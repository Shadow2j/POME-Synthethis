"""Durasi efek sesi dosis per fitur dgn koreksi perancu cuaca + rentang bootstrap + pembanding nol (27 Nov 2026).

Latar: kurva respons terkoreksi fase (analisis_sebelum_sesudah_dosis.py --fase) memberi TSS ~4 j, DO ~8 j, pH ~12 j, tetapi
kontrol negatif (cek_asumsi_bersih.py A) menunjukkan cuaca pun 'merespons' dosis sampai |z| 0,9 -> perancu hari/jam dosis.

Langkah:
1. Efek cara 1 & 2 (sama dgn analisis_sebelum_sesudah_dosis.py) utk fitur + radiasi & suhu air, placebo fase sama.
2. Koreksi cuaca: per kultur x fitur x cara x H, regresi di PLACEBO: efek_fitur ~ 1 + efek_radiasi + efek_suhu_air;
   efek terkoreksi = efek_fitur - b_rad x efek_radiasi - b_suhu x efek_suhu_air (kejadian & placebo), lalu distandarkan
   lagi dgn placebo fase sama -> z_terkoreksi.
3. Kejadian = SESI dosis (kejadian aksi berbeda di bin awal yg sama digabung) + versi khusus 1 aksi (KHUSUS).
4. Dua ukuran (arah harapan ARAH; median z antar kultur per jam, min 6 kultur):
   - durasi: efek 'mulai' bila z searah >= AMBANG di salah satu jam 1-3; durasi = jam terakhir sebelum 2 jam berturut-turut
     z searah < AMBANG (0 bila tidak mulai).
   - akhir_efek: jam terakhir dari rentetan >= 2 jam berturut-turut z searah >= AMBANG di mana pun (efek tertunda ikut);
     0 bila tidak ada. Bila = H_tersedia (jam terakhir dgn >= 6 kultur), efek mungkin lebih lama (tersensor).
   Rentang: bootstrap kultur 2000x. Pembanding nol: prosedur sama pada kejadian placebo acak (jumlah per kultur sama),
   1000x -> P(ukuran >= teramati | tanpa dosis).
5. Opsi --fase: kepekaan jendela placebo fase (hari). Besar dosis: per kultur, sesi dibagi besar/kecil di median volume
   sesi (log pompa) -> durasi per kelompok + selisih rata2 z jam 1..H_BANDING berpasangan per kultur (Wilcoxon).

Keluaran (menolak menimpa): outputs/durasi_<tag>_2026-11-27.xlsx + _<lembar>.csv
    python durasi_tss_do_ph.py                                     # tag tss_do_ph: tss do ph, 24 j, fase 2
    python durasi_tss_do_ph.py --fitur nh3 tds cod --h-maks 72 --tag nh3_tds_cod
    python durasi_tss_do_ph.py --fase 1 2 3 --tag tss_do_ph_kepekaan

Opsi --sumber sintetis (27 Nov, langkah 1 modul dosis): kolom state tiap kultur diganti nilai sintetis satu run
(<sint-dir>/synth_scale2000_m<model>_filtered.csv, run ..._m<model>_<ronde>) di timestamp yg sama. Jadwal dosis, jam
kalender & masker valid tetap dari data nyata (aksi sintetis = salinan nyata), jadi kejadian & placebo sama dgn analisis
nyata; bin tanpa baris sintetis (ditolak filter fisika) dianggap tidak valid. 1 replikat = 1 model x 1 ronde x 14 kultur.
    python durasi_tss_do_ph.py --fitur tss do ph nh3 tds cod --h-maks 24 --sumber sintetis --model 0 --tag sint_v5k5_m0
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import analisis_sebelum_sesudah_dosis as A
from analisis_pola_treatment import siapkan_data
from jalur_excel import jalur_excel

ARAH = {"tss": 1, "do": -1, "ph": 1, "nh3": -1, "tds": 1, "cod": 1}
KHUSUS = {"ph": "NaHCO3", "tds": "NaHCO3", "cod": "molase", "nh3": "molase"}
H_BANDING = {"tss": 3, "do": 4, "ph": 6, "nh3": 12, "tds": 24, "cod": 24}
CUACA = ["solar_radiation", "water_temp"]
AMBANG = [0.2, 0.25, 0.3]
AMBANG_UTAMA = 0.25
MIN_KULTUR, N_BOOT, N_NOL = 6, 2000, 1000
RNG = np.random.default_rng(0)
KUNCI = ["kultur", "metode", "H"]
H_MAKS = 24
STAT = ["n_placebo", "pmed", "pmad", "efek_koreksi", "z"]


def ganti_sintetis(data, sint_dir, model, ronde):
    """Kolom state data nyata -> nilai sintetis 1 run per kultur (timestamp sama); masker valid & aksi tetap nyata."""
    from config import ACTION_FEATURES, STATE_FEATURES
    s = pd.read_csv(os.path.join(sint_dir, f"synth_scale2000_m{model}_filtered.csv"),
                    usecols=["timestamp", "run_id", "kultur_asli", *STATE_FEATURES, *ACTION_FEATURES])
    s = s[s.run_id.str.endswith(f"_m{model}_{ronde}")]
    s["timestamp"] = pd.to_datetime(s.timestamp)
    out = {}
    for k, d in data.items():
        g = s[s.kultur_asli == k].set_index("timestamp")
        if g.empty:
            raise SystemExit(f"run sintetis m{model}_{ronde} K{k} tidak ada")
        x = g.reindex(d.timestamp)
        dif = np.nanmax(np.abs(x[ACTION_FEATURES].to_numpy() - d[ACTION_FEATURES].to_numpy()))
        assert dif < 1e-9, f"K{k}: aksi sintetis != nyata ({dif})"
        d = d.copy()
        for f in STATE_FEATURES:
            d[f] = x[f].to_numpy()
        d["valid"] = d["valid"].to_numpy() & ~x[STATE_FEATURES].isna().any(axis=1).to_numpy()
        out[k] = d
    print(f"sintetis m{model}_{ronde}: {len(out)} kultur dari {sint_dir}", flush=True)
    return out


def koreksi_cuaca(kj, pl, target):
    """-> (kj_r, pl_r) efek terkoreksi cuaca utk fitur target, + tabel koefisien."""
    pw = pl.pivot_table(index=["kultur", "t0", "metode", "H"], columns="fitur", values="efek").reset_index()
    kw = kj.pivot_table(index=["kultur", "aksi", "s", "t0", "bersama", "metode", "H"], columns="fitur",
                        values="efek").reset_index()
    koef, out_p, out_k = [], [], []
    for f in target:
        pf = pw.dropna(subset=[f, *CUACA])
        b = {}
        for key, g in pf.groupby(KUNCI):
            if len(g) < 20:
                continue
            X = np.column_stack([np.ones(len(g)), g[CUACA].to_numpy()])
            c, *_ = np.linalg.lstsq(X, g[f].to_numpy(), rcond=None)
            r2 = 1 - np.var(g[f].to_numpy() - X @ c) / max(np.var(g[f].to_numpy()), 1e-12)
            b[key] = c[1:]
            koef.append({"fitur": f, "kultur": key[0], "metode": key[1], "H": key[2], "n": len(g),
                         **{f"b_{w}": v for w, v in zip(CUACA, c[1:])}, "r2": r2})
        for src, dst, idx in ((pf, out_p, ["kultur", "t0"]), (kw.dropna(subset=[f, *CUACA]), out_k,
                                                              ["kultur", "aksi", "s", "t0", "bersama"])):
            if not len(src):
                continue
            bb = np.array([b.get(k, (np.nan, np.nan)) for k in zip(src.kultur, src.metode, src.H)])
            ef = src[f].to_numpy() - np.nansum(bb * src[CUACA].to_numpy(), axis=1)
            ef[np.isnan(bb).any(axis=1)] = np.nan
            dst.append(src[idx + ["metode", "H"]].assign(fitur=f, efek=ef).dropna(subset=["efek"]))
    return pd.concat(out_k, ignore_index=True), pd.concat(out_p, ignore_index=True), pd.DataFrame(koef)


def sesi(kj, f, khusus=None):
    g = kj[kj.fitur == f]
    if khusus:
        g = g[g.aksi == khusus]
    return g.sort_values("aksi").drop_duplicates(["kultur", "s", "metode", "H"])


def matriks(g, metode):
    """kultur x H (1..H_MAKS): median z per kultur."""
    return (g[(g.metode == metode) & (g.H <= H_MAKS)].groupby(["kultur", "H"]).z.median().unstack("H")
            .reindex(columns=range(1, H_MAKS + 1)))


def _ok(Z, arah, ambang):
    n = np.sum(~np.isnan(Z), axis=0)
    with np.errstate(all="ignore"):
        med = np.where(n >= MIN_KULTUR, np.nanmedian(Z, axis=0), np.nan) * arah
    return np.nan_to_num(med, nan=-np.inf) >= ambang


def durasi(Z, arah, ambang):
    """Efek mulai di jam 1-3; -> jam terakhir sebelum 2 jam berturut di bawah ambang."""
    ok = _ok(Z, arah, ambang)
    if not ok[:3].any():
        return 0
    for h in range(int(np.argmax(ok[:3])), len(ok) - 1):
        if not ok[h] and not ok[h + 1]:
            return h
    return len(ok)


def akhir_efek(Z, arah, ambang):
    """Jam terakhir dari rentetan >= 2 jam berturut z searah >= ambang (di mana pun); 0 bila tidak ada."""
    ok = _ok(Z, arah, ambang)
    dua = ok[:-1] & ok[1:]
    return int(np.flatnonzero(dua).max() + 2) if dua.any() else 0


def h_tersedia(Z):
    n = np.sum(~np.isnan(Z), axis=0)
    i = np.flatnonzero(n >= MIN_KULTUR)
    return int(i.max() + 1) if len(i) else 0


def kurva(g, metode, arah):
    Zm = matriks(g, metode)
    # efek dlm satuan fitur (efek - median placebo fase sama; sudah terkoreksi cuaca utk versi 'koreksi cuaca'):
    # median per kultur, lalu median & kuartil antar kultur
    Em = (g[(g.metode == metode) & (g.H <= H_MAKS)].groupby(["kultur", "H"]).efek_koreksi.median().unstack("H")
          .reindex(columns=range(1, H_MAKS + 1)))
    rows = []
    for h in Zm.columns:
        v = Zm[h].dropna()
        e = Em[h].dropna()
        p = float(wilcoxon(v).pvalue) if len(v) >= MIN_KULTUR and not np.all(v == 0) else np.nan
        rows.append({"H": h, "n_kultur": len(v), "median_z": v.median() if len(v) else np.nan,
                     "n_kultur_searah": int((np.sign(v) == arah).sum()), "p_kultur": p,
                     "median_efek_satuan": e.median() if len(e) else np.nan,
                     "p25_efek_satuan": e.quantile(0.25) if len(e) else np.nan,
                     "p75_efek_satuan": e.quantile(0.75) if len(e) else np.nan})
    return pd.DataFrame(rows), Zm


def nol(pl_f, n_per_kultur, metode, arah):
    """{(ukuran, ambang): array} pada kejadian placebo acak (jumlah per kultur = kejadian nyata)."""
    P = pl_f[(pl_f.metode == metode) & (pl_f.H <= H_MAKS)].pivot_table(index=["kultur", "t0"], columns="H", values="z")
    P = P.reindex(columns=range(1, H_MAKS + 1))
    per = {k: P.loc[k].to_numpy() for k in n_per_kultur.index if k in P.index.get_level_values(0)}
    hasil = {(u, a): [] for u in ("durasi", "akhir_efek") for a in AMBANG}
    for _ in range(N_NOL):
        Z = []
        for k, n in n_per_kultur.items():
            if k not in per:
                continue
            M = per[k]
            pick = M[RNG.choice(len(M), size=min(n, len(M)), replace=False)]
            with np.errstate(all="ignore"):
                Z.append(np.nanmedian(pick, axis=0))
        Z = np.array(Z)
        for a in AMBANG:
            hasil[("durasi", a)].append(durasi(Z, arah, a))
            hasil[("akhir_efek", a)].append(akhir_efek(Z, arah, a))
    return {k: np.array(v) for k, v in hasil.items()}


def ukur(Z, g, pl_f, metode, arah, base):
    rows = []
    nk = g[g.metode == metode].groupby("kultur").s.nunique()
    nl = nol(pl_f, nk, metode, arah)
    ht = h_tersedia(Z)
    for u, fn in (("durasi", durasi), ("akhir_efek", akhir_efek)):
        for a in AMBANG:
            boot = np.array([fn(Z[RNG.integers(0, len(Z), len(Z))], arah, a) for _ in range(N_BOOT)])
            d0 = fn(Z, arah, a)
            rows.append({**base, "metode": metode, "ukuran": u, "ambang_z": a, "n_kultur": len(Z), "H_tersedia": ht,
                         "nilai_jam": d0, "tersensor": bool(d0 > 0 and d0 >= ht), "boot_median": np.median(boot),
                         "boot_p25": np.percentile(boot, 25), "boot_p75": np.percentile(boot, 75),
                         "boot_p5": np.percentile(boot, 5), "boot_p95": np.percentile(boot, 95),
                         "boot_P_efek_ada": float(np.mean(boot > 0)),
                         "nol_P_ge_teramati": float(np.mean(nl[(u, a)] >= d0)) if d0 > 0 else np.nan,
                         "nol_median": float(np.median(nl[(u, a)])), "nol_p95": float(np.percentile(nl[(u, a)], 95))})
    return rows


def besar_dosis(kj, vol, target):
    """Per kultur, sesi dibagi besar/kecil di median volume sesi; cara 1."""
    rows, pas = [], []
    for f in target:
        arah = ARAH[f]
        g = sesi(kj, f)
        g = g[g.metode == "cara1"].merge(vol, on=["kultur", "s"], how="left")
        med = g.drop_duplicates(["kultur", "s"]).groupby("kultur").vol_sesi.median().rename("med_k")
        g = g.merge(med, on="kultur")
        g["kelompok"] = np.where(g.vol_sesi > g.med_k, "besar", "kecil")
        for kel, x in g.groupby("kelompok"):
            Z = matriks(x, "cara1").to_numpy()
            rows.append({"fitur": f, "kelompok": kel, "n_kultur": len(Z), "n_sesi": x.drop_duplicates(["kultur", "s"]).shape[0],
                         "median_vol_sesi_mL": x.drop_duplicates(["kultur", "s"]).vol_sesi.median(),
                         "durasi_jam": durasi(Z, arah, AMBANG_UTAMA), "akhir_efek_jam": akhir_efek(Z, arah, AMBANG_UTAMA),
                         "H_tersedia": h_tersedia(Z)})
        hb = H_BANDING[f]
        m = (g[g.H <= hb].groupby(["kultur", "kelompok"]).z.mean().unstack("kelompok").dropna())
        if {"besar", "kecil"} <= set(m.columns):
            dif = (m.besar - m.kecil) * arah
            pas.append({"fitur": f, "jam_dibandingkan": f"1-{hb}", "n_kultur_berpasangan": len(dif),
                        "median_selisih_z_searah_besar_minus_kecil": dif.median(),
                        "n_kultur_besar_lebih_kuat": int((dif > 0).sum()),
                        "p_kultur": float(wilcoxon(dif).pvalue) if len(dif) >= MIN_KULTUR else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(pas)


def main(argv=None):
    global H_MAKS
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitur", nargs="+", default=["tss", "do", "ph"])
    ap.add_argument("--h-maks", type=int, default=24)
    ap.add_argument("--fase", nargs="+", type=int, default=[2])
    ap.add_argument("--tag", default="tss_do_ph")
    ap.add_argument("--sumber", choices=["nyata", "sintetis"], default="nyata")
    ap.add_argument("--sint-dir", default=os.path.join("outputs", "scale2000_v5k5"))
    ap.add_argument("--model", type=int, default=0)
    ap.add_argument("--ronde", default="v0")
    args = ap.parse_args(argv)
    H_MAKS = args.h_maks
    target = {f: ARAH[f] for f in args.fitur}
    pre = os.path.join("outputs", f"durasi_{args.tag}_2026-11-27")
    xlsx = jalur_excel(f"{pre}.xlsx")
    if os.path.exists(xlsx):
        raise SystemExit(f"Menolak menimpa {xlsx}")
    A.FITUR = list(target) + CUACA
    A.FASE_HARI = args.fase[0]
    A.SINYAL.update({f: "logger" for f in CUACA})
    data = siapkan_data()
    if args.sumber == "sintetis":
        data = ganti_sintetis(data, args.sint_dir, args.model, args.ronde)
    kj0, pl0 = A.hitung(data)
    print(f"efek mentah: kejadian {len(kj0)}, placebo {len(pl0)}", flush=True)
    kj_r, pl_r, koef = koreksi_cuaca(kj0, pl0, target)
    vol = (kj0.drop_duplicates(["kultur", "aksi", "s"]).groupby(["kultur", "s"]).volume_mL.sum().rename("vol_sesi")
           .reset_index())
    kj0m, pl0m = kj0.drop(columns=STAT), pl0.drop(columns=STAT)

    kurva_rows, dur_rows, bd, bp = [], [], [], []
    for fase in args.fase:
        A.FASE_HARI = fase
        versi = {"tanpa koreksi cuaca": A.standarkan_fase(kj0m.copy(), pl0m.copy()),
                 "koreksi cuaca": A.standarkan_fase(kj_r.copy(), pl_r.copy())}
        for f, arah in target.items():
            labels = [("sesi dosis", None)] + ([(KHUSUS[f], KHUSUS[f])] if f in KHUSUS else [])
            for label, khusus in labels:
                for vn, (kj, pl) in versi.items():
                    g = sesi(kj, f, khusus)
                    for metode in ("cara1", "cara2"):
                        kv, Zm = kurva(g, metode, arah)
                        base = {"fitur": f, "kejadian": label, "versi": vn, "fase_hari": fase}
                        kurva_rows.append(kv.assign(**base, metode=metode))
                        Z = Zm.to_numpy()
                        if h_tersedia(Z) == 0:
                            continue
                        dur_rows += ukur(Z, g, pl[pl.fitur == f], metode, arah, base)
                        print(f"fase {fase} {f} {label} {vn} {metode} selesai", flush=True)
        if fase == args.fase[0]:
            bd, bp = besar_dosis(versi["koreksi cuaca"][0], vol, target)
    kv = pd.concat(kurva_rows, ignore_index=True)
    dur = pd.DataFrame(dur_rows)
    km = (koef.groupby(["fitur", "metode"]).agg(n_kelompok=("n", "size"), median_b_radiasi=("b_solar_radiation", "median"),
                                                 median_b_suhu_air=("b_water_temp", "median"), median_r2=("r2", "median"))
          .reset_index())
    T = []
    utama = dur[(dur.ambang_z == AMBANG_UTAMA) & (dur.metode == "cara1")]
    for r in utama.itertuples():
        nolp = "" if np.isnan(r.nol_P_ge_teramati) else f"; nol P(>= teramati) {r.nol_P_ge_teramati:.3f}"
        T.append((f"{r.fitur} ({r.kejadian}, {r.versi}, fase +-{r.fase_hari} h, cara1): {r.ukuran}",
                  f"{'>= ' if r.tersensor else ''}{r.nilai_jam} j (data s.d. {r.H_tersedia} j); bootstrap median {r.boot_median:.0f} j, "
                  f"50 % {r.boot_p25:.0f}-{r.boot_p75:.0f}, 90 % {r.boot_p5:.0f}-{r.boot_p95:.0f}, P(efek ada) {r.boot_P_efek_ada:.2f}"
                  f"{nolp}, p95 nol {r.nol_p95:.0f} j"))
    for r in bd.itertuples():
        T.append((f"Besar dosis {r.fitur} {r.kelompok}", f"{r.n_sesi} sesi, {r.n_kultur} kultur, median {r.median_vol_sesi_mL:.0f} mL: "
                  f"durasi {r.durasi_jam} j, akhir efek {r.akhir_efek_jam} j (data s.d. {r.H_tersedia} j)"))
    for r in bp.itertuples():
        T.append((f"Besar vs kecil {r.fitur} (jam {r.jam_dibandingkan})", f"selisih z searah {r.median_selisih_z_searah_besar_minus_kecil:+.2f}, "
                  f"besar lebih kuat di {r.n_kultur_besar_lebih_kuat}/{r.n_kultur_berpasangan} kultur, p {r.p_kultur:.3f}"))
    for r in km.itertuples():
        T.append((f"Koreksi cuaca {r.fitur} {r.metode}", f"median koef radiasi {r.median_b_radiasi:+.3g}, suhu air "
                  f"{r.median_b_suhu_air:+.3g}, median R2 placebo {r.median_r2:.2f}"))
    T = pd.DataFrame(T, columns=["topik", "temuan (dihitung skrip)"])
    lembar = {"Temuan": T, "Penjelasan": pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[1:3]]}),
              "Durasi": dur, "Kurva": kv, "Besar_dosis": bd, "Besar_vs_kecil": bp, "Koef_cuaca_ringkas": km, "Koef_cuaca": koef}
    for nm, df in lembar.items():
        df.to_csv(f"{pre}_{nm}.csv", index=False)
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(4).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                w = 130 if (nm in ("Temuan", "Penjelasan") and i == df.shape[1]) else min(max(10, len(str(col)) + 2), 26)
                ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    for r in T.itertuples():
        print(f"- [{r.topik}] {r[2]}")
    print("tersimpan", xlsx)
    return 0


if __name__ == "__main__":
    sys.exit(main())

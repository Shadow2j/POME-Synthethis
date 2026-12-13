"""Validasi kernel dosis v8, uji U2 (30 Nov 2026): LOCO prediktif, data NYATA saja, tanpa generator.

Rancangan: ../docs/RANCANGAN_VALIDASI_KERNEL_DOSIS_2026-11-30.md bagian U2. Pertanyaan: apakah kurva kernel yg dibuat
TANPA kultur k menebak efek nyata di kultur k lebih baik daripada tebakan "tanpa efek" (kurva 0)?

Per pasangan (pH <- NaHCO3, NH3 <- molase, TSS <- sesi dosis; DO tidak, modul DO mati) dan per kultur k:
- Efek per kultur = kernel_dosis.efek_per_kultur (cara 1, koreksi cuaca, placebo fase +-2 hari, satuan fitur, median per
  jam H). Koreksi cuaca & placebo dihitung di dalam tiap kultur, jadi tidak ada informasi antar kultur di langkah ini.
- Prediksi = kernel_dosis.kurva(efek tanpa k, D_-k): median antar kultur sisanya, dihaluskan, dipotong di D_-k + taper.
  D_-k = durasi_tss_do_ph.durasi (median z, ambang 0,25, min 6 kultur) dihitung ulang TANPA k -> bentuk tidak bocor.
- Kenyataan = kurva efek kultur k sendiri. Jendela nilai = jam 1..D_semua (D dari semua kultur = jendela pakai v8);
  jendela ini tidak memakai hasil k utk membentuk prediksi. Jam tanpa data di kultur k dilewati.
- Ukuran: RMSE kernel vs RMSE tebakan nol (menang bila lebih kecil), arah (tanda luas sama), rasio luas nyata k / luas
  prediksi, cakupan rentang v8: luas sintetis v8 / luas nyata = r_s + U(0, c) x (1 - r_s) (r_s = rasio_sint_dipakai,
  c = faktor_atas, dari kernel_dosis_2026-11-27_v2_Ringkasan = semua kultur, sedikit bocor; dicatat) dan v8b U(2-c, c).
- Ringkasan: jumlah kultur menang, Wilcoxon bertanda satu sisi (RMSE nol - RMSE kernel > 0, unit = kultur) + Holm antar
  3 pasangan, uji binomial arah, % cakupan. Kriteria rancangan: menang >= 8/11 dan p <= 0,05.
- Tambahan NH3: Spearman dalam kultur antara volume sesi molase (log pompa, peringkat saja) dan luas efek NH3 per sesi
  jam 1..D -> menguji aturan pengali x peringkat volume v8. Ringkasan: median rho, uji Wilcoxon rho != 0 antar kultur.

Keluaran (menolak menimpa): outputs/validasi_kernel_dosis_2026-11-30_U2_{per_kultur,kurva,ringkasan,volume_nh3,
Penjelasan}.csv + outputs/excels/validasi_kernel_dosis_2026-11-30_U2.xlsx
    python validasi_kernel_dosis.py --loco
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon

import analisis_sebelum_sesudah_dosis as A
import durasi_tss_do_ph as D
import kernel_dosis as K
from analisis_pola_treatment import siapkan_data
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "validasi_kernel_dosis_2026-11-30_U2")
RING_KERNEL = os.path.join("outputs", "kernel_dosis_2026-11-27_v2_Ringkasan.csv")
PASANGAN = [p for p in K.PASANGAN if p[0] != "do"]
MIN_SESI_VOL = 4


def hitung_efek(data):
    """Sama dgn kernel_dosis.efek_per_kultur, tetapi juga mengembalikan matriks z (utk durasi) dan tabel sesi."""
    target = {f: D.ARAH[f] for f, *_ in K.PASANGAN}
    A.FITUR = list(target) + D.CUACA
    A.FASE_HARI = K.FASE
    A.SINYAL.update({f: "logger" for f in D.CUACA})
    kj0, pl0 = A.hitung(data)
    kj_r, pl_r, _ = D.koreksi_cuaca(kj0, pl0, target)
    kj, _ = A.standarkan_fase(kj_r, pl_r)
    E, Z, S = {}, {}, {}
    for f, _, khusus, _ in PASANGAN:
        g = D.sesi(kj, f, khusus)
        g = g[(g.metode == "cara1") & (g.H <= K.H_MAKS)]
        E[f] = (g.groupby(["kultur", "H"]).efek_koreksi.median().unstack("H")
                .reindex(columns=range(1, K.H_MAKS + 1)))
        Z[f] = D.matriks(g, "cara1")
        S[f] = g
    return E, Z, S, kj0


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def uji_loco(E, Z, ring):
    rows, kurva_rows = [], []
    for f, kej, _, _ in PASANGAN:
        arah = D.ARAH[f]
        d_semua = D.durasi(Z[f].to_numpy(), arah, D.AMBANG_UTAMA)
        assert d_semua == K.durasi_nyata(f, kej, [p for p in K.PASANGAN if p[0] == f][0][3]), f"{f}: durasi != Durasi.csv"
        r = ring.loc[f]
        rs, c = float(r.rasio_sint_dipakai), float(r.faktor_atas)
        for k in E[f].index:
            nyata = E[f].loc[k].to_numpy()
            if not np.isfinite(nyata[:d_semua]).any():
                continue
            d_k = D.durasi(Z[f].drop(index=k).to_numpy(), arah, D.AMBANG_UTAMA)
            pred = K.kurva(E[f].drop(index=k), d_k)[1:]          # H = 1..H_MAKS
            jam = np.arange(1, d_semua + 1)
            m = np.isfinite(nyata[:d_semua])
            y, p = nyata[:d_semua][m], pred[:d_semua][m]
            r_k, r_0 = rmse(p, y), rmse(np.zeros_like(y), y)
            luas_y, luas_p = float(y.sum()), float(p.sum())
            rasio = luas_y / luas_p if luas_p != 0 else np.nan
            rows.append({"fitur": f, "kejadian": kej, "kultur": k, "durasi_semua_jam": d_semua, "durasi_tanpa_k_jam": d_k,
                         "n_jam_dinilai": int(m.sum()), "rmse_kernel": r_k, "rmse_nol": r_0,
                         "skill": 1 - r_k / r_0 if r_0 > 0 else np.nan, "kernel_menang": bool(r_k < r_0),
                         "luas_nyata_k": luas_y, "luas_prediksi": luas_p,
                         "arah_sama": bool(np.sign(luas_y) == np.sign(luas_p) and luas_p != 0),
                         "nyata_searah_harapan": bool(np.sign(luas_y) == arah),
                         "rasio_luas_nyata_per_prediksi": rasio,
                         "cakup_v8": bool(np.isfinite(rasio) and rs <= rasio <= rs + c * (1 - rs)),
                         "cakup_v8b": bool(np.isfinite(rasio) and rs + max(0.0, 2 - c) * (1 - rs) <= rasio <= rs + c * (1 - rs))})
            for h, yy, pp in zip(jam, nyata[:d_semua], pred[:d_semua]):
                kurva_rows.append({"fitur": f, "kultur": k, "H": int(h), "efek_nyata_k": yy, "prediksi_kernel_tanpa_k": pp})
    return pd.DataFrame(rows), pd.DataFrame(kurva_rows)


def ringkas(per, ring):
    out = []
    for f, g in per.groupby("fitur", sort=False):
        dif = (g.rmse_nol - g.rmse_kernel).to_numpy()
        p_w = float(wilcoxon(dif, alternative="greater").pvalue) if np.any(dif != 0) else 1.0
        n_arah = int(g.arah_sama.sum())
        r = ring.loc[f]
        rs, c = float(r.rasio_sint_dipakai), float(r.faktor_atas)
        out.append({"fitur": f, "kejadian": g.kejadian.iloc[0], "n_kultur": len(g),
                    "durasi_semua_jam": int(g.durasi_semua_jam.iloc[0]),
                    "durasi_tanpa_k_min": int(g.durasi_tanpa_k_jam.min()), "durasi_tanpa_k_max": int(g.durasi_tanpa_k_jam.max()),
                    "n_kernel_menang": int(g.kernel_menang.sum()), "median_skill": float(g.skill.median()),
                    "median_rmse_kernel": float(g.rmse_kernel.median()), "median_rmse_nol": float(g.rmse_nol.median()),
                    "p_wilcoxon_satu_sisi": p_w,
                    "n_arah_sama": n_arah, "p_binomial_arah": float(binomtest(n_arah, len(g), 0.5, alternative="greater").pvalue),
                    "n_nyata_searah_harapan": int(g.nyata_searah_harapan.sum()),
                    "median_rasio_luas": float(g.rasio_luas_nyata_per_prediksi.median()),
                    "rentang_v8": f"[{rs:.3f}; {rs + c * (1 - rs):.3f}]",
                    "pct_cakup_v8": 100 * float(g.cakup_v8.mean()), "pct_cakup_v8b": 100 * float(g.cakup_v8b.mean())})
    df = pd.DataFrame(out)
    # Holm antar pasangan
    p = df.p_wilcoxon_satu_sisi.to_numpy()
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    df["p_holm"] = adj
    df["lolos_kriteria"] = (df.n_kernel_menang >= np.ceil(8 / 11 * df.n_kultur)) & (df.p_holm <= 0.05)
    return df


def uji_volume_nh3(S, kj0, d_nh3):
    """Spearman dalam kultur: volume sesi molase vs luas efek NH3 per sesi jam 1..D."""
    g = S["nh3"][S["nh3"].H <= d_nh3]
    luas = g.groupby(["kultur", "s"]).efek_koreksi.agg(["sum", "count"]).reset_index()
    luas = luas[luas["count"] == d_nh3]
    vol = (kj0[kj0.aksi == "molase"].drop_duplicates(["kultur", "s"])[["kultur", "s", "volume_mL"]])
    x = luas.merge(vol, on=["kultur", "s"], how="inner")
    rows = []
    for k, h in x.groupby("kultur"):
        if len(h) < MIN_SESI_VOL or h.volume_mL.nunique() < 2:
            rows.append({"kultur": k, "n_sesi": len(h), "rho": np.nan, "p": np.nan})
            continue
        res = spearmanr(h.volume_mL, h["sum"])
        rows.append({"kultur": k, "n_sesi": len(h), "rho": float(res.statistic), "p": float(res.pvalue)})
    df = pd.DataFrame(rows)
    rho = df.rho.dropna().to_numpy()
    # aturan v8: volume lebih besar -> efek lebih besar searah (NH3 turun) -> rho harapan negatif
    p_all = float(wilcoxon(rho).pvalue) if len(rho) >= 6 and np.any(rho != 0) else np.nan
    ring = pd.DataFrame([{"kultur": "RINGKASAN", "n_sesi": int(df.n_sesi.sum()), "rho": float(np.median(rho)) if len(rho) else np.nan,
                          "p": p_all, "n_kultur_dinilai": len(rho), "n_rho_negatif": int((rho < 0).sum()),
                          "n_p_lt_005": int((df.p < 0.05).sum())}])
    return pd.concat([df, ring], ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--loco", action="store_true", help="U2 LOCO prediktif (satu-satunya mode yg sudah ada)")
    a = ap.parse_args(argv)
    if not a.loco:
        raise SystemExit("Pilih mode: --loco (U1/U3 belum dibuat)")
    xl = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xl) or os.path.exists(f"{PRE}_ringkasan.csv"):
        raise SystemExit(f"Menolak menimpa {PRE}*")
    ring = pd.read_csv(RING_KERNEL).set_index("fitur")
    data = siapkan_data()
    E, Z, S, kj0 = hitung_efek(data)
    # cek: median antar kultur = kernel 'nyata' semua kultur di kernel_dosis v2
    kern = pd.read_csv(os.path.join("outputs", "kernel_dosis_2026-11-27_v2_Kernel.csv"))
    for f, *_ in PASANGAN:
        dd = int(ring.loc[f].durasi_jam)
        ref = kern[(kern.fitur == f) & (kern.kultur_keluar == 0)].set_index("H").nyata
        mine = K.kurva(E[f], dd)[ref.index.to_numpy()]
        assert np.nanmax(np.abs(mine - ref.to_numpy())) < 1e-9, f"{f}: kernel != kernel_dosis v2"
    print("cek kernel semua kultur = kernel_dosis v2: OK", flush=True)

    per, kv = uji_loco(E, Z, ring)
    rk = ringkas(per, ring)
    vol = uji_volume_nh3(S, kj0, int(rk.set_index("fitur").loc["nh3"].durasi_semua_jam))
    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:3]]})
    lembar = {"ringkasan": rk, "per_kultur": per, "kurva": kv, "volume_nh3": vol, "Penjelasan": penj}
    for nm, df in lembar.items():
        df.to_csv(f"{PRE}_{nm}.csv", index=False)
    with pd.ExcelWriter(xl, engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(5).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 130 if nm == "Penjelasan" else min(max(10, len(str(col)) + 2), 26)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(rk.round(4).T.to_string())
        print(per.round(4).to_string(index=False))
        print(vol.round(4).to_string(index=False))
    print("tersimpan", xl, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

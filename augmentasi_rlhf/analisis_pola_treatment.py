"""Analisis POLA treatment di data nyata (18 Nov 2026): jadwal dosis, kebijakan (kapan dosis diberi) & respons tertunda.

Melengkapi analisis_sebab_treatment.py (17 Nov; efek 1-24 jam: tidak terbukti). Tujuannya bahan generator sintetis:
aksi seperti apa yg realistis dan apakah ada respons state yg bisa ditiru. Data 15 menit pipeline (load_cultures),
14 kultur ml_loco.FOLDS (TIMEVAE_PAKAI_K5=1), bin valid & K4 sesudah 7 Nov 12:00 dibuang (uji_treatment.siapkan).
Volume = log pompa (diragukan, lihat cek_log_dosis); pola WAKTU dosis tetap dipakai.

1. Jadwal   : kejadian dosis (uji_treatment.kejadian_dosis: bin berjarak <= 1 jam digabung) per kultur x aksi -> jumlah,
              volume, selang antar kejadian, jam & hari kultivasi.
2. Kombinasi: kejadian gabungan (dosis aksi mana pun) -> kombinasi aksi & rasio volume molase / NaHCO3.
3. Kebijakan: keadaan sebelum dosis vs saat sama tanpa dosis. Pembanding tiap kejadian = bin dgn jam kalender +-1 jam,
              +-3 hari, tanpa dosis apa pun +-1 jam, data valid. Persentil kejadian di antara pembandingnya utk
              level (rata2 1 jam sebelum) & tren (level - level 4 jam sebelumnya). Unit = kultur (median persentil),
              Wilcoxon vs 0,5, Holm per aksi.
4. Respons  : lintasan d(L) = r4[s+L] - r4[s-1] (r4 = rata2 1 jam) utk L = -24..+48 jam, dikurangi median pembanding
              (pembanding sama dgn 3, lintasan dihitung dgn cara sama); z = efek / (1,4826 MAD pembanding). Unit = kultur
              (median z), Wilcoxon, Holm per aksi atas fitur x lag uji. Lag NEGATIF = placebo: kalau "efek" sudah ada
              sebelum dosis, itu tren / kebijakan, bukan akibat dosis.
Keluaran (menolak menimpa): outputs/pola_treatment_2026-11-18_<lembar>.csv + outputs/pola_treatment_2026-11-18.xlsx.
    python analisis_pola_treatment.py
"""
from __future__ import annotations

import os

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from ml_loco import FOLDS, _holm
from timevae_similar import DATASET_PATH, load_cultures
from uji_treatment import NAMA, _r4, generasi, kejadian_dosis, menit_per_bin, siapkan
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "pola_treatment_2026-11-18")
AKSI = list(NAMA)[:3]                       # nahco3_dose, molasses_dose, algae_dose
FITUR = ["ph", "nh3", "tss", "do", "cod", "tds"]
SINYAL = {"ph": "logger", "nh3": "logger", "tss": "logger (1,5 x kekeruhan)", "do": "interpolasi lab (K1-9)",
          "cod": "interpolasi lab (K1-9)", "tds": "interpolasi lab (K1-9)"}
LAG_JAM = np.arange(-24, 49)                # kurva lengkap, per jam
LAG_UJI = [-24, -12, -4, -1, 1, 2, 4, 8, 12, 24, 48]
JARAK, TOL_MENIT, BEBAS, MIN_PEMB = 288, 60, 4, 3


def bin_dosis(d):
    return np.vstack([d[a].to_numpy(float) > 0 for a in AKSI]).any(axis=0)


def pembanding(d, s, ada_dosis, valid):
    """Bin pembanding kejadian mulai s: jam kalender +-1 jam, +-3 hari, |c - s| > 1 jam, tanpa dosis apa pun di
    [c-4, c+4], valid di [c-4, c]."""
    n = len(d)
    mj = d["menit_jam"].to_numpy()
    c = np.arange(max(BEBAS + 16, s - JARAK), min(n - BEBAS, s + JARAK + 1))
    dm = np.abs(mj[c] - mj[s])
    c = c[(np.minimum(dm, 1440 - dm) <= TOL_MENIT) & (np.abs(c - s) > BEBAS)]
    cs = np.concatenate([[0], np.cumsum(ada_dosis)])
    cv = np.concatenate([[0], np.cumsum(~valid)])
    ok = (cs[c + BEBAS + 1] - cs[c - BEBAS] == 0) & (cv[c + 1] - cv[c - BEBAS] == 0)
    return c[ok]


def siapkan_data():
    data = siapkan(load_cultures(DATASET_PATH), menit_per_bin())
    assert sorted(data) == FOLDS, sorted(data)
    for d in data.values():
        d["hari"] = (d.timestamp - d.timestamp.iloc[0]).dt.total_seconds() / 86400
    return data


def jadwal(data):
    rows = []
    for k, d in data.items():
        lama = d.hari.iloc[-1]
        for a in AKSI:
            ev = kejadian_dosis(d, a)
            r = {"kultur": k, "generasi": generasi(k), "aksi": NAMA[a], "lama_kultivasi_hari": round(lama, 1),
                 "n_kejadian": len(ev)}
            if ev:
                s = np.array([e[0] for e in ev])
                v = np.array([e[2] for e in ev])
                jam = d.timestamp.iloc[s].dt.hour.to_numpy()
                gap = np.diff(d.hari.iloc[s].to_numpy()) * 24
                r.update({"kejadian_per_hari": len(ev) / lama, "total_mL": v.sum(), "median_mL": np.median(v),
                          "p10_mL": np.percentile(v, 10), "p90_mL": np.percentile(v, 90),
                          "n_volume_berbeda": len(np.unique(np.round(v, 2))),
                          "median_selang_jam": np.median(gap) if len(gap) else np.nan,
                          "p10_selang_jam": np.percentile(gap, 10) if len(gap) else np.nan,
                          "hari_dosis_pertama": d.hari.iloc[s[0]], "hari_dosis_terakhir": d.hari.iloc[s[-1]],
                          "pct_jam_00_06": np.mean(jam < 6) * 100, "pct_jam_06_12": np.mean((jam >= 6) & (jam < 12)) * 100,
                          "pct_jam_12_18": np.mean((jam >= 12) & (jam < 18)) * 100, "pct_jam_18_24": np.mean(jam >= 18) * 100,
                          "jam_tersering": int(np.bincount(jam, minlength=24).argmax())})
            rows.append(r)
    return pd.DataFrame(rows)


def per_hari(data):
    rows = []
    for k, d in data.items():
        h = d.hari.astype(int)
        for a in AKSI:
            g = d.groupby(h)[a].sum()
            for hari, v in g.items():
                rows.append({"kultur": k, "generasi": generasi(k), "aksi": NAMA[a], "hari": hari, "mL": v})
    t = pd.DataFrame(rows)
    return (t.groupby(["generasi", "aksi", "hari"])
            .agg(n_kultur=("kultur", "nunique"), n_kultur_ada_dosis=("mL", lambda x: int((x > 0).sum())),
                 median_mL=("mL", "median"), rata_mL=("mL", "mean")).reset_index())


def kombinasi(data):
    rows, ras = [], []
    for k, d in data.items():
        ada = bin_dosis(d)
        tmp = d.assign(_any=ada.astype(float))
        for s, e, _ in kejadian_dosis(tmp, "_any"):
            v = {NAMA[a]: float(d[a].iloc[s:e + 1].sum()) for a in AKSI}
            rows.append({"kultur": k, "generasi": generasi(k), "kombinasi": " + ".join(x for x in v if v[x] > 0),
                         **{f"{x}_mL": y for x, y in v.items()}})
            if v["molase"] > 0 and v["NaHCO3"] > 0:
                ras.append({"kultur": k, "generasi": generasi(k), "rasio": v["molase"] / v["NaHCO3"]})
    ev = pd.DataFrame(rows)
    kb = (ev.groupby(["generasi", "kombinasi"]).size().rename("n_kejadian").reset_index())
    kb["pct_dlm_generasi"] = kb.n_kejadian / kb.groupby("generasi").n_kejadian.transform("sum") * 100
    r = pd.DataFrame(ras)
    rr = (r.groupby("generasi").agg(n=("rasio", "size"), pct_sama_persis=("rasio", lambda x: np.mean(np.isclose(x, 1)) * 100),
                                    median_rasio=("rasio", "median"), p10=("rasio", lambda x: np.percentile(x, 10)),
                                    p90=("rasio", lambda x: np.percentile(x, 90))).reset_index())
    return kb.sort_values(["generasi", "n_kejadian"], ascending=[True, False]), rr, ev


def kejadian_semua(data):
    """Per kultur x aksi x kejadian: pembanding + nilai yg dibutuhkan kebijakan & respons."""
    L = LAG_JAM * 4
    out_k, out_r = [], []
    for k, d in data.items():
        valid = d["valid"].to_numpy()
        ada = bin_dosis(d)
        n = len(d)
        r4 = {}
        for f in FITUR:
            x = _r4(d[f].to_numpy(float))
            x[~valid] = np.nan
            r4[f] = x
        for a in AKSI:
            for s, e, vol in kejadian_dosis(d, a):
                if s - 20 < 0 or not valid[s - 4:s].all():
                    continue
                c = pembanding(d, s, ada, valid)
                if len(c) < MIN_PEMB:
                    continue
                lain = [NAMA[b] for b in AKSI if b != a and d[b].iloc[max(0, s - 4):e + 5].sum() > 0]
                base = {"kultur": k, "generasi": generasi(k), "aksi": NAMA[a], "s": s, "volume_mL": vol,
                        "jam": int(d.timestamp.iloc[s].hour), "hari": d.hari.iloc[s], "n_pembanding": len(c),
                        "bersama": "+".join(lain) or "sendiri"}
                for f in FITUR:
                    x = r4[f]
                    lv_e, lv_c = x[s - 1], x[c - 1]
                    tr_e, tr_c = x[s - 1] - x[s - 17], x[c - 1] - x[c - 17]
                    rows = {}
                    for nama, ve, vc in (("level", lv_e, lv_c), ("tren_4jam", tr_e, tr_c)):
                        vc = vc[~np.isnan(vc)]
                        rows[f"persentil_{nama}"] = (np.nan if np.isnan(ve) or len(vc) < MIN_PEMB else
                                                     (np.sum(vc < ve) + 0.5 * np.sum(vc == ve)) / len(vc))
                    out_k.append({**base, "fitur": f, **rows})
                    ie = s + L
                    ye = np.where((ie >= 0) & (ie < n), x[np.clip(ie, 0, n - 1)], np.nan) - x[s - 1]
                    ic = c[:, None] + L[None, :]
                    yc = np.where((ic >= 0) & (ic < n), x[np.clip(ic, 0, n - 1)], np.nan) - x[c - 1][:, None]
                    with np.errstate(all="ignore"):
                        nc = np.sum(~np.isnan(yc), axis=0)
                        med = np.nanmedian(yc, axis=0)
                        mad = 1.4826 * np.nanmedian(np.abs(yc - med), axis=0)
                    ef = ye - med
                    z = np.where((nc >= MIN_PEMB) & (mad > 0), ef / np.where(mad > 0, mad, 1), np.nan)
                    out_r.append(pd.DataFrame({**base, "fitur": f, "lag_jam": LAG_JAM, "efek": np.where(nc >= MIN_PEMB, ef, np.nan),
                                               "z": z}))
    return pd.DataFrame(out_k), pd.concat(out_r, ignore_index=True)


def _wil(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 6 or np.all(x == 0):
        return np.nan
    return float(wilcoxon(x).pvalue)


def kebijakan(kej):
    rows = []
    for (gen_lbl, gl) in (("K1-16", ["K1-9", "K10-16"]), ("K1-9", ["K1-9"]), ("K10-16", ["K10-16"])):
        g0 = kej[kej.generasi.isin(gl)]
        for (a, f), g in g0.groupby(["aksi", "fitur"]):
            for ukuran in ("level", "tren_4jam"):
                col = f"persentil_{ukuran}"
                pk = g.groupby("kultur")[col].median()
                rows.append({"generasi": gen_lbl, "aksi": a, "fitur": f, "ukuran": ukuran, "sinyal": SINYAL[f],
                             "n_kejadian": int(g[col].notna().sum()), "n_kultur": int(pk.notna().sum()),
                             "median_persentil": g[col].median(), "median_persentil_per_kultur": pk.median(),
                             "n_kultur_di_bawah_0_5": int((pk < 0.5).sum()), "n_kultur_di_atas_0_5": int((pk > 0.5).sum()),
                             "p_kultur": _wil(pk - 0.5)})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for _, idx in t.groupby(["generasi", "aksi"]).groups.items():
        ok = t.loc[idx, "p_kultur"].notna()
        ii = t.loc[idx][ok].index
        t.loc[ii, "p_holm"] = _holm(t.loc[ii, "p_kultur"].to_numpy())
    t["arah"] = np.where(t.median_persentil_per_kultur < 0.5, "lebih rendah dari biasa", "lebih tinggi dari biasa")
    t["nyata"] = (t.p_holm < 0.05) & ((t.median_persentil_per_kultur - 0.5).abs() >= 0.1)
    return t


def respons(rsp):
    kurva = (rsp.groupby(["aksi", "fitur", "lag_jam"])
             .agg(n_kejadian=("z", lambda x: int(x.notna().sum())), median_z=("z", "median"), median_efek=("efek", "median"))
             .reset_index())
    pk = rsp.groupby(["aksi", "fitur", "lag_jam", "kultur"]).agg(z=("z", "median"), efek=("efek", "median")).reset_index()
    kk = (pk.groupby(["aksi", "fitur", "lag_jam"])
          .agg(n_kultur=("z", lambda x: int(x.notna().sum())), median_z_kultur=("z", "median"),
               median_efek_kultur=("efek", "median"), n_kultur_naik=("z", lambda x: int((x > 0).sum())),
               n_kultur_turun=("z", lambda x: int((x < 0).sum()))).reset_index())
    kurva = kurva.merge(kk, on=["aksi", "fitur", "lag_jam"])
    uji = kurva[kurva.lag_jam.isin(LAG_UJI)].copy()
    uji["p_kultur"] = [_wil(pk[(pk.aksi == a) & (pk.fitur == f) & (pk.lag_jam == l)].z)
                       for a, f, l in zip(uji.aksi, uji.fitur, uji.lag_jam)]
    uji["p_holm"] = np.nan
    for _, idx in uji.groupby("aksi").groups.items():
        ok = uji.loc[idx, "p_kultur"].notna()
        ii = uji.loc[idx][ok].index
        uji.loc[ii, "p_holm"] = _holm(uji.loc[ii, "p_kultur"].to_numpy())
    uji["nyata"] = (uji.p_holm < 0.05) & (uji.median_z_kultur.abs() >= 0.25)
    uji["jenis_lag"] = np.where(uji.lag_jam < 0, "placebo (sebelum dosis)", "sesudah dosis")
    uji["sinyal"] = uji.fitur.map(SINYAL)
    # ketergantungan volume: gabungan semua kejadian (tercampur beda generasi: K1-9 volume besar) DAN di dalam kultur
    # (Spearman per kultur dgn >= 8 kejadian & >= 3 volume berbeda, lalu Wilcoxon antar kultur) -> yg dipakai = dalam kultur
    vol = []
    for (a, f, l), g in rsp[rsp.lag_jam.isin([x for x in LAG_UJI if x > 0])].groupby(["aksi", "fitur", "lag_jam"]):
        g = g.dropna(subset=["efek"])
        rho, p = spearmanr(g.volume_mL, g.efek) if len(g) >= 10 else (np.nan, np.nan)
        rk = [spearmanr(x.volume_mL, x.efek)[0] for _, x in g.groupby("kultur")
              if len(x) >= 8 and x.volume_mL.nunique() >= 3]
        rk = np.array([r for r in rk if not np.isnan(r)])
        vol.append({"aksi": a, "fitur": f, "lag_jam": l, "n": len(g), "spearman_gabungan": rho, "p_gabungan": p,
                    "n_kultur": len(rk), "median_spearman_dlm_kultur": np.median(rk) if len(rk) else np.nan,
                    "n_kultur_positif": int((rk > 0).sum()), "p_dlm_kultur": _wil(rk)})
    vol = pd.DataFrame(vol)
    vol["p_holm_dlm_kultur"] = np.nan
    ok = vol.p_dlm_kultur.notna()
    vol.loc[ok, "p_holm_dlm_kultur"] = _holm(vol.loc[ok, "p_dlm_kultur"].to_numpy())
    return kurva, uji, vol


def temuan(jd, kb, rr, kbj, uji, vol, ph):
    T = []
    for gen, g in jd.groupby("generasi"):
        for a, x in g.groupby("aksi"):
            x = x[x.n_kejadian > 0]
            T.append(("Jadwal", f"{gen} {a}: {len(x)} kultur diberi; median {x.kejadian_per_hari.median():.2f} kejadian/hari, "
                      f"volume median {x.median_mL.median():.1f} mL (p10-p90 antar kultur {x.p10_mL.median():.1f}-{x.p90_mL.median():.1f}), "
                      f"selang median {x.median_selang_jam.median():.1f} jam; jam 00-06 {x.pct_jam_00_06.median():.0f}%, "
                      f"06-12 {x.pct_jam_06_12.median():.0f}%, 12-18 {x.pct_jam_12_18.median():.0f}%, 18-24 {x.pct_jam_18_24.median():.0f}%"))
    for gen, g in kb.groupby("generasi"):
        top = g.head(3)
        T.append(("Kombinasi", f"{gen}: " + "; ".join(f"{r.kombinasi} {r.pct_dlm_generasi:.0f}%" for r in top.itertuples())))
    for r in rr.itertuples():
        T.append(("Rasio molase/NaHCO3", f"{r.generasi}: {r.n} kejadian berdua; sama persis {r.pct_sama_persis:.0f}%, "
                  f"median rasio {r.median_rasio:.2f} (p10-p90 {r.p10:.2f}-{r.p90:.2f})"))
    for gen in ("K1-9", "K10-16"):
        g = ph[ph.generasi == gen]
        aktif = g[g.n_kultur_ada_dosis > 0]
        T.append(("Hari kultivasi", f"{gen}: dosis ada di hari " + ", ".join(
            f"{a} {int(x.hari.min())}-{int(x.hari.max())}" for a, x in aktif.groupby("aksi"))))
    k = kbj[(kbj.generasi == "K1-16") & kbj.nyata]
    T.append(("Kebijakan (K1-16)", "; ".join(f"{r.aksi} diberi saat {r.fitur} {r.ukuran} {r.arah} (persentil {r.median_persentil_per_kultur:.2f}, "
                                              f"{r.n_kultur_di_bawah_0_5 if r.median_persentil_per_kultur < 0.5 else r.n_kultur_di_atas_0_5}/{r.n_kultur} kultur, "
                                              f"Holm {r.p_holm:.3f}; sinyal {r.sinyal})" for r in k.itertuples()) or "tidak ada yg nyata"))
    for gl in ("K1-9", "K10-16"):
        k = kbj[(kbj.generasi == gl) & kbj.nyata]
        T.append((f"Kebijakan ({gl})", "; ".join(f"{r.aksi}: {r.fitur} {r.ukuran} {r.median_persentil_per_kultur:.2f}" for r in k.itertuples())
                  or "tidak ada yg nyata (n kultur kecil)"))
    for jenis in ("sesudah dosis", "placebo (sebelum dosis)"):
        u = uji[(uji.jenis_lag == jenis) & uji.nyata]
        T.append((f"Respons {jenis}", f"{len(u)} dari {int((uji.jenis_lag == jenis).sum())} uji nyata (Holm < 0,05 & |median z| >= 0,25)"
                  + (": " + "; ".join(f"{r.aksi}->{r.fitur} {r.lag_jam:+d} j z {r.median_z_kultur:+.2f} ({r.n_kultur_naik} naik/{r.n_kultur_turun} turun)"
                                      for r in u.itertuples()) if len(u) else "")))
    s = uji[uji.lag_jam > 0]
    i = s.median_z_kultur.abs().idxmax()
    T.append(("Respons terbesar sesudah dosis", f"{s.loc[i, 'aksi']}->{s.loc[i, 'fitur']} {s.loc[i, 'lag_jam']:+d} jam: median z "
              f"{s.loc[i, 'median_z_kultur']:+.2f}, efek {s.loc[i, 'median_efek_kultur']:+.3g}, Holm {s.loc[i, 'p_holm']:.3f}"))
    g = vol[vol.p_gabungan < 0.05 / max(1, len(vol))]
    T.append(("Volume vs efek, semua kejadian digabung", f"{len(g)} dari {len(vol)} signifikan (Bonferroni), "
              f"{int((g.spearman_gabungan < 0).sum())} di antaranya negatif; TIDAK dipakai: volume besar hampir hanya di K1-9, "
              "jadi tercampur beda generasi/kultur"))
    v = vol[vol.p_holm_dlm_kultur < 0.05]
    T.append(("Volume vs efek, di dalam kultur", f"{len(v)} dari {int(vol.p_dlm_kultur.notna().sum())} signifikan (Holm); "
              f"median Spearman dlm kultur {vol.median_spearman_dlm_kultur.min():+.2f} s.d. {vol.median_spearman_dlm_kultur.max():+.2f}"
              + (": " + "; ".join(f"{r.aksi}->{r.fitur} {r.lag_jam}j rho {r.median_spearman_dlm_kultur:+.2f}" for r in v.itertuples())
                 if len(v) else "")))
    a = uji[(uji.aksi == "alga") & (uji.fitur == "tss") & (uji.lag_jam > 0)]
    T.append(("Alga -> TSS (sesudah)", "; ".join(f"{r.lag_jam:+d} j z {r.median_z_kultur:+.2f} ({r.n_kultur_naik}/{r.n_kultur} kultur naik, "
                                                 f"Holm {r.p_holm:.2f})" for r in a.itertuples())))
    return pd.DataFrame(T, columns=["topik", "temuan (dihitung skrip)"])


def main():
    xlsx = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xlsx):
        raise SystemExit(f"Menolak menimpa {xlsx}")
    data = siapkan_data()
    print("data:", {k: len(d) for k, d in data.items()}, flush=True)
    jd = jadwal(data)
    ph = per_hari(data)
    kb, rr, _ = kombinasi(data)
    kej, rsp = kejadian_semua(data)
    print(f"kejadian dgn pembanding: {len(kej) // len(FITUR)} | baris respons {len(rsp)}", flush=True)
    kbj = kebijakan(kej)
    kurva, uji, vol = respons(rsp)
    T = temuan(jd, kb, rr, kbj, uji, vol, ph)
    lembar = {"Temuan": T, "Jadwal_per_kultur": jd, "Dosis_per_hari": ph, "Kombinasi": kb, "Rasio_molase_NaHCO3": rr,
              "Kebijakan": kbj, "Respons_uji": uji, "Respons_kurva": kurva, "Volume_vs_efek": vol}
    for n, df in lembar.items():
        df.to_csv(f"{PRE}_{n}.csv", index=False)
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for n, df in lembar.items():
            df.round(4).to_excel(xw, sheet_name=n, index=False)
            ws = xw.sheets[n]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                w = 120 if (n == "Temuan" and i == 2) else min(max(10, len(str(col)) + 2), 30)
                ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 400)
    for r in T.itertuples():
        print(f"- [{r.topik}] {r[2]}")
    print("tersimpan", xlsx)
    return 0


if __name__ == "__main__":
    sys.exit(main())

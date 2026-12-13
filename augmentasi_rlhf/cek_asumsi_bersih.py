"""Uji asumsi di balik batas data bersih per fitur (27 Nov 2026; lihat buat_data_bersih_per_fitur.py).

A. Cuaca (water_temp, air_temp, humidity, solar_radiation) tidak terpengaruh dosis: kurva respons cara 1 & 2 dgn placebo
   fase sama (+-2 hari), sama persis dgn ``analisis_sebelum_sesudah_dosis.py --fase``.
B. BOD & TOC hanya turunan COD: rasio BOD/COD & TOC/COD per kultur, korelasi perubahan 15 menit.
C. Keterlambatan COD & TDS (~16 j) karena interpolasi lab: per kejadian, z (cara 1, fase sama) 2 jam SEBELUM vs 2 jam
   SESUDAH sampel lab berikutnya (jam dari dosis ke sampel lab berbeda tiap kejadian). Bila hipotesis benar, perubahan
   menumpuk di sekitar sampel lab (sesudah - sebelum > 0 utk COD & TDS). pH (sinyal logger) = pembanding.
   Ditambah: lompatan 15 menit di sekitar sampel lab vs jam lain (data dijangkarkan ke lab -> lompatan di jam sampel).
D. Data sebelum dosis pertama (resep awal hari 0): |perubahan 1 jam| di 24 jam pertama vs periode bersih lain (>= 48 j
   sesudah dosis), per kultur, Wilcoxon.
E. Penurunan NH3 tertunda (5-12 j) terkait molase: kejadian NaHCO3/alga TANPA molase vs kejadian dgn molase (z NH3 cara 1).

Keluaran (menolak menimpa): outputs/cek_asumsi_2026-11-27.xlsx + _<lembar>.csv
    python cek_asumsi_bersih.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import analisis_sebelum_sesudah_dosis as A
from analisis_lab_harian import baca_lab
from analisis_pola_treatment import siapkan_data
from ml_loco import _holm
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "cek_asumsi_2026-11-27")
CUACA = ["water_temp", "air_temp", "humidity", "solar_radiation"]
LAB_UJI = ["cod", "tds", "ph"]


def _wil(x, minimal=6):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < minimal or np.all(x == 0):
        return np.nan
    return float(wilcoxon(x).pvalue)


def bagian_a_c(data, lab):
    A.FITUR = LAB_UJI + CUACA
    A.FASE_HARI = 2
    A.SINYAL.update({f: "logger" for f in CUACA})
    kj, pl = A.hitung(data)
    print(f"A/C: baris kejadian {len(kj)}, placebo {len(pl)}", flush=True)
    kc, plc = kj[kj.fitur.isin(CUACA)], pl[pl.fitur.isin(CUACA)]
    uji = A.uji(kc, plc)
    kurva, _ = A.kurva_durasi(kc)
    # C: z sebelum vs sesudah sampel lab berikutnya
    c1 = kj[(kj.metode == "cara1") & kj.fitur.isin(LAB_UJI)].copy()
    rows = []
    for (k, aksi, s, f), g in c1.groupby(["kultur", "aksi", "s", "fitur"]):
        t = g.waktu.iloc[0]
        L = lab.get(k)
        if L is None:
            continue
        nxt = L.waktu[L.waktu > t]
        if nxt.empty:
            continue
        tl = (nxt.iloc[0] - t).total_seconds() / 3600
        zh = g.set_index("H").z
        hb, ha = int(np.floor(tl)) - 2, int(np.ceil(tl)) + 2
        if hb < 1 or ha not in zh.index or hb not in zh.index:
            continue
        rows.append({"kultur": k, "aksi": aksi, "s": s, "fitur": f, "jam_ke_lab": tl, "z_sebelum_lab": zh[hb],
                     "z_sesudah_lab": zh[ha], "selisih": zh[ha] - zh[hb]})
    ev = pd.DataFrame(rows)
    ring = []
    for f, g in ev.groupby("fitur"):
        pk = g.groupby("kultur").selisih.median()
        ring.append({"fitur": f, "sinyal": A.SINYAL.get(f, ""), "n_kejadian": len(g), "n_kultur": len(pk),
                     "median_jam_dosis_ke_lab": g.jam_ke_lab.median(),
                     "median_selisih_z_sesudah_minus_sebelum_lab": pk.median(),
                     "n_kultur_naik": int((pk > 0).sum()), "p_kultur": _wil(pk)})
    return uji, kurva, ev, pd.DataFrame(ring)


def lompatan_lab(data, lab):
    """|perubahan 15 mnt| di bin sampel lab (+-15 mnt) dibagi median |perubahan| jam lain, per kultur x fitur."""
    rows = []
    for k, d in data.items():
        L = lab.get(k)
        if L is None:
            continue
        ts = d.timestamp.to_numpy()
        dek = np.zeros(len(d), bool)
        for t in L.waktu:
            dek |= np.abs((ts - np.datetime64(t)) / np.timedelta64(1, "m")) <= 15
        valid = d["valid"].to_numpy()
        for f in ["cod", "tds", "do", "ph", "nh3", "tss"]:
            x = d[f].to_numpy(float)
            dx = np.abs(np.diff(x, prepend=np.nan))
            ok = valid & ~np.isnan(dx)
            a, b = dx[ok & dek], dx[ok & ~dek]
            if len(a) >= 3 and np.median(b) > 0:
                rows.append({"kultur": k, "fitur": f, "n_bin_lab": len(a), "rasio_median": np.median(a) / np.median(b),
                             "rasio_p90": np.percentile(a, 90) / np.percentile(b, 90)})
            elif len(a) >= 3:
                rows.append({"kultur": k, "fitur": f, "n_bin_lab": len(a), "rasio_median": np.nan,
                             "rasio_p90": np.percentile(a, 90) / max(np.percentile(b, 90), 1e-12)})
    t = pd.DataFrame(rows)
    ring = (t.groupby("fitur").agg(n_kultur=("kultur", "size"), median_rasio_p90=("rasio_p90", "median"),
                                   n_kultur_rasio_p90_gt_1=("rasio_p90", lambda v: int((v > 1).sum())))
            .reset_index())
    ring["p_kultur"] = [_wil(np.log(t[t.fitur == f].rasio_p90)) for f in ring.fitur]
    return t, ring


def turunan_cod(data):
    rows = []
    for k, d in data.items():
        v = d[d["valid"]]
        dc, db, dt = (v[c].diff() for c in ("cod", "bod", "toc"))
        rows.append({"kultur": k, "median_bod_per_cod": (v.bod / v.cod).median(), "sd_bod_per_cod": (v.bod / v.cod).std(),
                     "median_toc_per_cod": (v.toc / v.cod).median(), "sd_toc_per_cod": (v.toc / v.cod).std(),
                     "korelasi_level_bod_cod": v.bod.corr(v.cod), "korelasi_level_toc_cod": v.toc.corr(v.cod),
                     "korelasi_delta15_bod_cod": db.corr(dc), "korelasi_delta15_toc_cod": dt.corr(dc)})
    return pd.DataFrame(rows)


def awal_kultur(data):
    rows = []
    for k, d in data.items():
        valid = d["valid"].to_numpy()
        hari = d.hari.to_numpy()
        ada = A.bin_dosis(d)
        i = np.arange(len(d))
        last = np.maximum.accumulate(np.where(ada, i, -1))
        js = np.where(last >= 0, (i - last) / 4, np.inf)
        awal = valid & (hari < 1)
        bersih = valid & (hari >= 1) & (js >= 48)
        for f in ["cod", "tds", "do", "ph", "nh3", "tss"] + CUACA:
            x = d[f].to_numpy(float)
            dx = np.abs(x[4:] - x[:-4])                  # |perubahan 1 jam|
            m_a, m_b = awal[4:] & valid[:-4], bersih[4:] & valid[:-4]
            if m_a.sum() < 20 or m_b.sum() < 20:
                continue
            a, b = np.median(dx[m_a]), np.median(dx[m_b])
            rows.append({"kultur": k, "fitur": f, "jam_awal": m_a.sum() / 4, "jam_bersih_pembanding": m_b.sum() / 4,
                         "median_abs_delta1j_awal": a, "median_abs_delta1j_bersih": b,
                         "rasio": a / b if b > 0 else np.nan,
                         "level_awal_minus_bersih": np.nanmedian(x[awal]) - np.nanmedian(x[bersih])})
    t = pd.DataFrame(rows)
    ring = (t.groupby("fitur").agg(n_kultur=("kultur", "size"), median_rasio=("rasio", "median"),
                                   n_kultur_rasio_gt_1=("rasio", lambda v: int((v > 1).sum())))
            .reset_index())
    ring["p_kultur"] = [_wil(np.log(t[(t.fitur == f) & (t.rasio > 0)].rasio)) for f in ring.fitur]
    ok = ring.p_kultur.notna()
    ring["p_holm"] = np.nan
    ring.loc[ok, "p_holm"] = _holm(ring.loc[ok, "p_kultur"].to_numpy())
    return t, ring


def nh3_molase():
    kj = pd.read_csv(os.path.join("outputs", "sebelum_sesudah_dosis_2026-11-26_fase_Kejadian_efek.csv"))
    g = kj[(kj.fitur == "nh3") & (kj.metode == "cara1")].copy()
    g["kelompok"] = np.where(g.aksi == "molase", "molase (+ lain)",
                             np.where(g.bersama.astype(str).str.contains("molase"), None, "tanpa molase"))
    g = g.dropna(subset=["kelompok"])
    rows = []
    for (kel, h), x in g.groupby(["kelompok", "H"]):
        pk = x.groupby("kultur").z.median()
        rows.append({"kelompok": kel, "H_jam": h, "n_kejadian": len(x), "n_kultur": len(pk), "median_z_kultur": pk.median(),
                     "n_kultur_turun": int((pk < 0).sum()), "p_kultur": _wil(pk)})
    return pd.DataFrame(rows)


def temuan(ua, kv, ring_c, ring_l, tr, ring_aw, nh):
    T = []
    ny = ua[ua.nyata]
    T.append(("A. Cuaca vs dosis", f"{len(ny)} dari {int(ua.p_kultur.notna().sum())} uji nyata (Holm, |z| >= 0,25)"
              + (": " + "; ".join(f"{r.aksi}->{r.fitur} {r.metode} {r.H_jam} j z {r.median_z_kultur:+.2f}" for r in ny.itertuples())
                 if len(ny) else "")))
    k1 = kv[(kv.metode == "cara1") & (kv.n_kultur >= 6) & (kv.H <= 24)]
    big = k1.loc[k1.median_z_kultur.abs().groupby([k1.aksi, k1.fitur]).idxmax()]
    T.append(("A. Cuaca: |median z| terbesar per aksi x fitur (cara 1, <= 24 j)", "; ".join(
        f"{r.aksi}->{r.fitur} {int(r.H)} j z {r.median_z_kultur:+.2f} ({r.n_kultur_naik}/{r.n_kultur} naik)" for r in big.itertuples())))
    T.append(("B. BOD/TOC turunan COD", f"BOD/COD median per kultur {tr.median_bod_per_cod.min():.3f}-{tr.median_bod_per_cod.max():.3f}; "
              f"TOC/COD {tr.median_toc_per_cod.min():.4f}-{tr.median_toc_per_cod.max():.4f}; korelasi level BOD-COD min "
              f"{tr.korelasi_level_bod_cod.min():.3f}, TOC-COD min {tr.korelasi_level_toc_cod.min():.3f}; korelasi perubahan 15 mnt "
              f"BOD-COD median {tr.korelasi_delta15_bod_cod.median():.2f}, TOC-COD {tr.korelasi_delta15_toc_cod.median():.2f}"))
    for r in ring_c.itertuples():
        T.append((f"C. {r.fitur}: perubahan di sekitar sampel lab berikutnya", f"z sesudah - sebelum lab median {r.median_selisih_z_sesudah_minus_sebelum_lab:+.2f} "
                  f"({r.n_kultur_naik}/{r.n_kultur} kultur naik, p {r.p_kultur:.3f}); jam dosis ke lab median {r.median_jam_dosis_ke_lab:.1f}; "
                  f"{r.n_kejadian} kejadian"))
    T.append(("C. Lompatan 15 mnt di jam sampel lab (p90 lab / p90 jam lain)", "; ".join(
        f"{r.fitur} {r.median_rasio_p90:.2f}x ({r.n_kultur_rasio_p90_gt_1}/{r.n_kultur} kultur > 1, p {r.p_kultur:.3f})" for r in ring_l.itertuples())))
    T.append(("D. 24 jam pertama vs periode bersih (|perubahan 1 jam|, rasio)", "; ".join(
        f"{r.fitur} {r.median_rasio:.2f}x ({r.n_kultur_rasio_gt_1}/{r.n_kultur} > 1, Holm {r.p_holm:.3f})" for r in ring_aw.itertuples())))
    for kel, x in nh.groupby("kelompok"):
        x = x[x.H_jam.isin([4, 8, 12])]
        T.append((f"E. NH3 sesudah dosis: {kel}", "; ".join(
            f"{int(r.H_jam)} j z {r.median_z_kultur:+.2f} ({r.n_kultur_turun}/{r.n_kultur} turun"
            + (f", p {r.p_kultur:.2f}" if not np.isnan(r.p_kultur) else ", kultur < 6") + ")" for r in x.itertuples())))
    return pd.DataFrame(T, columns=["topik", "temuan (dihitung skrip)"])


def main():
    xlsx = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xlsx):
        raise SystemExit(f"Menolak menimpa {xlsx}")
    data = siapkan_data()
    lab, _ = baca_lab(set(data))
    tr = turunan_cod(data)
    aw, ring_aw = awal_kultur(data)
    nh = nh3_molase()
    lj, ring_l = lompatan_lab(data, lab)
    print("B, D, E, lompatan selesai", flush=True)
    ua, kv, ev, ring_c = bagian_a_c(data, lab)
    T = temuan(ua, kv, ring_c, ring_l, tr, ring_aw, nh)
    lembar = {"Temuan": T, "Penjelasan": pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[1:2]]}),
              "A_Cuaca_uji": ua, "A_Cuaca_kurva": kv, "B_Turunan_COD": tr, "C_Lab_ringkas": ring_c, "C_Lab_kejadian": ev,
              "C_Lompatan_ringkas": ring_l, "C_Lompatan_per_kultur": lj, "D_Awal_ringkas": ring_aw, "D_Awal_per_kultur": aw,
              "E_NH3_molase": nh}
    for nm, df in lembar.items():
        df.to_csv(f"{PRE}_{nm}.csv", index=False)
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(4).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                w = 130 if (nm in ("Temuan", "Penjelasan") and i == df.shape[1]) else min(max(10, len(str(col)) + 2), 30)
                ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    for r in T.itertuples():
        print(f"- [{r.topik}] {r[2]}")
    print("tersimpan", xlsx)
    return 0


if __name__ == "__main__":
    sys.exit(main())

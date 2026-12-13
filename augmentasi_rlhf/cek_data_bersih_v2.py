"""Cek data bersih per fitur v2 (27 Nov 2026): keterwakilan fase kultivasi & lebar gangguan sampel lab.

1. Fase: sebaran hari kultivasi di data bersih per fitur vs semua data valid (bin hari 0-3, 3-7, 7-14, >= 14), dan jam
   bersih di fase awal (hari < 5) per kultur. Dosis menumpuk di awal -> data bersih condong ke fase akhir.
2. Sampel lab: |perubahan 15 mnt| menurut jarak ke sampel lab terdekat (cincin 0-15, 15-30, 30-60, 60-120 mnt) dibagi
   jarak > 120 mnt di jam kalender sama +-2 j (pembanding), rasio p90 per kultur -> median antar kultur, Wilcoxon log rasio. Menentukan lebar jendela
   (v2 memakai +-30 mnt utk NH3 & TSS).

Keluaran (menolak menimpa): outputs/cek_data_bersih_v2_2026-11-27.xlsx + _<lembar>.csv
    python cek_data_bersih_v2.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from analisis_lab_harian import baca_lab
from jalur_excel import jalur_excel

MASUK = os.path.join("outputs", "data_bersih_per_fitur_2026-11-27_v2.csv")
PRE = os.path.join("outputs", "cek_data_bersih_v2_2026-11-27")
FASE = [(0, 3), (3, 7), (7, 14), (14, 99)]
CINCIN = [(0, 15), (15, 30), (30, 60), (60, 120)]
FITUR_LAB = ["nh3", "tss", "cod", "ph", "do", "tds"]


def fase(d):
    fitur = [c[len("bersih_"):] for c in d.columns if c.startswith("bersih_")]
    v = d[d.valid]
    rows, per = [], []
    for f in fitur:
        b = v[v[f"bersih_{f}"]]
        r = {"fitur": f, "jam_bersih": len(b) / 4, "hari_median_valid": v.hari.median(), "hari_median_bersih": b.hari.median()}
        for lo, hi in FASE:
            r[f"%valid_hari_{lo}-{hi}"] = round(100 * v.hari.between(lo, hi, inclusive="left").mean(), 1)
            r[f"%bersih_hari_{lo}-{hi}"] = round(100 * b.hari.between(lo, hi, inclusive="left").mean(), 1) if len(b) else np.nan
        rows.append(r)
        for k, g in v.groupby("kultur"):
            per.append({"fitur": f, "kultur": k, "jam_valid_hari<5": (g.hari < 5).sum() / 4,
                        "jam_bersih_hari<5": ((g.hari < 5) & g[f"bersih_{f}"]).sum() / 4})
    per = pd.DataFrame(per)
    ring = (per.groupby("fitur").agg(n_kultur_ada_bersih_hari_lt5=("jam_bersih_hari<5", lambda x: int((x > 0).sum())),
                                     total_jam_bersih_hari_lt5=("jam_bersih_hari<5", "sum"),
                                     total_jam_valid_hari_lt5=("jam_valid_hari<5", "sum")).reset_index())
    return pd.DataFrame(rows).merge(ring, on="fitur"), per


def sampel_lab(d):
    lab, _ = baca_lab(set(d.kultur))
    rows = []
    for k, g in d.groupby("kultur"):
        L = lab.get(k)
        if L is None or L.empty:
            continue
        ts = g.timestamp.to_numpy()
        jarak = np.min(np.abs((ts[:, None] - L.waktu.to_numpy()[None, :]) / np.timedelta64(1, "m")), axis=1)
        # pembanding hanya di jam kalender yg sama (+-2 j dari jam sampel lab mana pun): sampel diambil siang, malam tenang
        mj = g.timestamp.dt.hour.to_numpy() * 60 + g.timestamp.dt.minute.to_numpy()
        lj = (L.waktu.dt.hour * 60 + L.waktu.dt.minute).to_numpy()
        dm = np.abs(mj[:, None] - lj[None, :])
        jam_sama = np.min(np.minimum(dm, 1440 - dm), axis=1) <= 120
        valid = g.valid.to_numpy()
        for f in FITUR_LAB:
            x = g[f].to_numpy(float)
            dx = np.abs(np.diff(x, prepend=np.nan))
            ok = valid & np.r_[False, valid[:-1]] & ~np.isnan(dx)
            ref = dx[ok & (jarak > 120) & jam_sama]
            if len(ref) < 50 or np.percentile(ref, 90) <= 0:
                continue
            for lo, hi in CINCIN:
                a = dx[ok & (jarak >= lo) & (jarak < hi)]
                if len(a) >= 5:
                    rows.append({"kultur": k, "fitur": f, "cincin_menit": f"{lo}-{hi}", "n_bin": len(a),
                                 "rasio_p90": np.percentile(a, 90) / np.percentile(ref, 90)})
    t = pd.DataFrame(rows)
    ring = []
    for (f, c), g in t.groupby(["fitur", "cincin_menit"], sort=False):
        lr = np.log(g.rasio_p90[g.rasio_p90 > 0])
        ring.append({"fitur": f, "cincin_menit": c, "n_kultur": len(g), "median_rasio_p90": g.rasio_p90.median(),
                     "n_kultur_gt_1": int((g.rasio_p90 > 1).sum()),
                     "p_kultur": float(wilcoxon(lr).pvalue) if len(lr) >= 6 and not np.all(lr == 0) else np.nan})
    return pd.DataFrame(ring), t


def main():
    xlsx = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xlsx):
        raise SystemExit(f"Menolak menimpa {xlsx}")
    d = pd.read_csv(MASUK, parse_dates=["timestamp"])
    fr, fp = fase(d)
    lr, lt = sampel_lab(d)
    T = []
    for _, r in fr.iterrows():
        T.append((f"Fase: {r.fitur}", f"hari median valid {r.hari_median_valid:.1f} vs bersih {r.hari_median_bersih:.1f}; "
                  f"hari 0-3 valid {r['%valid_hari_0-3']}% vs bersih {r['%bersih_hari_0-3']}%, hari 3-7 "
                  f"{r['%valid_hari_3-7']}% vs {r['%bersih_hari_3-7']}%; bersih di hari < 5: "
                  f"{r.total_jam_bersih_hari_lt5:.0f} dari {r.total_jam_valid_hari_lt5:.0f} jam valid, {r.n_kultur_ada_bersih_hari_lt5} kultur"))
    for f, g in lr.groupby("fitur", sort=False):
        T.append((f"Sampel lab: {f}", "; ".join(f"{r.cincin_menit} mnt {r.median_rasio_p90:.2f}x ({r.n_kultur_gt_1}/{r.n_kultur} > 1"
                                                 + (f", p {r.p_kultur:.3f}" if not np.isnan(r.p_kultur) else "") + ")"
                                                 for r in g.itertuples())))
    T = pd.DataFrame(T, columns=["topik", "temuan (dihitung skrip)"])
    lembar = {"Temuan": T, "Fase_ringkas": fr, "Fase_per_kultur": fp, "Lab_cincin": lr, "Lab_per_kultur": lt}
    for nm, df in lembar.items():
        df.to_csv(f"{PRE}_{nm}.csv", index=False)
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(4).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                w = 130 if (nm == "Temuan" and i == 2) else min(max(10, len(str(col)) + 2), 26)
                ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    for r in T.itertuples():
        print(f"- [{r.topik}] {r[2]}")
    print("tersimpan", xlsx)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Langkah 4.3 modul dosis (27 Nov 2026): sebaran perubahan 15 mnt & 1 jam per fitur, nyata vs sintetis, per wilayah.

Wilayah (dari outputs/data_bersih_per_fitur_2026-11-27_v4.csv, per kultur x timestamp):
- bersih       : bersih_<fitur> = True (bin tidak terpengaruh dosis menurut batas v4).
- sekitar_dosis: valid & 0 <= jam_sejak_dosis_terakhir <= panjang kernel fitur (pH 8, NH3 12, TSS 5 j = durasi + taper,
                 outputs/kernel_dosis_2026-11-27_v2_Kernel.csv); hanya fitur berkernel.
Perubahan lag L (1 = 15 mnt, 4 = 1 jam): x[t] - x[t - L], dipakai bila bin t - L .. t semuanya masuk wilayah. Sintetis
dibaca di timestamp yg sama dgn nyata (kultur_asli), semua run 5 model. Sumber: nyata, v5k5_dimuat (model v5k5 dimuat,
modul dosis mati = pasangan persis v8), v8 (TIMEVAE_DOSIS=kernel).
Ukuran: n, std, persentil 1/5/50/95/99, rasio std sintetis / nyata, KS (statistik D) vs nyata (sampel <= 200.000).

Keluaran (menolak menimpa): outputs/dinamika_bin_bersih_2026-11-27.xlsx + _Ringkasan.csv
    python dinamika_bin_bersih.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from config import STATE_FEATURES
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "dinamika_bin_bersih_2026-11-27")
BERSIH = os.path.join("outputs", "data_bersih_per_fitur_2026-11-27_v4.csv")
KERNEL = os.path.join("outputs", "kernel_dosis_2026-11-27_v2_Kernel.csv")
SUMBER = {"v5k5_dimuat": os.path.join("outputs", "scale2000_v5k5_dimuat"), "v8": os.path.join("outputs", "scale2000_v8")}
LAG = {"15 mnt": 1, "1 jam": 4}
N_KS = 200_000
RNG = np.random.default_rng(0)


def selisih(x: np.ndarray, m: np.ndarray, lag: int) -> np.ndarray:
    ok = m.copy()
    for i in range(1, lag + 1):
        ok[i:] &= m[:-i]
    ok[:lag] = False
    d = np.full(len(x), np.nan)
    d[lag:] = x[lag:] - x[:-lag]
    return d[ok & ~np.isnan(d)]


def main():
    if os.path.exists(jalur_excel(f"{PRE}.xlsx")):
        raise SystemExit(f"Menolak menimpa {jalur_excel(PRE + '.xlsx')}")
    b = pd.read_csv(BERSIH, parse_dates=["timestamp"])
    kern = pd.read_csv(KERNEL)
    panjang = kern[(kern.kultur_keluar == 0) & (kern.tambah != 0)].groupby("fitur").H.max().to_dict()
    print("panjang kernel (jam):", panjang, flush=True)
    wilayah = {}
    for f in STATE_FEATURES:
        if f"bersih_{f}" in b:
            wilayah[(f, "bersih")] = b[f"bersih_{f}"].to_numpy(bool)
        if f in panjang:
            j = b.jam_sejak_dosis_terakhir.to_numpy(float)
            wilayah[(f, "sekitar_dosis")] = b.valid.to_numpy(bool) & (j >= 0) & (j <= panjang[f])
    kultur = b.kultur.to_numpy()
    idx_k = {k: np.flatnonzero(kultur == k) for k in np.unique(kultur)}

    # nilai per sumber: {sumber: [(kultur, array STATE (n_k, F))]}, sintetis di timestamp nyata
    nilai = {"nyata": [(k, b.loc[i, STATE_FEATURES].to_numpy(float)) for k, i in idx_k.items()]}
    for nm, d in SUMBER.items():
        nilai[nm] = []
        for m in range(5):
            s = pd.read_csv(os.path.join(d, f"synth_scale2000_m{m}_filtered.csv"),
                            usecols=["timestamp", "run_id", "kultur_asli", *STATE_FEATURES], parse_dates=["timestamp"])
            for (k, _), g in s.groupby(["kultur_asli", "run_id"]):
                ts = b.timestamp.to_numpy()[idx_k[k]]
                nilai[nm].append((k, g.set_index("timestamp")[STATE_FEATURES].reindex(ts).to_numpy(float)))
        print(nm, len(nilai[nm]), "run", flush=True)

    rows = []
    for (f, w), mask in wilayah.items():
        j = STATE_FEATURES.index(f)
        for lab, lag in LAG.items():
            dist = {nm: np.concatenate([selisih(x[:, j], mask[idx_k[k]], lag) for k, x in L]) for nm, L in nilai.items()}
            ny = dist["nyata"]
            for nm, v in dist.items():
                r = {"fitur": f, "wilayah": w, "lag": lab, "sumber": nm, "n": len(v)}
                if len(v):
                    q = np.percentile(v, [1, 5, 50, 95, 99])
                    r.update({"std": v.std(), **{f"p{p}": x for p, x in zip((1, 5, 50, 95, 99), q)},
                              "rasio_std_vs_nyata": v.std() / ny.std() if ny.std() > 0 else np.nan})
                    if nm != "nyata" and len(ny):
                        vs = v if len(v) <= N_KS else RNG.choice(v, N_KS, replace=False)
                        r["ks_D_vs_nyata"] = ks_2samp(ny, vs).statistic
                rows.append(r)
        print(f, w, "selesai", flush=True)
    ring = pd.DataFrame(rows)
    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:3]]})
    ring.to_csv(f"{PRE}_Ringkasan.csv", index=False)
    with pd.ExcelWriter(jalur_excel(f"{PRE}.xlsx"), engine="openpyxl") as xw:
        for nm, df in {"Ringkasan": ring, "Penjelasan": penj}.items():
            df.round(5).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 130 if nm == "Penjelasan" else min(max(10, len(str(col)) + 2), 22)
    print("tersimpan", jalur_excel(f"{PRE}.xlsx"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

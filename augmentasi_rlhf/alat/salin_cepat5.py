"""Cek salinan pola dalam-hari (bagian cepat = x - rata2 bergerak 1 hari).
Per hari sintetis (langkah 16..95 tiap blok 96, bagian yg tidak diblend), per fitur: korelasi maks dgn
hari nyata mana pun di kultur asal (awal hari kelipatan 96). Acuan: hari nyata vs hari nyata LAIN
(kultur sama, j != d). Keluaran: scratchpad CSV."""
import os, sys
import numpy as np
import pandas as pd

ROOT = r"D:\PunyaRaymond\UTAMA\KP-Mikroalga\augmentasi_rlhf"
os.chdir(ROOT); sys.path.insert(0, ROOT)
from timevae_similar import load_cultures, DATASET_PATH

FEATS = ["cod", "bod", "toc", "ph", "do", "tds", "nh3", "tss"]
P, A = 96, 16
OUT = os.path.dirname(os.path.abspath(__file__))
N_RUN = 30  # run sintetis per kultur per model


def fast(a):
    return a - pd.DataFrame(a).rolling(P, center=True, min_periods=1).mean().to_numpy()


def days(f):
    n = (len(f) - P) // P + 1
    return np.stack([f[d * P + A:d * P + P] for d in range(n)])  # (hari, 80, fitur)


def zs(x):
    x = x - x.mean(1, keepdims=True)
    s = np.sqrt((x ** 2).sum(1, keepdims=True))
    return np.where(s > 1e-12, x / np.maximum(s, 1e-12), np.nan)


cult = load_cultures(DATASET_PATH)
rows = []
for versi, m in [(v, m) for v in ["v3", "v5"] for m in range(5)]:
    s = pd.read_csv(f"outputs/scale2000_{versi}/synth_scale2000_m{m}_filtered.csv",
                    usecols=["timestamp", "run_id", "kultur_asli"] + FEATS, parse_dates=["timestamp"])
    for k, df in cult.items():
        R = zs(days(fast(df.sort_values("timestamp")[FEATS].to_numpy(float))))   # (Dr, 80, F)
        if versi == "v3" and m == 0:  # acuan nyata vs nyata lain
            for fi, c in enumerate(FEATS):
                C = np.einsum("dt,jt->dj", R[:, :, fi], R[:, :, fi])
                np.fill_diagonal(C, np.nan)
                for d in range(len(C)):
                    rows.append({"versi": "nyata_vs_nyata_lain", "kultur": k, "fitur": c,
                                 "maks_r": np.nanmax(C[d]) if np.isfinite(C[d]).any() else np.nan, "geser_hari": np.nan})
        sk = s[s.kultur_asli == k]
        runs = sk.run_id.unique()[:N_RUN]
        for rid in runs:
            g = sk[sk.run_id == rid].sort_values("timestamp")
            S = zs(days(fast(g[FEATS].to_numpy(float))))
            for fi, c in enumerate(FEATS):
                C = np.einsum("dt,jt->dj", S[:, :, fi], R[:, :, fi])
                for d in range(len(C)):
                    if not np.isfinite(C[d]).any():
                        continue
                    j = int(np.nanargmax(C[d]))
                    rows.append({"versi": versi, "model": m, "kultur": k, "fitur": c, "maks_r": C[d, j], "geser_hari": j - d})

D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT, "salin_cepat5_detail.csv"), index=False)
ring = D.groupby(["fitur", "versi"]).agg(median_maks_r=("maks_r", "median"),
                                         persen_r_di_atas_0_9=("maks_r", lambda x: (x > 0.9).mean() * 100),
                                         persen_r_di_atas_0_99=("maks_r", lambda x: (x > 0.99).mean() * 100),
                                         persen_geser_dlm_2hari=("geser_hari", lambda x: (x.abs() <= 2).mean() * 100 if x.notna().any() else np.nan))
ring = ring.reset_index().pivot(index="fitur", columns="versi")
ring.to_csv(os.path.join(OUT, "salin_cepat5_ringkas.csv"))
with pd.option_context("display.width", 250, "display.max_columns", None):
    print(ring.round(2))
per_model = D[D.versi.isin(["v3", "v5"])].groupby(["versi", "model"]).agg(
    median_maks_r=("maks_r", "median"), persen_r_0_9=("maks_r", lambda x: (x > 0.9).mean() * 100),
    persen_r_0_99=("maks_r", lambda x: (x > 0.99).mean() * 100))
per_model.to_csv(os.path.join(OUT, "salin_cepat5_per_model.csv"))
print(per_model.round(2))

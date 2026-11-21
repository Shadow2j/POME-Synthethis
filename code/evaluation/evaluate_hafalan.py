"""Cek hafalan (DCR -- Distance to Closest Record): apakah data sintetis cuma menyalin data
nyata, atau genuinely baru. Metode diporting dari
``generative_baseline/src/evaluate.py`` (``_min_dist_chunked``/``_memorization_core``/
``memorization_metrics``) -- metodenya generik (jarak Euclidean di ruang terskala), tidak
spesifik ke fitur hourly, jadi langsung dipakai ulang di sini (bukan ditulis dari nol).

Prinsip: hitung jarak sintetis->nyata TERDEKAT (rata2 dari subsample), bandingkan dgn baseline
nyata->nyata TERDEKAT (rata2, buang jarak ke diri sendiri). ``ratio = d_syn / d_real``:
  - ratio jauh < 1: sintetis jauh lebih dekat ke nyata dibanding nyata ke sesamanya sendiri --
    tanda HAFALAN (sintetis cuma menyalin titik nyata, bukan generalisasi).
  - ratio ~ 1 (atau lebih besar): sintetis selevel "baru"-nya dgn variasi natural antar titik
    data nyata -- AMAN, bukan hafalan.

Ruang fitur: ``STATE_FEATURES`` diskalakan robust (median/MAD) dgn ``timevae_similar.fit_scaler``
-- skala yg SAMA dipakai saat training TimeVAE, bukan skala baru.

Jalankan:
    python evaluate_hafalan.py                  # semua outputs/filtered/*_filtered.csv
    python evaluate_hafalan.py --sample 800 --seed 0
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

from config import STATE_FEATURES

SAMPLE_DEFAULT = 800   # sama dgn default generative_baseline/src/evaluate.py: cukup representatif & cepat


def _min_dist_chunked(a: np.ndarray, b: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """Jarak minimum tiap baris ``a`` ke himpunan ``b`` (dipecah agar hemat memori) --
    diporting dari ``generative_baseline/src/evaluate.py``."""
    out = np.full(len(a), np.inf)
    for i in range(0, len(b), chunk):
        bb = b[i:i + chunk]
        d = np.sqrt(((a[:, None, :] - bb[None, :, :]) ** 2).sum(-1))
        out = np.minimum(out, d.min(axis=1))
    return out


def memorization_metrics(real_scaled: np.ndarray, synth_scaled: np.ndarray,
                          sample: int = SAMPLE_DEFAULT, seed: int = 0) -> dict:
    """(jarak sintetis->nyata, baseline jarak nyata->nyata, ratio) -- diporting dari
    ``generative_baseline/src/evaluate.py:_memorization_core``."""
    rng = np.random.default_rng(seed)
    Xr = real_scaled
    Xs = synth_scaled
    if len(Xs) > sample:
        Xs = Xs[rng.choice(len(Xs), sample, replace=False)]
    d_syn = float(_min_dist_chunked(Xs, Xr).mean())

    n = min(len(Xr), sample)
    idx = rng.choice(len(Xr), n, replace=False)
    A = Xr[idx]
    d = np.sqrt(((A[:, None, :] - Xr[None, :, :]) ** 2).sum(-1))
    d[np.arange(n), idx] = np.inf   # buang jarak ke diri sendiri
    d_real = float(d.min(axis=1).mean())
    return {"min_dist_synth": d_syn, "min_dist_real": d_real, "ratio": d_syn / max(d_real, 1e-9)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inputs", nargs="*", default=None,
                     help="file sintetis (sudah difilter fisika); default: outputs/filtered/*_filtered.csv")
    ap.add_argument("--sample", type=int, default=SAMPLE_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args(argv)

    inputs = args.inputs or sorted(glob.glob(os.path.join("outputs", "filtered", "*_filtered.csv")))
    if not inputs:
        print("Tidak ada file ditemukan di outputs/filtered/.", file=sys.stderr)
        return 1

    from models.timevae_similar import load_cultures, DATASET_PATH, fit_scaler

    print("Memuat data nyata (13 kultur latih) sbg pembanding...")
    real = pd.concat(load_cultures(DATASET_PATH).values(), ignore_index=True)
    real_raw = real[STATE_FEATURES].to_numpy(dtype=np.float64)
    center, scale = fit_scaler(real_raw)
    real_scaled = (real_raw - center) / scale

    rows = []
    for path in inputs:
        synth = pd.read_csv(path, parse_dates=["timestamp"])
        synth_scaled = (synth[STATE_FEATURES].to_numpy(dtype=np.float64) - center) / scale
        m = memorization_metrics(real_scaled, synth_scaled, sample=args.sample, seed=args.seed)

        label = os.path.basename(path)
        verdict = "AMAN (bukan hafalan)" if m["ratio"] >= 0.8 else "WASPADA -- mendekati hafalan"
        print(f"\n=== {label} ===")
        print(f"  jarak sintetis->nyata terdekat (rata2, n={min(len(synth_scaled), args.sample)}): {m['min_dist_synth']:.4f}")
        print(f"  jarak nyata->nyata terdekat (rata2, baseline, n={min(len(real_scaled), args.sample)}): {m['min_dist_real']:.4f}")
        print(f"  ratio: {m['ratio']:.3f}  -> {verdict}")
        rows.append({"file": label, **m, "verdict": verdict})

    out_path = os.path.join(args.out_dir, "evaluasi_hafalan_dcr.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\n-> disimpan ke {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Baseline B — Gaussian copula residual + komponen temporal AR(1) (Tahap 3).

Dua komponen:
  * **ketergantungan serentak lintas-variabel** dimodelkan Gaussian copula:
    residual -> pseudo-observasi (rank/uniform) -> skor normal -> matriks
    korelasi di ruang normal;
  * **urutan temporal** dimodelkan AR(1) per variabel pada residual terskala.

Generasi: bangkitkan lintasan Gaussian AR(1) dengan inovasi berkorelasi
(Cholesky korelasi copula), lalu petakan tiap variabel melalui **fungsi
kuantil empiris** marjinalnya (bukan asumsi Gaussian) sehingga struktur
serentak copula terjaga. Setelah itu tambahkan tren dan balikkan skala.

Jalankan: ``python -m src.baselines.copula``
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from .. import features
from ..load import load_config
from ..preprocess import Preprocessor
from . import base


# --------------------------------------------------------------------------- #
# Estimasi
# --------------------------------------------------------------------------- #
def fit_copula(series: list[dict]) -> dict:
    X = np.vstack([s["X"] for s in series])
    K = X.shape[1]

    # marjinal empiris (fungsi kuantil) per variabel dari data latih
    margins = [np.sort(X[:, j]) for j in range(K)]

    # pseudo-observasi -> skor normal (hubungan serentak)
    n = len(X)
    U = np.empty_like(X)
    for j in range(K):
        # rank rata-rata -> uniform (hindari 0/1)
        order = np.argsort(X[:, j], kind="mergesort")
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.arange(1, n + 1)
        U[:, j] = ranks / (n + 1)
    Z = norm.ppf(U)
    corr = np.corrcoef(Z, rowvar=False)
    corr = 0.5 * (corr + corr.T)
    corr += 1e-8 * np.eye(K)
    L = np.linalg.cholesky(corr)

    # AR(1) per variabel (pooled di dalam kultivasi)
    num = np.zeros(K)
    den = np.zeros(K)
    for s in series:
        x = s["X"]
        num += np.sum(x[1:] * x[:-1], axis=0)
        den += np.sum(x[:-1] ** 2, axis=0)
    rho = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    rho = np.clip(rho, -0.999, 0.999)
    return {"margins": margins, "corr": corr, "L": L, "rho": rho, "K": K}


def _quantile(margin: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Fungsi kuantil empiris (interpolasi pada nilai terurut)."""
    m = len(margin)
    pos = np.clip(u, 1e-6, 1 - 1e-6) * (m - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, m - 1)
    frac = pos - lo
    return margin[lo] * (1 - frac) + margin[hi] * frac


def generate_series(model: dict, s: dict, rng: np.random.Generator) -> np.ndarray:
    K, L, rho = model["K"], model["L"], model["rho"]
    X0, T = s["X"], len(s["X"])

    # state awal -> skor normal lewat marjinal empiris
    g = np.zeros((T, K), dtype=float)
    u0 = np.empty(K)
    for j in range(K):
        m = model["margins"][j]
        u0[j] = np.searchsorted(m, X0[0, j], side="left") / (len(m) + 1)
    g[0] = norm.ppf(np.clip(u0, 1e-4, 1 - 1e-4))

    for t in range(1, T):
        eps = L @ rng.standard_normal(K)
        g[t] = rho * g[t - 1] + eps

    # normalisasi varians stasioner AR(1) -> 1, lalu ke uniform & kuantil empiris
    g = g * np.sqrt(np.maximum(1 - rho ** 2, 1e-6))[None, :]
    U = norm.cdf(g)
    X = np.empty_like(U)
    for j in range(K):
        X[:, j] = _quantile(model["margins"][j], U[:, j])
    return X


# --------------------------------------------------------------------------- #
# Antarmuka generik
# --------------------------------------------------------------------------- #
def generate(cfg: dict, df: pd.DataFrame, pre: Preprocessor,
             cultures: list[int], seed: int = 0) -> pd.DataFrame:
    series, ref = base.series_for_cultures(cfg, df, pre, cultures)
    model = fit_copula(series)
    rng = np.random.default_rng(seed)
    blocks = [generate_series(model, s, rng) for s in series]
    X = np.vstack(blocks)
    return base.finalize(cfg, ref, X, pre)


def main():
    cfg, df, _ = base.load_prepared()
    pre = base.load_artifact_preprocessor()
    train = list(cfg["splits"]["train"])
    gen = features.generated_columns(cfg)
    real = base.rows_for_cultures(df, train)

    all_rows = []
    for seed in cfg["seeds"]:
        synth = generate(cfg, df, pre, train, seed=seed)
        base.save_frame_npz(os.path.join(base.OUTPUTS_DIR,
                                         f"synth_copula_seed{seed}.npz"), synth)
        qm = base.quick_metrics(real, synth, gen)
        qm["seed"] = seed
        all_rows.append(qm)
        print(f"seed {seed}: MAE-mean rata-rata = {qm['mae_mean'].mean():.4f}")
    out = pd.concat(all_rows, ignore_index=True)
    os.makedirs(base.OUTPUTS_DIR, exist_ok=True)
    out.to_csv(os.path.join(base.OUTPUTS_DIR, "quick_copula.csv"), index=False)
    print("-> outputs/synth_copula_seed*.npz & outputs/quick_copula.csv")


if __name__ == "__main__":
    sys.exit(main())

"""Baseline A — VAR / AR(1) pada residual (Tahap 3).

VAR(p) diestimasi lewat OLS ber-ridge pada matriks lag **di dalam** tiap
kultivasi (transisi antar-kultivasi tidak dipakai, sehingga tidak ada kebocoran
antar-deret). Kondisi treatment & ``hari_ke_norm`` masuk sebagai eksogen
(VAR-X). Generasi mengondisikan pada kondisi nyata dan ``state awal`` tiap
kultivasi (baris residual pertama dari kultivasi latih itu sendiri — data latih).

Jalankan: ``python -m src.baselines.var``
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from .. import features
from ..load import load_config
from ..preprocess import Preprocessor
from . import base

VAR_P = 2
VAR_RIDGE = 1e-3


# --------------------------------------------------------------------------- #
# Estimasi
# --------------------------------------------------------------------------- #
def _design(series: list[dict], p: int):
    xs, ys = [], []
    for s in series:
        X, C = s["X"], s["cond"]
        T = len(X)
        for t in range(p, T):
            lags = np.concatenate([X[t - 1 - i] for i in range(p)])
            xs.append(np.concatenate([lags, C[t], [1.0]]))
            ys.append(X[t])
    return np.asarray(xs), np.asarray(ys)


def fit_var(series: list[dict], p: int = VAR_P, ridge: float = VAR_RIDGE) -> dict:
    Xd, Y = _design(series, p)
    D = Xd.shape[1]
    K = Y.shape[1]
    A = Xd.T @ Xd + ridge * np.eye(D)
    B = np.linalg.solve(A, Xd.T @ Y)
    resid = Y - Xd @ B
    dof = max(1, len(Y) - D)
    cov = (resid.T @ resid) / dof
    cov = cov + 1e-9 * np.eye(K)          # jamin definit positif
    return {"B": B, "p": p, "K": K, "cond_dim": None, "cov": cov, "n_obs": len(Y)}


def generate_series(model: dict, s: dict, rng: np.random.Generator) -> np.ndarray:
    """Simulasi residual terskala (T, K) memakai inisialisasi state awal nyata."""
    p, K = model["p"], model["K"]
    B, C = model["B"], s["cond"]
    X0, T = s["X"], len(s["X"])
    out = np.zeros((T, K), dtype=float)
    out[:p] = X0[:p]
    for t in range(p, T):
        lags = np.concatenate([out[t - 1 - i] for i in range(p)])
        feat = np.concatenate([lags, C[t], [1.0]])
        mean = feat @ B
        out[t] = mean + rng.multivariate_normal(np.zeros(K), model["cov"])
    return out


# --------------------------------------------------------------------------- #
# Antarmuka generik
# --------------------------------------------------------------------------- #
def generate(cfg: dict, df: pd.DataFrame, pre: Preprocessor,
             cultures: list[int], seed: int = 0, p: int = VAR_P) -> pd.DataFrame:
    series, ref = base.series_for_cultures(cfg, df, pre, cultures)
    model = fit_var(series, p=p)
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
                                         f"synth_var_seed{seed}.npz"), synth)
        qm = base.quick_metrics(real, synth, gen)
        qm["seed"] = seed
        all_rows.append(qm)
        print(f"seed {seed}: MAE-mean rata-rata = {qm['mae_mean'].mean():.4f}")
    out = pd.concat(all_rows, ignore_index=True)
    os.makedirs(base.OUTPUTS_DIR, exist_ok=True)
    out.to_csv(os.path.join(base.OUTPUTS_DIR, "quick_var.csv"), index=False)
    print("-> outputs/synth_var_seed*.npz & outputs/quick_var.csv")


if __name__ == "__main__":
    sys.exit(main())

"""Detrend kurva ``hari_ke`` + skala robust (fit pada kultivasi latih saja).

Ditaruh di modul terpisah agar kelas ``Preprocessor`` punya identitas tunggal
dapat-di-pickle (dipakai lintas modul & disimpan via ``preprocessor.joblib``).
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd


class Preprocessor:
    """Detrend (median harian di-smooth) + skala robust residual — train-only.

    ``fit`` hanya boleh melihat kultivasi latih. ``transform``/``inverse`` boleh
    diterapkan ke kultivasi mana pun tanpa kebocoran informasi uji.
    """

    def __init__(self, generated: list[str], smooth_window: int = 3):
        self.generated = list(generated)
        self.smooth_window = smooth_window
        self.trend_grid: np.ndarray | None = None      # (G,) nilai hari_ke
        self.trend_vals: np.ndarray | None = None      # (G, K) tren per variabel
        self.center: np.ndarray | None = None          # (K,)
        self.scale: np.ndarray | None = None           # (K,)

    # ---- fitting ---------------------------------------------------------- #
    def fit(self, df_train: pd.DataFrame) -> "Preprocessor":
        k = len(self.generated)
        hk = df_train["hari_ke"].to_numpy(dtype=float)
        days = np.floor(hk).astype(int)
        g = int(days.max()) + 1
        grid = np.arange(g, dtype=float)
        trend = np.zeros((g, k), dtype=float)
        for j, col in enumerate(self.generated):
            v = df_train[col].to_numpy(dtype=float)
            med = np.full(g, np.nan, dtype=float)
            for d in range(g):
                m = days == d
                if m.any():
                    med[d] = np.median(v[m])
            ok = ~np.isnan(med)
            if ok.sum() == 0:
                med[:] = 0.0
            elif ok.sum() < g:
                med = np.interp(grid, grid[ok], med[ok])
            if self.smooth_window and self.smooth_window > 1 and g >= self.smooth_window:
                pad = self.smooth_window // 2
                padded = np.pad(med, pad, mode="edge")
                ker = np.ones(self.smooth_window) / self.smooth_window
                med = np.convolve(padded, ker, mode="valid")[:g]
            trend[:, j] = med

        self.trend_grid, self.trend_vals = grid, trend

        resid = self._detrend(df_train)
        center = np.median(resid, axis=0)
        q1 = np.percentile(resid, 25, axis=0)
        q3 = np.percentile(resid, 75, axis=0)
        scale = q3 - q1
        std = resid.std(axis=0)
        scale = np.where(scale > 1e-9, scale, np.where(std > 1e-9, std, 1.0))
        self.center, self.scale = center, scale
        return self

    # ---- transform -------------------------------------------------------- #
    def _trend(self, hari_ke: np.ndarray) -> np.ndarray:
        hk = np.asarray(hari_ke, dtype=float)
        out = np.empty((len(hk), len(self.generated)), dtype=float)
        for j in range(len(self.generated)):
            out[:, j] = np.interp(hk, self.trend_grid, self.trend_vals[:, j])
        return out

    def _detrend(self, df: pd.DataFrame) -> np.ndarray:
        vals = df[self.generated].to_numpy(dtype=float)
        return vals - self._trend(df["hari_ke"].to_numpy())

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        resid = self._detrend(df)
        return (resid - self.center) / self.scale

    def inverse(self, x_scaled: np.ndarray, hari_ke: np.ndarray) -> np.ndarray:
        resid = np.asarray(x_scaled, dtype=float) * self.scale + self.center
        return resid + self._trend(hari_ke)

    # ---- persistensi ------------------------------------------------------ #
    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "Preprocessor":
        return joblib.load(path)

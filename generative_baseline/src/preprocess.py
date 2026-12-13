"""Tahap 1 — preprocessing resolusi jam (anti-bocor).

Urutan wajib:
  1. muat tabel jam & validasi,
  2. pisahkan K3/K15 (OOD),
  3. tandai peran kolom,
  4. transformasi kondisi treatment,
  5. detrend **fit pada kultivasi latih saja**,
  6. normalisasi residual (robust) **fit pada latih saja**,
  7. windowing,
  8. simpan artefak ``dataset_hourly.npz`` + ``preprocessor.joblib``.

``Preprocessor.fit`` hanya boleh melihat kultivasi latih; ``transform`` /
``inverse`` boleh diterapkan ke kultivasi mana pun tanpa kebocoran.
"""
from __future__ import annotations

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

from . import features
from .load import (PROJECT_DIR, load_config, load_daftar, load_hourly, load_lab,
                   culture_lengths)
from .scaling import Preprocessor

PROCESSED_DIR = os.path.join(PROJECT_DIR, "data", "processed")


# --------------------------------------------------------------------------- #
# Pembersihan kondisi "tak terhingga" (mis. hari_ke_norm saat 1 titik)
# --------------------------------------------------------------------------- #
def sanitize_conditions(X: np.ndarray, names: list[str]) -> np.ndarray:
    X = np.asarray(X, dtype=float).copy()
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


# --------------------------------------------------------------------------- #
# Windowing
# --------------------------------------------------------------------------- #
def make_windows(df: pd.DataFrame, W: int, stride: int = 1):
    """Kembalikan (start_idx, kultivasi) jendela panjang W; jendela tumpang-tindih."""
    starts, cult = [], []
    for k, d in df.groupby("kultivasi", sort=True):
        idx = np.arange(len(d))
        if len(d) < W:
            continue
        s = np.arange(0, len(d) - W + 1, stride)
        starts.append(s + idx[0])
        cult.append(np.full(len(s), int(k)))
    if not starts:
        return np.array([], dtype=int), np.array([], dtype=int)
    return np.concatenate(starts), np.concatenate(cult)


# --------------------------------------------------------------------------- #
# Perakitan frame sintetis
# --------------------------------------------------------------------------- #
def rows_for_cultures(df: pd.DataFrame, cultures: list[int]) -> pd.DataFrame:
    return (df[df["kultivasi"].isin(cultures)]
            .sort_values(["kultivasi", "timestamp"]).reset_index(drop=True))


def assemble_synthetic(cfg: dict, ref_df: pd.DataFrame, values: np.ndarray,
                       pre: Preprocessor) -> pd.DataFrame:
    """Bangun frame sintetis: nilai generated + kondisi nyata + turunan dihitung."""
    out = ref_df[["timestamp", "kultivasi", "hari_ke", "n_data",
                  "lux_max_pwm100"]].copy()
    for j, col in enumerate(pre.generated):
        out[col] = values[:, j]
    # kondisi & eval-only: kondisi treatment diberikan (observasi), bukan dibangkitkan
    keep = (features.condition_columns(cfg) + features.eval_only_columns(cfg)
            + ["sumber_treatment", "sumber_treatment_lab"])
    for c in keep:
        if c in ref_df.columns:
            out[c] = ref_df[c].values
    out = features.compute_derived(out, cfg, lampu_max=out["lux_max_pwm100"])
    return out


# --------------------------------------------------------------------------- #
# Bangun artefak dataset
# --------------------------------------------------------------------------- #
def build_dataset(cfg: dict, df: pd.DataFrame, pre: Preprocessor,
                  train_cultures: list[int], W: int, stride: int = 1) -> dict:
    """Bangun dict artefak (residual terskala + kondisi + label + jendela)."""
    gen = pre.generated
    X_scaled = pre.transform(df)
    resid = pre._detrend(df)
    cond_names = features.condition_columns(cfg)
    cond = sanitize_conditions(df[cond_names].to_numpy(dtype=float), cond_names)
    starts, wcult = make_windows(df, W, stride)
    art = {
        "generated_names": np.array(gen, dtype=object),
        "cond_names": np.array(cond_names, dtype=object),
        "X_scaled": X_scaled.astype(np.float32),
        "resid": resid.astype(np.float32),
        "y_physical": df[gen].to_numpy(dtype=np.float64),
        "conditions": cond.astype(np.float64),
        "kultivasi": df["kultivasi"].to_numpy(dtype=int),
        "hari_ke": df["hari_ke"].to_numpy(dtype=float),
        "timestamp_ns": df["timestamp"].astype("int64").to_numpy(),
        "is_train": df["kultivasi"].isin(train_cultures).to_numpy(),
        "window_W": np.array([W], dtype=int),
        "window_stride": np.array([stride], dtype=int),
        "window_start": starts.astype(int),
        "window_culture": wcult.astype(int),
        "trend_grid": pre.trend_grid,
        "trend_vals": pre.trend_vals,
        "scaler_center": pre.center,
        "scaler_scale": pre.scale,
        "meta": np.array([json.dumps({
            "train_cultures": [int(c) for c in train_cultures],
            "ood_cultures": [int(c) for c in sorted(df["kultivasi"].unique())
                             if int(c) not in [int(x) for x in train_cultures]],
            "n_rows": int(len(df)),
            "primary_h": W,
        })], dtype=object),
    }
    return art


def window_counts(df: pd.DataFrame, candidates: list[int], stride: int = 1) -> dict:
    return {W: int(len(make_windows(df, W, stride)[0])) for W in candidates}


def main():
    cfg = load_config()
    df = load_hourly(cfg)
    daftar = load_daftar(cfg)
    try:
        lab = load_lab(cfg)
    except Exception:
        lab = None
        print("  (peringatan: data lab gagal dimuat; sumber_treatment_lab dilewati)")
    df = features.attach_conditions(df, daftar, cfg, lab=lab)

    split = cfg["splits"]
    train_cultures = list(split["train"])
    ood_cultures = list(split["ood"])
    W = int(cfg["windows"]["primary_h"])
    stride = int(cfg["windows"]["stride"])

    print("== Validasi keluaran ==")
    print("kultivasi latih:", len(train_cultures), train_cultures)
    print("kultivasi OOD  :", ood_cultures)
    for Wc in cfg["windows"]["candidates_h"]:
        n = len(make_windows(rows_for_cultures(df, train_cultures), Wc, stride)[0])
        print(f"  jendela W={Wc:>3}h stride={stride}: {n}"
              "   (hanya kultur latih; tumpang-tindih -> BUKAN ukuran sampel)")

    pre = Preprocessor(features.generated_columns(cfg)).fit(
        rows_for_cultures(df, train_cultures))
    art = build_dataset(cfg, df, pre, train_cultures, W, stride)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    npz_path = os.path.join(PROCESSED_DIR, "dataset_hourly.npz")
    np.savez_compressed(npz_path, **art)
    pre.save(os.path.join(PROCESSED_DIR, "preprocessor.joblib"))

    tr = df[df["kultivasi"].isin(train_cultures)]
    print("\n== Artefak tersimpan ==")
    print("npz          :", npz_path)
    print("preprocessor :", os.path.join(PROCESSED_DIR, "preprocessor.joblib"))
    print("bentuk X_scaled:", art["X_scaled"].shape,
          "| kondisi:", art["conditions"].shape)
    n_w_tr = int(np.isin(art["window_culture"], train_cultures).sum())
    n_w_ood = int(len(art["window_culture"]) - n_w_tr)
    print("jendela utama :", len(art["window_start"]),
          f"= {n_w_tr} kultur latih + {n_w_ood} OOD"
          "   (tumpang-tindih; jumlah ini BUKAN ukuran sampel)")
    print("baris latih   :", len(tr), "| baris OOD:",
          int((~art["is_train"]).sum()))


if __name__ == "__main__":
    sys.exit(main())

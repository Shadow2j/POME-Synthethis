"""Utilitas bersama untuk baseline generatif (VAR, copula, deep).

Semua model menerima: frame jam yang sudah dikondisikan (``attach_conditions``),
``Preprocessor`` yang di-fit pada kultivasi latih, daftar kultivasi yang akan
direplikasi, dan ``seed``. Menghasilkan **frame fisik** siap pakai
(generated + kondisi nyata + kolom turunan dihitung).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .. import features
from ..load import PROJECT_DIR, load_config, load_daftar, load_hourly, load_lab
from ..preprocess import (PROCESSED_DIR, Preprocessor, assemble_synthetic,
                          rows_for_cultures)

OUTPUTS_DIR = os.path.join(PROJECT_DIR, "outputs")


def load_prepared(with_lab: bool = False):
    """Muat config + tabel jam + kondisi; kembalikan (cfg, df, daftar)."""
    cfg = load_config()
    df = load_hourly(cfg)
    daftar = load_daftar(cfg)
    lab = None
    if with_lab:
        try:
            lab = load_lab(cfg)
        except Exception:
            lab = None
    df = features.attach_conditions(df, daftar, cfg, lab=lab)
    return cfg, df, daftar


def load_artifact_preprocessor() -> Preprocessor:
    return Preprocessor.load(os.path.join(PROCESSED_DIR, "preprocessor.joblib"))


def series_for_cultures(cfg: dict, df: pd.DataFrame, pre: Preprocessor,
                        cultures: list[int]):
    """Potong data per kultivasi -> daftar dict residual terskala + kondisi."""
    ref = rows_for_cultures(df, cultures)
    cond_names = features.condition_columns(cfg)
    X = pre.transform(ref)
    cond = ref[cond_names].to_numpy(dtype=float)
    out = []
    for k in sorted(cultures):
        m = (ref["kultivasi"] == k).to_numpy()
        if m.sum() == 0:
            continue
        out.append({
            "kultivasi": int(k),
            "X": X[m],
            "cond": np.nan_to_num(cond[m], nan=0.0, posinf=0.0, neginf=0.0),
            "ref": ref.loc[m].reset_index(drop=True),
        })
    return out, ref


def finalize(cfg: dict, ref: pd.DataFrame, X_scaled: np.ndarray,
             pre: Preprocessor, path: str | None = None) -> pd.DataFrame:
    """residual terskala -> frame fisik sintetis (opsional simpan npz)."""
    values = pre.inverse(X_scaled, ref["hari_ke"].to_numpy())
    synth = assemble_synthetic(cfg, ref, values, pre)
    if path is not None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, synth=synth.to_numpy(dtype=object),
                            columns=np.array(synth.columns, dtype=object))
    return synth


def save_frame_npz(path: str, frame: pd.DataFrame):
    """Simpan frame (numerik + kolom teks terpisah + provenans clip) ke npz."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    num = frame.select_dtypes(include=[np.number])
    str_cols = [c for c in frame.columns if c not in num.columns]
    extra = {}
    clip = getattr(frame, "attrs", {}).get("clip_report") if hasattr(frame, "attrs") else None
    if clip:
        extra["clip_frac_cols"] = np.array(list(clip.keys()), dtype=object)
        extra["clip_frac_vals"] = np.array(list(clip.values()), dtype=float)
    np.savez_compressed(
        path,
        data=num.to_numpy(dtype=float),
        columns=np.array(list(num.columns), dtype=object),
        str_data=(frame[str_cols].astype(str).to_numpy(dtype=object)
                  if str_cols else np.empty((len(frame), 0), dtype=object)),
        str_columns=np.array(str_cols, dtype=object),
        **extra,
    )
    return path


def load_frame_npz(path: str) -> pd.DataFrame:
    z = np.load(path, allow_pickle=True)
    out = pd.DataFrame(z["data"], columns=list(z["columns"]))
    str_cols = list(z["str_columns"])
    if str_cols:
        sdf = pd.DataFrame(z["str_data"], columns=str_cols)
        if "timestamp" in sdf.columns:
            sdf["timestamp"] = pd.to_datetime(sdf["timestamp"])
        out = pd.concat([out, sdf], axis=1)
    out = out[list(z["columns"]) + list(z["str_columns"])]
    if "clip_frac_cols" in z.files:
        out.attrs["clip_report"] = {str(c): float(v) for c, v in
                                    zip(z["clip_frac_cols"], z["clip_frac_vals"])}
    return out


def quick_metrics(real: pd.DataFrame, synth: pd.DataFrame,
                  generated: list[str]) -> pd.DataFrame:
    """Metrik cepat: MAE per variabel antara median sintetis vs nyata."""
    rows = []
    for c in generated:
        r = real[c].to_numpy(dtype=float)
        s = synth[c].to_numpy(dtype=float)
        rows.append({
            "variabel": c,
            "mean_nyata": float(np.mean(r)),
            "mean_sintetis": float(np.mean(s)),
            "mae_mean": float(abs(np.mean(r) - np.mean(s))),
            "std_nyata": float(np.std(r)),
            "std_sintetis": float(np.std(s)),
        })
    return pd.DataFrame(rows)

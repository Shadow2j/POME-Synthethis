"""Pemilihan low-confidence ala ADLC untuk augmentasi RLHF.

Memakai ``PETSEnsemble`` (world model, terlatih di ``paket_rlhf/checkpoints`` atas transisi NYATA
saja) sbg pengganti "keyakinan kNN" di ADLC asli (RENCANA bagian 3): ketidaksepakatan ensemble
(varians epistemik lintas 5 model dinamika) dipakai sbg skor low-confidence per baris data
sintetis. Baris dgn skor tinggi = daerah yang model dinamika paling ragu -- itu yang diprioritaskan
ADLC utk augmentasi, bukan sampling rata ke semua data.

``world_model.py`` dicopy persis dari ``paket_rlhf`` (sama seperti ``config.py``/``data_pipeline.py``
-- lihat README). Checkpoint (``pets_model_*.pt``) TIDAK dicopy, dipakai dari lokasi asli
(``paket_rlhf/checkpoints``, read-only), sama seperti dataset ``GABUNGAN_sensor_menit.csv``.
PETSEnsemble TIDAK dilatih ulang di sini. ``TransitionStandardizer`` di-fit ulang dari transisi
NYATA (13 kultur latih) karena checkpoint tidak menyimpan standardizer-nya sendiri.

**Belum dikerjakan** (RENCANA bagian 3: "rasio augmentasi dinamis berbasis umpan balik performa"):
di sini rasio seleksi masih STATIS (``--top-frac``), bukan dinamis -- itu butuh loop evaluasi
performa PETS dgn-vs-tanpa augmentasi (langkah 5 rencana) yang belum dibangun. Yang disediakan:
skor low-confidence per baris + pemilihan top-K% sbg dasar sblm loop dinamisnya dibangun.

Jalankan:
    python low_confidence_select.py                       # semua outputs/filtered/*_filtered.csv
    python low_confidence_select.py --top-frac 0.3
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

from config import Config, STATE_FEATURES, ACTION_FEATURES
from data_pipeline import DataPipeline, TransitionStandardizer

DEFAULT_CHECKPOINT_DIR = os.path.join("..", "..", "paket_rlhf", "checkpoints")
STATE_DIM = len(STATE_FEATURES)


def _with_run_meta(cultures: dict) -> pd.DataFrame:
    """Tambah ``run_id``/``is_treatment`` (dibutuhkan ``build_transitions``) -- ``load_cultures``
    di ``timevae_similar.py`` tidak menyimpannya (hanya timestamp+STATE+ACTION)."""
    frames = []
    for k, df in cultures.items():
        d = df.copy()
        d["run_id"] = f"kultivasi_{k}"
        d["is_treatment"] = 1
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def fit_standardizer_on_real(dataset_path=None, exclude=None) -> TransitionStandardizer:
    """Fit ``TransitionStandardizer`` dari transisi NYATA (13 kultur latih) -- harus sama dgn cara
    standardizer di-fit saat melatih checkpoint PETS (``paket_rlhf/main.py``: fit pada training
    fold saja, tidak termasuk data sintetis -- hindari kebocoran)."""
    from timevae_similar import load_cultures, DATASET_PATH

    cultures = load_cultures(dataset_path or DATASET_PATH, exclude=exclude)
    combined = _with_run_meta(cultures)
    dp = DataPipeline(Config())
    transitions = dp.build_transitions(combined)
    std = TransitionStandardizer()
    std.fit(transitions)
    return std


def score_low_confidence(frame: pd.DataFrame, ensemble, standardizer: TransitionStandardizer) -> pd.DataFrame:
    """Varians epistemik (ketidaksepakatan ensemble) per baris: kolom per fitur (satuan asli,
    utk interpretasi) + ``low_confidence_score`` total (dipool dlm ruang TERNORMALISASI, supaya
    fitur beda skala -- mis. COD vs pH -- tak mendominasi skor gabungan)."""
    s = frame[STATE_FEATURES].to_numpy(dtype=np.float32)
    a = frame[ACTION_FEATURES].to_numpy(dtype=np.float32)
    norm = standardizer.transform_input(s, a)
    s_norm, a_norm = norm[:, :STATE_DIM], norm[:, STATE_DIM:]

    preds = ensemble.predict(s_norm, a_norm, return_numpy=True)
    epi_norm = preds["epistemic_var"]                                            # ruang ternormalisasi
    epi_phys = standardizer.inverse_transform_target_variance(epi_norm)          # satuan asli

    out = frame.copy()
    for i, col in enumerate(STATE_FEATURES):
        out[f"epistemic_var_{col}"] = epi_phys[:, i]
    out["low_confidence_score"] = epi_norm.sum(axis=1)
    return out


def select_top(frame_scored: pd.DataFrame, top_frac: float) -> pd.DataFrame:
    """Tandai top-K% baris dgn skor low-confidence tertinggi (``low_confidence_selected``)."""
    thresh = frame_scored["low_confidence_score"].quantile(1.0 - top_frac)
    out = frame_scored.copy()
    out["low_confidence_selected"] = out["low_confidence_score"] >= thresh
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inputs", nargs="*", default=None,
                     help="file sintetis (sudah difilter fisika); default: outputs/filtered/*_filtered.csv")
    ap.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    ap.add_argument("--top-frac", type=float, default=0.3)
    ap.add_argument("--out-dir", default=os.path.join("outputs", "selected"))
    args = ap.parse_args(argv)

    inputs = args.inputs or sorted(glob.glob(os.path.join("outputs", "filtered", "*_filtered.csv")))
    if not inputs:
        print("Tidak ada file (sudah difilter fisika) ditemukan di outputs/filtered/.", file=sys.stderr)
        return 1
    if not os.path.isdir(args.checkpoint_dir):
        print(f"Checkpoint PETS tidak ditemukan di {args.checkpoint_dir}", file=sys.stderr)
        return 1

    from world_model import PETSEnsemble

    cfg = Config()
    print(f"Memuat PETSEnsemble dari {args.checkpoint_dir} ...")
    ensemble = PETSEnsemble.load_from_checkpoint(args.checkpoint_dir, config=cfg)

    print("Fit TransitionStandardizer dari transisi nyata (13 kultur latih) ...")
    standardizer = fit_standardizer_on_real()

    from timevae_similar import load_cultures, DATASET_PATH
    real = pd.concat(load_cultures(DATASET_PATH).values(), ignore_index=True)
    real_scored = score_low_confidence(real, ensemble, standardizer)
    print(
        f"Baseline nyata (sanity check -- ensemble dilatih di data ini, harus rendah): "
        f"low_confidence_score median={real_scored['low_confidence_score'].median():.4f}, "
        f"p90={real_scored['low_confidence_score'].quantile(0.9):.4f}"
    )

    os.makedirs(args.out_dir, exist_ok=True)
    for path in inputs:
        frame = pd.read_csv(path, parse_dates=["timestamp"])
        scored = score_low_confidence(frame, ensemble, standardizer)
        selected = select_top(scored, args.top_frac)

        label = os.path.basename(path)
        print(f"\n=== {label} ===")
        print(
            f"  low_confidence_score: median={scored['low_confidence_score'].median():.4f}, "
            f"p90={scored['low_confidence_score'].quantile(0.9):.4f} "
            f"(vs baseline nyata median={real_scored['low_confidence_score'].median():.4f})"
        )
        print(f"  dipilih (top {args.top_frac*100:.0f}%): {int(selected['low_confidence_selected'].sum())} baris")

        out_name = label.replace("_filtered.csv", "") + "_selected.csv"
        out_path = os.path.join(args.out_dir, out_name)
        selected.to_csv(out_path, index=False)
        print(f"  -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

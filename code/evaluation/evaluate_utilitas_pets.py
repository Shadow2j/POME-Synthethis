"""Evaluasi kegunaan (RENCANA langkah 5): latih PETSEnsemble DENGAN vs TANPA data sintetis
augmentasi low-confidence, bandingkan Val RMSE pada kultur yang disisihkan -- metrik SAMA
dengan yang dipakai pipeline ``paket_rlhf/main.py`` sendiri (bukan metrik baru), supaya hasilnya
bisa dibandingkan langsung. Ini bagian yang sebelumnya BELUM ada -- tanpa ini klaim "augmentasi
membantu" baru konsep, belum bukti.

Desain perbandingan (satu-satunya beda sengaja dibuat = ADA/TIDAK data sintetis):
  - **Baseline ("tanpa augmentasi")**: dilatih ULANG dari nol di sini, BUKAN reuse checkpoint
    ``paket_rlhf/checkpoints`` yang sudah ada -- komposisi data latih checkpoint lama itu tidak
    bisa dipastikan sama (``--exclude-runs`` default paket_rlhf cuma K3/K15, beda dengan
    konvensi K5-disisihkan yang kita pakai), jadi melatih ulang keduanya di sini dgn komposisi
    data yang SAMA-SAMA diketahui lebih adil daripada membandingkan ke checkpoint "misteri".
  - 11 kultur latih nyata (K1,2,4,6,7,9-14,16 -- K3/K15/K5 selalu dikeluarkan spt
    ``timevae_similar.ALWAYS_EXCLUDE``/``RESERVED_TEST``), **K8 disisihkan utk validasi** (sama
    seperti default ``paket_rlhf/main.py --val-run kultivasi_8``).
  - **"Dengan augmentasi"**: 11 kultur nyata yang SAMA + transisi sintetis low-confidence (top-K%
    skor dari ``low_confidence_select.py``, dihitung ULANG di level TRANSISI -- bukan di level
    baris mentah, karena baris yang diseleksi acak dari jendela 15-menit jarang berurutan
    (`build_transitions` butuh dua baris berurutan utk satu transisi); di sini kita bangun DULU
    semua transisi sintetis yang valid, lalu pilih top-K% transisi berdasar skor baris AWAL-nya).
  - Standardizer di-fit SEKALI dari 11 kultur nyata saja (tanpa sintetis) dan dipakai utk KEDUA
    kondisi, supaya beda hasil murni dari data tambahannya, bukan dari beda normalisasi.

**Keterbatasan yang harus dicatat (belum serigid RENCANA bagian 5 penuh)**: ini SATU kali latih
per kondisi (bootstrap di ``EnsembleTrainer`` tidak di-seed persis sama antar kondisi karena
ukuran data latihnya beda), bukan multi-fold + uji Wilcoxon seperti yang diminta rencana. Hasil
di sini adalah bukti awal (satu titik), bukan bukti statistik final.

Jalankan:
    python evaluate_utilitas_pets.py                       # pakai outputs/selected/synth_similar_seed0_selected.csv
    python evaluate_utilitas_pets.py --synth-seed 1 --top-frac 0.3
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

from config import Config, STATE_FEATURES, ACTION_FEATURES
from data.data_pipeline import DataPipeline, TransitionStandardizer
from models.world_model import PETSEnsemble
from training.train import EnsembleTrainer

VAL_RUN = "kultivasi_5"
# K8 (bukan K3/K15) yang jadi kultur uji -- diperbaiki 8 Nov 2026 (ditemukan oleh kating pengguna):
# sebelumnya VAL_RUN="kultivasi_8" tapi K8 TIDAK disisihkan dari generator TimeVAE
# (timevae_similar.RESERVED_TEST cuma {5}), jadi ~25,67% dari 157.531 transisi sintetis terpilih
# berasal dari jendela K8 asli -- model augmented "mengintip" K8 lewat sintetisnya sendiri sebelum
# diuji di K8 asli (kebocoran data). K5 adalah SATU-SATUNYA kultur yang 100% tidak pernah disentuh
# generator (dicek langsung: kultur_asli=5 nol kemunculan di 5 file model skala 2.007) --
# jadi dipindah jadi kultur uji; K8 boleh kembali jadi kultur LATIH biasa (aman, krn bukan lagi
# kultur uji).
EXCLUDE_REAL = {3, 15}


def _real_transitions():
    from models.timevae_similar import load_cultures, DATASET_PATH

    cultures = load_cultures(DATASET_PATH, exclude=EXCLUDE_REAL)
    frames = []
    for k, df in cultures.items():
        d = df.copy()
        d["run_id"] = f"kultivasi_{k}"
        d["is_treatment"] = 1
        frames.append(d)
    combined = pd.concat(frames, ignore_index=True)
    dp = DataPipeline(Config())
    return dp.build_transitions(combined)


def _synth_transitions_scored(selected_path: str) -> pd.DataFrame:
    """Baca ``outputs/selected/*_selected.csv`` (sudah punya ``low_confidence_score`` per baris
    dari ``low_confidence_select.py``), bangun transisi, lalu warisi skor baris AWAL tiap
    transisi (gabung di ``run_id``+``timestamp``, sama dgn kolom awal transisi)."""
    frame = pd.read_csv(selected_path, parse_dates=["timestamp"])
    dp = DataPipeline(Config())
    trans = dp.build_transitions(frame)
    scored = frame[["run_id", "timestamp", "low_confidence_score"]]
    trans = trans.merge(scored, on=["run_id", "timestamp"], how="left")
    return trans


def _train_and_eval(train_df, val_df, standardizer, cfg, label, save_dir, seed=0):
    print(f"\n--- Melatih kondisi: {label} ({len(train_df)} transisi latih) ---")
    torch.manual_seed(seed)
    np.random.seed(seed)
    ensemble = PETSEnsemble(config=cfg)
    trainer = EnsembleTrainer(config=cfg)
    trainer.train_ensemble(ensemble, train_df, val_df, standardizer, save_dir=save_dir)

    val_s = val_df[[f"s_{c}" for c in STATE_FEATURES]].values
    val_a = val_df[[f"a_{c}" for c in ACTION_FEATURES]].values
    val_delta_true = val_df[[f"delta_{c}" for c in STATE_FEATURES]].values
    val_norm = standardizer.transform_input(val_s, val_a)
    preds = ensemble.predict(val_norm[:, :cfg.state_dim], val_norm[:, cfg.state_dim:], return_numpy=True)
    pred_delta_mean = standardizer.inverse_transform_target(preds["mean"])
    return np.sqrt(np.mean((val_delta_true - pred_delta_mean) ** 2, axis=0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synth-seed", type=int, default=0)
    ap.add_argument("--top-frac", type=float, default=0.3)
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--synth-combined", default=None,
                     help="pakai file transisi sintetis yg SUDAH dirakit (kolom s_/a_/delta_ sudah "
                          "ada, mis. outputs/final/synth_transitions_terpilih.csv) alih2 1 seed mentah")
    ap.add_argument("--train-seed", type=int, default=0,
                     help="seed training (torch/np) utk KEDUA kondisi -- beda nilai di sini "
                          "menghasilkan ulangan yg genuinely beda acakannya (bukan cuma rerun "
                          "deterministik yg hasilnya identik), dipakai utk cek konsistensi 3x spt "
                          "notebooks/evaluasi_top50_multiseed.ipynb.")
    args = ap.parse_args(argv)

    cfg = Config()
    if not torch.cuda.is_available():
        cfg.device = "cpu"
        cfg.epochs = 35
        cfg.batch_size = 128
        cfg.early_stopping_patience = 10

    print("Membangun transisi nyata (11 kultur latih, K3/K15/K5 dikeluarkan, K8 disisihkan)...")
    real_trans = _real_transitions()
    val_df = real_trans.loc[real_trans["run_id"] == VAL_RUN].reset_index(drop=True)
    train_real_df = real_trans.loc[real_trans["run_id"] != VAL_RUN].reset_index(drop=True)
    print(f"  latih (nyata saja): {len(train_real_df)} transisi, {train_real_df['run_id'].nunique()} kultur")
    print(f"  validasi ({VAL_RUN}): {len(val_df)} transisi")

    standardizer = TransitionStandardizer()
    standardizer.fit(train_real_df)

    if args.synth_combined:
        if not os.path.exists(args.synth_combined):
            print(f"Tidak ditemukan {args.synth_combined}.", file=sys.stderr)
            return 1
        print(f"Memakai transisi sintetis yang sudah dirakit: {args.synth_combined} ...")
        synth_top = pd.read_csv(args.synth_combined, parse_dates=["timestamp"])
        print(f"  transisi sintetis (semua seed, sudah terpilih): {len(synth_top)}")
    else:
        selected_path = os.path.join("outputs", "selected", f"synth_similar_seed{args.synth_seed}_selected.csv")
        if not os.path.exists(selected_path):
            print(f"Tidak ditemukan {selected_path} -- jalankan low_confidence_select.py dulu.", file=sys.stderr)
            return 1

        print(f"Membangun transisi sintetis dari {selected_path} ...")
        synth_trans = _synth_transitions_scored(selected_path)
        thresh = synth_trans["low_confidence_score"].quantile(1.0 - args.top_frac)
        synth_top = synth_trans.loc[synth_trans["low_confidence_score"] >= thresh].reset_index(drop=True)
        print(
            f"  transisi sintetis total (valid, berurutan): {len(synth_trans)}, "
            f"dipilih top {args.top_frac*100:.0f}%: {len(synth_top)}"
        )

    train_aug_df = pd.concat([train_real_df, synth_top], ignore_index=True)

    rmse_base = _train_and_eval(
        train_real_df, val_df, standardizer, cfg, "TANPA augmentasi (hanya nyata)",
        os.path.join(args.out_dir, "checkpoints_baseline"), seed=args.train_seed,
    )
    rmse_aug = _train_and_eval(
        train_aug_df, val_df, standardizer, cfg, "DENGAN augmentasi (nyata + sintetis low-confidence)",
        os.path.join(args.out_dir, "checkpoints_augmented"), seed=args.train_seed,
    )

    tabel = pd.DataFrame({
        "fitur": STATE_FEATURES,
        "rmse_tanpa_augmentasi": rmse_base,
        "rmse_dengan_augmentasi": rmse_aug,
    })
    tabel["selisih_persen"] = (
        (tabel["rmse_dengan_augmentasi"] - tabel["rmse_tanpa_augmentasi"])
        / tabel["rmse_tanpa_augmentasi"] * 100
    )
    tabel["lebih_baik"] = tabel["selisih_persen"] < 0

    print(f"\n=== Perbandingan Val RMSE pada kultur disisihkan ({VAL_RUN}), satuan asli ===")
    print(tabel.round(4).to_string(index=False))
    n_better = int(tabel["lebih_baik"].sum())
    print(f"\n{n_better}/{len(tabel)} fitur RMSE-nya membaik dengan augmentasi (satu kali latih, lihat keterbatasan di docstring).")

    out_path = os.path.join(args.out_dir, "evaluasi_utilitas_pets.csv")
    tabel.to_csv(out_path, index=False)
    print(f"-> disimpan ke {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

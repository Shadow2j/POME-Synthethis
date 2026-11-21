"""Uji kegunaan data sintetis di model ML STANDAR (bukan cuma PETS) -- diminta pembimbing: coba
dulu di beberapa model ML umum, dipisah dari kerumitan arsitektur RLHF (world model ensemble +
MPPI controller), supaya "data sintetisnya bagus/berguna" tidak tercampur dgn "arsitektur PETS-nya
kebetulan cocok". Metodologi TSTR-style, SAMA PERSIS dgn ``evaluate_utilitas_pets.py`` (kultur uji
K5 yang genuinely tidak tersentuh generator, data sintetis = seleksi per-fitur yg sudah terbukti
lebih baik) -- cuma prediktornya diganti 3 keluarga ML standar, bukan ensemble neural network:

  - LinearRegression        -- baseline linear, tercepat
  - RandomForestRegressor   -- bagging, non-linear
  - HistGradientBoostingRegressor -- boosting, non-linear, skalabel ke ratusan ribu baris

Satu model regresi PER FITUR (bukan multi-output sekaligus) -- konsisten dgn cara pelaporan RMSE
per-fitur yg sudah dipakai di seluruh proyek ini, dan menghindari keterbatasan multi-output di
sebagian model sklearn.

**Keterbatasan**: satu kali latih (random_state tetap utk RandomForest), belum multi-seed spt
evaluasi PETS -- kalau hasilnya menjanjikan, ulangi dgn beberapa random_state spt yg dilakukan utk
PETS sebelumnya.

Jalankan:
    python ml_general_utility.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from config import STATE_FEATURES, ACTION_FEATURES
from data.data_pipeline import TransitionStandardizer
from evaluation.evaluate_utilitas_pets import VAL_RUN, _real_transitions

MODEL_FACTORIES = {
    "LinearRegression": lambda: LinearRegression(),
    "RandomForest": lambda: RandomForestRegressor(n_estimators=100, max_depth=14, n_jobs=-1, random_state=0),
    "HistGradientBoosting": lambda: HistGradientBoostingRegressor(random_state=0),
}


def _fit_eval_one(model_name, X_train, y_train_norm, X_val, standardizer):
    preds_norm = np.zeros((X_val.shape[0], len(STATE_FEATURES)), dtype=np.float32)
    t0 = time.time()
    for i, feat in enumerate(STATE_FEATURES):
        model = MODEL_FACTORIES[model_name]()
        model.fit(X_train, y_train_norm[:, i])
        preds_norm[:, i] = model.predict(X_val)
    print(f"  [{model_name}] {X_train.shape[0]} baris latih -> selesai dlm {time.time()-t0:.1f}s")
    return standardizer.inverse_transform_target(preds_norm)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synth-ratio", type=float, default=None,
                     help="rasio sintetis:nyata (mis. 1 = sintetis sebanyak data nyata). "
                          "Default: pakai SELURUH pool sintetis (rasio ~29:1) spt semula.")
    ap.add_argument("--out", default=os.path.join("outputs", "ml_general_utility.csv"))
    args = ap.parse_args(argv)

    print("Membangun transisi nyata (K3/K15 dikeluarkan, K5 disisihkan)...")
    real_trans = _real_transitions()
    val_df = real_trans.loc[real_trans["run_id"] == VAL_RUN].reset_index(drop=True)
    train_real_df = real_trans.loc[real_trans["run_id"] != VAL_RUN].reset_index(drop=True)
    print(f"  latih (nyata saja): {len(train_real_df)} transisi")
    print(f"  validasi ({VAL_RUN}): {len(val_df)} transisi")

    synth_path = os.path.join("outputs", "scale2000", "synth_transitions_perfeature.csv")
    print(f"Memuat data sintetis (seleksi per-fitur, terbukti lebih baik): {synth_path} ...")
    synth_top = pd.read_csv(synth_path, parse_dates=["timestamp"])
    if args.synth_ratio is not None:
        n_synth = min(int(round(args.synth_ratio * len(train_real_df))), len(synth_top))
        synth_top = synth_top.sample(n=n_synth, random_state=0)
        print(f"  transisi sintetis (disubsample ke rasio {args.synth_ratio}x): {len(synth_top)}")
    else:
        print(f"  transisi sintetis (pool penuh): {len(synth_top)}")
    train_aug_df = pd.concat([train_real_df, synth_top], ignore_index=True)

    standardizer = TransitionStandardizer()
    standardizer.fit(train_real_df)

    s_cols = [f"s_{c}" for c in STATE_FEATURES]
    a_cols = [f"a_{c}" for c in ACTION_FEATURES]
    delta_cols = [f"delta_{c}" for c in STATE_FEATURES]

    X_val = standardizer.transform_input(val_df[s_cols].values, val_df[a_cols].values)
    y_val_true = val_df[delta_cols].values

    X_train_real = standardizer.transform_input(train_real_df[s_cols].values, train_real_df[a_cols].values)
    y_train_real_norm = standardizer.transform_target(train_real_df[delta_cols].values)

    X_train_aug = standardizer.transform_input(train_aug_df[s_cols].values, train_aug_df[a_cols].values)
    y_train_aug_norm = standardizer.transform_target(train_aug_df[delta_cols].values)

    all_rows = []
    for model_name in MODEL_FACTORIES:
        print(f"\n=== {model_name} ===")
        print(" TANPA augmentasi:")
        pred_base = _fit_eval_one(model_name, X_train_real, y_train_real_norm, X_val, standardizer)
        print(" DENGAN augmentasi:")
        pred_aug = _fit_eval_one(model_name, X_train_aug, y_train_aug_norm, X_val, standardizer)

        rmse_base = np.sqrt(np.mean((y_val_true - pred_base) ** 2, axis=0))
        rmse_aug = np.sqrt(np.mean((y_val_true - pred_aug) ** 2, axis=0))
        selisih = (rmse_aug - rmse_base) / rmse_base * 100

        tabel = pd.DataFrame({
            "model": model_name,
            "fitur": STATE_FEATURES,
            "rmse_tanpa_augmentasi": rmse_base,
            "rmse_dengan_augmentasi": rmse_aug,
            "selisih_persen": selisih,
        })
        tabel["lebih_baik"] = tabel["selisih_persen"] < 0
        print(tabel.round(4).to_string(index=False))
        n_better = int(tabel["lebih_baik"].sum())
        print(f" -> {n_better}/{len(tabel)} fitur membaik dgn augmentasi ({model_name})")
        all_rows.append(tabel)

    out = pd.concat(all_rows, ignore_index=True)
    out_path = os.path.join("outputs", "ml_general_utility.csv")
    out.to_csv(out_path, index=False)
    print(f"\n-> disimpan ke {out_path}")

    print("\n=== Ringkasan: berapa dari 3 model setuju 'membaik', per fitur ===")
    pivot = out.pivot(index="fitur", columns="model", values="lebih_baik")
    pivot["menang_x_dari_3_model"] = pivot.sum(axis=1).astype(int)
    print(pivot.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

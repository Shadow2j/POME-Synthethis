"""Pembanding naif "delta = 0" (state berikut = state sekarang) per fold LOCO.

Untuk menafsirkan TSTR: kalau model yg dilatih data sintetis halus hampir sama dgn tebakan nol,
'perbaikan' RMSE-nya berasal dari menebak perubahan kecil, bukan dari belajar dinamika.
Keluaran: outputs/pembanding_nol_per_fold.csv (rmse_nol per fold x fitur) dan
outputs/pembanding_nol_ringkasan_<tag>.csv (median selisih % thd base, utk nol dan utk tag tsb).
"""
import argparse
import os

import numpy as np
import pandas as pd

from ml_loco import D_COLS, DATASET_PATH, FOLDS, STATE_FEATURES, _transitions, load_cultures

M = {"LinearRegression": "LR", "RandomForest": "RF", "HistGradientBoosting": "HGB"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", nargs="+", default=["tstr_biasa_5seed", "tstr_v5_5seed"])
    args = ap.parse_args()
    # RMSE tebakan nol per kultur hanya bergantung pada data nyata kultur itu -> cache per set fold.
    # File lama pembanding_nol_per_fold.csv = 13 kultur (K5 disisihkan); dgn TIMEVAE_PAKAI_K5=1 (14 kultur)
    # cache-nya pembanding_nol_per_fold_14kultur.csv (16 Nov: dulu cache 13 kultur dipakai & K5 hilang diam-diam).
    f_nol = os.path.join("outputs", "pembanding_nol_per_fold.csv" if len(FOLDS) == 13 else
                         f"pembanding_nol_per_fold_{len(FOLDS)}kultur.csv")
    if os.path.exists(f_nol):
        nol = pd.read_csv(f_nol)
    else:
        cultures = load_cultures(DATASET_PATH)
        real = _transitions({f"kultivasi_{k}": df for k, df in cultures.items()})
        rows = []
        for k in FOLDS:
            y = real.loc[real["run_id"] == f"kultivasi_{k}", D_COLS].to_numpy(float)
            for feat, r in zip(STATE_FEATURES, np.sqrt(np.mean(y ** 2, axis=0))):
                rows.append({"fold_uji": k, "fitur": feat, "rmse_nol": r})
        nol = pd.DataFrame(rows)
        nol.to_csv(f_nol, index=False)
    assert sorted(nol.fold_uji.unique()) == sorted(FOLDS), (f_nol, sorted(nol.fold_uji.unique()), FOLDS)
    for tag in args.tag:
        out = os.path.join("outputs", f"pembanding_nol_ringkasan_{tag}.csv")
        if os.path.exists(out):
            raise SystemExit(f"{out} sudah ada, tidak ditimpa")
        pf = pd.read_csv(os.path.join("outputs", f"ml_loco_per_fold_{tag}.csv"))
        assert set(pf.fold_uji) == set(nol.fold_uji), f"fold {tag} {sorted(set(pf.fold_uji))} != cache {sorted(set(nol.fold_uji))}"
        p = pf.merge(nol, on=["fold_uji", "fitur"])
        p["nol_vs_base_persen"] = (p.rmse_nol - p.rmse_base) / p.rmse_base * 100
        p["aug_vs_nol_persen"] = (p.rmse_aug - p.rmse_nol) / p.rmse_nol * 100
        s = p.groupby(["model", "fitur"], sort=False).agg(
            median_selisih_aug_vs_base=("selisih_persen", "median"),
            median_nol_vs_base=("nol_vs_base_persen", "median"),
            median_aug_vs_nol=("aug_vs_nol_persen", "median")).reset_index()
        s.to_csv(out, index=False)
        s["model"] = s.model.map(M)
        print(f"== {tag}\n", s.round(1).to_string(index=False))


if __name__ == "__main__":
    main()

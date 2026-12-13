"""TSTR LOCO untuk ``hybrid`` (protokol sama dengan ``src/tstr.py:run_loco``).

Per lipatan (holdout k dari 14 kultur latih): model ODE dilatih tanpa k
(``python -m src.hybrid_ode --mode ude --amm --nn-scale 1 --wd 0 --seed s --holdout k``
-> ``outputs/hybrid_loco/``), sintetis 13 kultur dibangkitkan, prediktor dilatih pada
sintetis, diuji pada k nyata. Lipatan/seed tanpa model dilewati (bisa dicicil).

Hasil: ``outputs/tstr_hybrid_per_fold.csv``; baris ``hybrid`` di ``tstr_per_fold.csv`` dan
``tstr_results.csv`` diganti, jadi ``src.stats_tests`` / ``src.report`` ikut memuatnya.

    python -m src.tstr_hybrid                  # residual AR (v4), ganti baris hybrid
    python -m src.tstr_hybrid --resid timevae  # eksperimen, hanya tstr_hybrid_timevae_per_fold.csv
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from . import features as F
from .baselines import base, hybrid_gen as G
from .load import load_config
from .preprocess import Preprocessor, rows_for_cultures
from .tstr import _fit_predict, _metrics, feature_columns, make_predictors, summarize


def run(cfg, df, resid: str = "ar") -> pd.DataFrame:
    train = list(cfg["splits"]["train"])
    rows = []
    for fold, hold in enumerate(train, start=1):
        tr = [k for k in train if k != hold]
        seeds = [s for s in cfg["seeds"] if os.path.exists(G.model_path(s, hold))]
        if not seeds:
            print(f"  lipatan {fold:>2} (K{hold}): belum ada model, dilewati"); continue
        pre = Preprocessor(F.generated_columns(cfg)).fit(rows_for_cultures(df, tr))
        rte = rows_for_cultures(df, [hold])
        for seed in seeds:
            synth = G.generate(cfg, df, pre, tr, seed=seed, holdout=hold, resid=resid)
            for target in cfg["targets_soft_sensor"]:
                feats = feature_columns(cfg, target)
                for pname, est in make_predictors(seed).items():
                    m = _metrics(rte[target], _fit_predict(synth, rte, feats, target, est))
                    rows.append({"model": "hybrid", "predictor": pname, "target": target,
                                 "split": "TSTR", "seed": seed, "fold": fold, "holdout": hold, **m})
        print(f"  lipatan {fold:>2} (K{hold}) selesai, seed {seeds}")
    return pd.DataFrame(rows)


def replace_rows(path: str, new: pd.DataFrame):
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if not old.empty:
        old = old[old["model"] != "hybrid"]
    pd.concat([old, new], ignore_index=True).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resid", choices=["ar", "timevae"], default="ar",
                    help="timevae: hasil hanya ke tstr_hybrid_timevae_per_fold.csv (baris hybrid tidak diganti)")
    ap.add_argument("--light-fix", action="store_true",
                    help="model _lfix + 2_light K13 diperbaiki; hasil hanya ke tstr_hybrid_lfix_per_fold.csv")
    ap.add_argument("--logis", action="store_true",
                    help="model _logis (batas kapasitas); hasil hanya ke tstr_hybrid_logis[_lfix]_per_fold.csv")
    args = ap.parse_args()
    G.LIGHT_FIX, G.LOGIS = args.light_fix, args.logis
    cfg = load_config()
    df = base.load_prepared()[1]
    loco = run(cfg, df, args.resid)
    if loco.empty:
        raise SystemExit("belum ada model di outputs/hybrid_loco/")
    summ = summarize(loco)
    prim = summ[summ["predictor"] == "xgb"]
    print(prim[["target", "r2_mean", "mae_mean", "spearman_mean", "n_folds"]].round(3).to_string(index=False))
    if args.resid != "ar" or args.light_fix or args.logis:  # eksperimen: jangan sentuh hasil resmi sampai terbukti lebih baik
        suffix = "_".join(([args.resid] if args.resid != "ar" else []) + (["logis"] if args.logis else [])
                          + (["lfix"] if args.light_fix else []))
        out = os.path.join(base.OUTPUTS_DIR, f"tstr_hybrid_{suffix}_per_fold.csv")
        loco.to_csv(out, index=False)
        print(f"-> {out} (tstr_per_fold.csv & tstr_results.csv tidak diubah)")
        return
    loco.to_csv(os.path.join(base.OUTPUTS_DIR, "tstr_hybrid_per_fold.csv"), index=False)
    replace_rows(os.path.join(base.OUTPUTS_DIR, "tstr_per_fold.csv"), loco)
    replace_rows(os.path.join(base.OUTPUTS_DIR, "tstr_results.csv"), summ)
    print("-> outputs/tstr_hybrid_per_fold.csv; baris hybrid di tstr_per_fold.csv & tstr_results.csv")


if __name__ == "__main__":
    main()

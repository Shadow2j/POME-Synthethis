"""LOCO PENUH (Leave-One-Culture-Out) utk uji kegunaan data sintetis di model ML standar (tanpa
PETS, tanpa seleksi low-confidence -- 12 Nov 2026: fokus ke kinerja sistem generatif).

Per fold (kultur uji = k, 13 fold):
  - latih nyata = 12 kultur lain (K3/K15 selalu dibuang; K5 tidak ikut).
  - sumber sintetis:
      ``per-fold`` (bawaan): TimeVAE DILATIH ULANG hanya dgn 12 kultur latih fold itu, lalu
        membangkitkan sintetis dari 12 kultur itu saja (``timevae_similar.prepare_context`` /
        ``synthesize`` + filter fisika). Kultur uji tidak pernah dilihat generator -- menutup
        kebocoran tidak langsung versi lama (generator dilatih dgn semua 13 kultur).
      ``fixed``: pool transisi tetap (default: ``outputs/scale2000/synth_transitions_perfeature.csv``,
        generator lama + seleksi PETS), baris dgn kultur asal = k dibuang -- utk pembanding.
  - Tiap fold dicek: 0 baris sintetis dari kultur uji (assert, dicatat di CSV audit).
  - Sintetis diambil ACAK (tanpa seleksi) sebanyak rasio x jumlah transisi nyata latih.
  - Standardizer di-fit ulang per fold dari nyata latih fold itu saja.

Statistik lintas 13 fold per fitur x model: jumlah fold membaik, median/mean selisih %, bootstrap
95% CI median selisih %, uji Wilcoxon bertanda (log RMSE_aug/RMSE_base, dua sisi) + koreksi Holm
lintas fitur dalam satu model.

Jalankan:
    python ml_loco.py --tag gen_v2                       # per-fold, rasio 1, 3 model
    python ml_loco.py --synth fixed --tag lama           # pool tetap lama
    python ml_loco.py --latih sintetis --tag tstr_v2     # TSTR (pakai cache loco_gen_tstr_v2 -> salin dulu)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import data.physics_filter as pf
from config import ACTION_FEATURES, Config, STATE_FEATURES
from data.data_pipeline import DataPipeline, TransitionStandardizer
from evaluation.ml_general_utility import MODEL_FACTORIES, _fit_eval_one
from models.timevae_similar import (
    ALWAYS_EXCLUDE, DATASET_PATH, RESERVED_TEST, assemble_synthetic, context_windows, load_cultures, noise_pool,
    prepare_context, synthesize, train_timevae,
)

# 13 fold [1,2,4,6..14,16]; 14 fold (+K5) bila TIMEVAE_PAKAI_K5=1
FOLDS = sorted(set(range(1, 17)) - ALWAYS_EXCLUDE - RESERVED_TEST)
SYNTH_PATH = os.path.join("outputs", "scale2000", "synth_transitions_perfeature.csv")
S_COLS = [f"s_{c}" for c in STATE_FEATURES]
A_COLS = [f"a_{c}" for c in ACTION_FEATURES]
D_COLS = [f"delta_{c}" for c in STATE_FEATURES]


def _transitions(frames: dict) -> pd.DataFrame:
    """{run_id: DataFrame} -> transisi (s, a) -> delta via DataPipeline (sama dgn paket_rlhf)."""
    parts = []
    for run_id, df in frames.items():
        d = df.copy()
        d["run_id"], d["is_treatment"] = run_id, 1
        parts.append(d)
    return DataPipeline(Config()).build_transitions(pd.concat(parts, ignore_index=True))


def _source(run_id: pd.Series) -> pd.Series:
    src = run_id.str.extract(r"^kultivasi_(\d+)_sintetis")[0]
    if src.isna().any():
        raise ValueError(f"{int(src.isna().sum())} baris sintetis tanpa kultur asal yg bisa dibaca")
    return src.astype(int)


def _load_fixed(path: str) -> pd.DataFrame:
    synth = pd.read_csv(path, usecols=["run_id"] + S_COLS + A_COLS + D_COLS)
    synth["kultur_asli"] = _source(synth["run_id"])
    return synth


def _generate_fold(cultures: dict, train_ids: list, rounds: int, epochs: int, seed: int,
                   cache: str | None) -> pd.DataFrame:
    """Latih TimeVAE dgn ``train_ids`` saja, bangkitkan ``rounds`` ronde, filter fisika, transisi."""
    if cache and os.path.exists(cache):
        return pd.read_csv(cache)
    ctx = prepare_context(cultures, train_ids)
    Xw, Cw, Sw = context_windows(ctx, 96, 8)
    model = train_timevae(Xw, Cw, Sw, 96, epochs, seed)
    pool = noise_pool(model, ctx, 96)
    frames = []
    for r in range(rounds):
        f = assemble_synthetic(cultures, synthesize(model, ctx, 96, seed * 10_000 + r, 0.3, pool),
                               ctx.scalers, ctx.hk_all)
        f["run_id"] = f["run_id"] + f"_v{r}"
        frames.append(f)
    bersih, _ = pf.filter_synthetic(pd.concat(frames, ignore_index=True), drop_bad_runs=True)
    trans = DataPipeline(Config()).build_transitions(bersih.drop(columns=["kultur_asli", "kelompok_pola"]))
    trans = trans[["run_id"] + S_COLS + A_COLS + D_COLS].copy()
    trans["kultur_asli"] = _source(trans["run_id"])
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        trans.to_csv(cache, index=False)
    return trans


def _holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def _summarise(per_fold: pd.DataFrame, n_boot: int = 10000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for (model, ratio, feat), g in per_fold.groupby(["model", "rasio", "fitur"], sort=False):
        pct = g["selisih_persen"].to_numpy()
        logr = np.log(g["rmse_aug"].to_numpy() / g["rmse_base"].to_numpy())
        boot = np.median(rng.choice(pct, size=(n_boot, len(pct)), replace=True), axis=1)
        p = wilcoxon(logr).pvalue if np.any(logr != 0) and len(logr) > 1 else 1.0
        rows.append({
            "model": model, "rasio": ratio, "fitur": feat,
            "n_fold": len(g), "n_membaik": int((pct < 0).sum()),
            "median_selisih_persen": np.median(pct), "mean_selisih_persen": pct.mean(),
            "ci95_median_bawah": np.percentile(boot, 2.5), "ci95_median_atas": np.percentile(boot, 97.5),
            "min_selisih_persen": pct.min(), "max_selisih_persen": pct.max(),
            "median_rmse_base": g["rmse_base"].median(), "median_rmse_aug": g["rmse_aug"].median(),
            "min_rmse_base": g["rmse_base"].min(), "max_rmse_base": g["rmse_base"].max(),
            "min_rmse_aug": g["rmse_aug"].min(), "max_rmse_aug": g["rmse_aug"].max(),
            "p_wilcoxon": p,
        })
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, idx in out.groupby(["model", "rasio"]).groups.items():
        out.loc[idx, "p_holm"] = _holm(out.loc[idx, "p_wilcoxon"].to_numpy())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth", choices=["per-fold", "fixed"], default="per-fold")
    ap.add_argument("--synth-path", default=SYNTH_PATH, help="pool transisi utk --synth fixed")
    ap.add_argument("--ratios", nargs="+", default=["1"], help="rasio sintetis:nyata, angka atau 'full'")
    ap.add_argument("--rounds", type=int, default=3, help="ronde generate per fold (per-fold)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--gen-seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=list(MODEL_FACTORIES), choices=list(MODEL_FACTORIES))
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS, help="subset fold (utk uji cepat)")
    ap.add_argument("--latih", choices=["nyata+sintetis", "sintetis"], default="nyata+sintetis",
                    help="'sintetis' = TSTR: latih HANYA sintetis (sebanyak rasio x nyata latih), uji nyata")
    ap.add_argument("--tag", default="", help="akhiran nama file keluaran")
    args = ap.parse_args(argv)
    tag = f"_{args.tag}" if args.tag else ""

    cultures = load_cultures(DATASET_PATH)
    assert sorted(cultures) == FOLDS, sorted(cultures)
    real = _transitions({f"kultivasi_{k}": df for k, df in cultures.items()})
    fixed = _load_fixed(args.synth_path) if args.synth == "fixed" else None
    print(f"Nyata: {len(real)} transisi, {len(FOLDS)} kultur | sumber sintetis: {args.synth}")

    rows, audit = [], []
    for k in args.folds:
        t0 = time.time()
        test_id = f"kultivasi_{k}"
        test_df = real.loc[real["run_id"] == test_id]
        train_real = real.loc[real["run_id"] != test_id]
        train_ids = sorted(int(r.split("_")[1]) for r in train_real["run_id"].unique())
        assert k not in train_ids and len(train_ids) == len(FOLDS) - 1
        if fixed is not None:
            pool = fixed.loc[fixed["kultur_asli"] != k]
        else:
            cache = os.path.join("outputs", f"loco_gen{tag}", f"synth_transitions_fold{k}.csv")
            pool = _generate_fold(cultures, train_ids, args.rounds, args.epochs, args.gen_seed, cache)
        assert set(pool["kultur_asli"].unique()) <= set(train_ids)

        std = TransitionStandardizer()
        std.fit(train_real)
        X_test = std.transform_input(test_df[S_COLS].values, test_df[A_COLS].values)
        y_test = test_df[D_COLS].values
        X_real = std.transform_input(train_real[S_COLS].values, train_real[A_COLS].values)
        y_real = std.transform_target(train_real[D_COLS].values)
        print(f"\n##### Fold uji K{k}: latih nyata {len(train_real)}, uji {len(test_df)}, "
              f"pool sintetis {len(pool)} ({time.time() - t0:.0f}s)", flush=True)

        base_rmse = {}
        for model in args.models:
            pred = _fit_eval_one(model, X_real, y_real, X_test, std)
            base_rmse[model] = np.sqrt(np.mean((y_test - pred) ** 2, axis=0))

        for ratio in args.ratios:
            n = len(pool) if ratio == "full" else min(int(round(float(ratio) * len(train_real))), len(pool))
            synth_s = pool if n == len(pool) else pool.sample(n=n, random_state=k)
            n_leak = int((synth_s["kultur_asli"] == k).sum())
            assert n_leak == 0, f"BOCOR: {n_leak} baris sintetis dari K{k} di data latih fold K{k}"
            audit.append({"fold_uji": k, "rasio": ratio, "n_real_latih": len(train_real), "n_uji": len(test_df),
                          "n_synth_pool": len(pool), "n_synth_latih": n,
                          "n_synth_dari_kultur_uji": n_leak, "persen_synth_dari_kultur_uji": 100.0 * n_leak / max(n, 1)})
            X_syn = std.transform_input(synth_s[S_COLS].values, synth_s[A_COLS].values)
            y_syn = std.transform_target(synth_s[D_COLS].values)
            if args.latih == "sintetis":
                X_aug, y_aug = X_syn, y_syn
            else:
                X_aug, y_aug = np.vstack([X_real, X_syn]), np.vstack([y_real, y_syn])
            for model in args.models:
                pred = _fit_eval_one(model, X_aug, y_aug, X_test, std)
                aug = np.sqrt(np.mean((y_test - pred) ** 2, axis=0))
                for feat, b, a in zip(STATE_FEATURES, base_rmse[model], aug):
                    rows.append({"model": model, "rasio": ratio, "fold_uji": k, "fitur": feat,
                                 "rmse_base": b, "rmse_aug": a, "selisih_persen": (a - b) / b * 100})

    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(os.path.join("outputs", f"ml_loco_per_fold{tag}.csv"), index=False)
    pd.DataFrame(audit).to_csv(os.path.join("outputs", f"ml_loco_audit_bocor{tag}.csv"), index=False)
    summ = _summarise(per_fold)
    summ.to_csv(os.path.join("outputs", f"ml_loco_ringkasan{tag}.csv"), index=False)

    print(f"\nAudit kebocoran: maks baris sintetis dari kultur uji = {max(a['n_synth_dari_kultur_uji'] for a in audit)}")
    show = summ.assign(membaik=summ["n_membaik"].astype(str) + "/" + summ["n_fold"].astype(str),
                       ci95=summ.apply(lambda r: f"[{r.ci95_median_bawah:+.1f}, {r.ci95_median_atas:+.1f}]", axis=1))
    for (model, ratio), g in show.groupby(["model", "rasio"], sort=False):
        print(f"\n=== {model}, rasio {ratio} ===")
        print(g[["fitur", "membaik", "median_selisih_persen", "ci95", "min_selisih_persen", "max_selisih_persen",
                 "median_rmse_base", "median_rmse_aug", "p_wilcoxon", "p_holm"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

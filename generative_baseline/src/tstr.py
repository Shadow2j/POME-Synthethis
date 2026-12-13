"""Tahap 5.4 — protokol TSTR (+ batas atas TRTR) & evaluasi OOD.

Per lipatan *leave-one-cultivation-out* (LOCO) pada 14 kultivasi latih:
  1. latih generator G pada 13 kultivasi (detrend+scaler **per lipatan**, latih saja);
  2. bangkitkan sintetis berkondisi (replika 13 kultivasi);
  3. latih prediktor P (ridge, XGBoost) pada sintetis (fitur = sensor mudah diukur,
     **tanpa** target & turunannya);
  4. uji pada kultivasi latih yang di-hold-out (nyata) -> **TSTR**;
  5. **TRTR** = P dilatih pada nyata 13 -> uji hold-out (batas atas).
Diulang untuk tiap ``seeds`` -> mean ± std.

Nilai mentah **per lipatan** ikut disimpan (``outputs/tstr_per_fold.csv``) sebagai
bahan uji berpasangan antar-model di ``src/stats_tests.py`` (TRTR = seed -1).

OOD: latih pada 14, uji pada K3 & K15; dilaporkan terpisah.

Jalankan: ``python -m src.tstr``
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import features as F
from .baselines import base, copula as copula_mod, var as var_mod
from .load import load_config, load_lab
from .preprocess import Preprocessor, rows_for_cultures

FIGS_DIR = os.path.join(base.OUTPUTS_DIR, "figs")
# Label pendek agar sumbu gambar terbaca; tanda * / ** dijelaskan di catatan gambar.
TARGET_LABEL = {"1_cod(mg/L)": "COD", "1_do(mg/L)": "DO", "1_ph": "pH",
                "od680_estimasi(AU)": "OD680*", "1_nh3(mg/L)": "NH\u2083**"}


# --------------------------------------------------------------------------- #
# Fitur & prediktor
# --------------------------------------------------------------------------- #
def feature_columns(cfg: dict, target: str) -> list[str]:
    """Fitur = sensor mudah diukur + kondisi; **tanpa** target, anak & induknya.

    Membuang induk penting saat target berupa kolom turunan (mis. biomassa
    adalah transformasi affine OD680): tanpa itu prediktor hanya menghafal
    rumus dan metrik terlihat sempurna secara palsu.
    """
    drop = {target, *F.leaky_columns(target)}
    feats = [g for g in F.generated_columns(cfg) if g not in drop]
    feats += F.condition_columns(cfg)
    return feats


def make_predictors(seed: int) -> dict:
    from xgboost import XGBRegressor  # impor lambat: `--figs-only` tak butuh xgboost

    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "xgb": XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=seed,
            n_jobs=4, verbosity=0, tree_method="hist"),
    }


def _metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[m], y_pred[m]
    if len(y_true) < 3:
        return {"r2": np.nan, "rmse": np.nan, "mae": np.nan, "spearman": np.nan, "n": len(y_true)}
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    # R^2 setelah membuang bias konstan (daya menangkap variasi dalam-kultivasi)
    pred_dm = y_pred - y_pred.mean() + y_true.mean()
    r2_dm = 1 - np.sum((y_true - pred_dm) ** 2) / ss_tot if ss_tot > 0 else np.nan
    pear = np.corrcoef(y_true, y_pred)[0, 1] if y_true.std() > 0 and y_pred.std() > 0 else np.nan
    sp = spearmanr(y_true, y_pred).correlation
    return {"r2": float(r2), "r2_demeaned": float(r2_dm),
            "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
            "mae": float(np.mean(np.abs(y_true - y_pred))),
            "pearson": float(pear) if pear == pear else np.nan,
            "spearman": float(sp) if sp == sp else np.nan, "n": int(len(y_true))}


def _fit_predict(train_df, test_df, feats, target, predictor):
    Xtr = train_df[feats].to_numpy(dtype=float)
    ytr = train_df[target].to_numpy(dtype=float)
    Xte = test_df[feats].to_numpy(dtype=float)
    predictor.fit(Xtr, ytr)
    return predictor.predict(Xte)


# --------------------------------------------------------------------------- #
# LOCO TSTR + TRTR
# --------------------------------------------------------------------------- #
def run_loco(cfg, df, train, verbose=True, seeds=None):
    targets = cfg["targets_soft_sensor"]
    seeds = list(seeds) if seeds is not None else cfg["seeds"]
    models = {"var": var_mod.generate, "copula": copula_mod.generate}
    rows, stored = [], []

    for fold, hold in enumerate(train, start=1):
        tr = [k for k in train if k != hold]
        pre = Preprocessor(F.generated_columns(cfg)).fit(rows_for_cultures(df, tr))
        rtr = rows_for_cultures(df, tr)
        rte = rows_for_cultures(df, [hold])
        feats_cache = {t: feature_columns(cfg, t) for t in targets}

        # --- TRTR (batas atas), tak bergantung seed ------------------------- #
        for target in targets:
            feats = feats_cache[target]
            for pname, _ in make_predictors(0).items():
                pred = _fit_predict(rtr, rte, feats, target, make_predictors(0)[pname])
                m = _metrics(rte[target], pred)
                rows.append({"model": "TRTR(nyata)", "predictor": pname, "target": target,
                             "split": "TRTR", "seed": -1, "fold": fold, "holdout": hold, **m})

        # --- TSTR ----------------------------------------------------------- #
        for model, gfun in models.items():
            for seed in seeds:
                synth = gfun(cfg, df, pre, tr, seed=seed)
                for target in targets:
                    feats = feats_cache[target]
                    for pname, est in make_predictors(seed).items():
                        pred = _fit_predict(synth, rte, feats, target, est)
                        m = _metrics(rte[target], pred)
                        rows.append({"model": model, "predictor": pname, "target": target,
                                     "split": "TSTR", "seed": seed, "fold": fold,
                                     "holdout": hold, **m})
                        if seed == 0:
                            stored.append(pd.DataFrame({
                                "model": model, "predictor": pname, "target": target,
                                "kultivasi": hold,
                                "hari_ke": rte["hari_ke"].to_numpy(),
                                "y_true": rte[target].to_numpy(dtype=float),
                                "y_pred": pred}))
        if verbose:
            print(f"  lipatan {fold:>2}/14 (holdout K{hold}) selesai")
    return pd.DataFrame(rows), (pd.concat(stored, ignore_index=True) if stored else pd.DataFrame())


def summarize(loco: pd.DataFrame) -> pd.DataFrame:
    return (loco.groupby(["model", "predictor", "target", "split"])
            .agg(r2_mean=("r2", "mean"), r2_std=("r2", "std"),
                 r2_demeaned_mean=("r2_demeaned", "mean"),
                 rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
                 mae_mean=("mae", "mean"), mae_std=("mae", "std"),
                 pearson_mean=("pearson", "mean"),
                 spearman_mean=("spearman", "mean"),
                 spearman_std=("spearman", "std"),
                 n_folds=("fold", "nunique"))
            .reset_index())


# --------------------------------------------------------------------------- #
# OOD (K3 & K15)
# --------------------------------------------------------------------------- #
def run_ood(cfg, df, train, ood):
    targets = cfg["targets_soft_sensor"]
    gen = F.generated_columns(cfg)
    pre = Preprocessor(gen).fit(rows_for_cultures(df, train))
    rtr = rows_for_cultures(df, train)
    per_ood = rows_for_cultures(df, ood)
    rows = []
    feats_cache = {t: feature_columns(cfg, t) for t in targets}

    def add_all(model_name, train_df):
        for target in targets:
            feats = feats_cache[target]
            for pname in ("ridge", "xgb"):
                pred = _fit_predict(train_df, per_ood, feats, target,
                                    make_predictors(0)[pname])
                for k in ood:
                    mk = (per_ood["kultivasi"] == k).to_numpy()
                    m = _metrics(per_ood.loc[mk, target], pred[mk])
                    rows.append({"model": model_name, "predictor": pname,
                                 "target": target, "split": "TRTR/OOD", "ood": int(k), **m})

    print("OOD: TRTR(nyata) ...")
    add_all("TRTR(nyata)", rtr)
    print("OOD: var ...")
    add_all("var", var_mod.generate(cfg, df, pre, train, seed=0))
    print("OOD: copula ...")
    add_all("copula", copula_mod.generate(cfg, df, pre, train, seed=0))
    for kind in ("timevae", "timegan", "diffusion", "hybrid"):
        path = os.path.join(base.OUTPUTS_DIR, f"synth_{kind}_seed0.npz")
        if os.path.exists(path):
            print(f"OOD: {kind} ...")
            add_all(kind, base.load_frame_npz(path))
    out = pd.DataFrame(rows)
    if not out.empty:
        out.loc[out["model"] != "TRTR(nyata)", "split"] = "TSTR/OOD"
        out.loc[out["model"] == "TRTR(nyata)", "split"] = "TRTR/OOD"
    return out


# --------------------------------------------------------------------------- #
# Evaluasi acuan lab harian
# --------------------------------------------------------------------------- #
def lab_point_eval(cfg, preds: pd.DataFrame) -> pd.DataFrame:
    if preds.empty:
        return pd.DataFrame()
    try:
        lab = load_lab(cfg)
    except Exception:
        return pd.DataFrame()
    if lab.empty or "hari" not in lab.columns:
        return pd.DataFrame()
    lab_days = {int(k): set(d["hari"].dropna().round().astype(int).tolist())
                for k, d in lab.groupby("kultivasi")}
    lab_cod = {}
    for k, d in lab.groupby("kultivasi"):
        if "cod_lab" in d.columns:
            for _, r in d[["hari", "cod_lab"]].dropna().iterrows():
                lab_cod[(int(k), int(round(r["hari"])))] = float(r["cod_lab"])

    rows = []
    for (model, predictor), g in preds.groupby(["model", "predictor"]):
        if predictor != "ridge":
            continue
        agg = []
        for (k, target), gg in g.groupby(["kultivasi", "target"]):
            days = lab_days.get(int(k), set())
            if not days:
                continue
            gg = gg.copy()
            gg["day"] = gg["hari_ke"].round().astype(int)
            sel = gg[gg["day"].isin(days)]
            if len(sel) < 3:
                continue
            sp = spearmanr(sel["y_true"], sel["y_pred"]).correlation
            mre = np.mean(np.abs(sel["y_true"] - sel["y_pred"])
                          / np.maximum(np.abs(sel["y_true"]), 1e-6))
            entry = {"kultivasi": int(k), "target": target, "n": len(sel),
                     "spearman": float(sp) if sp == sp else np.nan,
                     "mre": float(mre)}
            if target == "1_cod(mg/L)":
                lv = [lab_cod.get((int(k), int(d))) for d in sel["day"]]
                lv = np.array([np.nan if v is None else v for v in lv], dtype=float)
                mm = np.isfinite(lv)
                if mm.sum() >= 3:
                    entry["spearman_vs_lab_cod"] = float(
                        spearmanr(lv[mm], sel["y_pred"].to_numpy()[mm]).correlation)
                    entry["rasio_lab_sensor_mean"] = float(
                        np.mean(lv[mm] / np.maximum(sel["y_true"].to_numpy()[mm], 1e-6)))
            agg.append(entry)
        if not agg:
            continue
        adf = pd.DataFrame(agg)
        rows.append({"model": model, "target": "ALL",
                     "spearman_mean": float(adf["spearman"].mean()), "n_kultivasi": len(adf)})
        for target, tg in adf.groupby("target"):
            rec = {"model": model, "target": target,
                   "spearman_mean": float(tg["spearman"].mean()),
                   "n_kultivasi": len(tg)}
            if "spearman_vs_lab_cod" in tg.columns:
                rec["spearman_vs_lab_cod_mean"] = float(tg["spearman_vs_lab_cod"].mean())
            rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Gambar ringkas (dibaca dari CSV → gambar tak pernah beda dari angka laporan)
# --------------------------------------------------------------------------- #
def plot_tstr_vs_trtr(predictor: str = "xgb", out: str | None = None) -> str:
    """Batang TRTR (batas atas) vs TSTR VAR & copula per target.

    Dibaca dari ``outputs/tstr_results.csv``; prediktor default ``xgb`` agar sama
    dengan yang dipakai laporan/deck. Tiap batang diberi nilai (desimal koma).
    Ukuran disetel pas slide (5,9 × 3,3 inci).
    """
    df = pd.read_csv(os.path.join(base.OUTPUTS_DIR, "tstr_results.csv"))
    df = df[df["predictor"] == predictor]
    trtr = df[df["split"] == "TRTR"].groupby("target")["spearman_mean"].mean()
    tstr = (df[df["split"] == "TSTR"]
            .pivot_table(index="target", columns="model", values="spearman_mean",
                         aggfunc="mean"))
    order = [t for t in ["1_cod(mg/L)", "1_do(mg/L)", "1_ph", "od680_estimasi(AU)",
                         "1_nh3(mg/L)"] if t in tstr.index]
    labels = [TARGET_LABEL.get(t, t) for t in order]
    series = [("TRTR (batas atas)", trtr),
              ("TSTR VAR", tstr["var"] if "var" in tstr.columns else None),
              ("TSTR copula", tstr["copula"] if "copula" in tstr.columns else None)]

    x = np.arange(len(order))
    w = 0.26
    fig, ax = plt.subplots(figsize=(5.9, 3.3))
    for i, (name, s) in enumerate(series):
        if s is None:
            continue
        vals = [float(s.get(t, np.nan)) for t in order]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=name)
        dy = 11 if i == 1 else 3   # seri tengah dinaikkan agar label tak bertumpuk
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.annotate(f"{v:.3f}".replace(".", ","),
                            (b.get_x() + b.get_width() / 2, v),
                            textcoords="offset points", xytext=(0, dy),
                            ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Spearman (mean lipatan & seed)", fontsize=8.5)
    ax.tick_params(axis="y", labelsize=8, pad=1)
    ax.set_title(f"Utilitas prediktif: TSTR vs TRTR — prediktor {predictor}",
                 fontsize=10, pad=4)
    ax.legend(fontsize=8, loc="upper right")
    fig.text(0.01, 0.01, "*OD680 = interpolasi lab harian (sirkular, turunan); "
                        "**NH\u2083 tanpa pasangan lab", fontsize=6.5, color="0.35")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    os.makedirs(FIGS_DIR, exist_ok=True)
    out = out or os.path.join(FIGS_DIR, "tstr_vs_trtr.png")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--folds", type=int, default=None, help="batasi jumlah lipatan (debug)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--figs-only", action="store_true",
                    help="hanya gambar ulang outputs/figs/tstr_vs_trtr.png dari CSV")
    args = ap.parse_args(argv)

    if args.figs_only:
        print("->", plot_tstr_vs_trtr())
        return 0

    cfg = load_config()
    df = base.load_prepared()[1]
    train = list(cfg["splits"]["train"])
    ood = list(cfg["splits"]["ood"])
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    if args.folds:
        train = train[:args.folds]
    preds_cache = os.path.join(base.PROCESSED_DIR, "tstr_predictions.csv")
    per_fold_path = os.path.join(base.OUTPUTS_DIR, "tstr_per_fold.csv")

    # Cache prediksi hemat waktu, tetapi **bukan** sumber nilai per-lipatan
    # (cache hanya menyimpan prediksi seed-0). Bila nilai per-lipatan belum ada,
    # LOCO dihitung ulang sekali agar bahan uji signifikansi tersedia.
    use_cache = ((not args.no_cache) and os.environ.get("TSTR_CACHE", "1") == "1"
                 and args.seeds is None and args.folds is None
                 and os.path.exists(preds_cache) and os.path.exists(per_fold_path))
    if use_cache:
        print("Memuat prediksi TSTR dari cache (set TSTR_CACHE=0 untuk menghitung ulang)")
        stored = pd.read_csv(preds_cache)
        summ_path = os.path.join(base.OUTPUTS_DIR, "tstr_results.csv")
        summary = pd.read_csv(summ_path) if os.path.exists(summ_path) else pd.DataFrame()
    else:
        print(f"Menjalankan LOCO TSTR + TRTR ({len(train)} lipatan x {len(seeds)} seed) ...")
        loco, stored = run_loco(cfg, df, train, seeds=seeds)
        summary = summarize(loco)
        # Nilai mentah **per lipatan** (bukan agregat): bahan uji berpasangan
        # antar-model di src/stats_tests.py.
        loco.to_csv(per_fold_path, index=False)

    os.makedirs(base.OUTPUTS_DIR, exist_ok=True)
    summary.to_csv(os.path.join(base.OUTPUTS_DIR, "tstr_results.csv"), index=False)
    if not stored.empty:
        os.makedirs(base.PROCESSED_DIR, exist_ok=True)
        stored.to_csv(preds_cache, index=False)

    print("OOD ...")
    ood_df = run_ood(cfg, df, train, ood)
    ood_df.to_csv(os.path.join(base.OUTPUTS_DIR, "tstr_ood.csv"), index=False)

    lab_df = lab_point_eval(cfg, stored)
    lab_df.to_csv(os.path.join(base.OUTPUTS_DIR, "tstr_lab_points.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n== Ringkasan TSTR vs TRTR (mean over folds & seeds) ==")
    cols = ["model", "predictor", "target", "split", "r2_mean", "r2_demeaned_mean",
            "rmse_mean", "spearman_mean", "spearman_std", "n_folds"]
    prim = cfg.get("targets_primary", cfg["targets_soft_sensor"])
    show = summary[summary["target"].isin(prim)]
    print(show[[c for c in cols if c in show.columns]].round(3).to_string(index=False))
    print("\n== OOD (K3 & K15), ringkas ==")
    oshow = ood_df[ood_df["target"].isin(prim)]
    ocols = ["model", "predictor", "target", "split", "ood", "r2",
             "r2_demeaned", "rmse", "spearman", "n"]
    print(oshow[[c for c in ocols if c in oshow.columns]].round(3).to_string(index=False))
    if not lab_df.empty:
        print("\n== Acuan lab harian (mean Spearman prediksi) ==")
        print(lab_df.round(3).to_string(index=False))
    try:
        print("\n->", plot_tstr_vs_trtr())
    except Exception as e:  # pragma: no cover
        print("\n  (gagal membuat gambar ringkas:", e, ")")
    print("-> outputs/tstr_results.csv, tstr_ood.csv, tstr_lab_points.csv, "
          "tstr_per_fold.csv")


if __name__ == "__main__":
    sys.exit(main())

"""World model di JENDELA DOSIS (7 Des 2026): apakah sintetis membantu menebak AKIBAT treatment?

Sama persis dgn ``ml_loco.py`` (LOCO 14 fold, 3 model, rasio 1, sampel sintetis random_state=k, cache
``outputs/loco_gen_gen_<g>/synth_transitions_fold<k>.csv``; tidak membangkitkan ulang), tetapi:
  - tebakan per baris disimpan sementara, lalu RMSE dihitung di dua jendela baris uji:
      ``semua``      = semua transisi kultur uji (harus sama dgn ml_loco_per_fold_gen_<g>.csv),
      ``dosis_0_6j`` = transisi 0-6 jam sesudah dosis NaHCO3 / alga / molase (termasuk baris dosis itu).
  - lengan: nyata saja, nyata + sintetis tiap generator, dan TEBAKAN NOL (delta = 0, "sensor tidak berubah").
Uji: per (lengan vs nyata | lengan vs nol, model, jendela, fitur) Wilcoxon log RMSE lintas fold + Holm
lintas 12 fitur.

    TIMEVAE_PAKAI_K5=1 python ml_loco_jendela.py --gen monodk v8 var --tag 2026-12-07
Keluaran: outputs/ml_loco_jendela_<tag>_{per_fold,ringkasan}.csv (tidak menimpa).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import STATE_FEATURES
from data_pipeline import TransitionStandardizer
from ml_general_utility import MODEL_FACTORIES, _fit_eval_one
from ml_loco import A_COLS, D_COLS, DATASET_PATH, FOLDS, S_COLS, _holm, _transitions, load_cultures

DOSIS = ["a_nahco3_dose", "a_algae_dose", "a_molasses_dose"]
JAM = 6.0


def jendela_dosis(df: pd.DataFrame) -> np.ndarray:
    """True utk baris 0..JAM jam sesudah dosis terakhir (per run, menurut timestamp)."""
    t = pd.to_datetime(df["timestamp"])
    dosis = (df[DOSIS] > 0).any(axis=1)
    akhir = t.where(dosis).groupby(df["run_id"]).ffill()
    jam = (t - akhir).dt.total_seconds() / 3600
    return (jam >= 0).to_numpy() & (jam <= JAM).to_numpy()


def ringkas(pf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    lengan = [l for l in pf.lengan.unique() if l not in ("nyata", "nol")]
    for a, b in [(g, "nyata") for g in lengan] + [(g, "nol") for g in ["nyata"] + lengan]:
        A = pf[pf.lengan == a].set_index(["model", "jendela", "fitur", "fold_uji"]).rmse
        B = pf[pf.lengan == b]
        if b == "nol":   # nol tidak bergantung model
            B = pd.concat([B.assign(model=m) for m in pf.model.unique() if m != "-"])
        B = B.set_index(["model", "jendela", "fitur", "fold_uji"]).rmse
        j = pd.concat([A.rename("a"), B.rename("b")], axis=1, join="inner").dropna()
        for (m, jd, f), d in j.groupby(level=["model", "jendela", "fitur"]):
            lr = np.log(d.a / d.b)
            p = wilcoxon(lr).pvalue if len(lr) > 1 and np.any(lr != 0) else 1.0
            rows.append({"banding": f"{a} vs {b}", "model": m, "jendela": jd, "fitur": f, "n_fold": len(d),
                         "n_lebih_baik": int((lr < 0).sum()), "median_rmse_a": d.a.median(), "median_rmse_b": d.b.median(),
                         "median_selisih_persen": float(np.median((d.a / d.b - 1) * 100)), "p_wilcoxon": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, idx in out.groupby(["banding", "model", "jendela"]).groups.items():
        out.loc[idx, "p_holm"] = _holm(out.loc[idx, "p_wilcoxon"].to_numpy())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", nargs="+", default=["monodk", "v8", "var"])
    ap.add_argument("--models", nargs="+", default=list(MODEL_FACTORIES), choices=list(MODEL_FACTORIES))
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    ap.add_argument("--tag", default="2026-12-07")
    a = ap.parse_args(argv)
    awal = os.path.join("outputs", f"ml_loco_jendela_{a.tag}")
    if os.path.exists(f"{awal}_per_fold.csv"):
        raise SystemExit(f"{awal}_per_fold.csv sudah ada (tidak menimpa)")
    for g in a.gen:
        for k in a.folds:
            f = os.path.join("outputs", f"loco_gen_gen_{g}", f"synth_transitions_fold{k}.csv")
            assert os.path.exists(f), f"cache tidak ada: {f}"

    cultures = load_cultures(DATASET_PATH)
    assert sorted(cultures) == FOLDS, sorted(cultures)
    real = _transitions({f"kultivasi_{k}": df for k, df in cultures.items()})
    rows, t0 = [], time.time()
    for k in a.folds:
        test_df = real.loc[real.run_id == f"kultivasi_{k}"]
        train_real = real.loc[real.run_id != f"kultivasi_{k}"]
        train_ids = sorted(int(r.split("_")[1]) for r in train_real.run_id.unique())
        w = {"semua": np.ones(len(test_df), bool), "dosis_0_6j": jendela_dosis(test_df)}
        std = TransitionStandardizer()
        std.fit(train_real)
        X_test = std.transform_input(test_df[S_COLS].values, test_df[A_COLS].values)
        y_test = test_df[D_COLS].values
        X_real = std.transform_input(train_real[S_COLS].values, train_real[A_COLS].values)
        y_real = std.transform_target(train_real[D_COLS].values)

        def catat(lengan, model, pred):
            for jd, m in w.items():
                if m.sum() < 2:
                    continue
                r = np.sqrt(np.mean((y_test[m] - pred[m]) ** 2, axis=0))
                rows.extend({"fold_uji": k, "lengan": lengan, "model": model, "jendela": jd, "n_baris": int(m.sum()),
                             "fitur": f, "rmse": v} for f, v in zip(STATE_FEATURES, r))

        catat("nol", "-", np.zeros_like(y_test))
        for model in a.models:
            catat("nyata", model, _fit_eval_one(model, X_real, y_real, X_test, std))
        for g in a.gen:
            pool = pd.read_csv(os.path.join("outputs", f"loco_gen_gen_{g}", f"synth_transitions_fold{k}.csv"))
            assert set(pool.kultur_asli.unique()) <= set(train_ids) and k not in set(pool.kultur_asli)
            n = min(len(train_real), len(pool))
            s = pool if n == len(pool) else pool.sample(n=n, random_state=k)
            X_aug = np.vstack([X_real, std.transform_input(s[S_COLS].values, s[A_COLS].values)])
            y_aug = np.vstack([y_real, std.transform_target(s[D_COLS].values)])
            for model in a.models:
                catat(g, model, _fit_eval_one(model, X_aug, y_aug, X_test, std))
        pd.DataFrame(rows).to_csv(f"{awal}_per_fold.csv", index=False)
        print(f"fold K{k}: jendela dosis {int(w['dosis_0_6j'].sum())}/{len(test_df)} baris "
              f"({time.time() - t0:.0f} s)", flush=True)

    pf = pd.DataFrame(rows)
    rk = ringkas(pf)
    rk.to_csv(f"{awal}_ringkasan.csv", index=False)
    sig = rk.assign(baik=(rk.p_holm < 0.05) & (rk.median_selisih_persen < 0),
                    buruk=(rk.p_holm < 0.05) & (rk.median_selisih_persen > 0))
    print(sig.groupby(["banding", "jendela"])[["baik", "buruk"]].sum().to_string())
    print(f"\nselesai {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

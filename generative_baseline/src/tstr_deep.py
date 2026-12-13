"""TSTR LOCO untuk model deep (TimeVAE, TimeGAN, diffusion) — data per jam.

Beda dengan ``src/baselines/deep.py`` (latih sekali pada 14 kultivasi memakai
preprocessor global -> tidak sah untuk LOCO), di sini **setiap lipatan**:
  1. Preprocessor (detrend + scaler) di-fit pada 13 kultivasi latih saja;
  2. model deep dilatih ulang dari nol pada jendela 13 kultivasi itu;
  3. data sintetis direplikasi untuk 13 kultivasi (kondisi nyata);
  4. ridge & XGBoost dilatih pada sintetis -> diuji pada kultivasi hold-out.

Protokol fitur, prediktor & metrik **identik** dengan ``src/tstr.py``
(fungsi diimpor langsung), jadi angkanya sebanding dengan VAR/copula.

Checkpoint: tiap (model, seed, lipatan) disimpan ke
``outputs/tstr_deep_parts/{model}_s{seed}_f{fold:02d}.csv``. Kalau proses
terputus, jalankan ulang perintah yang sama -> bagian yang sudah ada dilewati.

Setelah semua selesai (atau dengan ``--merge-only``) baris deep digabung ke
``outputs/tstr_per_fold.csv`` & ``outputs/tstr_results.csv`` (baris VAR, copula,
TRTR tetap; baris deep lama diganti).

Jalankan:
  python -m src.tstr_deep                       # semua: 3 model x 5 seed x 14 lipatan
  python -m src.tstr_deep --kinds timevae --seeds 0 --folds 2   # uji coba cepat
  python -m src.tstr_deep --merge-only          # hanya gabung checkpoint
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

from . import features as F
from .baselines import base
from .load import load_config
from .preprocess import Preprocessor, rows_for_cultures
from .tstr import _fit_predict, _metrics, feature_columns, make_predictors

PARTS_DIR = os.path.join(base.OUTPUTS_DIR, "tstr_deep_parts")
KINDS = ("timevae", "timegan", "diffusion")
DEFAULT_EPOCHS = {"timevae": 120, "timegan": 120, "diffusion": 60}


# --------------------------------------------------------------------------- #
# Adaptor: data lipatan -> struktur "z" yang dipakai deep.py / diffusion.py
# --------------------------------------------------------------------------- #
def fold_arrays(cfg, df, pre: Preprocessor, cultures):
    ref = rows_for_cultures(df, cultures)
    X = pre.transform(ref)
    cond = ref[F.condition_columns(cfg)].to_numpy(dtype=float)
    z = {
        "X_scaled": np.nan_to_num(np.asarray(X, dtype=float)),
        "conditions": np.nan_to_num(cond, nan=0.0, posinf=0.0, neginf=0.0),
        "kultivasi": ref["kultivasi"].to_numpy(),
        "hari_ke": ref["hari_ke"].to_numpy(dtype=float),
    }
    return z, ref


def generate_deep(kind, cfg, df, pre, cultures, seed, epochs, timesteps=100,
                  latent_scale: float = 0.1, salinan: int = 1, kultur: bool = False):
    """Latih model deep pada `cultures` lalu kembalikan frame fisik sintetis.

    TimeVAE saja: `latent_scale` = sd derau laten saat membangkitkan (0,1 = perilaku lama);
    `salinan` = jumlah kultur sintetis per kultur nyata (frame ditumpuk); `kultur` = kondisi
    ditambah ciri tingkat kultur (``deep.culture_descriptors``). Bawaan = hasil lama."""
    from .baselines import deep as D   # impor lambat: butuh torch

    z, ref = fold_arrays(cfg, df, pre, cultures)
    W, stride = D.W_DEFAULT, D.STRIDE
    desc = D.culture_descriptors(z, cultures) if (kultur and kind == "timevae") else None
    Xw, Cw = D.build_windows(z, None, cultures, W, stride, desc)
    mu, sd = Cw.mean(axis=0), Cw.std(axis=0) + 1e-8
    Cwn = (Cw - mu) / sd
    if kind == "timevae":
        m = D.train_timevae(Xw, Cwn, W, epochs, seed)
        if desc is not None:
            # salinan 0 = ciri kultur aslinya; salinan lain = campuran acak dengan kultur latih lain
            # (lambda ~ U(0,5; 1)) -> kultur sintetis baru di antara kultur nyata, ide gain/level kating.
            rng = np.random.default_rng(seed + 4242)
            frames = []
            for i in range(salinan):
                d_i = {}
                for k in cultures:
                    if i == 0:
                        d_i[k] = desc[k]
                    else:
                        j = rng.choice([c for c in cultures if c != k])
                        lam = rng.uniform(0.5, 1.0)
                        d_i[k] = lam * desc[k] + (1 - lam) * desc[j]
                Xs_i = D.gen_timevae(m, z, cultures, W, mu, sd, seed + 1000 * i, latent_scale, d_i)
                frames.append(base.finalize(cfg, ref, Xs_i, pre))
            return pd.concat(frames, ignore_index=True)
        if salinan > 1 or latent_scale != 0.1:
            return pd.concat([base.finalize(cfg, ref, D.gen_timevae(m, z, cultures, W, mu, sd, seed + 1000 * i,
                                                                    latent_scale), pre)
                              for i in range(salinan)], ignore_index=True)
        Xs = D.gen_timevae(m, z, cultures, W, mu, sd, seed)
    elif kind == "timegan":
        E, R, G = D.train_timegan(Xw, Cwn, W, epochs, seed)
        Xs = D.gen_timegan(E, R, G, z, cultures, W, mu, sd, seed)
    elif kind == "diffusion":
        from .baselines import diffusion as Df
        sched = Df.make_schedule(timesteps)
        m = Df.train_diffusion(Xw, Cwn, W, epochs, seed, sched)
        Xs = Df.gen_diffusion(m, sched, z, cultures, W, mu, sd, seed)
    else:
        raise ValueError(kind)
    return base.finalize(cfg, ref, Xs, pre)


# --------------------------------------------------------------------------- #
# Loop LOCO dengan checkpoint
# --------------------------------------------------------------------------- #
def part_path(kind, seed, fold):
    return os.path.join(PARTS_DIR, f"{kind}_s{seed}_f{fold:02d}.csv")


def run(cfg, df, train, kinds, seeds, epochs, timesteps=100, folds=None):
    os.makedirs(PARTS_DIR, exist_ok=True)
    targets = cfg["targets_soft_sensor"]
    feats_cache = {t: feature_columns(cfg, t) for t in targets}
    fold_list = list(enumerate(train, start=1))
    if folds:
        fold_list = fold_list[:folds]
    jobs = [(k, s, f, h) for k in kinds for s in seeds for f, h in fold_list]
    todo = [j for j in jobs if not os.path.exists(part_path(j[0], j[1], j[2]))]
    print(f"{len(jobs)} pekerjaan, {len(jobs) - len(todo)} sudah ada (checkpoint), "
          f"{len(todo)} akan dijalankan", flush=True)
    t_all = time.time()
    for i, (kind, seed, fold, hold) in enumerate(todo, start=1):
        t0 = time.time()
        tr = [k for k in train if k != hold]
        pre = Preprocessor(F.generated_columns(cfg)).fit(rows_for_cultures(df, tr))
        rte = rows_for_cultures(df, [hold])
        synth = generate_deep(kind, cfg, df, pre, tr, seed, epochs[kind], timesteps)
        rows, preds = [], []
        for target in targets:
            feats = feats_cache[target]
            for pname, est in make_predictors(seed).items():
                pred = _fit_predict(synth, rte, feats, target, est)
                rows.append({"model": kind, "predictor": pname, "target": target,
                             "split": "TSTR", "seed": seed, "fold": fold,
                             "holdout": hold, **_metrics(rte[target], pred)})
                if seed == 0:
                    preds.append(pd.DataFrame({
                        "model": kind, "predictor": pname, "target": target,
                        "kultivasi": hold, "hari_ke": rte["hari_ke"].to_numpy(),
                        "y_true": rte[target].to_numpy(dtype=float),
                        "y_pred": pred}))
        tmp = part_path(kind, seed, fold) + ".tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        if preds:
            pd.concat(preds).to_csv(part_path(kind, seed, fold).replace(".csv", "_pred.csv.gz"),
                                    index=False)
        os.replace(tmp, part_path(kind, seed, fold))   # atomik: tak ada part setengah jadi
        dt = time.time() - t0
        sisa = (time.time() - t_all) / i * (len(todo) - i)
        sp = {r["target"]: r["spearman"] for r in rows if r["predictor"] == "xgb"}
        print(f"[{i}/{len(todo)}] {kind} seed={seed} lipatan {fold:>2} (K{hold}) "
              f"{dt:.0f} dtk | xgb Spearman COD={sp.get('1_cod(mg/L)', np.nan):.3f} "
              f"| perkiraan sisa {sisa/60:.0f} mnt", flush=True)


# --------------------------------------------------------------------------- #
# Gabung ke CSV TSTR utama
# --------------------------------------------------------------------------- #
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


def merge():
    parts = [p for p in glob.glob(os.path.join(PARTS_DIR, "*_f*.csv"))]
    if not parts:
        print("Belum ada checkpoint di", PARTS_DIR)
        return
    deep = pd.concat([pd.read_csv(p) for p in sorted(parts)], ignore_index=True)
    per_fold_path = os.path.join(base.OUTPUTS_DIR, "tstr_per_fold.csv")
    old = pd.read_csv(per_fold_path) if os.path.exists(per_fold_path) else pd.DataFrame()
    if not old.empty:
        old = old[~old["model"].isin(KINDS)]
    allf = pd.concat([old, deep], ignore_index=True)
    allf.to_csv(per_fold_path, index=False)
    summarize(allf).to_csv(os.path.join(base.OUTPUTS_DIR, "tstr_results.csv"), index=False)

    # Kelengkapan: lipatan per (model, seed) — uji signifikansi butuh 14 lipatan
    cek = deep.groupby(["model", "seed"])["fold"].nunique().unstack(fill_value=0)
    print("Lipatan selesai per model x seed:\n" + cek.to_string())
    s = summarize(deep)
    s = s[s["predictor"] == "xgb"].pivot_table(index="target", columns="model",
                                                values="spearman_mean")
    print("\nSpearman TSTR (xgb, rata-rata lipatan & seed):\n" + s.round(3).to_string())
    print("\n-> outputs/tstr_per_fold.csv & tstr_results.csv diperbarui "
          "(lanjutkan: python -m src.stats_tests)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="*", default=list(KINDS), choices=KINDS)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--folds", type=int, default=None, help="batasi lipatan (uji coba)")
    ap.add_argument("--epochs-timevae", type=int, default=DEFAULT_EPOCHS["timevae"])
    ap.add_argument("--epochs-timegan", type=int, default=DEFAULT_EPOCHS["timegan"])
    ap.add_argument("--epochs-diffusion", type=int, default=DEFAULT_EPOCHS["diffusion"])
    ap.add_argument("--timesteps", type=int, default=100)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.merge_only:
        cfg = load_config()
        df = base.load_prepared()[1]
        train = list(cfg["splits"]["train"])
        seeds = args.seeds if args.seeds is not None else cfg["seeds"]
        epochs = {"timevae": args.epochs_timevae, "timegan": args.epochs_timegan,
                  "diffusion": args.epochs_diffusion}
        run(cfg, df, train, args.kinds, seeds, epochs, args.timesteps, args.folds)
    merge()


if __name__ == "__main__":
    sys.exit(main())

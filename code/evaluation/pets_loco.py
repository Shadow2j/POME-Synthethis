"""LOCO 13 fold untuk world model PETS RLHF (14 Nov 2026): apakah augmentasi sintetis menurunkan galat
prediksi PETS di kultur yang tidak pernah dilihat?

Sama dgn ``ml_loco.py`` (fold, transisi, standardizer dari nyata latih, audit bocor) tetapi modelnya
``PETSEnsemble`` + ``EnsembleTrainer`` (salinan paket_rlhf, metrik sama dgn ``evaluate_utilitas_pets.py``: RMSE
delta mean ensemble, satuan asli). Data sintetis TIDAK dibangkitkan di sini: dibaca dari cache per-fold
``outputs/loco_gen_<gen-tag>/synth_transitions_fold{k}.csv`` (generator dilatih ulang tanpa kultur k).

Seleksi sintetis (``--seleksi``):
- ``acak`` (bawaan): sampel acak ``rasio x nyata latih`` dgn ``random_state=k`` (sama persis dgn ml_loco.py).
- ``lowconf``: gaya ADLC (Sunaryono dkk. 2025) untuk regresi. PETS baseline fold itu (dilatih nyata saja, tanpa
  kultur uji) menilai varians epistemik tiap transisi pool; per fitur prioritas reward (COD, pH, DO, NH3, TSS)
  diambil top ``--top-frac`` lalu digabung (union), sama dgn ``rebuild_selection_perfeature.py``.

Early stopping memakai validasi DALAM (10% acak transisi nyata latih, dikeluarkan dari latih di kedua kondisi),
bukan kultur uji. Baseline & augmentasi dilatih dgn seed yang sama (``--train-seed``).

Jalankan (satu seed; hasil disimpan per fold, run yang terputus melanjutkan fold yang belum ada):
    python pets_loco.py --gen-tag gen_v5 --train-seed 0 --tag pets_v5
    python pets_loco.py --gen-tag gen_v5_s1 --train-seed 1 --tag pets_v5_lowconf_s1 --seleksi lowconf
Keluaran: outputs/pets_loco_per_fold_<tag>.csv (+ _audit_bocor), ringkasan Wilcoxon+Holm:
outputs/pets_loco_ringkasan_<tag>.csv. Gabung 5 seed: ``python pets_loco.py --gabung pets_v5``
-> pets_loco_{per_fold,ringkasan}_pets_v5_5seed.csv, pets_loco_antar_seed_pets_v5.csv.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from config import Config, STATE_FEATURES
from data.data_pipeline import TransitionStandardizer
from evaluation.ml_loco import FOLDS, S_COLS, A_COLS, D_COLS, _transitions, _summarise
from models.timevae_similar import DATASET_PATH, load_cultures
from training.train import EnsembleTrainer
from models.world_model import PETSEnsemble

O = "outputs"
PRIORITY_FEATURES = ["cod", "ph", "do", "nh3", "tss"]  # sama dgn rebuild_selection_perfeature.py


def _cfg(epochs: int) -> Config:
    cfg = Config()
    if not torch.cuda.is_available():  # sama dgn evaluate_utilitas_pets.py di CPU
        cfg.device = "cpu"
        cfg.batch_size = 128
        cfg.early_stopping_patience = 10
    cfg.epochs = epochs
    return cfg


def _train(train_df, inner_val, std, cfg, seed, save_dir) -> PETSEnsemble:
    torch.manual_seed(seed)
    np.random.seed(seed)
    ens = PETSEnsemble(config=cfg)
    EnsembleTrainer(config=cfg).train_ensemble(ens, train_df, inner_val, std, save_dir=save_dir)
    return ens


def _predict(ens, df, std, cfg) -> dict:
    x = std.transform_input(df[S_COLS].values, df[A_COLS].values)
    return ens.predict(x[:, :cfg.state_dim], x[:, cfg.state_dim:], return_numpy=True)


def _rmse(ens, test_df, std, cfg) -> np.ndarray:
    delta = std.inverse_transform_target(_predict(ens, test_df, std, cfg)["mean"])
    return np.sqrt(np.mean((test_df[D_COLS].values - delta) ** 2, axis=0))


def select_lowconf(ens, pool, std, cfg, top_frac: float) -> pd.DataFrame:
    """Union top-``top_frac`` varians epistemik per fitur prioritas (peringkat per fitur, skala tak dibandingkan)."""
    epi = _predict(ens, pool, std, cfg)["epistemic_var"]
    keep = np.zeros(len(pool), dtype=bool)
    for f in PRIORITY_FEATURES:
        v = epi[:, STATE_FEATURES.index(f)]
        keep |= v >= np.quantile(v, 1.0 - top_frac)
    return pool.loc[keep]


def gabung(base: str, prefix: str = "pets_loco", seeds=(0, 1, 2, 3, 4)) -> None:
    """Gabung seed: beda dgn loco_gabung_seed.py, RMSE baseline PETS JUGA berubah per seed (jaringan saraf),
    jadi rmse_base dan rmse_aug sama-sama dirata-rata geometrik lintas seed per (fold, fitur)."""
    frames = [pd.read_csv(os.path.join(O, f"{prefix}_per_fold_{base if k == 0 else f'{base}_s{k}'}.csv"))
              for k in seeds]
    n_unit = frames[0]["fold_uji"].nunique()
    assert all(f["fold_uji"].nunique() == n_unit == len(FOLDS) for f in frames), "ada seed yang belum lengkap"
    geo = lambda s: float(np.exp(np.log(s).mean()))
    per_fold = (pd.concat(frames).groupby(["model", "rasio", "fold_uji", "fitur"], sort=False)
                .agg(rmse_base=("rmse_base", geo), rmse_aug=("rmse_aug", geo)).reset_index())
    per_fold["selisih_persen"] = (per_fold.rmse_aug - per_fold.rmse_base) / per_fold.rmse_base * 100
    per_fold.to_csv(os.path.join(O, f"{prefix}_per_fold_{base}_5seed.csv"), index=False)
    summ = _summarise(per_fold)
    summ.to_csv(os.path.join(O, f"{prefix}_ringkasan_{base}_5seed.csv"), index=False)
    per_seed = pd.concat(_summarise(f).assign(seed=k) for k, f in zip(seeds, frames))
    per_seed.to_csv(os.path.join(O, f"{prefix}_antar_seed_{base}.csv"), index=False)
    print(summ[["rasio", "fitur", "n_membaik", "median_selisih_persen", "min_selisih_persen", "max_selisih_persen",
                "p_holm"]].round(3).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gabung", default=None, help="hanya gabung 5 seed tag ini (mis. pets_v5), tanpa latih")
    if (pre := ap.parse_known_args(argv)[0]).gabung:
        return gabung(pre.gabung)
    ap.add_argument("--gen-tag", required=True, help="cache generator, mis. gen_v5 atau gen_v5_s1")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seleksi", choices=["acak", "lowconf"], default="acak")
    ap.add_argument("--rasio", type=float, default=1.0, help="utk --seleksi acak")
    ap.add_argument("--top-frac", type=float, default=0.05, help="utk --seleksi lowconf")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--folds", type=int, nargs="+", default=FOLDS)
    args = ap.parse_args(argv)

    out_pf = os.path.join(O, f"pets_loco_per_fold_{args.tag}.csv")
    out_audit = os.path.join(O, f"pets_loco_audit_bocor_{args.tag}.csv")
    done = pd.read_csv(out_pf) if os.path.exists(out_pf) else pd.DataFrame()
    audit = pd.read_csv(out_audit).to_dict("records") if os.path.exists(out_audit) else []
    rows = done.to_dict("records")
    done_folds = set(done["fold_uji"]) if len(done) else set()
    rasio = args.rasio if args.seleksi == "acak" else f"lowconf{args.top_frac}"

    real = _transitions({f"kultivasi_{k}": d for k, d in load_cultures(DATASET_PATH).items()})
    cfg = _cfg(args.epochs)
    ckpt = os.path.join(O, f"pets_loco_ckpt_{args.tag}")  # ditimpa tiap fold; hanya utk EnsembleTrainer
    for k in args.folds:
        if k in done_folds:
            continue
        t0 = time.time()
        test_df = real.loc[real["run_id"] == f"kultivasi_{k}"]
        train_real = real.loc[real["run_id"] != f"kultivasi_{k}"]
        assert train_real["run_id"].nunique() == len(FOLDS) - 1
        pool = pd.read_csv(os.path.join(O, f"loco_gen_{args.gen_tag}", f"synth_transitions_fold{k}.csv"))
        assert int((pool["kultur_asli"] == k).sum()) == 0, f"BOCOR: pool fold K{k} memuat K{k}"

        rng = np.random.default_rng(1000 + args.train_seed)
        is_val = rng.random(len(train_real)) < 0.10
        fit_real, inner_val = train_real.loc[~is_val], train_real.loc[is_val]
        std = TransitionStandardizer()
        std.fit(fit_real)
        base_ens = _train(fit_real, inner_val, std, cfg, args.train_seed, ckpt)
        base = _rmse(base_ens, test_df, std, cfg)
        if args.seleksi == "acak":
            syn = pool.sample(n=min(int(round(args.rasio * len(train_real))), len(pool)), random_state=k)
        else:
            syn = select_lowconf(base_ens, pool, std, cfg, args.top_frac)
        audit.append({"fold_uji": k, "rasio": rasio, "n_real_latih": len(train_real), "n_uji": len(test_df),
                      "n_synth_pool": len(pool), "n_synth_latih": len(syn),
                      "n_synth_dari_kultur_uji": int((syn["kultur_asli"] == k).sum())})
        aug = _rmse(_train(pd.concat([fit_real, syn], ignore_index=True), inner_val, std, cfg, args.train_seed, ckpt),
                    test_df, std, cfg)
        for feat, b, a in zip(STATE_FEATURES, base, aug):
            rows.append({"model": "PETS", "rasio": rasio, "fold_uji": k, "fitur": feat,
                         "rmse_base": b, "rmse_aug": a, "selisih_persen": (a - b) / b * 100})
        pd.DataFrame(rows).to_csv(out_pf, index=False)
        pd.DataFrame(audit).to_csv(out_audit, index=False)
        print(f"##### fold K{k} selesai {time.time() - t0:.0f}s (sintetis latih {len(syn)})", flush=True)

    per_fold = pd.DataFrame(rows)
    if per_fold["fold_uji"].nunique() == len(FOLDS):
        summ = _summarise(per_fold)
        summ.to_csv(os.path.join(O, f"pets_loco_ringkasan_{args.tag}.csv"), index=False)
        print(summ[["fitur", "n_membaik", "median_selisih_persen", "p_holm"]].round(3).to_string(index=False))
    print(f"Audit kebocoran: maks baris sintetis dari kultur uji = {max(a['n_synth_dari_kultur_uji'] for a in audit)}")


if __name__ == "__main__":
    main()

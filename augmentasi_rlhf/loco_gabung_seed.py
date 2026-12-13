"""Gabungkan LOCO dari 5 seed generator (13 Nov 2026). Tiap seed = 13 generator per-fold dgn
``ml_loco.py --gen-seed k`` (seed 0 = tag ``gen_v3``/``tstr_v3``, seed k>0 = ``*_v3_s{k}``).

- ML (augmentasi & TSTR): per (model, fold, fitur) RMSE_aug digabung sbg rata-rata geometrik 5 seed
  (RMSE_base sama di semua seed: model dilatih data nyata saja, random_state tetap). Unit uji
  statistik tetap 13 fold (Wilcoxon + Holm via ``ml_loco._summarise``). Plus rentang median per seed.
- Distribusi: metrik sintetis per (fold, fitur) dirata-rata lintas seed, lalu diringkas spt
  ``loco_distribusi.summarise``.

Jalankan: python loco_gabung_seed.py [--versi v4]
Keluaran: outputs/ml_loco_ringkasan_{gen,tstr}_v3_5seed.csv, ml_loco_per_fold_{..}_5seed.csv,
ml_loco_antar_seed_{gen,tstr}_v3.csv, loco_distribusi_gen_v3_5seed_{per_fold,ringkasan}.csv.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

from loco_distribusi import summarise as summarise_dist
from ml_loco import _summarise

O = "outputs"
SEEDS = [0, 1, 2, 3, 4]


def _tag(base: str, k: int) -> str:
    return base if k == 0 else f"{base}_s{k}"


def gabung_ml(base: str, tol: float = 1e-9) -> None:
    """tol: beda relatif RMSE_base antar seed yg masih diterima (7 Des: Linear beda <=5e-6 krn pembulatan BLAS)."""
    frames = []
    for k in SEEDS:
        d = pd.read_csv(os.path.join(O, f"ml_loco_per_fold_{_tag(base, k)}.csv"))
        frames.append(d.assign(seed=k))
    allf = pd.concat(frames, ignore_index=True)
    key = ["model", "rasio", "fold_uji", "fitur"]
    spread = allf.groupby(key)["rmse_base"].agg(lambda s: s.max() / s.min() - 1)
    assert spread.max() < tol, f"RMSE_base beda antar seed ({spread.max():.2e})"
    g = allf.groupby(key, sort=False)
    per_fold = g.agg(rmse_base=("rmse_base", "first"),
                     rmse_aug=("rmse_aug", lambda s: float(np.exp(np.log(s).mean())))).reset_index()
    per_fold["selisih_persen"] = (per_fold.rmse_aug - per_fold.rmse_base) / per_fold.rmse_base * 100
    per_fold.to_csv(os.path.join(O, f"ml_loco_per_fold_{base}_5seed.csv"), index=False)
    summ = _summarise(per_fold)
    summ.to_csv(os.path.join(O, f"ml_loco_ringkasan_{base}_5seed.csv"), index=False)

    per_seed = pd.concat(_summarise(f.drop(columns="seed")).assign(seed=k)
                         for k, f in zip(SEEDS, frames)).reset_index(drop=True)
    antar = per_seed.groupby(["model", "fitur"], sort=False).agg(
        median_min=("median_selisih_persen", "min"), median_max=("median_selisih_persen", "max"),
        n_seed_memburuk_sig=("p_holm", lambda p: int(((p < 0.05) & (per_seed.loc[p.index, "median_selisih_persen"] > 0)).sum())),
        n_seed_membaik_sig=("p_holm", lambda p: int(((p < 0.05) & (per_seed.loc[p.index, "median_selisih_persen"] < 0)).sum())),
    ).reset_index()
    antar.to_csv(os.path.join(O, f"ml_loco_antar_seed_{base}.csv"), index=False)
    print(f"\n=== {base}: gabungan 5 seed ===")
    print(summ[["model", "fitur", "n_membaik", "median_selisih_persen", "p_holm"]].round(3).to_string(index=False))


def gabung_dist(base: str) -> None:
    frames = [pd.read_csv(os.path.join(O, f"loco_distribusi_{_tag(base, k)}_per_fold.csv")) for k in SEEDS]
    per_fold = pd.concat(frames).groupby(["fold_uji", "fitur"], sort=False).mean().reset_index()
    per_fold.to_csv(os.path.join(O, f"loco_distribusi_{base}_5seed_per_fold.csv"), index=False)
    summ = summarise_dist(per_fold)
    summ.to_csv(os.path.join(O, f"loco_distribusi_{base}_5seed_ringkasan.csv"), index=False)
    print("\n=== distribusi: rata-rata 5 seed ===")
    print(summ.round(3).to_string(index=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--versi", default="v3", help="versi generator (tag gen_<versi> / tstr_<versi>)")
    v = ap.parse_args(argv).versi
    gabung_ml(f"gen_{v}")
    gabung_ml(f"tstr_{v}")
    gabung_dist(f"gen_{v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

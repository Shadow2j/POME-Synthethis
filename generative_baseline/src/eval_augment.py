"""Uji augmentasi & kronologis untuk generator deep (TimeVAE) — 5 Nov 2026.

Per lipatan, prediktor (ridge, XGB; fitur & metrik sama dengan ``src/tstr.py``) dilatih dengan
tiga set data lalu diuji pada kultur nyata yang disisihkan:
  * TRTR   : kultur nyata latih saja (batas acuan)
  * TSTR   : sintetis saja (generator dilatih ulang dari kultur latih lipatan itu)
  * TR+TS  : nyata + sintetis (augmentasi — tujuan sebenarnya data sintetis)

Protokol:
  * loco        : 14 lipatan, uji 1 kultur, latih 13 sisanya
  * kronologis  : expanding window, uji kultur k, latih semua kultur latih sebelum k
                  (K1..K9 -> K10, K1..K10 -> K11, ..., -> K16; nomor kultur = urutan waktu)

Hasil: ``outputs/augment_per_fold.csv`` (tidak menyentuh tstr_per_fold.csv / tstr_results.csv).
Checkpoint per (generator, protokol, seed, kultur uji) di ``outputs/augment_parts/``.

    python -m src.eval_augment                              # timevae, 2 protokol, seed config
    python -m src.eval_augment --protokol kronologis --seeds 0
    python -m src.eval_augment --merge-only
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import pandas as pd

from . import features as F
from .baselines import base
from .load import load_config
from .preprocess import Preprocessor, rows_for_cultures
from .tstr import _fit_predict, _metrics, feature_columns, make_predictors
from .tstr_deep import DEFAULT_EPOCHS, generate_deep

PARTS_DIR = os.path.join(base.OUTPUTS_DIR, "augment_parts")
OUT = os.path.join(base.OUTPUTS_DIR, "augment_per_fold.csv")
KRONO_MIN_TRAIN = 9   # uji mulai kultur ke-10 dalam urutan (cukup data latih)


def folds(train: list[int], protokol: str) -> list[tuple[int, list[int]]]:
    tr = sorted(train)
    if protokol == "loco":
        return [(h, [k for k in tr if k != h]) for h in tr]
    if protokol == "kronologis":
        return [(h, [k for k in tr if k < h]) for h in tr if len([k for k in tr if k < h]) >= KRONO_MIN_TRAIN]
    raise ValueError(protokol)


def part_path(gen, protokol, seed, hold):
    return os.path.join(PARTS_DIR, f"{gen}_{protokol}_s{seed}_ho{hold:02d}.csv")


def run(cfg, df, gen, protokols, seeds, epochs, latent_scale=0.1, salinan=1, kultur=False):
    os.makedirs(PARTS_DIR, exist_ok=True)
    targets = cfg["targets_soft_sensor"]
    feats = {t: feature_columns(cfg, t) for t in targets}
    kind = gen
    if (latent_scale, salinan) != (0.1, 1):          # varian: nama generator memuat setelannya
        gen = f"{gen}_ls{latent_scale:g}_n{salinan}"
    if kultur:
        gen += "_kul"
    jobs = [(p, s, h, tr) for p in protokols for s in seeds for h, tr in folds(cfg["splits"]["train"], p)]
    todo = [j for j in jobs if not os.path.exists(part_path(gen, j[0], j[1], j[2]))]
    print(f"{len(jobs)} pekerjaan, {len(jobs) - len(todo)} sudah ada, {len(todo)} dijalankan", flush=True)
    t_all = time.time()
    for i, (prot, seed, hold, tr) in enumerate(todo, start=1):
        t0 = time.time()
        real = rows_for_cultures(df, tr)
        test = rows_for_cultures(df, [hold])
        pre = Preprocessor(F.generated_columns(cfg)).fit(real)
        synth = generate_deep(kind, cfg, df, pre, tr, seed, epochs, latent_scale=latent_scale, salinan=salinan,
                              kultur=kultur)
        sets = {"TRTR": real, "TSTR": synth, "TR+TS": pd.concat([real, synth], ignore_index=True)}
        rows = []
        for target in targets:
            for name, d in sets.items():
                for pname, est in make_predictors(seed).items():
                    pred = _fit_predict(d, test, feats[target], target, est)
                    rows.append({"generator": gen, "protokol": prot, "set": name, "predictor": pname,
                                 "target": target, "seed": seed, "holdout": hold, "n_latih": len(tr),
                                 **_metrics(test[target], pred)})
        tmp = part_path(gen, prot, seed, hold) + ".tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, part_path(gen, prot, seed, hold))
        sisa = (time.time() - t_all) / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] {prot} seed={seed} K{hold} ({len(tr)} latih) {time.time() - t0:.0f} dtk"
              f" | sisa ±{sisa / 60:.0f} mnt", flush=True)


def merge():
    parts = sorted(glob.glob(os.path.join(PARTS_DIR, "*_ho*.csv")))
    if not parts:
        print("belum ada hasil di", PARTS_DIR); return
    d = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    d.to_csv(OUT, index=False)
    x = d[d.predictor == "xgb"]
    pd.set_option("display.width", 200)
    for (g, p), sub in x.groupby(["generator", "protokol"]):
        print(f"\n== {g} | {p} | Spearman XGB (rata lipatan × seed)")
        print(sub.pivot_table(index="target", columns="set", values="spearman").round(3).to_string())
        print(f"== {g} | {p} | MAE XGB")
        print(sub.pivot_table(index="target", columns="set", values="mae").round(3).to_string())
    print("\n->", OUT)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="timevae", choices=["timevae", "timegan", "diffusion"])
    ap.add_argument("--protokol", nargs="*", default=["loco", "kronologis"], choices=["loco", "kronologis"])
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--latent-scale", type=float, default=0.1, help="TimeVAE: sd derau laten (0,1 = lama)")
    ap.add_argument("--salinan", type=int, default=1, help="TimeVAE: kultur sintetis per kultur nyata")
    ap.add_argument("--kultur", action="store_true", help="TimeVAE: kondisi + ciri tingkat kultur")
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args(argv)
    if not a.merge_only:
        cfg = load_config()
        df = base.load_prepared()[1]
        seeds = a.seeds if a.seeds is not None else cfg["seeds"]
        run(cfg, df, a.generator, a.protokol, seeds, a.epochs or DEFAULT_EPOCHS[a.generator],
            a.latent_scale, a.salinan, a.kultur)
    merge()


if __name__ == "__main__":
    sys.exit(main())

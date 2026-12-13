"""Augmentasi di PETS dgn split WAKTU di dalam kultur (14 Nov 2026), padanan cara uji paper ADLC (data uji
berasal dari kultur yang sama dgn data latih), versi jujur utk deret waktu: 80% awal tiap kultur = latih, 20%
akhir = uji (split acak per baris akan bocor krn baris berurutan hampir sama).

- Generator v5 (``timevae_similar``, flag v6 mati) dilatih ULANG hanya dari 80% awal ke-13 kultur, lalu
  dibangkitkan dari jendela 80% awal itu juga -> tidak ada data sintetis yg berasal dari periode uji.
  Cache: ``outputs/waktu_gen_v5[_s<k>]/synth_transitions.csv``.
- PETS dilatih 3 kondisi dgn seed yang sama: nyata saja; + sintetis acak (1x nyata latih); + sintetis
  low-confidence per fitur prioritas (``pets_loco.select_lowconf``, dinilai oleh PETS nyata-saja). Early stopping
  pakai 10% acak transisi nyata latih.
- Unit uji statistik = 13 kultur (RMSE di 20% akhir masing-masing), Wilcoxon + Holm spt ml_loco.

Jalankan: python pets_waktu.py --seed 0 --tag pets_waktu_v5     (seed k: generator & latih PETS)
Gabung 5 seed: python pets_waktu.py --gabung pets_waktu_v5
Keluaran: outputs/pets_waktu_{per_fold,ringkasan}_<tag>.csv (kolom ``rasio`` = acak1 / lowconf0.05;
``fold_uji`` = kultur yang dinilai).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from config import STATE_FEATURES
from data_pipeline import TransitionStandardizer
from ml_loco import FOLDS, _generate_fold, _transitions, _summarise
from pets_loco import O, _cfg, _train, _rmse, select_lowconf, gabung
from timevae_similar import DATASET_PATH, load_cultures

LATIH_FRAC = 0.8


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gabung", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--top-frac", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=35)
    args = ap.parse_args(argv)
    if args.gabung:
        return gabung(args.gabung, prefix="pets_waktu")
    assert os.environ.get("TIMEVAE_NOISE_MATCH", "0") != "1", "generator harus v5 (flag v6 mati)"

    t0 = time.time()
    cultures = load_cultures(DATASET_PATH)
    assert sorted(cultures) == sorted(FOLDS)
    cut = {k: int(len(d) * LATIH_FRAC) for k, d in cultures.items()}
    latih = {k: d.iloc[:cut[k]].reset_index(drop=True) for k, d in cultures.items()}
    uji = {k: d.iloc[cut[k]:].reset_index(drop=True) for k, d in cultures.items()}

    sfx = "" if args.seed == 0 else f"_s{args.seed}"
    cache = os.path.join(O, f"waktu_gen_v5{sfx}", "synth_transitions.csv")
    pool = _generate_fold(latih, sorted(latih), 3, 200, args.seed, cache)  # generator hanya lihat 80% awal
    print(f"pool sintetis {len(pool)} ({time.time() - t0:.0f}s)", flush=True)

    train_real = _transitions({f"kultivasi_{k}": d for k, d in latih.items()})
    test_all = _transitions({f"kultivasi_{k}": d for k, d in uji.items()})
    rng = np.random.default_rng(1000 + args.seed)
    is_val = rng.random(len(train_real)) < 0.10
    fit_real, inner_val = train_real.loc[~is_val], train_real.loc[is_val]
    std = TransitionStandardizer()
    std.fit(fit_real)
    cfg = _cfg(args.epochs)
    ckpt = os.path.join(O, f"pets_waktu_ckpt_{args.tag}")

    base_ens = _train(fit_real, inner_val, std, cfg, args.seed, ckpt)
    syn = {"acak1": pool.sample(n=min(len(train_real), len(pool)), random_state=args.seed),
           f"lowconf{args.top_frac}": select_lowconf(base_ens, pool, std, cfg, args.top_frac)}
    per_k = lambda ens: {k: _rmse(ens, test_all.loc[test_all.run_id == f"kultivasi_{k}"], std, cfg) for k in FOLDS}
    base = per_k(base_ens)
    rows, info = [], []
    for name, s in syn.items():
        aug = per_k(_train(pd.concat([fit_real, s], ignore_index=True), inner_val, std, cfg, args.seed, ckpt))
        info.append({"kondisi": name, "n_real_latih": len(train_real), "n_synth_latih": len(s),
                     "n_uji": len(test_all), "n_synth_pool": len(pool)})
        for k in FOLDS:
            for feat, b, a in zip(STATE_FEATURES, base[k], aug[k]):
                rows.append({"model": "PETS", "rasio": name, "fold_uji": k, "fitur": feat,
                             "rmse_base": b, "rmse_aug": a, "selisih_persen": (a - b) / b * 100})
        print(f"##### kondisi {name} selesai ({time.time() - t0:.0f}s, sintetis latih {len(s)})", flush=True)

    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(os.path.join(O, f"pets_waktu_per_fold_{args.tag}.csv"), index=False)
    pd.DataFrame(info).to_csv(os.path.join(O, f"pets_waktu_info_{args.tag}.csv"), index=False)
    summ = _summarise(per_fold)
    summ.to_csv(os.path.join(O, f"pets_waktu_ringkasan_{args.tag}.csv"), index=False)
    print(summ[["rasio", "fitur", "n_membaik", "median_selisih_persen", "p_holm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

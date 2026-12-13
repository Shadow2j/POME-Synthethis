"""World model PETS RLHF, LOCO 14 fold, dgn sintetis VAR / Monod-TimeVAE / campuran 50/50 (8 Des 2026).

Pertanyaan: hasil ``ml_loco_campur.py`` (LR/RF/HGB: +VAR dan +campur membaik di 16/36 sel, +Monod 1/36) -- apakah
juga berlaku utk world model yg benar2 dipakai RLHF, yaitu ``PETSEnsemble``?

Sama dgn ``pets_loco.py`` (fold, transisi, standardizer dari nyata latih, validasi DALAM 10 % acak transisi nyata latih
dgn rng 1000+seed, epoch 35, CPU batch 128) tetapi per fold dilatih SATU baseline lalu tiap lengan augmentasi:
  ``nyata`` (baseline), ``<g>`` utk tiap g di --gens (nyata + n_latih baris cache g, random_state=k), dan ``campur``
  (nyata + n_latih/2 baris tiap generator di --campur; total rasio 1), persis spt ml_loco_campur.py.
Seed s = cache generator ``loco_gen_gen_<g>[_s<s>]`` DAN seed latih PETS s (spt pets_loco: baseline juga berubah per seed).
Jendela ``semua`` dan ``dosis_0_6j`` (``ml_loco_jendela.jendela_dosis``).
Baris ditulis dlm format ``ml_loco_campur`` (kolom fold_uji, seed, lengan, model=PETS, jendela, n_baris, fitur, rmse);
lengan ``nol`` hanya ditulis oleh proses seed 0. Gabung + uji (rata-rata geometrik antar seed, Wilcoxon 14 fold + Holm)
memakai ``ml_loco_campur.gabung`` dgn awalan berkas pets_loco_campur:

    python pets_loco_campur.py --seed 0 --folds 1 2 4 5 6 7 8 --tag 2026-12-08_s0a
    python ml_loco_campur.py --prefix pets_loco_campur --ringkas <semua tag> --keluar 2026-12-08
Keluaran: outputs/pets_loco_campur_<tag>_per_fold.csv (+ _audit_bocor.csv);
outputs/pets_loco_campur_<keluar>_{per_fold_gabung,ringkasan}.csv. Lanjut setelah terhenti: fold yg sudah ada dilewati.
"""
from __future__ import annotations

import os

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import STATE_FEATURES  # noqa: E402
from data_pipeline import TransitionStandardizer  # noqa: E402
from ml_loco import D_COLS, FOLDS, _transitions  # noqa: E402
from ml_loco_campur import cache  # noqa: E402
from ml_loco_jendela import jendela_dosis  # noqa: E402
from pets_loco import _cfg, _predict, _train  # noqa: E402
from timevae_similar import DATASET_PATH, load_cultures  # noqa: E402

O = "outputs"


def jalankan(a) -> None:
    out = os.path.join(O, f"pets_loco_campur_{a.tag}_per_fold.csv")
    out_audit = os.path.join(O, f"pets_loco_campur_{a.tag}_audit_bocor.csv")
    lama = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=["fold_uji"])
    audit = pd.read_csv(out_audit).to_dict("records") if os.path.exists(out_audit) else []
    folds = [k for k in a.folds if k not in set(lama.fold_uji.unique())]
    gens = sorted(set(a.gens) | set(a.campur))
    for g in gens:
        for k in folds:
            assert os.path.exists(cache(g, a.seed, k)), f"cache tidak ada: {cache(g, a.seed, k)}"
    real = _transitions({f"kultivasi_{k}": d for k, d in load_cultures(DATASET_PATH).items()})
    assert real.run_id.nunique() == len(FOLDS)
    cfg = _cfg(a.epochs)
    ckpt = os.path.join(O, f"pets_loco_campur_ckpt_{a.tag}")  # ditimpa tiap latih; hanya utk EnsembleTrainer
    rows, t0 = [lama] if len(lama) else [], time.time()
    for k in folds:
        test_df = real.loc[real.run_id == f"kultivasi_{k}"]
        train_real = real.loc[real.run_id != f"kultivasi_{k}"]
        train_ids = {int(r.split("_")[1]) for r in train_real.run_id.unique()}
        w = {"semua": np.ones(len(test_df), bool), "dosis_0_6j": jendela_dosis(test_df)}
        y_test = test_df[D_COLS].values
        rng = np.random.default_rng(1000 + a.seed)
        is_val = rng.random(len(train_real)) < 0.10
        fit_real, inner_val = train_real.loc[~is_val], train_real.loc[is_val]
        std = TransitionStandardizer()
        std.fit(fit_real)
        baru = []

        def catat(lengan, seed, pred):
            for jd, m in w.items():
                if m.sum() < 2:
                    continue
                r = np.sqrt(np.mean((y_test[m] - pred[m]) ** 2, axis=0))
                baru.extend({"fold_uji": k, "seed": seed, "lengan": lengan, "model": "PETS", "jendela": jd,
                             "n_baris": int(m.sum()), "fitur": f, "rmse": v} for f, v in zip(STATE_FEATURES, r))

        def prediksi(train_df):
            ens = _train(train_df, inner_val, std, cfg, a.seed, ckpt)
            return std.inverse_transform_target(_predict(ens, test_df, std, cfg)["mean"])

        if a.seed == 0:
            catat("nol", -1, np.zeros_like(y_test))
        catat("nyata", a.seed, prediksi(fit_real))
        n = len(train_real)
        pools = {g: pd.read_csv(cache(g, a.seed, k)) for g in gens}
        lengan = {g: (pools[g] if len(pools[g]) <= n else pools[g].sample(n=n, random_state=k)) for g in a.gens}
        lengan["campur"] = pd.concat([pools[g].sample(n=min(n // len(a.campur), len(pools[g])), random_state=k)
                                      for g in a.campur], ignore_index=True)
        for nama, s in lengan.items():
            asal = set(s.kultur_asli.unique())
            assert asal <= train_ids and k not in asal, f"BOCOR: lengan {nama} fold K{k}"
            audit.append({"fold_uji": k, "seed": a.seed, "lengan": nama, "n_real_latih": len(train_real),
                          "n_synth_latih": len(s), "n_synth_dari_kultur_uji": int((s.kultur_asli == k).sum())})
            catat(nama, a.seed, prediksi(pd.concat([fit_real, s], ignore_index=True)))
        rows.append(pd.DataFrame(baru))
        pd.concat(rows, ignore_index=True).to_csv(out, index=False)
        pd.DataFrame(audit).to_csv(out_audit, index=False)
        print(f"fold K{k} seed {a.seed}: jendela dosis {int(w['dosis_0_6j'].sum())}/{len(test_df)} "
              f"({time.time() - t0:.0f} s)", flush=True)
    if audit:
        print(f"Audit kebocoran: maks baris sintetis dari kultur uji = "
              f"{max(r['n_synth_dari_kultur_uji'] for r in audit)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True, help="seed cache generator = seed latih PETS")
    ap.add_argument("--gens", nargs="+", default=["var", "monodk"])
    ap.add_argument("--campur", nargs="+", default=["var", "monodk"])
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    ap.add_argument("--tag", required=True)
    jalankan(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())

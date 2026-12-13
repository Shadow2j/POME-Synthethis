"""World model LOCO dgn sintetis CAMPURAN (7 Des 2026): nyata + 50 % VAR + 50 % Monod-TimeVAE (total rasio 1).

Pertanyaan: VAR membantu world model (dugaan: efek regularisasi), Monod-TimeVAE menjaga pola fisika/dosis tetapi tidak
menaikkan akurasi. Apakah campuran keduanya mendapat keuntungan VAR tanpa kehilangan apa-apa?
Sama dgn ``ml_loco_jendela.py`` (LOCO 14 fold, 3 model, cache ``outputs/loco_gen_gen_<g>[_s<seed>]``, tidak membangkitkan
ulang; sampel sintetis random_state=k), dgn tambahan:
  - lengan per seed generator: ``<g>`` (nyata + n_latih baris g) utk tiap g di --gens, dan ``campur`` (nyata +
    n_latih/2 baris tiap generator di --campur; total = rasio 1). Lengan ``nyata`` & ``nol`` dihitung sekali (tidak
    bergantung seed generator; random_state model tetap).
  - jendela ``semua`` dan ``dosis_0_6j`` (fungsi ``jendela_dosis`` dari ml_loco_jendela).
  - gabungan seed: RMSE per (lengan, model, jendela, fitur, fold) = rata-rata geometrik antar seed (spt
    loco_gabung_seed.gabung_ml), lalu uji ``ml_loco_jendela.ringkas`` (Wilcoxon 14 fold + Holm lintas 12 fitur)
    + banding campur vs tiap generator.
Paralel: jalankan beberapa proses dgn --folds berbeda & --tag berbeda, lalu ``--ringkas tag1 tag2 ... --keluar nama``.
Lanjut setelah terhenti: per_fold ditulis tiap fold; menjalankan ulang tag yg sama melewati fold yg sudah ada.

    python ml_loco_campur.py --folds 1 2 4 5 6 --tag 2026-12-07_a
    python ml_loco_campur.py --ringkas 2026-12-07_a 2026-12-07_b 2026-12-07_c --keluar 2026-12-07
Keluaran: outputs/ml_loco_campur_<tag>_per_fold.csv; outputs/ml_loco_campur_<keluar>_{per_fold_gabung,ringkasan}.csv
"""
from __future__ import annotations

import os

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from config import STATE_FEATURES  # noqa: E402
from data_pipeline import TransitionStandardizer  # noqa: E402
from ml_general_utility import MODEL_FACTORIES, _fit_eval_one  # noqa: E402
from ml_loco import A_COLS, D_COLS, DATASET_PATH, FOLDS, S_COLS, _holm, _transitions, load_cultures  # noqa: E402
from ml_loco_jendela import jendela_dosis, ringkas  # noqa: E402

O = "outputs"


def cache(g: str, s: int, k: int) -> str:
    return os.path.join(O, f"loco_gen_gen_{g}" + ("" if s == 0 else f"_s{s}"), f"synth_transitions_fold{k}.csv")


def jalankan(a) -> None:
    out = os.path.join(O, f"ml_loco_campur_{a.tag}_per_fold.csv")
    lama = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=["fold_uji"])
    selesai = set(lama.fold_uji.unique())
    folds = [k for k in a.folds if k not in selesai]
    gens = sorted(set(a.gens) | set(a.campur))
    for g in gens:
        for s in a.seeds:
            for k in folds:
                assert os.path.exists(cache(g, s, k)), f"cache tidak ada: {cache(g, s, k)}"
    cultures = load_cultures(DATASET_PATH)
    real = _transitions({f"kultivasi_{k}": df for k, df in cultures.items()})
    rows, t0 = [lama] if len(lama) else [], time.time()
    for k in folds:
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
        baru = []

        def catat(lengan, seed, model, pred):
            for jd, m in w.items():
                if m.sum() < 2:
                    continue
                r = np.sqrt(np.mean((y_test[m] - pred[m]) ** 2, axis=0))
                baru.extend({"fold_uji": k, "seed": seed, "lengan": lengan, "model": model, "jendela": jd,
                             "n_baris": int(m.sum()), "fitur": f, "rmse": v} for f, v in zip(STATE_FEATURES, r))

        def latih(lengan, seed, s):
            assert set(s.kultur_asli.unique()) <= set(train_ids) and k not in set(s.kultur_asli), "BOCOR"
            X_aug = np.vstack([X_real, std.transform_input(s[S_COLS].values, s[A_COLS].values)])
            y_aug = np.vstack([y_real, std.transform_target(s[D_COLS].values)])
            for model in a.models:
                catat(lengan, seed, model, _fit_eval_one(model, X_aug, y_aug, X_test, std))

        catat("nol", -1, "-", np.zeros_like(y_test))
        for model in a.models:
            catat("nyata", -1, model, _fit_eval_one(model, X_real, y_real, X_test, std))
        n = len(train_real)
        for s_ in a.seeds:
            pools = {g: pd.read_csv(cache(g, s_, k)) for g in gens}
            for g in a.gens:
                p = pools[g]
                latih(g, s_, p if len(p) <= n else p.sample(n=n, random_state=k))
            bagian = [pools[g].sample(n=min(n // len(a.campur), len(pools[g])), random_state=k) for g in a.campur]
            latih("campur", s_, pd.concat(bagian, ignore_index=True))
        rows.append(pd.DataFrame(baru))
        pd.concat(rows, ignore_index=True).to_csv(out, index=False)
        print(f"fold K{k}: jendela dosis {int(w['dosis_0_6j'].sum())}/{len(test_df)} ({time.time() - t0:.0f} s)",
              flush=True)


def gabung(tags: list[str], keluar: str, prefix: str = "ml_loco_campur") -> None:
    pre = os.path.join(O, f"{prefix}_{keluar}")
    for f in (f"{pre}_per_fold_gabung.csv", f"{pre}_ringkasan.csv"):
        if os.path.exists(f):
            raise SystemExit(f"Menolak menimpa {f}")
    P = pd.concat([pd.read_csv(os.path.join(O, f"{prefix}_{t}_per_fold.csv")) for t in tags], ignore_index=True)
    assert not P.duplicated(["fold_uji", "seed", "lengan", "model", "jendela", "fitur"]).any(), "fold dobel antar tag"
    folds = sorted(P.fold_uji.unique())
    print(f"fold: {folds} ({len(folds)}), seed: {sorted(P.seed.unique())}")
    key = ["fold_uji", "lengan", "model", "jendela", "fitur"]
    G = P.groupby(key, sort=False).agg(rmse=("rmse", lambda v: float(np.exp(np.log(v).mean()))),
                                       n_seed=("seed", "nunique")).reset_index()
    G.to_csv(f"{pre}_per_fold_gabung.csv", index=False)
    rk = ringkas(G)
    # banding campur vs tiap generator (Holm lintas 12 fitur)
    extra = []
    for g in [x for x in G.lengan.unique() if x not in ("nyata", "nol", "campur")]:
        A = G[G.lengan == "campur"].set_index(["model", "jendela", "fitur", "fold_uji"]).rmse
        B = G[G.lengan == g].set_index(["model", "jendela", "fitur", "fold_uji"]).rmse
        j = pd.concat([A.rename("a"), B.rename("b")], axis=1, join="inner").dropna()
        for (m, jd, f), d in j.groupby(level=["model", "jendela", "fitur"]):
            lr = np.log(d.a / d.b)
            p = wilcoxon(lr).pvalue if len(lr) > 1 and np.any(lr != 0) else 1.0
            extra.append({"banding": f"campur vs {g}", "model": m, "jendela": jd, "fitur": f, "n_fold": len(d),
                          "n_lebih_baik": int((lr < 0).sum()), "median_rmse_a": d.a.median(),
                          "median_rmse_b": d.b.median(), "median_selisih_persen": float(np.median((d.a / d.b - 1) * 100)),
                          "p_wilcoxon": p})
    E = pd.DataFrame(extra)
    E["p_holm"] = np.nan
    for _, idx in E.groupby(["banding", "model", "jendela"]).groups.items():
        E.loc[idx, "p_holm"] = _holm(E.loc[idx, "p_wilcoxon"].to_numpy())
    rk = pd.concat([rk, E], ignore_index=True)
    rk.to_csv(f"{pre}_ringkasan.csv", index=False)
    sig = rk.assign(baik=(rk.p_holm < 0.05) & (rk.median_selisih_persen < 0),
                    buruk=(rk.p_holm < 0.05) & (rk.median_selisih_persen > 0))
    t = sig.groupby(["banding", "jendela"])[["baik", "buruk"]].sum()
    t["sama"] = sig.groupby(["banding", "jendela"]).size() - t.baik - t.buruk
    print(t.to_string())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gens", nargs="+", default=["var", "monodk"])
    ap.add_argument("--campur", nargs="+", default=["var", "monodk"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=list(MODEL_FACTORIES), choices=list(MODEL_FACTORIES))
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    ap.add_argument("--tag", default="2026-12-07")
    ap.add_argument("--ringkas", nargs="+", default=None, help="tag per_fold yg digabung (mode ringkas)")
    ap.add_argument("--keluar", default="2026-12-07")
    ap.add_argument("--prefix", default="ml_loco_campur", help="awalan berkas per_fold (pets_loco_campur utk PETS)")
    a = ap.parse_args(argv)
    if a.ringkas:
        gabung(a.ringkas, a.keluar, a.prefix)
    else:
        jalankan(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())

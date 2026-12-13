"""Bagian D revisi 13 Des (pengganti ablation_berpasangan yg gagal di revisi_jwpe_2026-12-13.py):
Monod-TimeVAE (monodk) vs ablation (v5k5) per seed memakai definisi metrik yg sama dgn ringkasan_8_generator_5seed.per_seed;
+ keragaman atas 10 kanal independen (tanpa BOD, TOC: fraksi tetap COD), semua generator;
+ jumlah run sintetis yg tersisa per fold di cache (dari 13 x 3 = 39 run) = run lolos filter arah COD.
-> outputs/revisi_jwpe_2026-12-13/{ablation_berpasangan,ablation_per_seed,keragaman_10_kanal,run_lolos}.csv"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ringkasan_8_generator_5seed import per_seed  # noqa: E402

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
OUT = os.path.join(O, "revisi_jwpe_2026-12-13")
GENS = ["monodk", "v5k5", "var", "copula", "timevae_polos", "timegan", "difusi"]
rows = [dict(seed=s, gen=g, **per_seed(g, s)) for s in range(5) for g in ["monodk", "v5k5"]]
w = pd.DataFrame(rows).pivot(index="seed", columns="gen")
w.to_csv(os.path.join(OUT, "ablation_per_seed.csv"))
out = []
for m in ["auc_pembeda", "jarak_acf", "temporal_beda_bermakna", "keragaman_12_sensor", "dcr_rasio"]:
    x = w[m]["monodk"] - w[m]["v5k5"]
    out.append(dict(metrik=m, monod_mean=w[m]["monodk"].mean(), monod_sd=w[m]["monodk"].std(),
                    ablation_mean=w[m]["v5k5"].mean(), ablation_sd=w[m]["v5k5"].std(),
                    n_seed_monod_lebih_tinggi=int((x > 0).sum()), selisih_mean=x.mean(),
                    p_wilcoxon_exact=wilcoxon(x).pvalue if np.any(x != 0) else np.nan))
ab = pd.DataFrame(out); ab.to_csv(os.path.join(OUT, "ablation_berpasangan.csv"), index=False); print(ab.round(4).to_string())
kr = []
for s in range(5):
    k = pd.read_csv(os.path.join(O, "kualitas_pembanding_2026-12-07_keragaman_sensor.csv" if s == 0
                                 else f"kualitas_pembanding_2026-12-07_s{s}_keragaman_sensor.csv"))
    k = k[~k.fitur.isin(["bod", "toc"])]
    for g, gg in k.groupby("generator"):
        kr.append(dict(seed=s, generator=g, n_kanal=len(gg), keragaman_10=gg.rasio_ke_nyata.median()))
kr = pd.DataFrame(kr).groupby("generator").keragaman_10.agg(["mean", "std", "min", "max"]).reset_index()
kr.to_csv(os.path.join(OUT, "keragaman_10_kanal.csv"), index=False); print(kr.round(3))
rl = []
for g in GENS:
    for s in range(5):
        d = os.path.join(O, f"loco_gen_gen_{g}" + (f"_s{s}" if s else ""))
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.startswith("synth_transitions_fold"):
                n = pd.read_csv(os.path.join(d, f), usecols=["run_id"]).run_id.nunique()
                rl.append(dict(gen=g, seed=s, fold=f, n_run=n))
rl = pd.DataFrame(rl)
r = rl.groupby("gen").n_run.agg(["count", "mean", "min", "max"]).reset_index()
r["persen_run_ditolak"] = 100 * (1 - r["mean"] / 39)
r.to_csv(os.path.join(OUT, "run_lolos.csv"), index=False); print(r.round(2))

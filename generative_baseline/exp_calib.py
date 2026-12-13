"""v4 (PARAMS global) vs v5 (pola PARAMS per kultur, outputs/hybrid_calib_seed0.csv). 4 Nov.
Jalankan dari generative_baseline: python exp_calib.py   (tidak menulis ke outputs/)
Metrik: KS 4 state rata 5 seed (kecil = baik) + KS per kultur (sintetis kultur k vs nyata k)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import ks_2samp
from src.baselines import base, hybrid_gen as G
from src import hybrid_ode as H

cfg, df, _ = base.load_prepared(); pre = base.load_artifact_preprocessor()
TR = cfg["splits"]["train"]; real = base.rows_for_cultures(df, TR)
if G.calib_deltas(G.load_model(G.model_path(0))) is None:
    raise SystemExit("outputs/hybrid_calib_seed0.csv tidak ada: jalankan sel 7 (python -m src.calib_culture --seed 0) dulu")
print("state:", [c[:8] for c in H.STATES])
for name, uc, own in [("v4", False, False), ("v5acak", True, False), ("v5sendiri", True, True)]:
    ks, kk = [], []
    for s in cfg["seeds"]:
        y = G.generate(cfg, df, pre, TR, seed=s, use_calib=uc, pair_own=own)
        ks.append([ks_2samp(real[c].dropna(), y[c].dropna()).statistic for c in H.STATES])
        kk.append([[ks_2samp(real[real.kultivasi == k][c].dropna(), y[y.kultivasi == k][c].dropna()).statistic
                    for c in H.STATES] for k in TR])
    ks, kk = np.mean(ks, 0), np.mean(kk, (0, 1))
    print(f"{name:9s} KS {np.round(ks, 3)} rata {ks.mean():.3f} | KS per kultur {np.round(kk, 3)} rata {kk.mean():.3f}",
          flush=True)

"""Tahap 3 langkah 4.1: residual AR (v4) vs TimeVAE, cek cepat in-sample 5 seed. 4 Nov.
Jalankan dari generative_baseline: python exp_resid.py   (tidak menulis ke outputs/)
Metrik: KS 4 state (kecil = baik); sd selisih per jam DO (semua) dan NH3 K1–9 / K10+, nyata vs sintetis."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import ks_2samp
from src.baselines import base, hybrid_gen as G
from src import hybrid_ode as H

cfg, df, _ = base.load_prepared(); pre = base.load_artifact_preprocessor()
TR = cfg["splits"]["train"]; real = base.rows_for_cultures(df, TR)
DO, NH3 = "1_do(mg/L)", "1_nh3(mg/L)"


def dsd(frame, col, ks):
    """sd selisih per jam dalam tiap kultur (urut waktu)."""
    return np.concatenate([np.diff(frame[frame.kultivasi == k].sort_values("timestamp")[col].to_numpy(float))
                           for k in ks]).std()


old = [k for k in TR if k < G.NH3_NEW_SENSOR]; new = [k for k in TR if k >= G.NH3_NEW_SENSOR]
print("state:", [c[:8] for c in H.STATES])
print(f"nyata     dDO {dsd(real, DO, TR):.3f}  dNH3 K1-9 {dsd(real, NH3, old):.2f}  K10+ {dsd(real, NH3, new):.2f}")
for resid in ["ar", "timevae"]:
    ks, dd = [], []
    for s in cfg["seeds"]:
        y = G.generate(cfg, df, pre, TR, seed=s, resid=resid)
        ks.append([ks_2samp(real[c].dropna(), y[c].dropna()).statistic for c in H.STATES])
        dd.append([dsd(y, DO, TR), dsd(y, NH3, old), dsd(y, NH3, new)])
    ks, dd = np.mean(ks, 0), np.mean(dd, 0)
    print(f"{resid:9s} KS {np.round(ks, 3)} rata {ks.mean():.3f} | dDO {dd[0]:.3f}  dNH3 K1-9 {dd[1]:.2f}  K10+ {dd[2]:.2f}",
          flush=True)

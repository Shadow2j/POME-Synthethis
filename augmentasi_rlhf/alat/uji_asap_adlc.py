"""Uji asap: generator dari 80% awal (epoch kecil) tanpa NaN; select_lowconf jalan. Tidak menulis ke outputs/."""
import os, sys, time
ROOT = r"D:\PunyaRaymond\UTAMA\KP-Mikroalga\augmentasi_rlhf"
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from ml_loco import _generate_fold, _transitions
from timevae_similar import DATASET_PATH, load_cultures
from data_pipeline import TransitionStandardizer
import pets_loco as pl

t0 = time.time()
c = load_cultures(DATASET_PATH)
lat = {k: d.iloc[:int(len(d) * 0.8)].reset_index(drop=True) for k, d in c.items()}
pool = _generate_fold(lat, sorted(lat), 1, 2, 0, None)
print("pool", pool.shape, "NaN:", int(pool.isna().sum().sum()), "sumber:", sorted(pool.kultur_asli.unique()), f"{time.time()-t0:.0f}s")
tr = _transitions({f"kultivasi_{k}": d for k, d in lat.items()})
std = TransitionStandardizer(); std.fit(tr)
cfg = pl._cfg(1)
ens = pl._train(tr.sample(3000, random_state=0), tr.sample(500, random_state=1), std, cfg, 0,
                r"D:\PunyaRaymond\UTAMA\KP-Mikroalga\augmentasi_rlhf\alat\ckpt_asap")
sel = pl.select_lowconf(ens, pool, std, cfg, 0.05)
print("terpilih", len(sel), f"({len(sel)/len(pool)*100:.1f}% pool)", f"{time.time()-t0:.0f}s")

import os, sys
os.environ["TIMEVAE_MODE"] = "serupa"; os.environ["TIMEVAE_NOISE_MATCH"] = "0"
ROOT = r"D:\PunyaRaymond\UTAMA\KP-Mikroalga\augmentasi_rlhf"
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
import timevae_similar as tv
import ml_loco as ml
assert not tv.MODE_BIASA and not tv.NOISE_MATCH
c = tv.load_cultures(tv.DATASET_PATH)
p = ml._generate_fold(c, [k for k in ml.FOLDS if k != 16], 3, 200, 0, None)
v5 = pd.read_csv("outputs/loco_gen_gen_v5/synth_transitions_fold16.csv")
num = [x for x in v5.columns if x != "run_id"]
print("identik dgn cache v5:", p.shape == v5.shape and np.allclose(p[num].to_numpy(float), v5[num].to_numpy(float), rtol=1e-6, atol=1e-6))

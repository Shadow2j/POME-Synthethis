"""Uji asap mode biasa (epoch kecil): jalan, berapa baris/kultur lolos filter fisika. Tidak menulis ke outputs/."""
import os, sys
os.environ["TIMEVAE_MODE"] = "biasa"
ROOT = r"D:\PunyaRaymond\UTAMA\KP-Mikroalga\augmentasi_rlhf"
os.chdir(ROOT); sys.path.insert(0, ROOT)
import timevae_similar as tv
from ml_loco import _generate_fold
assert tv.MODE_BIASA
c = tv.load_cultures(tv.DATASET_PATH)
ids = [k for k in c if k != 16]
p = _generate_fold(c, ids, 1, 5, 0, None)
print("transisi", len(p), "kultur sumber", p.kultur_asli.nunique(), "NaN", int(p.isna().sum().sum()))
print(p[[x for x in p.columns if x.startswith("s_")]].describe().loc[["mean", "std", "min"]].round(2).to_string())

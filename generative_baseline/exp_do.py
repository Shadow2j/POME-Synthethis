"""Percobaan perbaikan residual DO hybrid_gen (4 Nov). Jalankan dari generative_baseline:
    python exp_do.py
Membandingkan KS DO (5 seed) untuk 4 varian; kode src tidak diubah."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import ks_2samp
from src.baselines import base, hybrid_gen as G
from src import hybrid_ode as H

cfg, df, _ = base.load_prepared(); pre = base.load_artifact_preprocessor()
tr = cfg['splits']['train']; real = base.rows_for_cultures(df, tr); J = H.STATES.index('1_do(mg/L)')
orig_fit, orig_samp = G.fit_residual_ar, G.sample_residual
st = {}

def fit(m, df, train):
    ar = orig_fit(m, df, train); w, offs = [], []
    for k in train:
        y, u, imp = H.culture_arrays(df, k)
        r = G.to_resid(y.numpy().astype(float), G.rollout(m, y[0], u, imp))[:, J]
        w.append(r - r.mean()); offs.append(r.mean())
    ar['sd'][J] = np.concatenate(w).std() * np.sqrt(1 - ar['phi'][J] ** 2)  # ragam stasioner = ragam nyata
    st['offs'] = np.array(offs); st['pool'] = []
    return ar

def samp(mode):
    def f(ar, T, rng):
        x = orig_samp(ar, T, rng)
        if mode == 'var':
            return x
        x[:, J] -= x[:, J].mean()  # buang offset normal, ganti dengan offset nyata
        if mode == 'boot':
            o = rng.choice(st['offs'])
        else:
            if not st['pool']: st['pool'] = list(rng.permutation(st['offs']))
            o = st['pool'].pop()
        x[:, J] += o
        return x
    return f

for mode in ['v3', 'var', 'boot', 'perm']:
    G.fit_residual_ar = orig_fit if mode == 'v3' else fit
    G.sample_residual = orig_samp if mode == 'v3' else samp(mode)
    ks, clip = [], []
    for s in cfg['seeds']:
        y = G.generate(cfg, df, pre, tr, seed=s)
        ks.append(ks_2samp(real['1_do(mg/L)'].dropna(), y['1_do(mg/L)']).statistic)
        clip.append(y.attrs['clip_report']['1_do(mg/L)'])
    print(f"{mode:5s} KS DO per seed {np.round(ks, 3)}  rata {np.mean(ks):.3f}  clip maks {max(clip):.3f}", flush=True)

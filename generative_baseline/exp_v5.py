"""Percobaan residual hybrid_gen v5 (4 Nov). Jalankan dari generative_baseline: python exp_v5.py
Kode src tidak diubah; tidak menulis ke outputs/. Metrik: KS 4 state (5 seed) + rasio sd dalam-kultur
(sintetis/nyata, ideal 1) + rasio autokorelasi lag-24 jam (ideal 1).

Varian:
  v4     : hybrid_gen sekarang (offset nyata diacak hanya DO)
  offsX  : + offset OD680 juga dari kultur nyata (vektor DO+OD680 dari 1 kultur)
  offsA  : offset semua state dari kultur nyata
  ph     : v4 + NH3 terukur = NH3 + b*(pH - rerata pH kultur)  (interferensi pH sensor NH3; b dari K10+)
  varX   : v4 + ragam stasioner AR OD680 = ragam residual nyata
  varN   : v4 + ragam stasioner AR NH3 = ragam residual nyata (K10+)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from scipy.stats import ks_2samp

from src.baselines import base, hybrid_gen as G
from src import hybrid_ode as H

cfg, df, _ = base.load_prepared(); pre = base.load_artifact_preprocessor()
TR = cfg["splits"]["train"]; real = base.rows_for_cultures(df, TR)
JN, JX = H.STATES.index("1_nh3(mg/L)"), H.STATES.index("od680_estimasi(AU)")
orig_fit, orig_gc = G.fit_residual_ar, G.generate_culture
ST = {}


def ac24(x):
    x = x - x.mean()
    return float(x[:-24] @ x[24:] / (x @ x + 1e-12)) if len(x) > 48 else np.nan


def stats_within(frame):
    sd, ac = [], []
    for k in TR:
        g = frame[frame.kultivasi == k]
        sd.append(g[H.STATES].std().to_numpy()); ac.append([ac24(g[c].to_numpy(float)) for c in H.STATES])
    return np.nanmean(sd, 0), np.nanmean(ac, 0)


def make_fit(variant):
    def fit(m, df, train):
        ar = orig_fit(m, df, train)
        res, ph = {}, {}
        for k in train:
            y, u, imp = H.culture_arrays(df, k)
            res[k] = G.to_resid(y.numpy().astype(float), G.rollout(m, y[0], u, imp))
            ph[k] = u[:, 2].numpy().astype(float)
        ST["offs"] = np.array([res[k].mean(0) for k in train])  # (kultur, state)
        ST["b"] = 0.0
        if variant == "ph":
            ks = [k for k in train if k >= G.NH3_NEW_SENSOR]
            r = np.concatenate([res[k][:, JN] - res[k][:, JN].mean() for k in ks])
            p = np.concatenate([ph[k] - ph[k].mean() for k in ks])
            ST["b"] = float(p @ r / (p @ p))
            for k in ks:  # AR NH3 dilatih pada residual setelah suku pH dibuang
                res[k][:, JN] -= ST["b"] * (ph[k] - ph[k].mean())
            w = np.concatenate([res[k][:, JN] - res[k][:, JN].mean() for k in ks])
            ar["sd"][JN] = min(ar["sd"][JN], w.std() * np.sqrt(1 - ar["phi"][JN] ** 2))  # jangan hitung suku pH dua kali
        if variant in ("varX", "varN"):
            for j in ((JX,) if variant == "varX" else (JN,)):
                ks = [k for k in train if j != JN or k >= G.NH3_NEW_SENSOR]
                w = np.concatenate([res[k][:, j] - res[k][:, j].mean() for k in ks])
                ar["sd"][j] = w.std() * np.sqrt(1 - ar["phi"][j] ** 2)
        ST["pool"] = []
        return ar
    return fit


def make_gc(variant):
    def gc(m, sigma, ar, ref, k, rng, do_off=None):
        scen = G.vary_dosing(ref, rng)
        y, u, imp = H.culture_arrays(scen, k)
        y0 = y[0] * torch.tensor(np.exp(G.Y0_SD * rng.standard_normal(4)), dtype=torch.float32)
        r = G.sample_residual(ar, len(y), rng, do_off)
        if not ST["pool"]:
            ST["pool"] = list(rng.permutation(len(ST["offs"])))
        o = ST["offs"][ST["pool"].pop()]
        mask = {"offsX": [JX, H.STATES.index("1_do(mg/L)")], "offsA": list(range(4))}.get(variant, [])
        r[:, mask] += o[mask] - r[:, mask].mean(0)
        r[:, JN] += ST["b"] * (u[:, 2].numpy() - u[:, 2].numpy().mean())
        return scen, G.add_resid(G.rollout(G.perturbed(m, sigma, rng), y0, u, imp), r)
    return gc


sd_real, ac_real = stats_within(real)
print("state:", [c[:8] for c in H.STATES])
for variant in ["v4", "offsX", "offsA", "ph", "varX", "varN"]:
    G.fit_residual_ar = orig_fit if variant == "v4" else make_fit(variant)
    G.generate_culture = orig_gc if variant == "v4" else make_gc(variant)
    ks, sdr, acr = [], [], []
    for s in cfg["seeds"]:
        y = G.generate(cfg, df, pre, TR, seed=s)
        ks.append([ks_2samp(real[c].dropna(), y[c].dropna()).statistic for c in H.STATES])
        sd, ac = stats_within(y); sdr.append(sd / sd_real); acr.append(ac / ac_real)
    ks = np.mean(ks, 0)
    print(f"{variant:5s} KS {np.round(ks, 3)} rata {ks.mean():.3f} | sd {np.round(np.mean(sdr, 0), 2)} | "
          f"ac24 {np.round(np.mean(acr, 0), 2)}" + (f" | b_pH {ST['b']:.2f}" if variant != "v4" else ""), flush=True)

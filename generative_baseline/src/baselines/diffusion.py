"""Tahap 4b — baseline **diffusion kondisional** (ringkas, gaya Diffusion-TS/CSDI).

DDPM atas **jendela residual terskala**, dikondisikan pada vektor aktuator
(kondisi treatment + ``hari_ke``). Denoiser = tumpukan Conv1d kecil dengan
embedding waktu & kondisi; dijalankan di CPU.

Handoff & format keluaran identik dengan ``baselines/deep.py``:
``data/processed/dataset_hourly.npz`` -> ``outputs/synth_diffusion_seed*.npz``.

Catatan anti-bocor: seperti TimeVAE/TimeGAN, model ini memakai preprocessor
global 14-kultivasi sehingga **tidak** diikutkan dalam loop LOCO TSTR; hasilnya
dilaporkan pada distribusi/struktur/fisis/temporal/hafalan + OOD.

Jalankan: ``python -m src.baselines.diffusion [--epochs 80] [--timesteps 100]``
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..load import load_config
from . import base
from .deep import (DEVICE, STRIDE, W_DEFAULT, _assemble, _cond_vec,
                   _trend_interp, build_windows, culture_slices, load_npz)


# --------------------------------------------------------------------------- #
# Jadwal difusi
# --------------------------------------------------------------------------- #
def make_schedule(T: int, beta0: float = 1e-4, beta1: float = 0.02) -> dict:
    betas = torch.linspace(beta0, beta1, T, device=DEVICE)
    alpha = 1.0 - betas
    alpha_bar = torch.cumprod(alpha, dim=0)
    return {"T": T, "beta": betas, "alpha": alpha, "alpha_bar": alpha_bar}


# --------------------------------------------------------------------------- #
# Denoiser
# --------------------------------------------------------------------------- #
class Denoiser(nn.Module):
    def __init__(self, K, W, cond_dim, hid=64, t_dim=32):
        super().__init__()
        self.K, self.W = K, W
        self.t_mlp = nn.Sequential(nn.Linear(1, t_dim), nn.ReLU(),
                                   nn.Linear(t_dim, t_dim))
        self.c_mlp = nn.Sequential(nn.Linear(cond_dim, t_dim), nn.ReLU(),
                                   nn.Linear(t_dim, t_dim))
        self.emb = nn.Linear(t_dim, hid)
        self.inp = nn.Conv1d(K, hid, 3, padding=1)
        self.mid = nn.ModuleList([
            nn.Conv1d(hid, hid, 3, padding=2, dilation=2),
            nn.Conv1d(hid, hid, 3, padding=4, dilation=4),
            nn.Conv1d(hid, hid, 3, padding=1),
        ])
        self.out = nn.Conv1d(hid, K, 1)

    def forward(self, x, t, c):
        temb = self.emb(self.t_mlp(t / 100.0) + self.c_mlp(c))   # (B, hid)
        h = self.inp(x) + temb[:, :, None]
        for conv in self.mid:
            h = h + torch.relu(conv(h))
        return self.out(h)


# --------------------------------------------------------------------------- #
# Latih & generate
# --------------------------------------------------------------------------- #
def train_diffusion(Xw, Cw, W, epochs, seed, sched, bs=128):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    K, cond_dim, T = Xw.shape[2], Cw.shape[1], sched["T"]
    model = Denoiser(K, W, cond_dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    Xt = torch.tensor(Xw, dtype=torch.float32, device=DEVICE).transpose(1, 2)  # (N,K,W)
    Ct = torch.tensor(Cw, dtype=torch.float32, device=DEVICE)
    ab = sched["alpha_bar"]
    n = len(Xt)
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            x0, c = Xt[b], Ct[b]
            t = torch.randint(0, T, (len(b),), device=DEVICE)
            noise = torch.randn_like(x0)
            ac = ab[t][:, None, None]
            xt = torch.sqrt(ac) * x0 + torch.sqrt(1 - ac) * noise
            eps = model(xt, t.float()[:, None], c)
            loss = ((eps - noise) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def gen_diffusion(model, sched, z, cultures, W, mu, sd, seed):
    X = z["X_scaled"].astype(np.float64)
    kond, hk = z["conditions"], z["hari_ke"].astype(np.float64)
    out = np.zeros_like(X)
    torch.manual_seed(seed + 777)
    model.eval()
    byk: dict[int, list] = {}
    for k, idx in culture_slices(z, cultures, W):
        byk.setdefault(k, []).append(idx)
    ab, alpha, beta, T = (sched["alpha_bar"], sched["alpha"],
                          sched["beta"], sched["T"])
    for k, idxs in byk.items():
        cvecs = np.stack([_cond_vec(kond, hk, idx, mu, sd) for idx in idxs])
        cb = torch.tensor(cvecs, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            xs = torch.randn(len(idxs), X.shape[1], W, device=DEVICE)
            for t in reversed(range(T)):
                tb = torch.full((len(idxs), 1), float(t), device=DEVICE)
                eps = model(xs, tb, cb)
                mean = (xs - (1 - alpha[t]) / torch.sqrt(1 - ab[t]) * eps) / torch.sqrt(alpha[t])
                xs = mean + (torch.sqrt(beta[t]) * torch.randn_like(xs) if t > 0 else 0.0)
        arr = xs.cpu().numpy()
        for j, idx in enumerate(idxs):
            out[idx] = arr[j].T[:len(idx)]
    return out


# --------------------------------------------------------------------------- #
# Orkestrasi
# --------------------------------------------------------------------------- #
def run_npz(npz_path, out_dir, seeds, epochs, W=W_DEFAULT, T=100):
    z, meta = load_npz(npz_path)
    cfg = load_config()
    train = [int(c) for c in meta["train_cultures"]]
    gen_names = [str(x) for x in z["generated_names"]]
    center, scale = z["scaler_center"], z["scaler_scale"]
    trend_grid, trend_vals = z["trend_grid"], z["trend_vals"]
    hk = z["hari_ke"].astype(np.float64)

    Xw, Cw = build_windows(z, meta, train, W, STRIDE)
    mu, sd = Cw.mean(axis=0), Cw.std(axis=0) + 1e-8
    Cwn = (Cw - mu) / sd
    print(f"jendela latih: {Xw.shape} (W={W}, stride={STRIDE}), perangkat={DEVICE}")
    sched = make_schedule(T)
    for seed in seeds:
        print(f"  melatih diffusion seed={seed} ({epochs} epoch, T={T}) ...")
        model = train_diffusion(Xw, Cwn, W, epochs, seed, sched)
        Xsyn = gen_diffusion(model, sched, z, train, W, mu, sd, seed)
        values = Xsyn * scale + center + _trend_interp(hk, trend_grid, trend_vals)
        frame = _assemble(cfg, z, values, gen_names)
        base.save_frame_npz(os.path.join(out_dir, f"synth_diffusion_seed{seed}.npz"), frame)
        print(f"    -> synth_diffusion_seed{seed}.npz")
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(base.PROCESSED_DIR, "dataset_hourly.npz"))
    ap.add_argument("--out", default=base.OUTPUTS_DIR)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--timesteps", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    args = ap.parse_args(argv)
    cfg = load_config()
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    os.makedirs(args.out, exist_ok=True)
    run_npz(args.npz, args.out, seeds, args.epochs, T=args.timesteps)
    print("->", args.out)


if __name__ == "__main__":
    sys.exit(main())

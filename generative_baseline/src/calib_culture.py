"""Kalibrasi ODE hibrid per kultivasi ("sidik jari" PARAMS tiap kultur), Tahap 2 v5.

Mulai dari model global ``outputs/hybrid_ode_ude_amm_seed<s>.pt``; per kultur hanya PARAMS
teridentifikasi (FREE) yang dilatih ulang, NN dan PARAMS lain beku. Penalti LAM·(raw − raw_global)²
menjaga nilai dekat global (data per kultur sedikit). Keluaran:
``outputs/hybrid_calib_seed<s>.csv`` = kultivasi, PARAMS bebas, nRMSE lintasan penuh sebelum/sesudah.

    python -m src.calib_culture --seed 0
    python -m src.calib_culture --quick          # self-check: 1 kultur, 3 epoch, tanpa tulis
"""
from __future__ import annotations

import argparse
import copy
import os
import time

import pandas as pd
import torch

from . import hybrid_ode as H
from .baselines import base, hybrid_gen as G
from .load import load_config, load_hourly

FREE = ["mu_max", "k_d", "k_S", "kLa0", "k_strip", "Y_N"]


@torch.no_grad()
def nrmse(m, arrs, scale) -> list[float]:
    y, u, imp = arrs
    pred = m(y[None, 0], u[None], imp[None])[0]
    out = []
    for j in range(4):
        mk = H.lab_mask(len(y)) if j == 0 else torch.ones(len(y), dtype=torch.bool)
        out.append((torch.sqrt(((pred[mk, j] - y[mk, j]) ** 2).mean()) / scale[j]).item())
    return out


def calibrate(glob: H.HybridODE, arrs, scale, epochs: int, lam: float, lr: float, W: int):
    m = copy.deepcopy(glob)
    for q in m.nn.parameters():
        q.requires_grad_(False)
    mask = torch.tensor([n in FREE for n in m.names], dtype=torch.float32)
    raw0 = m.raw.detach().clone()
    y, u, imp = H.windows([arrs], W or len(arrs[0]))   # W = 0: satu lintasan penuh (= cara dinilai)
    opt = torch.optim.Adam([m.raw], lr=lr)
    for ep in range(epochs):
        opt.zero_grad()
        loss = H.loss_fn(m(y[:, 0], u, imp), y, scale) + lam * (mask * (m.raw - raw0) ** 2).sum()
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss tidak hingga di epoch {ep}")
        loss.backward()
        m.raw.grad *= mask          # PARAMS di luar FREE tetap
        opt.step()
    assert torch.equal(m.raw.detach()[mask == 0], raw0[mask == 0]), "PARAMS beku ikut berubah"
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lam", type=float, default=0.01, help="penalti jarak ke PARAMS global (ruang logit)")
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--window", type=int, default=0, help="0 = lintasan penuh kultur")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    cfg = load_config()
    df = load_hourly(cfg)
    train = list(cfg["splits"]["train"])
    arrs = {k: H.culture_arrays(df, k) for k in train}
    scale = torch.cat([arrs[k][0] for k in train]).std(0)   # sama dengan hybrid_ode.main
    glob = G.load_model(G.model_path(args.seed))
    if args.quick:
        train, args.epochs = train[:1], 3

    rows = []
    for k in train:
        t0 = time.time()
        before = nrmse(glob, arrs[k], scale)
        m = calibrate(glob, arrs[k], scale, args.epochs, args.lam, args.lr, args.window)
        after = nrmse(m, arrs[k], scale)
        p = m.params()
        rows.append({"kultivasi": k, **{n: p[n].item() for n in FREE},
                     **{f"nrmse0_{s}": v for s, v in zip(H.SHORT, before)},
                     **{f"nrmse_{s}": v for s, v in zip(H.SHORT, after)}})
        print(f"K{k:>2}: nRMSE {[round(v, 2) for v in before]} -> {[round(v, 2) for v in after]} "
              f"({time.time() - t0:.0f} s)", flush=True)
    out = pd.DataFrame(rows)
    b = out[[c for c in out if c.startswith("nrmse0_")]].mean().round(3).to_numpy()
    a = out[[c for c in out if c.startswith("nrmse_")]].mean().round(3).to_numpy()
    print("rata nRMSE", list(H.SHORT), "global", b, "-> per kultur", a)
    if not args.quick:
        path = os.path.join(base.OUTPUTS_DIR, f"hybrid_calib_seed{args.seed}.csv")
        out.to_csv(path, index=False)
        print("->", path)


if __name__ == "__main__":
    main()

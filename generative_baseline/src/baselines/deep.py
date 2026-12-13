"""Tahap 4 — model deep (TimeVAE & TimeGAN) pada residual terskala.

Implementasi ringkas berbasis PyTorch. Notebook Colab
``notebooks/colab_timevae_timegan.ipynb`` memuat kode yang sama secara
*self-contained* (hanya butuh ``dataset_hourly.npz`` + ``config.yaml``).

Handoff: ``data/processed/dataset_hourly.npz`` (residual terskala, kondisi,
tren & skala) — bukan data mentah 5 detik. Menghasilkan
``outputs/synth_{timevae,timegan}_seed*.npz`` dalam format frame yang sama
dengan baseline statistik (generated + kondisi + turunan dihitung).

Catatan: dengan data sekecil ini (14 kultivasi latih, jendela tumpang-tindih),
hasil deep **kemungkinan tidak stabil** — dilaporkan sebagai risiko §12.

Jalankan: ``python -m src.baselines.deep [--epochs 200] [--seeds 0 1]``
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .. import features
from ..load import load_config
from . import base

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
W_DEFAULT = 24
STRIDE = 6
H_LATENT = 16


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_npz(path):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta"][0]))
    return z, meta


def culture_descriptors(z, cultures):
    """Ciri tingkat kultur (5 Nov): rata-rata & kemiringan per hari residual terskala tiap variabel.

    Rata-rata = level kultur terhadap tren global (mis. DO K11 rendah, K13 tinggi); kemiringan = arah
    kultur terhadap tren global (mis. OD680 menurun di K2, K4-K10 vs tumbuh di K11-K16)."""
    X = np.nan_to_num(z["X_scaled"].astype(np.float64))
    kult, hk = z["kultivasi"], z["hari_ke"].astype(np.float64)
    out = {}
    for k in cultures:
        idx = np.where(kult == k)[0]
        h = hk[idx] - hk[idx].mean()
        slope = (h @ (X[idx] - X[idx].mean(axis=0))) / max(h @ h, 1e-9)
        out[k] = np.concatenate([X[idx].mean(axis=0), slope])
    return out


def build_windows(z, meta, cultures, W, stride, desc=None):
    """Potong residual terskala kultivasi latih -> jendela + vektor kondisi.

    desc (opsional): {kultur: ciri kultur} yang ditempel ke kondisi setiap jendela kultur itu."""
    X = z["X_scaled"].astype(np.float64)
    kond = z["conditions"].astype(np.float64)
    kult = z["kultivasi"]
    hk = z["hari_ke"].astype(np.float64)
    xs, cs = [], []
    for k in cultures:
        idx = np.where(kult == k)[0]
        if len(idx) < W:
            continue
        for s in range(0, len(idx) - W + 1, stride):
            sl = idx[s:s + W]
            xs.append(X[sl])
            cs.append(np.concatenate([kond[sl].mean(axis=0), [hk[sl[-1]]]] + ([desc[k]] if desc else [])))
    return np.asarray(xs), np.asarray(cs)


def culture_slices(z, cultures, W):
    """Irisan non-overlap panjang <=W per kultivasi (untuk generasi)."""
    kult = z["kultivasi"]
    out = []
    for k in cultures:
        idx = np.where(kult == k)[0]
        for s in range(0, len(idx), W):
            out.append((k, idx[s:s + W]))
    return out


def _cond_vec(kond, hk, idx, mu, sd, extra=None):
    cv = np.concatenate([kond[idx].mean(axis=0), [hk[idx[-1]]]] + ([extra] if extra is not None else []))
    return ((cv - mu) / sd).astype(np.float32)


# --------------------------------------------------------------------------- #
# Arsitektur
# --------------------------------------------------------------------------- #
def _conv_stack(cin, cout, layers=3, k=3, dil=2):
    mods, c = [], cin
    for i in range(layers):
        mods += [nn.Conv1d(c, cout, k, padding=(k // 2) * (dil ** i), dilation=dil ** i),
                 nn.ReLU()]
        c = cout
    return nn.Sequential(*mods)


class TimeVAE(nn.Module):
    def __init__(self, K, W, cond_dim, latent=8, hid=64):
        super().__init__()
        self.K, self.W, self.latent = K, W, latent
        self.enc = _conv_stack(K, hid)
        self.fc_mu = nn.Linear(hid + cond_dim, latent)
        self.fc_lv = nn.Linear(hid + cond_dim, latent)
        self.fc_dec = nn.Linear(latent + cond_dim, hid)
        self.dec = _conv_stack(hid, hid)
        self.out = nn.Conv1d(hid, K, 1)

    def encode(self, x, c):
        h = self.enc(x).mean(dim=2)
        hc = torch.cat([h, c], dim=1)
        return self.fc_mu(hc), self.fc_lv(hc)

    def decode(self, z, c):
        h = torch.relu(self.fc_dec(torch.cat([z, c], dim=1)))
        h = h[:, :, None].repeat(1, 1, self.W)
        return self.out(self.dec(h))

    def forward(self, x, c):
        mu, lv = self.encode(x, c)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        return self.decode(z, c), mu, lv


class Embedder(nn.Module):
    def __init__(self, K, H):
        super().__init__()
        self.net = _conv_stack(K, H)

    def forward(self, x):
        return torch.tanh(self.net(x))


class Recovery(nn.Module):
    def __init__(self, K, H):
        super().__init__()
        self.net = _conv_stack(H, H)
        self.out = nn.Conv1d(H, K, 1)

    def forward(self, h):
        return self.out(self.net(h))


class Generator(nn.Module):
    def __init__(self, H, W, cond_dim, noise=8):
        super().__init__()
        self.W, self.H = W, H
        self.fc = nn.Linear(noise + cond_dim, H)
        self.net = _conv_stack(H, H)
        self.out = nn.Conv1d(H, H, 1)

    def forward(self, z, c):
        h = torch.relu(self.fc(torch.cat([z, c], dim=1)))
        h = h[:, :, None].repeat(1, 1, self.W)
        return torch.tanh(self.out(self.net(h)))


class Supervisor(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.net = _conv_stack(H, H)
        self.out = nn.Conv1d(H, H, 1)

    def forward(self, h):
        return self.out(self.net(h))


class Discriminator(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.net = _conv_stack(H, H)
        self.out = nn.Linear(H, 1)

    def forward(self, h):
        return self.out(self.net(h).mean(dim=2))


# --------------------------------------------------------------------------- #
# Latih
# --------------------------------------------------------------------------- #
def _batches(n, bs, rng):
    perm = rng.permutation(n)
    for i in range(0, n, bs):
        yield perm[i:i + bs]


def train_timevae(Xw, Cw, W, epochs, seed, beta=1.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    K, cond_dim = Xw.shape[2], Cw.shape[1]
    model = TimeVAE(K, W, cond_dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    Xt = torch.tensor(Xw, dtype=torch.float32, device=DEVICE)
    Ct = torch.tensor(Cw, dtype=torch.float32, device=DEVICE)
    for _ in range(epochs):
        for b in _batches(len(Xt), 128, rng):
            xb = Xt[b].transpose(1, 2)           # (B, K, W)
            xrec, mu, lv = model(xb, Ct[b])
            rec = ((xrec - xb) ** 2).mean()
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            loss = rec + beta * kl / K
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def train_timegan(Xw, Cw, W, epochs, seed, H=H_LATENT):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    K, cond_dim = Xw.shape[2], Cw.shape[1]
    E, R = Embedder(K, H).to(DEVICE), Recovery(K, H).to(DEVICE)
    G = Generator(H, W, cond_dim, noise=H).to(DEVICE)
    S = Supervisor(H).to(DEVICE)
    D = Discriminator(H).to(DEVICE)
    ae = torch.optim.Adam(list(E.parameters()) + list(R.parameters()), lr=2e-3)
    gopt = torch.optim.Adam(G.parameters(), lr=1e-3)
    sopt = torch.optim.Adam(S.parameters(), lr=1e-3)
    dopt = torch.optim.Adam(D.parameters(), lr=1e-3)
    Xt = torch.tensor(Xw, dtype=torch.float32, device=DEVICE)
    Ct = torch.tensor(Cw, dtype=torch.float32, device=DEVICE)
    bce = nn.BCEWithLogitsLoss()
    ones = lambda n: torch.ones(n, 1, device=DEVICE)
    zeros = lambda n: torch.zeros(n, 1, device=DEVICE)

    for _ in range(epochs):                      # 1) autoencoder
        for b in _batches(len(Xt), 128, rng):
            xb = Xt[b].transpose(1, 2)
            h = E(xb)
            loss = ((R(h) - xb) ** 2).mean()
            ae.zero_grad(); loss.backward(); ae.step()
    E.eval()
    for _ in range(epochs):                      # 2) supervisor pada latent nyata
        for b in _batches(len(Xt), 128, rng):
            with torch.no_grad():
                h = E(Xt[b].transpose(1, 2))
            loss = ((S(h[:, :, :-1]) - h[:, :, 1:]) ** 2).mean()
            sopt.zero_grad(); loss.backward(); sopt.step()
    for _ in range(epochs):                      # 3) adversarial G/D + supervised
        for b in _batches(len(Xt), 128, rng):
            xb, cb = Xt[b].transpose(1, 2), Ct[b]
            with torch.no_grad():
                hreal = E(xb)
            hfake = G(torch.randn(len(b), H, device=DEVICE), cb)
            dloss = (bce(D(hreal), ones(len(b)))
                     + bce(D(hfake.detach()), zeros(len(b))))
            dopt.zero_grad(); dloss.backward(); dopt.step()
            hfake = G(torch.randn(len(b), H, device=DEVICE), cb)
            gloss = (bce(D(hfake), ones(len(b)))
                     + 100 * ((S(hfake[:, :, :-1]) - hfake[:, :, 1:]) ** 2).mean()
                     + 100 * ((hfake.mean(dim=2) - hreal.mean(dim=2)) ** 2).mean())
            gopt.zero_grad(); gloss.backward(); gopt.step()
    return E, R, G


# --------------------------------------------------------------------------- #
# Generasi
# --------------------------------------------------------------------------- #
def gen_timevae(model, z, cultures, W, mu, sd, seed, latent_scale: float = 0.1, desc=None):
    """latent_scale: sd derau laten saat membangkitkan. 0,1 = perilaku lama (hampir deterministik);
    1,0 = sampel penuh dari prior N(0, I) di sekitar rata-rata bersyarat (uji variasi 5 Nov).
    desc: {kultur: ciri kultur} bila model dilatih dengan ciri kultur (boleh ciri campuran)."""
    X = z["X_scaled"].astype(np.float64)
    kond, hk = z["conditions"], z["hari_ke"].astype(np.float64)
    out = np.zeros_like(X)
    torch.manual_seed(seed + 777)
    model.eval()
    for k, idx in culture_slices(z, cultures, W):
        c = torch.tensor(_cond_vec(kond, hk, idx, mu, sd, desc[k] if desc else None)[None, :], device=DEVICE)
        with torch.no_grad():
            m, _ = model.encode(torch.zeros(1, X.shape[1], W, device=DEVICE), c)
            g = model.decode(m + latent_scale * torch.randn_like(m), c)
        out[idx] = g[0].cpu().numpy().T[:len(idx)]
    return out


def gen_timegan(E, R, G, z, cultures, W, mu, sd, seed):
    X = z["X_scaled"].astype(np.float64)
    kond, hk = z["conditions"], z["hari_ke"].astype(np.float64)
    out = np.zeros_like(X)
    torch.manual_seed(seed + 777)
    E.eval(); R.eval(); G.eval()
    for k, idx in culture_slices(z, cultures, W):
        c = torch.tensor(_cond_vec(kond, hk, idx, mu, sd, desc[k] if desc else None)[None, :], device=DEVICE)
        with torch.no_grad():
            h = G(torch.randn(1, G.H, device=DEVICE), c)
            g = R(h)
        out[idx] = g[0].cpu().numpy().T[:len(idx)]
    return out


# --------------------------------------------------------------------------- #
# Perakitan & orkestrasi
# --------------------------------------------------------------------------- #
def _trend_interp(hk, grid, vals):
    out = np.empty((len(hk), vals.shape[1]))
    for j in range(vals.shape[1]):
        out[:, j] = np.interp(hk, grid, vals[:, j])
    return out


def _assemble(cfg, z, values, gen_names):
    frame = pd.DataFrame({
        "kultivasi": z["kultivasi"],
        "hari_ke": z["hari_ke"],
        "timestamp": pd.to_datetime(z["timestamp_ns"]),
    })
    for j, name in enumerate(gen_names):
        frame[name] = values[:, j]
    for j, cn in enumerate([str(x) for x in z["cond_names"]]):
        frame[cn] = z["conditions"][:, j]
    frame["lux_max_pwm100"] = np.where(frame["kelompok_lampu"] > 0, 1800.0, 1050.0)
    # 2_pressure eval-only: bukan bagian generasi -> pakai nilai standar
    frame["2_pressure(hPa)"] = 1013.0
    frame = features.compute_derived(frame, cfg, lampu_max=frame["lux_max_pwm100"])
    frame["n_data"] = 0
    return frame


def run_npz(npz_path, out_dir, seeds, epochs, W=W_DEFAULT, kinds=("timevae", "timegan")):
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

    for kind in kinds:
        for seed in seeds:
            print(f"  melatih {kind} seed={seed} ({epochs} epoch) ...")
            if kind == "timevae":
                model = train_timevae(Xw, Cwn, W, epochs, seed)
                Xsyn = gen_timevae(model, z, train, W, mu, sd, seed)
            else:
                E, R, G = train_timegan(Xw, Cwn, W, epochs, seed)
                Xsyn = gen_timegan(E, R, G, z, train, W, mu, sd, seed)
            values = Xsyn * scale + center + _trend_interp(hk, trend_grid, trend_vals)
            frame = _assemble(cfg, z, values, gen_names)
            base.save_frame_npz(os.path.join(out_dir, f"synth_{kind}_seed{seed}.npz"), frame)
            print(f"    -> synth_{kind}_seed{seed}.npz")
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(base.PROCESSED_DIR, "dataset_hourly.npz"))
    ap.add_argument("--out", default=base.OUTPUTS_DIR)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--kinds", nargs="*", default=["timevae", "timegan"])
    args = ap.parse_args(argv)
    cfg = load_config()
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    os.makedirs(args.out, exist_ok=True)
    run_npz(args.npz, args.out, seeds, args.epochs, kinds=tuple(args.kinds))
    print("->", args.out)


if __name__ == "__main__":
    sys.exit(main())

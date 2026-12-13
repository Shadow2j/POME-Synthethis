"""Tahap 2 — pembangkit sintetis berbasis hibrid ODE (ude + amm) + residual AR(1).

Rancangan: ``docs/RANCANGAN_TAHAP2.md``. Per kultivasi latih k (1 sintetis per kultur):
  1. input nyata k (cahaya, suhu air, pH, aerator, DO jenuh) dipakai apa adanya;
  2. dosing divariasikan: geser ±SHIFT_H jam, volume × U(1−VOL_J, 1+VOL_J);
  3. kondisi awal × exp(N(0, Y0_SD));
  4. PARAMS bebas ~ log-normal di sekitar nilai terkalibrasi, σ = sebaran log antar-seed
     model tersimpan (minimal SIGMA_MIN), dipotong ke batas PARAMS;
  5. rollout ODE -> X, COD, NH3, DO; + residual AR(1) per state (dilatih dari
     data − ODE di 14 kultur latih; inovasi AR sudah memuat noise sensor);
  6. kolom generated lain (suhu, pH, TDS, dst.) = nilai nyata k (input skenario);
     turunan (BOD, TOC, biomassa, ...) dihitung ``assemble_synthetic``.

Butuh bobot in-sample ``outputs/hybrid_ode_ude_amm_seed<k>.pt`` dari kode terkini:
    python -m src.hybrid_ode --mode ude --amm --nn-scale 1 --wd 0 --seed <k>

    python -m src.baselines.hybrid_gen            # semua seed config -> synth_hybrid_seed*.npz
    python -m src.baselines.hybrid_gen --quick    # self-check, tanpa tulis output
"""
from __future__ import annotations

import argparse
import copy
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

from .. import features
from .. import hybrid_ode as H
from . import base

PUMPS = ["Pump1_NaHCO3 (mL)", "Pump2_Molase (mL)", "Pump3_Microalgae (mL)"]
SHIFT_H = 6       # jam, geser jadwal dosing maksimum
VOL_J = 0.2       # ±20% volume dosing
Y0_SD = 0.1       # sd log kondisi awal
SIGMA_MIN = 0.05  # sd log PARAMS minimum (bila sebaran antar-seed ~0)
NN_SCALE = 1.0    # model final ude + amm: tanpa pengekang (s = 1, wd = 0)
# Eksperimen 5 Nov: model ``_lfix`` (dilatih dengan 2_light K13 diperbaiki, hybrid_ode --light-fix)
# + input cahaya yang sama. Satu sakelar untuk keduanya agar model & input tidak tercampur.
LIGHT_FIX = False
# Eksperimen 5 Nov: model ``_logis`` (batas kapasitas X_max, hybrid_ode --logis). Model logis dimuat
# tanpa error oleh HybridODE(logis=False) karena X_max selalu ada di PARAMS, jadi sakelar ini wajib.
LOGIS = False


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def model_path(seed: int, holdout: int | None = None) -> str:
    tag = "ude_amm" + ("_logis" if LOGIS else "") + ("_lfix" if LIGHT_FIX else "")
    if holdout is None:
        return os.path.join(base.OUTPUTS_DIR, f"hybrid_ode_{tag}_seed{seed}.pt")
    return os.path.join(base.OUTPUTS_DIR, "hybrid_loco", f"hybrid_ode_{tag}_seed{seed}_ho{holdout}.pt")


def load_model(path: str) -> H.HybridODE:
    m = H.HybridODE("ude", amm=True, logis=LOGIS, nn_scale=NN_SCALE)
    sd = torch.load(path)
    if sd["raw"].shape != m.raw.shape:
        raise SystemExit(f"{path} dilatih dengan PARAMS lama ({sd['raw'].numel()} vs "
                         f"{m.raw.numel()}). Latih ulang: python -m src.hybrid_ode --mode ude "
                         "--amm --nn-scale 1 --wd 0 --seed <k>")
    m.load_state_dict(sd)
    return m.eval()


def log_params(m: H.HybridODE) -> torch.Tensor:
    return m.lo + (m.hi - m.lo) * torch.sigmoid(m.raw.detach())


def param_sigma(holdout: int | None = None) -> torch.Tensor:
    """sd log PARAMS antar-seed model tersimpan (minimal SIGMA_MIN; tetap -> 0)."""
    paths = sorted(glob.glob(model_path(0, holdout).replace("seed0", "seed*")))
    models = [load_model(p) for p in paths]
    L = torch.stack([log_params(m) for m in models])
    sd = L.std(0) if len(models) > 1 else torch.zeros(L.shape[1])
    free = models[0].hi > models[0].lo
    return torch.where(free, sd.clamp(min=SIGMA_MIN), torch.zeros_like(sd))


def shifted(m: H.HybridODE, dlog: torch.Tensor) -> H.HybridODE:
    """Salinan model dengan log PARAMS + dlog, dipotong ke [lo, hi]."""
    out = copy.deepcopy(m)
    logv = torch.minimum(torch.maximum(log_params(m) + dlog, m.lo), m.hi)
    frac = torch.where(m.hi > m.lo, (logv - m.lo) / (m.hi - m.lo).clamp(min=1e-12),
                       torch.full_like(logv, 0.5))
    out.raw.data = torch.logit(frac.clamp(1e-4, 1 - 1e-4))
    return out


def perturbed(m: H.HybridODE, sigma: torch.Tensor, rng: np.random.Generator) -> H.HybridODE:
    """Salinan model dengan log PARAMS + N(0, σ)."""
    return shifted(m, sigma * torch.tensor(rng.standard_normal(len(sigma)), dtype=torch.float32))


def calib_deltas(m: H.HybridODE, seed: int = 0) -> dict | None:
    """Pola per kultur (src.calib_culture): log PARAMS kultur − log PARAMS model global.
    shortcut: kalibrasi hanya relatif model global seed 0; untuk lipatan LOCO selisihnya
    ditempel ke model lipatan (kultur holdout dibuang), tidak dikalibrasi ulang per lipatan."""
    path = os.path.join(base.OUTPUTS_DIR, f"hybrid_calib_seed{seed}.csv")
    if not os.path.exists(path):
        return None
    cal = pd.read_csv(path)
    glob_log = log_params(load_model(model_path(seed)))
    out = {}
    for _, r in cal.iterrows():
        d = torch.zeros(len(m.names))
        for n in m.names:
            if n in cal.columns:
                i = m.names.index(n)
                d[i] = float(np.log(r[n])) - glob_log[i]
        out[int(r["kultivasi"])] = d
    return out


@torch.no_grad()
def rollout(m: H.HybridODE, y0, u, imp) -> np.ndarray:
    return m(y0[None], u[None], imp[None])[0].numpy().astype(float)


# --------------------------------------------------------------------------- #
# Residual AR(1) per state
# --------------------------------------------------------------------------- #
COD_EPS = 10.0       # mg/L; residual COD di ruang log(COD + eps): ikut mengecil saat COD rendah
NH3_NEW_SENSOR = 10   # K1–K9 memakai sensor NH3 lama (std 25–45 mg/L) -> residual NH3 hanya K10+


J_COD = H.STATES.index("1_cod(mg/L)")


def to_resid(obs: np.ndarray, pred: np.ndarray) -> np.ndarray:
    r = obs - pred
    r[:, J_COD] = np.log(np.maximum(obs[:, J_COD], 0) + COD_EPS) - np.log(pred[:, J_COD] + COD_EPS)
    return r


def add_resid(pred: np.ndarray, r: np.ndarray) -> np.ndarray:
    out = pred + r
    out[:, J_COD] = (pred[:, J_COD] + COD_EPS) * np.exp(r[:, J_COD]) - COD_EPS
    return out


def fit_residual_ar(m: H.HybridODE, df: pd.DataFrame, train: list[int], deltas: dict | None = None) -> dict:
    """Residual = offset level per kultur (acak antar-kultur) + AR(1) rerata nol di dalam kultur.
    deltas: residual dihitung terhadap model terkalibrasi tiap kultur (pola PARAMS tidak dihitung dua kali)."""
    res = {}
    for k in train:
        y, u, imp = H.culture_arrays(df, k, LIGHT_FIX)
        mk = shifted(m, deltas[k]) if deltas else m
        res[k] = to_resid(y.numpy().astype(float), rollout(mk, y[0], u, imp))
    out = {"phi": [], "sd": [], "off_mu": []}
    j_do = H.STATES.index("1_do(mg/L)")
    for j, name in enumerate(H.STATES):
        ks = [k for k in train if name != "1_nh3(mg/L)" or k >= NH3_NEW_SENSOR]
        off = np.array([res[k][:, j].mean() for k in ks])
        P = np.concatenate([res[k][:-1, j] - res[k][:, j].mean() for k in ks])
        C = np.concatenate([res[k][1:, j] - res[k][:, j].mean() for k in ks])
        phi = float(np.clip(P @ C / (P @ P), -0.99, 0.99))         # jamin stasioner
        sd = (C - phi * P).std()
        if j == j_do:  # ragam stasioner AR = ragam residual nyata (φ terpotong 0,99 -> DO terlalu datar)
            sd = C.std() * np.sqrt(1 - phi ** 2)
        out["phi"].append(phi); out["sd"].append(sd)
        out["off_mu"].append(off.mean())
        if j == j_do:  # level DO per kultur: offset nyata diacak antar-kultur (exp_do.py: KS DO 0,176 -> 0,079)
            out["do_offs"] = off
    return {k: np.array(v) for k, v in out.items()}


def sample_residual(ar: dict, T: int, rng: np.random.Generator, do_off: float | None = None) -> np.ndarray:
    K = len(ar["phi"])
    stat_sd = ar["sd"] / np.sqrt(1 - ar["phi"] ** 2)
    r = np.zeros((T, K))
    r[0] = stat_sd * rng.standard_normal(K)
    for t in range(1, T):
        r[t] = ar["phi"] * r[t - 1] + ar["sd"] * rng.standard_normal(K)
    return r + ar_offset(ar, do_off)


def ar_offset(ar: dict, do_off: float | None = None) -> np.ndarray:
    off = ar["off_mu"].copy()
    if do_off is not None:
        off[H.STATES.index("1_do(mg/L)")] = do_off
    return off


# --------------------------------------------------------------------------- #
# Residual TimeVAE (Tahap 3, docs/RANCANGAN_HYBRID_TIMEVAE.md)
# --------------------------------------------------------------------------- #
RESID = "ar"          # "ar" (v4) | "timevae"; default ar sampai timevae terbukti lebih baik
SLOW_H = 24           # jam, jendela rata-rata bergerak komponen lambat
J_NH3 = H.STATES.index("1_nh3(mg/L)")


def tvae_path(seed: int, holdout: int | None = None) -> str:
    ho = "" if holdout is None else f"_ho{holdout}"
    return os.path.join(base.OUTPUTS_DIR, "resid_timevae", f"resid_timevae_seed{seed}{ho}.pt")


def load_tvae(path: str) -> dict:
    """Bobot dari notebooks/colab_timevae_residual.ipynb (kondisi = sensor_lama)."""
    from .deep import TimeVAE
    if not os.path.exists(path):
        raise SystemExit(f"{path} belum ada: jalankan notebooks/colab_timevae_residual.ipynb")
    ck = torch.load(path, weights_only=False)   # berkas sendiri; memuat array numpy `sd`
    m = TimeVAE(len(H.STATES), ck["W"], 1, latent=ck["latent"])
    m.load_state_dict(ck["state_dict"])
    return {"model": m.eval(), "sd": np.asarray(ck["sd"], float), "W": int(ck["W"])}


@torch.no_grad()
def sample_tvae(tv: dict, T: int, lama: bool, rng: np.random.Generator) -> np.ndarray:
    """Residual jangka pendek (T, 4) rerata nol: jendela W jam, overlap 50 %, bobot sinus
    (sin² + cos² = 1 -> ragam tidak mengecil di sambungan). Sama dengan sample_long di notebook."""
    m, W = tv["model"], tv["W"]
    hop = W // 2
    n = int(np.ceil((T + hop) / hop)) + 1
    g = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
    z = torch.randn(n, m.latent, generator=g)
    x = m.decode(z, torch.full((n, 1), float(lama))).transpose(1, 2).numpy()   # (n, W, K)
    taper = np.sin(np.pi * (np.arange(W) + 0.5) / W)[:, None]
    out = np.zeros(((n - 1) * hop + W, x.shape[2]))
    for i in range(n):
        out[i * hop:i * hop + W] += taper * x[i]
    off = int(rng.integers(hop))          # buang tepi yang hanya tertutup 1 jendela
    out = out[hop + off:hop + off + T]
    return (out - out.mean(0)) * tv["sd"]


def sample_residual_tvae(ar: dict, tv: dict, T: int, rng: np.random.Generator, do_off=None,
                         lama: bool = False) -> np.ndarray:
    """offset v4 + bentuk 24 jam (TimeVAE) + komponen lambat (AR v4 dirata-rata SLOW_H jam,
    diskala agar sd total = sd residual nyata). TimeVAE 24 jam sendiri kehilangan drift
    > 1 hari (sd DO 0,49 vs 1,48 nyata). Tetap AR (exp_resid.py, 4 Nov):
    - COD K10+: TimeVAE terlalu kecil di sana (sd 0,10 vs 0,47 nyata);
    - NH3 semua kultur: noise sensor lama K1–9 menumpuk di atas sebaran ODE yang sudah
      lebar (sd 47,6 vs 35,9 nyata) -> KS NH3 0,097 -> 0,140."""
    r_ar = sample_residual(ar, T, rng, do_off)
    off = ar_offset(ar, do_off)
    short = sample_tvae(tv, T, lama, rng)
    slow = pd.DataFrame(r_ar - off).rolling(SLOW_H, center=True, min_periods=1).mean().to_numpy()
    slow -= slow.mean(0)
    sd_slow = np.sqrt(np.maximum(tv["sd"] ** 2 - short.var(0), 0.0))
    r = off + short + slow / np.maximum(slow.std(0), 1e-12) * sd_slow
    keep_ar = [J_NH3] if lama else [J_COD, J_NH3]
    r[:, keep_ar] = r_ar[:, keep_ar]
    return r


# --------------------------------------------------------------------------- #
# Skenario & generasi
# --------------------------------------------------------------------------- #
def vary_dosing(ref: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Geser jadwal (±SHIFT_H jam, tumpuk di tepi) dan skala volume tiap pompa."""
    out = ref.copy()
    T = len(out)
    for p in PUMPS:
        v = out[p].fillna(0.0).to_numpy(float)
        idx = np.clip(np.arange(T) + rng.integers(-SHIFT_H, SHIFT_H + 1), 0, T - 1)
        new = np.zeros(T)
        np.add.at(new, idx, v * rng.uniform(1 - VOL_J, 1 + VOL_J))
        out[p] = new
    return out


def generate_culture(m, sigma, ar, ref: pd.DataFrame, k: int, rng, do_off=None,
                     delta=None, tv=None) -> tuple[pd.DataFrame, np.ndarray]:
    scen = vary_dosing(ref, rng)
    y, u, imp = H.culture_arrays(scen, k, LIGHT_FIX)
    y0 = y[0] * torch.tensor(np.exp(Y0_SD * rng.standard_normal(4)), dtype=torch.float32)
    mk = perturbed(m if delta is None else shifted(m, delta), sigma, rng)
    r = (sample_residual(ar, len(y), rng, do_off) if tv is None else
         sample_residual_tvae(ar, tv, len(y), rng, do_off, lama=k < NH3_NEW_SENSOR))
    traj = add_resid(rollout(mk, y0, u, imp), r)
    return scen, traj


def generate(cfg: dict, df: pd.DataFrame, pre, cultures: list[int], seed: int = 0,
             model_seed: int | None = None, holdout: int | None = None,
             use_calib: bool = False,  # v5 (kalibrasi per kultur) kalah TSTR, 4 Nov
             pair_own: bool = True, resid: str | None = None) -> pd.DataFrame:
    """holdout: pakai model lipatan LOCO (dilatih tanpa kultur itu); residual dari `cultures`.
    resid: "ar" (v4) atau "timevae" (TimeVAE lipatan yang sama, tanpa kultur holdout); None = RESID."""
    ms = seed if model_seed is None else model_seed
    m = load_model(model_path(ms, holdout))
    resid = resid or RESID
    if resid not in ("ar", "timevae"):
        raise ValueError(f"resid harus 'ar' atau 'timevae', bukan {resid!r}")
    tv = load_tvae(tvae_path(ms, holdout)) if resid == "timevae" else None
    sigma = param_sigma(holdout)
    train = [k for k in cfg["splits"]["train"] if k != holdout]
    deltas = calib_deltas(m) if use_calib else None
    if deltas is not None:
        train = [k for k in train if k in deltas]
    ar = fit_residual_ar(m, df, train, deltas)
    rng = np.random.default_rng(seed)
    daftar = base.load_daftar(cfg)
    blocks, clip_n, n = [], np.zeros(4), 0
    # satu kultur sumber per sintetis: pola PARAMS + offset DO dari kultur yang sama (diacak)
    src = np.resize(rng.permutation(len(train)), len(cultures))
    if deltas is not None and pair_own:  # pola kultur sendiri: pola terkalibrasi terikat input kultur itu
        src = [train.index(k) if k in train else j for k, j in zip(sorted(cultures), src)]
    for k, j in zip(sorted(cultures), src):
        ref = base.rows_for_cultures(df, [k]).sort_values("timestamp").reset_index(drop=True)
        scen, traj = generate_culture(m, sigma, ar, ref, k, rng, ar["do_offs"][j],
                                      None if deltas is None else deltas[train[j]], tv)
        clip_n += (traj < 0).sum(0); n += len(traj)
        traj = traj.clip(min=0)
        scen = features.attach_conditions(scen, daftar, cfg)     # pump*_cum/_active ikut dosing baru
        values = scen[pre.generated].to_numpy(float)
        for j, col in enumerate(H.STATES):
            values[:, pre.generated.index(col)] = traj[:, j]
        blocks.append(base.assemble_synthetic(cfg, scen, values, pre))
    out = pd.concat(blocks, ignore_index=True)
    out.attrs["clip_report"] = {c: float(v / n) for c, v in zip(H.STATES, clip_n)}
    return out


def selfcheck(cfg, df, pre):
    rng = np.random.default_rng(0)
    k = cfg["splits"]["train"][0]
    ref = base.rows_for_cultures(df, [k]).sort_values("timestamp").reset_index(drop=True)
    scen = vary_dosing(ref, rng)
    for p in PUMPS:
        tot0, tot1 = ref[p].fillna(0).sum(), scen[p].sum()
        assert tot0 * (1 - VOL_J) - 1e-6 <= tot1 <= tot0 * (1 + VOL_J) + 1e-6, (p, tot0, tot1)
    synth = generate(cfg, df, pre, [k], seed=0)
    assert len(synth) == len(ref), (len(synth), len(ref))
    S = synth[H.STATES].to_numpy(float)
    assert np.isfinite(S).all() and (S >= 0).all(), "state sintetis harus hingga & non-negatif"
    real = ref[H.STATES].to_numpy(float)
    assert not np.allclose(S, real), "sintetis tidak boleh salinan data nyata"
    print("self-check OK; clip:", synth.attrs["clip_report"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="self-check saja")
    ap.add_argument("--model-seed", type=int, default=None,
                    help="pakai satu bobot untuk semua seed (default: bobot seed yang sama)")
    args = ap.parse_args()
    cfg, df, _ = base.load_prepared()
    pre = base.load_artifact_preprocessor()
    train = list(cfg["splits"]["train"])
    if args.quick:
        selfcheck(cfg, df, pre)
        return
    real = base.rows_for_cultures(df, train)
    gen = features.generated_columns(cfg)
    rows = []
    for seed in cfg["seeds"]:
        ms = args.model_seed if args.model_seed is not None else seed
        if not os.path.exists(model_path(ms)):
            print(f"lewati seed {seed}: {model_path(ms)} belum ada")
            continue
        synth = generate(cfg, df, pre, train, seed=seed, model_seed=ms)
        base.save_frame_npz(os.path.join(base.OUTPUTS_DIR, f"synth_hybrid_seed{seed}.npz"), synth)
        qm = base.quick_metrics(real, synth, gen)
        qm["seed"] = seed
        rows.append(qm)
        print(f"seed {seed}: MAE-mean rata-rata = {qm['mae_mean'].mean():.4f}; "
              f"clip {synth.attrs['clip_report']}")
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(
            os.path.join(base.OUTPUTS_DIR, "quick_hybrid.csv"), index=False)
        print("-> outputs/synth_hybrid_seed*.npz & outputs/quick_hybrid.csv")


if __name__ == "__main__":
    sys.exit(main())

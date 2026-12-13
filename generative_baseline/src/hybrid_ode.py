"""Model hybrid ODE (UDE): neraca massa mekanistik + koreksi NN pada laju tumbuh μ.

Beda dengan ``simulator.py`` (pembangkit ground truth sintetis untuk benchmark),
modul ini **di-fit ke data nyata** per jam. Rumus & daftar kebutuhan:
``docs/KEBUTUHAN_HYBRID_ODE.md`` di root workspace.

Sistem: Chlorella vulgaris + bakteri di POME, reaktor utama 3 L, kedalaman 35 cm.

State  : X = OD680 (AU), S = COD, N = total amonia (TAN), O = DO   [mg/L]
Input  : 2_light, 1_temp_air, 1_ph, Aerator_RU, O_sat(T, P, TDS); dosing 3 pompa
Observasi: sensor 1_nh3 (NH3-N) = total amonia N langsung (dikonfirmasi tim 31 Okt);
         φ·N (NH3 bebas) hanya dipakai di inhibisi dan stripping

    dX/dt = (μ·f_L − k_d)·X,  f_L = max(0, 1 − X/X_max)   [f_L = 1 kecuali --logis]
    dS/dt = −r_S
    dN/dt = −Y_N·μ·X − k_strip·φ·N   [+ k_amm·r_S  bila --amm]
    dO/dt = Y_O·μ·X − k_r·X − Y_OS·r_S + kLa·(O_sat − O)
    μ     = μ_max·f_I(Steele, I_avg)·f_T(CTMI)·f_N(Monod)·f_inh(φ·N) · exp(s·tanh(NN))   [NN hanya --mode ude; s = --nn-scale]
    I_avg = I·(1 − e^(−a))/a,  a = k_par·ln(10)·X·L_cm      (Beer–Lambert, OD680 per cm)
    r_S   = k_S·S/(K_S+S)·O/(K_O+O)      φ = 1/(1+10^(pKa−pH)), pKa = 0.09018 + 2729.92/(T+273.15)
    Dosing v mL (pencampuran, volume tetap/overflow): y ← y·(1−f) + C_in·v/(V+Σv), f = Σv/(V+Σv)
    Opsional (4 Nov): --nh3-ph  observasi NH3 = N + b_pH·(pH − PH_REF)
                      --feed-n  C_in NH3-N cairan dosing = N_feed (ketiga pompa)

Pelatihan memakai jendela pendek (multiple shooting) yang dimulai dari state
teramati; evaluasi memakai rollout penuh dari jam ke-0 tiap kultivasi.
Loss X hanya di titik lab (tiap 24 jam), karena ``od680_estimasi`` = interpolasi PCHIP.

    python -m src.hybrid_ode --mode mech            # mekanistik saja
    python -m src.hybrid_ode --mode ude --amm       # + koreksi NN + amonifikasi
    python -m src.hybrid_ode --quick                # self-check + 2 epoch
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import features as F
from .load import PROJECT_DIR, load_config, load_hourly

STATES = ["od680_estimasi(AU)", "1_cod(mg/L)", "1_nh3(mg/L)", "1_do(mg/L)"]
SHORT = ["X", "COD", "NH3", "DO"]
Q_REF = 0.04  # L/s, laju aerator maksimum di data

# Terkonfirmasi tim (2026-10-28, KEBUTUHAN_HYBRID_ODE.md #2, #3, #6, #7)
V_ML = 3000.0      # volume kerja reaktor utama
# --vol-real (5 Nov, jawaban tim): komposisi awal 500 mL inokulum + 2000 mL POME, sampling 50 mL/hari
V0_REAL_ML = 2500.0
SAMPLING_ML_PER_H = 50.0 / 24
V_MAX_ML = 3000.0  # kapasitas (jawaban tim 28 Okt: 3 L); kelebihan dianggap meluap
C_MOL = 5000.0     # mg/L COD larutan molase
X_INO = 1.2        # AU, OD680 inokulum
DEPTH_CM = 35.0    # kedalaman reaktor

# Pengendali overfit koreksi NN (LOCO 3 seed: OD680 LOCO − in-sample +0,16 dengan s = 1, wd = 0).
# s membatasi koreksi μ ke [e^−s, e^s]; wd = weight decay hanya untuk bobot NN.
NN_SCALE = 0.5
NN_WD = 1e-3

# --------------------------------------------------------------------------- #
# Format: nama -> (nilai awal, batas bawah, batas atas). Bawah == atas -> tetap.
# Dilatih di ruang log antara batas. Sumber nilai: `python -m src.estimasi_params`
# -> outputs/params_data.csv (31 Okt; batas = [min(p10 bootstrap, v/2), max(p90, 2v)]).
# "tebakan": tak teridentifikasi dari data (alasan di CSV), tetap ±1 dekade dari
# tebakan lama sampai ada nilai literatur. Satuan X = AU: yield menyerap AU->massa.
# --------------------------------------------------------------------------- #
PARAMS = {
    # alga: Chlorella vulgaris
    "mu_max": (0.0145, 0.00726, 0.058),  # /jam, data (p95 laju OD680 + k_d); atas ×4 karena f_I·f_T·f_N ≤ 1
    "I_opt": (20.0, 2.0, 200.0),         # lux, tebakan; terhadap I_avg (setelah self-shading)
    "k_par": (1.0, 0.1, 10.0),           # tebakan; atenuasi PAR relatif terhadap absorbansi 680 nm
    "T_min": (10.0, 10.0, 10.0),         # °C, CTMI, tetap
    "T_opt": (30.0, 30.0, 30.0),         # °C, tetap
    "T_max": (40.0, 40.0, 40.0),         # °C, tetap
    "K_N": (5.0, 0.5, 50.0),             # mg/L N, tebakan (TAN jarang < 21 mg/L)
    "K_iA": (20.0, 2.0, 200.0),          # mg/L NH3-N bebas (φ·N), tebakan
    "k_d": (0.00254, 0.00127, 0.00507),  # /jam, data (median laju OD680 negatif)
    "Y_N": (10.0, 1.0, 100.0),           # mg/L N per AU tumbuh, tebakan (neraca N harian tak teridentifikasi)
    "Y_O": (5.0, 0.5, 50.0),             # mg/L O2 per AU tumbuh, tebakan
    "k_r": (0.2, 0.02, 2.0),             # mg/L/jam per AU (respirasi), tebakan
    # bakteri POME (digabung, biomassa bakteri tak diukur)
    "k_S": (217.0, 17.4, 2170.0),        # mg/L/jam; data: k_S/K_S = 0.0109/jam (laju COD orde-1)
    "K_S": (20000.0, 3216.0, 100000.0),  # mg/L; data: > p95 COD 3216 (laju lurus terhadap COD)
    "K_O": (0.5, 0.05, 5.0),             # mg/L, tebakan
    "Y_OS": (0.1, 0.01, 1.0),            # mg O2 per mg COD terurai, tebakan
    "k_amm": (0.02, 0.002, 0.2),         # mg N per mg COD terurai (hanya --amm), tebakan
    # fisika
    "kLa0": (1.0, 0.05, 5.0),           # /jam; DO ≈ 84% jenuh walau aerator tak berefek -> transfer dasar besar (uji tanpa latih 1 Nov: 1.0 terbaik dari 0.2–2)
    "kLa_a": (0.001, 1e-5, 0.003),       # /jam pada Q = Q_REF; data: DO tak naik saat aerator menyala (p90 0.003)
    "k_strip": (0.01, 0.001, 0.1),       # /jam per fraksi NH3 bebas, tebakan
    "X_max": (3.0, 2.0, 10.0),           # AU, kapasitas logistik (hanya --logis); bawah > maks OD680 latih 1,98
}

# Parameter opsional (4 Nov, perbaikan NH3). Hanya ditambahkan ke model bila flag-nya aktif,
# supaya model lama (v4) tetap bisa dimuat. Diagnosis: ODE v4 membuat NH3 turun di hampir semua
# kultur (stripping + pengenceran dosing), padahal NH3 nyata datar/naik dan berkorelasi positif
# dengan pH (Spearman dalam kultur 0,15–0,81 di 12/14 kultur latih).
EXTRA_PARAMS = {
    # --nh3-ph: observasi sensor = N + b_pH·(pH − PH_REF) (pengaruh pH pada sensor NH3-N; dugaan
    # di RANCANGAN_TAHAP2.md). State N tetap total amonia.
    "b_pH": (5.0, 0.1, 100.0),           # mg/L per satuan pH, tebakan
    # --feed-n: konsentrasi NH3-N cairan yang dipompa (ketiga pompa). K10 menerima 4,7 L ke reaktor
    # 3 L tetapi NH3 nyata tetap datar, jadi asumsi cairan dosing bebas N tidak cocok dengan data.
    "N_feed": (10.0, 0.1, 500.0),        # mg/L N, tebakan
    # --mixo (5 Nov): pertumbuhan heterotrof alga pada COD, DIJUMLAHKAN dengan pertumbuhan cahaya
    # (struktur Manhaeghe dkk. 2020, Water Res. 184:116152). Cahaya kita ±15 µmol di permukaan, < 1 µmol
    # rata-rata kolom, di bawah titik kompensasi ±25–30 µmol (Dall'Osto 2019), tetapi alga tetap tumbuh.
    # Atia dkk. 2026 (C. vulgaris, BBM, 27 µmol, molase): μ 0,19–0,27 d⁻¹ vs 0,05 d⁻¹ tanpa molase.
    "mu_H": (0.01, 0.002, 0.06),         # /jam; Atia ±0,01, maks heterotrof Manhaeghe 0,0525
    "K_H": (500.0, 10.0, 20000.0),       # mg/L COD; glukosa ±8 (Manhaeghe), COD POME sebagian lambat urai
    "Y_XS": (2.4e-4, 8e-5, 4.8e-4),      # AU per mg/L COD = (0,1–0,6 g DW/g COD) / 1,2487 g/L per AU / 1000
}
# --mixo: batas I_opt ke rentang literatur (K_I 96 µmol, Kuhfuß 2022; I½ 110 µmol, Dall'Osto 2019);
# 1 µmol ≈ 66,7 lux (1000 lux ≈ 15 µmol, LED putih). Tanpa ini fit memberi I_opt ±0,5 µmol (tidak fisis).
I_OPT_MIXO = (6700.0, 4000.0, 20000.0)
G_DW_PER_AU = 1.2487   # biomassa_estimasi = 1,2487·OD680 + 0,0156 (README dataset)
COD_PER_G_DW = 1.42    # g COD per g biomassa (standar neraca COD)
PH_REF = 9.0  # pH acuan offset sensor (median pH kultur latih 8,4–9,8)


class HybridODE(nn.Module):
    def __init__(self, mode: str = "mech", amm: bool = False, logis: bool = False,
                 nn_scale: float = NN_SCALE, nh3_ph: bool = False, feed_n: bool = False,
                 mixo: bool = False):
        super().__init__()
        self.amm, self.logis, self.nn_scale = amm, logis, nn_scale
        self.nh3_ph, self.feed_n, self.mixo = nh3_ph, feed_n, mixo
        spec = dict(PARAMS)
        if nh3_ph:
            spec["b_pH"] = EXTRA_PARAMS["b_pH"]
        if feed_n:
            spec["N_feed"] = EXTRA_PARAMS["N_feed"]
        if mixo:
            spec["I_opt"] = I_OPT_MIXO
            for k in ("mu_H", "K_H", "Y_XS"):
                spec[k] = EXTRA_PARAMS[k]
        self.names = list(spec)
        init, lo, hi = (torch.tensor([spec[k][i] for k in self.names]).log() for i in range(3))
        assert ((lo <= init) & (init <= hi)).all(), "nilai awal PARAMS harus di dalam batas"
        self.register_buffer("lo", lo)
        self.register_buffer("hi", hi)
        frac = torch.where(hi > lo, (init - lo) / (hi - lo).clamp(min=1e-12), torch.full_like(lo, 0.5))
        self.raw = nn.Parameter(torch.logit(frac.clamp(1e-4, 1 - 1e-4)))
        self.nn = None
        if mode == "ude":
            self.nn = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 16),
                                    nn.Tanh(), nn.Linear(16, 1))
            nn.init.zeros_(self.nn[-1].weight)   # mulai identik dengan mekanistik
            nn.init.zeros_(self.nn[-1].bias)

    def params(self) -> dict:
        v = torch.exp(self.lo + (self.hi - self.lo) * torch.sigmoid(self.raw))
        return dict(zip(self.names, v))

    def rhs(self, y, u, p):
        X, S, N, O = y.clamp(min=0).unbind(-1)
        I, T, pH, Q, Osat = u.unbind(-1)
        a = (p["k_par"] * np.log(10) * X * DEPTH_CM).clamp(min=1e-6)
        I = I * -torch.expm1(-a) / a                      # I_avg di kolom air
        f_I = (I / p["I_opt"]) * torch.exp(1 - I / p["I_opt"])
        tmin, topt, tmax = p["T_min"], p["T_opt"], p["T_max"]
        ctmi = ((T - tmax) * (T - tmin) ** 2 /
                ((topt - tmin) * ((topt - tmin) * (T - topt)
                                  - (topt - tmax) * (topt + tmin - 2 * T))))
        f_T = torch.where((T > tmin) & (T < tmax), ctmi, torch.zeros_like(T))
        phi = free_fraction(T, pH)
        mu = (p["mu_max"] * f_I * f_T * N / (p["K_N"] + N)
              * p["K_iA"] / (p["K_iA"] + phi * N))
        if self.nn is not None:
            feat = torch.stack([I / 1000, (T - 30) / 5, N / 50, pH - 9], -1)
            mu = mu * torch.exp(self.nn_scale * torch.tanh(self.nn(feat).squeeze(-1)))
        r_S = p["k_S"] * S / (p["K_S"] + S) * O / (p["K_O"] + O)
        kLa = p["kLa0"] + p["kLa_a"] * Q / Q_REF
        if self.logis:
            mu = mu * (1 - X / p["X_max"]).clamp(min=0)
        dX = (mu - p["k_d"]) * X
        dS = -r_S
        dN = -p["Y_N"] * mu * X - p["k_strip"] * phi * N
        if self.amm:
            dN = dN + p["k_amm"] * r_S
        dO = p["Y_O"] * mu * X - p["k_r"] * X - p["Y_OS"] * r_S + kLa * (Osat - O)
        if self.mixo:
            # alga heterotrof: tumbuh dari COD (aerob), COD terpakai = pertumbuhan / yield,
            # O2 terpakai = bagian COD yang tidak menjadi biomassa (neraca COD)
            g_H = p["mu_H"] * S / (p["K_H"] + S) * O / (p["K_O"] + O) * X
            uptake = g_H / p["Y_XS"]
            dX = dX + g_H
            dS = dS - uptake
            dO = dO - (1 - COD_PER_G_DW * G_DW_PER_AU * 1000 * p["Y_XS"]) * uptake
        return torch.stack([dX, dS, dN, dO], -1)

    def forward(self, y0, u, imp):
        """y0 (B,4) observasi awal, u (B,L,5), imp (B,L,3) mL -> lintasan observasi (B,L,4); RK4, dt = 1 jam.

        Tanpa --nh3-ph observasi = state. Dengan --nh3-ph, NH3 teramati = N + b_pH·(pH − PH_REF):
        y0 dibalik ke state N, lalu tiap jam state diubah lagi ke observasi."""
        p = self.params()
        off = (lambda h: p["b_pH"] * (u[:, h, 2] - PH_REF)) if self.nh3_ph else (lambda h: 0.0)
        n_feed = p["N_feed"] if self.feed_n else 0.0

        def obs(y, h):
            if not self.nh3_ph:
                return y
            return torch.stack([y[:, 0], y[:, 1], y[:, 2] + off(h), y[:, 3]], -1)

        y = y0
        if self.nh3_ph:
            y = torch.stack([y0[:, 0], y0[:, 1], (y0[:, 2] - off(0)).clamp(min=0), y0[:, 3]], -1)
        out = [obs(y, 0)]
        for h in range(u.shape[1] - 1):
            # dosing selama jam h terlihat di jam h+1; DO stok dianggap sama dengan reaktor
            v_bic, v_mol, v_ino = imp[:, h].unbind(-1)
            tot = V_ML + v_bic + v_mol + v_ino
            keep = V_ML / tot
            y = torch.stack([y[:, 0] * keep + X_INO * v_ino / tot,
                             y[:, 1] * keep + C_MOL * v_mol / tot,
                             y[:, 2] * keep + n_feed * (tot - V_ML) / tot, y[:, 3]], -1)
            uh = u[:, h]
            k1 = self.rhs(y, uh, p)
            k2 = self.rhs(y + 0.5 * k1, uh, p)
            k3 = self.rhs(y + 0.5 * k2, uh, p)
            k4 = self.rhs(y + k3, uh, p)
            y = (y + (k1 + 2 * k2 + 2 * k3 + k4) / 6).clamp(min=0)
            out.append(obs(y, h + 1))
        return torch.stack(out, 1)


def model_tag(mode, amm, logis, nn_scale, wd, seed, nh3_ph=False, feed_n=False, light_fix=False,
              no_dosing=False, mixo=False, vol_real=False) -> str:
    """<mode>[_amm][_mixo][_logis][_nph][_nfeed][_lfix][_nodose][_vol][_s<s>_wd<wd>]_seed<k>; varian NN hanya bila beda dari lama (s=1, wd=0)."""
    t = (mode + ("_amm" if amm else "") + ("_mixo" if mixo else "") + ("_logis" if logis else "")
         + ("_nph" if nh3_ph else "") + ("_nfeed" if feed_n else "") + ("_lfix" if light_fix else "")
         + ("_nodose" if no_dosing else "") + ("_vol" if vol_real else ""))
    if mode == "ude" and (nn_scale, wd) != (1.0, 0.0):
        t += f"_s{nn_scale:g}_wd{wd:g}"
    return f"{t}_seed{seed}"


def free_fraction(T, pH):
    """Fraksi NH3 bebas dari total amonia (Emerson dkk. 1975, pKa = 0.09018 + 2729.92/T)."""
    pKa = 0.09018 + 2729.92 / (T + 273.15)
    return 1 / (1 + 10 ** (pKa - pH))


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
# Median 2_light / 1_irradiance pada kultur latih saat keduanya hidup (5 Nov; K1–K9 189–192).
LUX_PER_WM2 = 190.0


def light_lux(g: pd.DataFrame) -> np.ndarray:
    """2_light, dengan jam sensor mati diganti LUX_PER_WM2·irradiance.

    K13 hari 0–12: 2_light 0–24 lux padahal lampu menyala (PWM 86–90%) dan irradiance
    normal (±4,2 W/m² ≈ 800 lux). Jam dianggap mati bila 2_light < 50% nilai dari irradiance
    dan irradiance menyala; jam gelap sungguhan (irradiance ≈ 0) tidak diubah."""
    lux = g["2_light(Lux)"].to_numpy(float)
    est = LUX_PER_WM2 * g["1_irradiance(W/m2)"].to_numpy(float)
    dead = (lux < 0.5 * est) & (est > 0.5 * LUX_PER_WM2)
    return np.where(dead, est, lux)


def volume_ml(imp: np.ndarray) -> np.ndarray:
    """Volume reaktor tiap jam (mL): mulai V0_REAL_ML, + dosing (dibatasi V_MAX_ML), − sampling 50 mL/hari."""
    v = np.empty(len(imp))
    cur = V0_REAL_ML
    for h in range(len(imp)):
        v[h] = cur
        cur = min(cur + imp[h].sum(), V_MAX_ML) - SAMPLING_ML_PER_H
    return v


def culture_arrays(df: pd.DataFrame, k: int, fix_light: bool = False, dosing: bool = True,
                   real_volume: bool = False):
    """fix_light: perbaiki 2_light yang mati (light_lux). Default False = input v4 apa adanya.
    real_volume: pencampuran dosing pada volume nyata (volume_ml) alih-alih V_ML tetap.
    dosing=False: abaikan log pompa (imp = 0). Uji per menit 5 Nov: dosing besar di log tidak
    meninggalkan jejak di COD/TDS (K1 280 mL molase: harap +343 mg/L, teramati +2)."""
    g = df[df["kultivasi"] == k].sort_values("timestamp")
    T = g["1_temp_air(C)"].to_numpy(float)
    osat = F.do_saturation_mgL(T, g["2_pressure(hPa)"].to_numpy(float),
                               F.salinity_from_tds(g["1_tds(ppm)"].to_numpy(float)))
    light = light_lux(g) if fix_light else g["2_light(Lux)"].to_numpy(float)
    u = np.column_stack([light, T, g["1_ph"], g["Aerator_RU (L/s)"], osat])
    imp = g[["Pump1_NaHCO3 (mL)", "Pump2_Molase (mL)", "Pump3_Microalgae (mL)"]].to_numpy(float)
    if not dosing:
        imp = np.zeros_like(imp)
    if real_volume:
        # forward mencampur dengan V_ML tetap; dengan v' = v·V_ML/V(t) hasilnya sama persis dengan
        # pencampuran pada volume nyata V(t): V/(V+Σv) dan C_in·v/(V+Σv)
        imp = imp * (V_ML / volume_ml(imp))[:, None]
    y = g[STATES].to_numpy(float)
    return [torch.tensor(a, dtype=torch.float32) for a in (y, u, imp)]


def windows(arrs, W: int):
    """Potong jendela panjang W, mulai tiap 24 jam (jadi jam relatif 0 = titik lab)."""
    ys, us, ims = [], [], []
    for y, u, imp in arrs:
        for s in range(0, len(y) - W + 1, 24):
            ys.append(y[s:s + W]); us.append(u[s:s + W]); ims.append(imp[s:s + W])
    return torch.stack(ys), torch.stack(us), torch.stack(ims)


def lab_mask(L: int, start: int = 0) -> torch.Tensor:
    # shortcut: titik lab dianggap jam ke-24k sejak baris pertama (H0); ganti dengan
    # timestamp lab dari load_lab bila titik lab tak tepat tiap 24 jam.
    return (torch.arange(start, start + L) % 24) == 0


def loss_fn(pred, obs, scale):
    err = ((pred - obs) / scale) ** 2                      # (B,L,4)
    m = lab_mask(obs.shape[1])
    return torch.stack([err[:, m, 0].mean()] + [err[..., j].mean() for j in (1, 2, 3)]).mean()


# --------------------------------------------------------------------------- #
# Latih & evaluasi
# --------------------------------------------------------------------------- #
def train(model, arrs, scale, epochs: int, W: int, lr: float, log_every: int = 25, wd: float = NN_WD):
    y, u, imp = windows(arrs, W)
    groups = [{"params": [model.raw], "weight_decay": 0.0}]   # parameter fisika tidak dihukum
    if model.nn is not None:
        groups.append({"params": model.nn.parameters(), "weight_decay": wd})
    opt = torch.optim.AdamW(groups, lr=lr)
    for ep in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(y[:, 0], u, imp), y, scale)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss tidak hingga di epoch {ep}; turunkan --lr")
        loss.backward()
        opt.step()
        if ep % log_every == 0 or ep == epochs - 1:
            print(f"epoch {ep:4d}  loss {loss.item():.4f}")
    return model


@torch.no_grad()
def evaluate(model, cfg, arrs_by_k: dict, scale) -> pd.DataFrame:
    rows = []
    for k, (y, u, imp) in arrs_by_k.items():
        pred = model(y[None, 0], u[None], imp[None])[0]
        split = "train" if k in cfg["splits"]["train"] else "ood"
        for j, name in enumerate(SHORT):
            m = lab_mask(len(y)) if j == 0 else torch.ones(len(y), dtype=torch.bool)
            rmse = torch.sqrt(((pred[m, j] - y[m, j]) ** 2).mean()).item()
            rows.append({"kultivasi": k, "split": split, "state": name,
                         "rmse": rmse, "nrmse": rmse / scale[j].item()})
    return pd.DataFrame(rows)


def selfcheck(arrs):
    y, u, imp = windows(arrs[:2], 48)
    torch.manual_seed(0)
    mech, ude = HybridODE("mech"), HybridODE("ude")
    for k, v in mech.params().items():
        assert abs(v.item() / PARAMS[k][0] - 1) < 1e-3, f"params() awal harus = PARAMS[{k}]"
    y0 = y[:, 0]
    a, b = mech(y0, u, imp), ude(y0, u, imp)
    assert torch.allclose(a, b), "UDE dengan NN nol harus identik dengan mekanistik"
    assert torch.isfinite(a).all() and (a >= 0).all(), "lintasan harus hingga & non-negatif"
    # dosing murni (tanpa kinetika): 300 mL molase ke COD 0 -> 5000·300/3300
    m = HybridODE("mech")
    z = torch.zeros(1, 2, 5)
    imp1 = torch.tensor([[[0.0, 300.0, 0.0], [0.0, 0.0, 0.0]]])
    s = m(torch.tensor([[0.0, 0.0, 0.0, 0.0]]), z, imp1)[0, 1, 1].item()
    assert abs(s - C_MOL * 300 / 3300) < 1e-2, s
    # logistik: tanpa pertumbuhan saat X = X_max
    lg = HybridODE("mech", logis=True)
    xm = lg.params()["X_max"]
    y1 = torch.tensor([[xm.item(), 100.0, 50.0, 6.0]])
    u1 = torch.tensor([[1000.0, 30.0, 8.0, 0.0, 7.5]])
    assert abs(lg.rhs(y1, u1, lg.params())[0, 0].item() + lg.params()["k_d"].item() * xm.item()) < 1e-5
    # --feed-n: dosing murni 300 mL ke N = 0 -> N_feed·300/3300
    fn = HybridODE("mech", feed_n=True)
    n = fn(torch.tensor([[0.0, 0.0, 0.0, 0.0]]), z, imp1)[0, 1, 2].item()
    assert abs(n - fn.params()["N_feed"].item() * 300 / 3300) < 1e-3, n
    # --nh3-ph: observasi awal dikembalikan apa adanya; tanpa kinetika & dosing offset ikut pH
    ph = HybridODE("mech", nh3_ph=True)
    assert torch.isfinite(ph(y0, u, imp)).all()
    big = y0.clone(); big[:, 2] = 500.0  # cukup besar agar N laten tak terpotong di 0
    assert torch.allclose(ph(big, u, imp)[:, 0, 2], big[:, 2], atol=1e-3), "y0 harus kembali apa adanya"
    # --mixo: dalam gelap, pertumbuhan bersih + kematian dibayar COD sebesar pertumbuhan / yield
    mx = HybridODE("mech", mixo=True); pm = mx.params()
    yd = torch.tensor([[1.0, 1000.0, 50.0, 6.0]]); ud = torch.tensor([[0.0, 30.0, 8.5, 0.0, 7.5]])
    r = mx.rhs(yd, ud, pm)[0]
    r_S = pm["k_S"] * 1000 / (pm["K_S"] + 1000) * 6 / (pm["K_O"] + 6)
    g_H = r[0] + pm["k_d"] * 1.0
    assert g_H > 0, "alga harus tumbuh dari COD dalam gelap"
    assert abs((r[1] + r_S) + g_H / pm["Y_XS"]) < 1e-3, "neraca COD mixo"
    print("self-check OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mech", "ude"], default="mech")
    ap.add_argument("--amm", action="store_true", help="tambah suku amonifikasi")
    ap.add_argument("--logis", action="store_true", help="tambah batas logistik X_max")
    ap.add_argument("--nh3-ph", action="store_true", help="observasi NH3 = N + b_pH·(pH − PH_REF)")
    ap.add_argument("--feed-n", action="store_true", help="cairan dosing membawa NH3-N (N_feed)")
    ap.add_argument("--light-fix", action="store_true", help="ganti 2_light yang mati dengan irradiance (K13)")
    ap.add_argument("--no-dosing", action="store_true", help="abaikan log pompa (tidak ada pencampuran dosing)")
    ap.add_argument("--mixo", action="store_true", help="alga juga tumbuh heterotrof dari COD; I_opt dibatasi literatur")
    ap.add_argument("--vol-real", action="store_true", help="volume nyata: 2,5 L awal, +dosing (maks 3 L), −50 mL/hari")
    ap.add_argument("--nn-scale", type=float, default=NN_SCALE, help="batas koreksi NN: μ·e^[−s, s]")
    ap.add_argument("--wd", type=float, default=NN_WD, help="weight decay bobot NN")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--window", type=int, default=72, help="jam per jendela latih")
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="self-check + 2 epoch, tanpa tulis output")
    ap.add_argument("--holdout", type=int, default=None,
                    help="LOCO: latih tanpa kultur ini -> outputs/hybrid_loco/<tag>_ho<k>.pt saja")
    args = ap.parse_args()
    os.makedirs(os.path.join(PROJECT_DIR, "outputs"), exist_ok=True)

    torch.manual_seed(args.seed)
    cfg = load_config()
    df = load_hourly(cfg)
    all_k = sorted(cfg["splits"]["train"] + cfg["splits"]["ood"])
    arrs_by_k = {k: culture_arrays(df, k, args.light_fix, not args.no_dosing, args.vol_real) for k in all_k}
    train_arrs = [arrs_by_k[k] for k in cfg["splits"]["train"] if k != args.holdout]
    scale = torch.cat([a[0] for a in train_arrs]).std(0)

    if args.quick:
        selfcheck(train_arrs)
        args.epochs = 2
    model = train(HybridODE(args.mode, args.amm, args.logis, args.nn_scale, args.nh3_ph, args.feed_n, args.mixo),
                  train_arrs, scale,
                  args.epochs, args.window, args.lr, wd=args.wd)
    res = evaluate(model, cfg, arrs_by_k, scale)
    print(res.groupby(["split", "state"])["nrmse"].mean().unstack().round(3))
    print({k: round(v.item(), 5) for k, v in model.params().items()})
    if args.quick:
        return

    tag = model_tag(args.mode, args.amm, args.logis, args.nn_scale, args.wd, args.seed,
                    args.nh3_ph, args.feed_n, args.light_fix, args.no_dosing, args.mixo, args.vol_real)
    if args.holdout is not None:  # model per lipatan TSTR: metrik in-sample tak dicatat
        d = os.path.join(PROJECT_DIR, "outputs", "hybrid_loco"); os.makedirs(d, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(d, f"hybrid_ode_{tag}_ho{args.holdout}.pt"))
        return
    res.insert(0, "model", tag)
    out = os.path.join(PROJECT_DIR, "outputs", "hybrid_ode_metrics.csv")
    if os.path.exists(out):
        old = pd.read_csv(out)
        res = pd.concat([old[old["model"] != tag], res], ignore_index=True)
    res.to_csv(out, index=False)
    torch.save(model.state_dict(), os.path.join(PROJECT_DIR, "outputs", f"hybrid_ode_{tag}.pt"))
    print("tersimpan:", out)


if __name__ == "__main__":
    main()

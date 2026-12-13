"""Simulator mekanistik ringkas (kebenaran dasar) untuk uji non-melingkar.

Menghasilkan lintasan **terkait** untuk 4 state inti kultivasi mikroalga pada
POME — biomassa (proxy OD680), **COD**, **NH3**, dan **DO** — dari ODE
terkopel dengan aktuator u(t) (molase, NaHCO3, aerator, lampu, suhu).

Pembangkit kebenaran memakai kinetika **Haldane** (ada suku inhibisi substrat).
``src/benchmark_sim.py`` membandingkan dua **bentuk kinetika** (Monod vs Haldane)
yang **keduanya dikalibrasi** ke lintasan ``observed`` lebih dulu (*system
identification*, hanya memakai data yang tersedia bagi praktisi) supaya
perbandingannya adil: yang berbeda hanya bentuk ``f_s`` (suku inhibisi), bukan
keberuntungan parameter. ``fit_params`` melakukan kalibrasi itu, dan
``simulate_fast`` (RK4 langkah-tetap) adalah integrator cepat di dalamnya.

State:
  X   biomassa (proxy AU)
  S   COD (mg/L)
  N   NH3 (mg/L)
  DO  oksigen terlarut (mg/L)
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

STATES = ["biomassa_estimasi(g/L)", "1_cod(mg/L)", "1_nh3(mg/L)", "1_do(mg/L)"]
SHORT = ["X", "COD", "NH3", "DO"]
DOSAT = 7.5

# Rentang prior log-uniform per parameter. Dipakai oleh sampling kebenaran MAUPUN
# oleh kalibrasi (batas bawah/atas fit), jadi kedua peran selalu konsisten.
PARAM_RANGES = {
    "mu_max": (0.04, 0.15),      # /jam
    "Ks": (80.0, 400.0),         # mg/L (COD)
    "Ki": (200.0, 1500.0),       # inhibisi substrat (Haldane)
    "Kn": (1.0, 8.0),            # mg/L (NH3)
    "kd": (0.004, 0.02),         # /jam
    "Yxs": (0.15, 0.45),
    "Yxn": (3.0, 6.0),
    "kstrip": (0.001, 0.02),     # /jam (NH3, fungsi pH)
    "kLa": (0.05, 0.30),         # /jam
    "resp": (0.01, 0.05),        # mg/L/jam per unit X
    "alpha": (0.05, 0.25),       # fotosintesis per unit X per jam
}
# Parameter yang dikalibrasi ke `observed`; sisanya diambil nilai tengah log-prior.
FIT_PARAMS = ["mu_max", "Ks", "Ki", "kd", "Yxs", "Yxn", "kLa", "alpha"]


# --------------------------------------------------------------------------- #
# Parameter (sebaran populasi) & jadwal aktuator
# --------------------------------------------------------------------------- #
def sample_params(rng: np.random.Generator, kinetic: str = "haldane") -> dict:
    """Parameter per siklus dari sebaran log-uniform (literatur, orde besaran)."""
    p = {k: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
         for k, (lo, hi) in PARAM_RANGES.items()}
    p["kinetic"] = kinetic
    return p


def prior_median() -> dict:
    """Nilai tengah log-prior tiap parameter (untuk parameter tak-dikalibrasi)."""
    return {k: float(np.sqrt(lo * hi)) for k, (lo, hi) in PARAM_RANGES.items()}


def actuator_schedule(rng: np.random.Generator, hours: int) -> dict:
    """u(t): molase (mL/h), NaHCO3, aerator, lampu PWM, suhu, cahaya."""
    h = np.arange(hours)
    # lampu: siklus terang-gelap 24 jam, PWM dasar 30-100
    pwm = 60 + 30 * np.sin(2 * np.pi * (h % 24 - 6) / 24.0)
    pwm = np.clip(pwm, 0, 100)
    aer = np.full(hours, rng.uniform(0.2, 0.6))
    mol = np.zeros(hours)
    for _ in range(rng.integers(2, 7)):        # beberapa event dosing molase
        t0 = int(rng.integers(0, hours))
        mol[t0] = rng.uniform(200, 900)        # mg/L ditambahkan (setara mL/V)
    nahco3 = np.zeros(hours)
    for _ in range(rng.integers(1, 5)):
        nahco3[int(rng.integers(0, hours))] = rng.uniform(50, 400)
    temp = 26 + 3 * np.sin(2 * np.pi * (h % 24) / 24.0) + rng.normal(0, 0.3, hours)
    return {"pwm": pwm, "aer": aer, "molase": mol, "nahco3": nahco3, "temp": temp}


# --------------------------------------------------------------------------- #
# ODE
# --------------------------------------------------------------------------- #
def simulate(params: dict, u: dict, x0, hours: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    t = np.arange(hours, dtype=float)
    light = u["pwm"] / 100.0
    mol = u["molase"]
    temp = u["temp"]

    def mu_t(i, S, N):
        f_s = S / (params["Ks"] + S) if params["kinetic"] == "monod" \
            else S / (params["Ks"] + S + S * S / params["Ki"])
        f_n = N / (params["Kn"] + N)
        f_l = light[min(i, len(light) - 1)]
        f_T = np.clip(1.0 - 0.02 * abs(temp[min(i, len(temp) - 1)] - 28.0), 0.1, 1.2)
        return params["mu_max"] * f_s * f_n * f_l * f_T

    def rhs(i, y):
        X, S, N, DO = np.clip(y, 0, None)
        m = mu_t(i, S, N)
        dX = m * X - params["kd"] * X
        dS = -m * X / params["Yxs"] + (mol[i] if i < len(mol) else 0.0)
        strip = params["kstrip"] * (1.0 + (7.5 - 8.0) ** 2)   # sederhana, fungsi pH~8
        dN = -m * X / params["Yxn"] - strip * N
        dDO = (params["alpha"] * m * X - params["resp"] * X
               - params["kLa"] * (DO - DOSAT))
        return [dX, dS, dN, dDO]

    y = np.asarray(x0, dtype=float)
    out = np.zeros((hours, 4))
    out[0] = y
    for i in range(hours - 1):
        sol = solve_ivp(lambda _t, yy: rhs(i, yy), [0, 1], y,
                        method="RK45", rtol=1e-3, atol=1e-3)
        y = np.clip(sol.y[:, -1], [0, 0, 0, 0], None)
        y[3] = min(y[3], DOSAT * 1.3)
        out[i + 1] = y
    return {"t": t, **{s: out[:, j] for j, s in enumerate(SHORT)}, "params": params}


def simulate_fast(params: dict, u: dict, x0, hours: int, dt: float = 1.0) -> dict:
    """Integrator RK4 langkah-tetap — versi cepat untuk **kalibrasi**.

    Meniru ``simulate`` (klip state >= 0, batas DO) tetapi tanpa overhead
    ``solve_ivp`` agar ratusan evaluasi dalam ``fit_params`` tetap wajar.
    Kalibrasi memakai versi ini; **penilaian akhir** tetap memakai ``simulate``.
    """
    n = max(1, int(round(1.0 / dt)))
    light = u["pwm"] / 100.0
    mol = u["molase"]
    temp = u["temp"]
    L = len(light)

    def rhs(i, y):
        X, S, N, DO = np.clip(y, 0, None)
        f_s = S / (params["Ks"] + S) if params["kinetic"] == "monod" \
            else S / (params["Ks"] + S + S * S / params["Ki"])
        f_n = N / (params["Kn"] + N)
        f_l = light[min(i, L - 1)]
        f_T = np.clip(1.0 - 0.02 * abs(temp[min(i, L - 1)] - 28.0), 0.1, 1.2)
        m = params["mu_max"] * f_s * f_n * f_l * f_T
        strip = params["kstrip"] * (1.0 + (7.5 - 8.0) ** 2)
        return np.array([
            m * X - params["kd"] * X,
            -m * X / params["Yxs"] + (mol[i] if i < len(mol) else 0.0),
            -m * X / params["Yxn"] - strip * N,
            params["alpha"] * m * X - params["resp"] * X - params["kLa"] * (DO - DOSAT),
        ], dtype=float)

    y = np.clip(np.asarray(x0, dtype=float), 0, None)
    out = np.zeros((hours, 4))
    out[0] = y
    for i in range(hours - 1):
        for _ in range(n):
            k1 = rhs(i, y)
            k2 = rhs(i, np.clip(y + 0.5 * dt * k1, 0, None))
            k3 = rhs(i, np.clip(y + 0.5 * dt * k2, 0, None))
            k4 = rhs(i, np.clip(y + dt * k3, 0, None))
            y = np.clip(y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), 0, None)
            y[3] = min(y[3], DOSAT * 1.3)
        out[i + 1] = y
    return {s: out[:, j] for j, s in enumerate(SHORT)}


def fit_params(obs: dict, u: dict, hours: int, x0, kinetic: str = "haldane",
               dt: float = 1.0, max_nfev: int = 80) -> dict:
    """Kalibrasi parameter kinetika ke lintasan ``observed`` (*system identification*).

    Hanya memakai ``observed`` (yang tersedia bagi praktisi), **bukan** kebenaran —
    jadi tidak melingkar. Residual dinormalisasi std tiap state agar keempat skala
    sebanding (X ~ 0.1, COD ~ 1000, NH3 ~ 10, DO ~ 5). Parameter di-fit di ruang
    log dengan batas = ``PARAM_RANGES``; paremeter di luar ``FIT_PARAMS`` diambil
    nilai tengah log-prior. ``Ki`` tidak di-fit untuk Monod (memang tak ada).
    """
    from scipy.optimize import least_squares

    fit = [p for p in FIT_PARAMS if not (p == "Ki" and kinetic == "monod")]
    base = prior_median()
    base["kinetic"] = kinetic
    y_obs = {s: np.asarray(obs[s], dtype=float) for s in SHORT}
    scale = {s: float(np.std(y_obs[s]) + 1e-9) for s in SHORT}

    def residuals(theta):
        p = dict(base)
        for k, v in zip(fit, np.exp(theta)):
            p[k] = float(v)
        sim = simulate_fast(p, u, x0, hours, dt=dt)
        return np.concatenate([(sim[s] - y_obs[s]) / scale[s] for s in SHORT])

    lo = np.log([PARAM_RANGES[p][0] for p in fit])
    hi = np.log([PARAM_RANGES[p][1] for p in fit])
    x_init = np.log([base[p] for p in fit])
    sol = least_squares(residuals, x_init, bounds=(lo, hi), x_scale="jac",
                        max_nfev=max_nfev)
    out = dict(base)
    for k, v in zip(fit, np.exp(sol.x)):
        out[k] = float(v)
    return out


def simulate_cycle(seed: int, hours: int, kinetic: str = "haldane") -> dict:
    rng = np.random.default_rng(seed)
    params = sample_params(rng, kinetic=kinetic)
    u = actuator_schedule(rng, hours)
    x0 = [rng.uniform(0.05, 0.30), rng.uniform(1000, 5000),
          rng.uniform(20, 120), rng.uniform(4, 7)]
    out = simulate(params, u, x0, hours, seed=seed)
    out["u"] = u
    out["x0"] = np.asarray(x0, dtype=float)
    return out


def add_noise(truth: dict, seed: int, phi: float = 0.8, sigma: float = 0.05) -> dict:
    """Sensor noise 5-detik disederhanakan: AR(1) + noise putih (relatif)."""
    rng = np.random.default_rng(seed + 10_000)
    obs = {"t": truth["t"]}
    for s in SHORT:
        x = np.asarray(truth[s], dtype=float)
        e = np.zeros_like(x)
        for i in range(1, len(x)):
            e[i] = phi * e[i - 1] + rng.normal(0, sigma)
        obs[s] = x * (1.0 + e)
    return obs


def truth_matrix(truth: dict) -> np.ndarray:
    return np.column_stack([truth[s] for s in SHORT])

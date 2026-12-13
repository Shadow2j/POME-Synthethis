"""Estimasi PARAMS hybrid ODE langsung dari data, satu proses per estimator.

Saran pembimbing (29 Okt): parameter dianalisis dari data nyata, literatur hanya untuk
sumber rumus dan cek kewajaran. Hasil -> ``outputs/params_data.csv`` (nilai, batas,
metode, atau alasan bila tak teridentifikasi). Nilai yang teridentifikasi dipakai
sebagai nilai awal + batas di ``src/hybrid_ode.py:PARAMS`` (dan salinan notebook LOCO).

Laju dikoreksi pengenceran dosing dengan rumus pencampuran yang sama dengan model.
Hanya 14 kultivasi latih (K3, K15 = OOD). Batas = [min(p10 bootstrap, nilai/2),
max(p90 bootstrap, nilai·2)], bootstrap per kultivasi.

    python -m src.estimasi_params
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from . import features as F
from .hybrid_ode import C_MOL, PARAMS, V_ML, X_INO, free_fraction
from .load import PROJECT_DIR, WORKSPACE, load_config, load_hourly

N_BOOT = 200
# NH3 K1/K8/K9: lonjakan & drift sensor (cek 29–31 Okt); K1–K9 juga perangkat lama (ESP32 U2)
NH3_SKIP = {1, 8, 9}
DOSE = ["Pump1_NaHCO3 (mL)", "Pump2_Molase (mL)", "Pump3_Microalgae (mL)"]
MINUTE_CSV = os.path.join("Data Kultivasi Mikroalga K1-16", "gabungan", "GABUNGAN_sensor_menit.csv")


def culture_frame(g: pd.DataFrame) -> pd.DataFrame:
    """Kolom ringkas per jam + laju terkoreksi pengenceran (per jam)."""
    g = g.sort_values("timestamp").reset_index(drop=True)
    v = g[DOSE].to_numpy(float)
    tot = V_ML + v.sum(1)
    d = pd.DataFrame({
        "X": g["od680_estimasi(AU)"], "S": g["1_cod(mg/L)"], "N": g["1_nh3(mg/L)"], "O": g["1_do(mg/L)"],
        "T": g["1_temp_air(C)"], "pH": g["1_ph"], "keep": V_ML / tot,
        "Sin": C_MOL * v[:, 1] / tot, "Xin": X_INO * v[:, 2] / tot, "dosed": v.sum(1) > 0})
    d["phi"] = free_fraction(d["T"].to_numpy(), d["pH"].to_numpy())
    # laju jam h -> h+1 setelah pencampuran dosing jam h (urutan sama dengan HybridODE.forward)
    dS = d["S"].shift(-1) - (d["S"] * d["keep"] + d["Sin"])
    d["rS"] = (-dS).rolling(5, center=True, min_periods=3).median()   # redam derau sensor COD
    # jam "bersih": tak ada dosing dalam ±2 jam (sensor butuh waktu tercampur)
    d["clean"] = ~d["dosed"].rolling(5, center=True, min_periods=1).max().astype(bool)
    return d


def lab_days(d: pd.DataFrame) -> pd.DataFrame:
    """Per hari lab (tiap 24 jam dari H0): laju tumbuh bersih OD680 & neraca N harian."""
    rows = []
    for a in range(0, len(d) - 24, 24):
        w = d.iloc[a:a + 25]
        X, N, S, Fsum = w["X"].iloc[0], w["N"].iloc[0], w["S"].iloc[0], 0.0
        for h in range(24):                        # campur dosing saja (tanpa kinetika)
            r = w.iloc[h]
            X, N, S = X * r.keep + r.Xin, N * r.keep, S * r.keep + r.Sin
            Fsum += r.phi * r.N                    # ∫ φ·N dt (NH3 bebas)
        rows.append({"net": np.log(w["X"].iloc[24] / X) / 24,     # /jam = μ − k_d
                     "Xmean": w["X"].mean(), "dN": w["N"].iloc[24] - N,
                     "cod_terurai": S - w["S"].iloc[24], "F": Fsum})
    return pd.DataFrame(rows)


def aerator_events(train: list) -> pd.DataFrame:
    """Kejadian aerator menyala (data per menit): kLa tersirat dari kenaikan DO 60–120 menit."""
    m = pd.read_csv(os.path.join(WORKSPACE, MINUTE_CSV), parse_dates=["timestamp"],
                    usecols=["timestamp", "kultivasi", "1_do(mg/L)", "1_temp_air(C)", "Aerator_RU (L/s)"])
    rows = []
    for k, g in m[m.kultivasi.isin(train)].sort_values("timestamp").groupby("kultivasi"):
        g = g.reset_index(drop=True)
        on = (g["Aerator_RU (L/s)"] > 0.01).astype(int).diff()
        do = g["1_do(mg/L)"].to_numpy()
        for i in np.where(on == 1)[0]:
            if i < 30 or i + 120 >= len(g) or (g.timestamp[i + 120] - g.timestamp[i]).total_seconds() > 121 * 60:
                continue
            o0, o1 = do[i - 30:i].mean(), do[i + 60:i + 120].mean()
            D = F.do_saturation_mgL(np.array([g["1_temp_air(C)"][i]]))[0] - o0
            if D > 0.5:                            # cukup jauh dari jenuh agar kenaikan terlihat
                # O(t) = Osat − D·e^(−kLa·t), t ≈ 1,5 jam; kenaikan ≤ 0 -> kLa_a ≈ 0
                rows.append({"k": k, "kla": -np.log(np.clip(1 - (o1 - o0) / D, 1e-3, 1.0)) / 1.5})
    return pd.DataFrame(rows)


def boot(fn, groups: list, rng) -> np.ndarray:
    """fn(list of per-kultivasi frames) -> array nilai; bootstrap kultivasi."""
    out = []
    for _ in range(N_BOOT):
        try:
            out.append(fn([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            continue
    return np.array(out)


def est_growth(days: list) -> np.ndarray:
    net = pd.concat(days)["net"].dropna()
    k_d = -net[net < 0].median()
    return np.array([np.quantile(net, 0.95) + k_d, k_d])   # μ_obs = net + k_d ≤ μ_max (faktor f ≤ 1)


def est_cod(hours: list) -> np.ndarray:
    """Laju penguraian COD per jam vs COD: kemiringan (orde-1) lewat median per bin COD."""
    h = pd.concat(hours)
    h = h[h.clean & h.rS.notna() & (h.S > 0)]
    b = pd.DataFrame({"S": h.S, "r": h.rS}).groupby(pd.qcut(h.S, 15, duplicates="drop"), observed=True).median()
    return np.array([np.sum(b.S * b.r) / np.sum(b.S ** 2)])   # r = k1·S (melalui titik nol)


def est_n(days: list, k_d: float) -> np.ndarray:
    """ΔN harian = −Y_N·∫μX + k_amm·COD terurai − k_strip·∫φN  (NNLS)."""
    d = pd.concat(days).dropna()
    G = np.clip(d.net + k_d, 0, None) * d.Xmean * 24
    return nnls(np.column_stack([-G, d.cod_terurai, -d.F]), d.dN.to_numpy())[0]   # Y_N, k_amm, k_strip


def main():
    cfg = load_config()
    df = load_hourly(cfg)
    train = list(cfg["splits"]["train"])
    hours = {k: culture_frame(df[df.kultivasi == k]) for k in train}
    days = {k: lab_days(hours[k]) for k in train}
    rng = np.random.default_rng(0)
    rows = []

    def add(names, fn, groups, method, n, note=""):
        val, bs = fn(groups), boot(fn, groups, rng)
        for j, name in enumerate(names):
            v = float(val[j])
            p10, p90 = np.quantile(bs[:, j], [0.1, 0.9]) if len(bs) else (np.nan, np.nan)
            ok = np.isfinite(v) and v > 0
            rows.append({"param": name, "nilai": v if ok else np.nan,
                         "lo": min(p10, v / 2) if ok else np.nan, "hi": max(p90, v * 2) if ok else np.nan,
                         "boot_p10": p10, "boot_p90": p90, "n": n, "metode": method,
                         "sumber": "data" if ok else "tidak teridentifikasi", "catatan": note})

    add(["mu_max", "k_d"], est_growth, [days[k] for k in train],
        "laju bersih ln(OD680) antar titik lab harian, terkoreksi inokulum; k_d = median laju negatif, "
        "mu_max = p95 laju + k_d", sum(len(d) for d in days.values()),
        "OD680 = interpolasi lab harian; mu_max batas bawah karena f_I·f_T·f_N ≤ 1")

    allh = pd.concat(hours.values())
    cod_hi = allh.S.quantile(0.95)
    add(["k1_cod"], est_cod, [hours[k] for k in train],
        "kemiringan laju turun COD per jam vs COD (jam tanpa dosing ±2 jam, terkoreksi pengenceran)",
        int(allh.clean.sum()),
        f"laju naik lurus terhadap COD sampai p95 COD = {cod_hi:.0f} mg/L: K_S ≫ COD, hanya k_S/K_S teridentifikasi")

    ev = aerator_events(train)
    ev_groups = [g for _, g in ev.groupby("k")]
    add(["kLa_a"], lambda g: np.array([pd.concat(g)["kla"].median()]), ev_groups,
        "kenaikan DO 60–120 menit setelah aerator menyala (data per menit), O = Osat − D·e^(−kLa·t)", len(ev),
        f"median ΔDO ≈ 0: aerasi tak menggeser DO terukur; {len(ev)} kejadian dari {len(ev_groups)} kultivasi")

    k_d = rows[1]["nilai"]
    nk = [k for k in train if k not in NH3_SKIP]
    add(["Y_N", "k_amm", "k_strip"], lambda g: est_n(g, k_d), [days[k] for k in nk],
        f"regresi NNLS neraca N harian (tanpa K{sorted(NH3_SKIP)}): serapan alga, amonifikasi, stripping φ·N",
        sum(len(days[k]) for k in nk), "TAN harian hampir datar; koefisien 0 = tak terlihat di atas derau sensor")

    light = df[df.kultivasi.isin(train)]["2_light(Lux)"]
    why = {
        "K_S": f"lihat k1_cod: K_S > p95 COD ({cod_hi:.0f} mg/L)",
        "K_N": f"TAN p5 = {allh.N.quantile(.05):.0f} mg/L: Monod(N) dekat 1 di hampir semua jam, kurva tak terlihat",
        "K_iA": "butuh variasi laju tumbuh vs NH3 bebas yang terpisah dari cahaya/COD; belum diuji",
        "I_opt": f"cahaya bervariasi (2_light p10–p90 = {light.quantile(.1):.0f}–{light.quantile(.9):.0f} lux), tapi laju tumbuh hanya harian dan tercampur faktor lain; belum ada estimator",
        "k_par": "sama dengan I_opt",
        "K_O": f"DO p1 = {allh.O.quantile(.01):.2f} mg/L: jarang mendekati K_O",
        "kLa0": "DO hampir konstan dan tak bereaksi pada aerator; neraca DO per jam tak bisa memisahkan suku",
        "Y_O": "sama dengan kLa0", "k_r": "sama dengan kLa0", "Y_OS": "sama dengan kLa0",
        "T_min": "rentang suhu air sempit; tetap", "T_opt": "tetap", "T_max": "tetap",
    }
    for name, note in why.items():
        rows.append({"param": name, "n": 0, "metode": note, "sumber": "tidak teridentifikasi"})

    res = pd.DataFrame(rows).set_index("param")
    res["init_lama"] = [PARAMS[p][0] if p in PARAMS else np.nan for p in res.index]
    out = os.path.join(PROJECT_DIR, "outputs", "params_data.csv")
    res.to_csv(out)
    pd.set_option("display.width", 220)
    print(res[["nilai", "lo", "hi", "boot_p10", "boot_p90", "n", "init_lama", "sumber"]]
          .to_string(float_format=lambda x: f"{x:.4g}"))
    print("tersimpan:", out)


if __name__ == "__main__":
    main()

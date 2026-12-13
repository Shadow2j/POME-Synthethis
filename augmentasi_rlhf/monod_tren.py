"""Langkah 1 Monod-TimeVAE (6 Des 2026): apakah tren Monod (COD & TSS harian) secocok tren median empiris v5k5?

Model (per kelompok pola, label = timevae_similar.PULIH / TIDAK_PULIH, sama dgn tren v5k5):
    X = biomassa ~ TSS (mg/L, logger; OD680 tidak ada di fitur paket_rlhf), S = COD terurai (mg/L)
    mu    = mu_max * S / (Ks + S)
    dX/dt = (mu - kd) * X
    dS/dt = -(mu / Y) * X
    COD   = S + S_inert,  S_inert = f_inert * COD0 (fraksi COD yg tidak terurai)
Nilai awal tiap kultur dari data hari 0 (rata2 hari ke-[0, 1)): X0 = TSS0, S0 = (1 - f_inert) * COD0.
Parameter bersama per kelompok: mu_max, Ks, Y, kd, f_inert (dipasang di log, batas di BATAS). Dosis tidak dimasukkan
(volume log pompa diragukan). Rata2 harian karena COD K1-9 = interpolasi lab harian & tren v5k5 juga harian.

Pembanding (semua dinilai pada rata2 harian nyata hari 1..akhir, LOCO: kultur uji tidak dipakai memasang apa pun selain
nilai awalnya):
  median      : tren v5k5 = median harian kultur lain sekelompok (satuan asli; v5k5 memakai ruang log utk COD -> mirip)
  median_awal : median kultur lain digeser supaya hari 0 = nilai kultur uji (pembanding adil utk Monod yg tahu nilai awal)
  monod       : Monod dgn parameter dipasang di kultur lain sekelompok
  monod_sendiri: Monod dipasang di kultur itu sendiri (batas atas: seberapa cocok BENTUK Monod, bukan prediksi)
Galat = RMSE harian per fitur, juga dibagi sd harian kultur itu (nRMSE) supaya COD & TSS bisa digabung.

Keluaran (menolak menimpa): outputs/monod_tren_2026-12-06_{parameter,per_kultur,ringkasan,kurva}.csv + excels/...xlsx
    python monod_tren.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from jalur_excel import jalur_excel
from timevae_similar import DATASET_PATH, PULIH, TIDAK_PULIH, hari_ke, load_cultures

PRE = os.path.join("outputs", "monod_tren_2026-12-06")
FITUR = ["cod", "tss"]
NAMA_P = ["mu_max", "Ks", "Y", "kd", "f_inert"]
BATAS = {"mu_max": (0.01, 5.0), "Ks": (1.0, 20000.0), "Y": (0.01, 5.0), "kd": (0.0001, 2.0), "f_inert": (0.0, 0.95)}
AWAL = {"mu_max": 0.3, "Ks": 500.0, "Y": 0.5, "kd": 0.05, "f_inert": 0.3}


def harian(df):
    """rata2 harian COD & TSS per hari ke-0, 1, 2, ... (bin [d, d+1))."""
    hk = hari_ke(df)
    d = pd.DataFrame({"hari": np.floor(hk).astype(int), "cod": df.cod.to_numpy(float), "tss": df.tss.to_numpy(float)})
    return d.groupby("hari")[FITUR].mean()


def lintasan(p, cod0, tss0, hari):
    mu_max, Ks, Y, kd, f = p
    s_in = f * cod0

    def f_ode(t, y):
        X, S = max(y[0], 0.0), max(y[1], 0.0)
        mu = mu_max * S / (Ks + S)
        return [(mu - kd) * X, -(mu / Y) * X]

    sol = solve_ivp(f_ode, (0, float(hari.max())), [tss0, (1 - f) * cod0], t_eval=hari.astype(float),
                    method="LSODA", rtol=1e-6, atol=1e-6)
    if not sol.success or sol.y.shape[1] != len(hari):
        return np.full((len(hari), 2), np.nan)
    return np.column_stack([sol.y[1] + s_in, sol.y[0]])          # kolom: cod, tss


def ke_p(theta):
    return np.array([np.exp(t) if n != "f_inert" else 1 / (1 + np.exp(-t)) * BATAS["f_inert"][1]
                     for n, t in zip(NAMA_P, theta)])


def dari_p(p):
    return np.array([np.log(v) if n != "f_inert" else np.log((v / BATAS["f_inert"][1]) / (1 - v / BATAS["f_inert"][1]))
                     for n, v in zip(NAMA_P, p)])


def pasang(H, ids):
    """least squares di rata2 harian (hari >= 1) semua kultur ids; galat tiap fitur dibagi sd harian kultur."""
    def res(theta):
        p = ke_p(theta)
        out = []
        for k in ids:
            h = H[k]
            pred = lintasan(p, h.cod.iloc[0], h.tss.iloc[0], h.index.to_numpy())
            for j, f in enumerate(FITUR):
                sd = max(h[f].std(), 1e-6)
                r = (pred[1:, j] - h[f].to_numpy()[1:]) / sd
                out.append(np.where(np.isfinite(r), r, 10.0))
        return np.concatenate(out)

    lo = dari_p([BATAS[n][0] for n in NAMA_P[:-1]] + [0.001])
    hi = dari_p([BATAS[n][1] for n in NAMA_P[:-1]] + [BATAS["f_inert"][1] - 0.001])
    best = None
    for mulai in ([AWAL[n] for n in NAMA_P], [1.0, 2000.0, 0.3, 0.1, 0.5], [0.1, 100.0, 1.0, 0.02, 0.1]):
        r = least_squares(res, np.clip(dari_p(mulai), lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    return ke_p(best.x), best.cost


def median_tren(H, ids, hari):
    tab = pd.concat([H[k] for k in ids], keys=ids, names=["kultur", "hari"]).groupby("hari").median()
    return np.column_stack([np.interp(hari, tab.index, tab[f]) for f in FITUR])


def main():
    if os.path.exists(jalur_excel(f"{PRE}.xlsx")):
        raise SystemExit(f"Menolak menimpa {jalur_excel(PRE + '.xlsx')}")
    data = load_cultures(DATASET_PATH)
    H = {k: harian(d) for k, d in data.items()}
    grup = {"pulih": [k for k in PULIH if k in H], "tidak_pulih": [k for k in TIDAK_PULIH if k in H]}
    par, rows, kurva = [], [], []
    for g, ids in grup.items():
        p, c = pasang(H, ids)
        par.append({"kelompok": g, "fold": "semua", **dict(zip(NAMA_P, p)), "cost": c, "kultur": ", ".join(f"K{k}" for k in ids)})
        print(g, "semua:", dict(zip(NAMA_P, np.round(p, 4))), flush=True)
        for k in ids:
            lain = [i for i in ids if i != k]
            h = H[k]
            hari = h.index.to_numpy()
            pk, _ = pasang(H, lain)
            ps, _ = pasang(H, [k])
            par.append({"kelompok": g, "fold": f"tanpa K{k}", **dict(zip(NAMA_P, pk))})
            par.append({"kelompok": g, "fold": f"sendiri K{k}", **dict(zip(NAMA_P, ps))})
            med = median_tren(H, lain, hari)
            pred = {"median": med,
                    "median_awal": med - med[0] + h[FITUR].to_numpy()[0],
                    "monod": lintasan(pk, h.cod.iloc[0], h.tss.iloc[0], hari),
                    "monod_sendiri": lintasan(ps, h.cod.iloc[0], h.tss.iloc[0], hari)}
            for m, y in pred.items():
                for j, f in enumerate(FITUR):
                    obs = h[f].to_numpy()
                    e = y[1:, j] - obs[1:]
                    rmse = float(np.sqrt(np.nanmean(e ** 2)))
                    rows.append({"kelompok": g, "kultur": k, "metode": m, "fitur": f, "n_hari": len(obs) - 1,
                                 "rmse": rmse, "nrmse_sd": rmse / max(obs.std(), 1e-6),
                                 "arah_benar": bool(np.sign(y[-1, j] - y[0, j]) == np.sign(obs[-1] - obs[0]))})
                    kurva += [{"kultur": k, "metode": m, "fitur": f, "hari": int(d), "nilai": float(v)}
                              for d, v in zip(hari, y[:, j])]
            for j, f in enumerate(FITUR):
                kurva += [{"kultur": k, "metode": "nyata", "fitur": f, "hari": int(d), "nilai": float(v)}
                          for d, v in zip(hari, h[f].to_numpy())]
            print(f"  K{k} selesai", flush=True)
    P, R, Kv = pd.DataFrame(par), pd.DataFrame(rows), pd.DataFrame(kurva)
    piv = R.pivot_table(index=["kelompok", "kultur", "fitur"], columns="metode", values="nrmse_sd")
    ring = []
    for (g, f), s in R.groupby(["kelompok", "fitur"]):
        q = piv.xs((g, f), level=["kelompok", "fitur"]) if g in piv.index.get_level_values(0) else None
        for m, t in s.groupby("metode"):
            ring.append({"kelompok": g, "fitur": f, "metode": m, "n_kultur": len(t),
                         "median_nrmse": t.nrmse_sd.median(), "median_rmse": t.rmse.median(),
                         "pct_arah_benar": 100 * t.arah_benar.mean(),
                         "n_kultur_monod_lebih_baik": int((q["monod"] < q[m]).sum()) if m != "monod" else np.nan})
    for f, s in R.groupby("fitur"):
        for m, t in s.groupby("metode"):
            ring.append({"kelompok": "semua", "fitur": f, "metode": m, "n_kultur": len(t),
                         "median_nrmse": t.nrmse_sd.median(), "median_rmse": t.rmse.median(),
                         "pct_arah_benar": 100 * t.arah_benar.mean()})
    Rg = pd.DataFrame(ring)
    lembar = {"parameter": P, "per_kultur": R, "ringkasan": Rg, "kurva": Kv}
    for n in lembar:
        if os.path.exists(f"{PRE}_{n}.csv"):
            raise SystemExit(f"Menolak menimpa {PRE}_{n}.csv")
    for n, df in lembar.items():
        df.to_csv(f"{PRE}_{n}.csv", index=False)
    with pd.ExcelWriter(jalur_excel(f"{PRE}.xlsx")) as w:
        pd.DataFrame({"catatan": [l for l in __doc__.splitlines()]}).to_excel(w, sheet_name="Penjelasan", index=False)
        for n, df in lembar.items():
            df.to_excel(w, sheet_name=n, index=False)
    print(Rg.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

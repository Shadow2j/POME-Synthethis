"""SINDy sederhana pada laju yang hilang dari ODE hibrid (4 Nov). Jalankan: python sindy_residual.py

Laju hilang per jam: m_t = y_obs[t+1] - (y_mix[t] + f(y_mix[t], u_t)), y_mix = y_obs[t] setelah dosing,
f = rhs model ude+amm seed 0 (Euler, dt = 1 jam), y_obs dihaluskan median 12 jam.
m_t diregresi ke pustaka suku kandidat (Lasso berstandar, CV per kultur = GroupKFold).
Suku yang terpilih stabil di bootstrap kultur -> kandidat suku fisika baru.
shortcut: Euler + turunan beda hingga dari data halus, kasar; cukup untuk memilih suku, bukan menaksir nilai.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LassoCV
from sklearn.model_selection import GroupKFold

from src.baselines import base, hybrid_gen as G
from src import hybrid_ode as H

cfg, df, _ = base.load_prepared()
m = G.load_model(G.model_path(0)); p = m.params()
rows = []
for k in cfg["splits"]["train"]:
    y, u, imp = H.culture_arrays(df, k)
    ys = pd.DataFrame(y.numpy()).rolling(12, center=True, min_periods=1).median().to_numpy()
    ys = torch.tensor(ys, dtype=torch.float32)
    v_bic, v_mol, v_ino = imp.unbind(-1)
    tot = H.V_ML + v_bic + v_mol + v_ino; keep = H.V_ML / tot
    ymix = torch.stack([ys[:, 0] * keep + H.X_INO * v_ino / tot, ys[:, 1] * keep + H.C_MOL * v_mol / tot,
                        ys[:, 2] * keep, ys[:, 3]], -1)
    with torch.no_grad():
        f = m.rhs(ymix, u, p)
    miss = (ys[1:] - (ymix[:-1] + f[:-1])).numpy()
    X_, S_, N_, O_ = ymix[:-1].clamp(min=0).numpy().T
    I_, T_, pH_, Q_, Os_ = u[:-1].numpy().T
    phi = H.free_fraction(torch.tensor(T_), torch.tensor(pH_)).numpy()
    d = pd.DataFrame({"kultivasi": k, "m_N": miss[:, 2], "m_O": miss[:, 3],
        # kandidat N
        "N": N_, "phi*N": phi * N_, "phi*N*(T-30)": phi * N_ * (T_ - 30), "phi*N*Q": phi * N_ * Q_,
        "N*(pH-9)": N_ * (pH_ - 9), "X*N": X_ * N_, "X": X_, "S": S_, "Q": Q_, "pH-9": pH_ - 9,
        # kandidat O
        "Osat-O": Os_ - O_, "(Osat-O)*Q": (Os_ - O_) * Q_, "X*I/1000": X_ * I_ / 1000, "I/1000": I_ / 1000,
        "O": O_, "X*(T-30)": X_ * (T_ - 30), "S*O": S_ * O_ / 1000})
    rows.append(d)
D = pd.concat(rows, ignore_index=True).dropna()
BLOCK = int(os.environ.get("BLOCK", "1"))  # 24: jumlahkan laju hilang & rata-ratakan suku per blok harian
if BLOCK > 1:
    D["blk"] = D.groupby("kultivasi").cumcount() // BLOCK
    g = D.groupby(["kultivasi", "blk"])
    D = g.mean().reset_index().drop(columns="blk")
    D[["m_N", "m_O"]] = g[["m_N", "m_O"]].sum().to_numpy()
LIB = [c for c in D.columns if c not in ("kultivasi", "m_N", "m_O")]


def sindy(target, data):
    Xs = data[LIB].to_numpy(); mu, sd = Xs.mean(0), Xs.std(0) + 1e-12
    Z = (Xs - mu) / sd; yv = data[target].to_numpy()
    cv = GroupKFold(n_splits=min(5, data.kultivasi.nunique()))
    las = LassoCV(cv=list(cv.split(Z, yv, data.kultivasi)), n_alphas=40, max_iter=5000).fit(Z, yv)
    return las.coef_ / sd, las.score(Z, yv)


rng = np.random.default_rng(0)
for target, keep in [("m_N", D.kultivasi >= G.NH3_NEW_SENSOR), ("m_O", D.kultivasi > 0)]:
    data = D[keep]; coef, r2 = sindy(target, data)
    ks = data.kultivasi.unique(); hits = np.zeros(len(LIB))
    for _ in range(20):  # stabilitas: bootstrap kultur
        b = rng.choice(ks, len(ks)); bd = pd.concat([data[data.kultivasi == x] for x in b])
        bd = bd.assign(kultivasi=np.repeat(np.arange(len(b)), [ (data.kultivasi == x).sum() for x in b]))
        hits += sindy(target, bd)[0] != 0
    out = pd.DataFrame({"suku": LIB, "koef": coef, "terpilih_bootstrap": hits / 20})
    out = out[out.koef != 0].reindex(out.koef.abs().sort_values(ascending=False).index).dropna()
    print(f"\n== {target}  R2 in-sample {r2:.3f}  (n = {len(data)}, sd target {data[target].std():.3f})")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

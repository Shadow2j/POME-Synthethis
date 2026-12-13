"""Langkah 2 Monod-TimeVAE (6 Des 2026): bentuk tren COD/TSS mana yg bisa diidentifikasi? (lanjutan monod_tren.py)

Cara & ukuran sama dgn langkah 1 (monod_tren.py, tidak diubah): rata2 harian COD & TSS 14 kultur, parameter bersama per
kelompok pola (pulih / tidak pulih), LOCO (kultur uji hanya memberi nilai awal hari 0), galat = RMSE harian hari 1..akhir
/ sd harian kultur itu (nRMSE). Bentuk yg dibandingkan:
  a  monod         : Monod penuh 5 parameter (mu_max, Ks, Y, kd, f_inert), COD & TSS terkopel (= langkah 1)
  b  orde1         : COD = f_inert*COD0 + (1-f_inert)*COD0*exp(-k t)  (= Monod bila Ks >> S); TSS = tren median
  c  monod_ks20    : Monod dgn Ks TETAP 20 mg COD/L (heterotrof ASM1: Henze, Gujer, Mino & van Loosdrecht 2000,
                     "Activated Sludge Models ASM1, ASM2, ASM2d and ASM3", IWA Sci. Tech. Report No. 9; dipilih krn
                     langkah 1 menunjukkan COD kemungkinan disisihkan bakteri, bukan alga), COD & TSS terkopel
                     (mu_max, Y, kd, f_inert dipasang). COD >> Ks -> praktis orde-0 thd COD.
  d  orde1_tss     : COD orde-1 (spt b) + TSS terpisah: pulih = logistik X0*q / (1 + (q-1) exp(-r t)) (r, q = K/X0);
                     tidak pulih = peluruhan X0*(a + (1-a) exp(-kd t)) (kd, a)
Pembanding: median (= tren v5k5), median_awal (median digeser ke nilai awal kultur uji).
Tiap bentuk juga dipasang per kultur sendiri (*_sendiri): batas atas kecocokan bentuk + sebaran parameter per kultur
(bahan sampling langkah 3).

Identifiabilitas (lembar identifikasi): per pemasangan, parameter 'menempel batas' bila dlm 1 % rentang (ruang log utk
parameter positif) dari batas; SE relatif dari Jacobian (cov = inv(J'J) * s2, s2 = 2*cost/(n - p)); sebaran per kultur
(median, p10, p90, CV log) dari pemasangan sendiri.

Keluaran (menolak menimpa): outputs/monod_tren_v2_2026-12-06_{parameter,identifikasi,per_kultur,ringkasan,kurva}.csv
+ outputs/excels/monod_tren_v2_2026-12-06.xlsx
    python monod_tren_v2.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import monod_tren as M1
from jalur_excel import jalur_excel
from timevae_similar import DATASET_PATH, PULIH, TIDAK_PULIH, load_cultures

PRE = os.path.join("outputs", "monod_tren_v2_2026-12-06")
KS_PUSTAKA = 20.0
# nama -> (batas bawah, atas, positif? -> dipasang di log)
BATAS = {
    "monod": {**{n: (*M1.BATAS[n], True) for n in ["mu_max", "Ks", "Y", "kd"]}, "f_inert": (0.0, 0.95, False)},
    "monod_ks20": {**{n: (*M1.BATAS[n], True) for n in ["mu_max", "Y", "kd"]}, "f_inert": (0.0, 0.95, False)},
    "orde1": {"k": (0.001, 5.0, True), "f_inert": (0.0, 0.95, False)},
    "logistik": {"r": (0.001, 5.0, True), "q": (1.0, 50.0, True)},
    "luruh": {"kd_tss": (0.001, 5.0, True), "a": (0.0, 0.99, False)},
}
MULAI = {
    "monod": [[0.3, 500.0, 0.5, 0.05, 0.3], [1.0, 2000.0, 0.3, 0.1, 0.5], [0.1, 100.0, 1.0, 0.02, 0.1]],
    "monod_ks20": [[0.3, 0.5, 0.05, 0.3], [1.0, 0.3, 0.1, 0.5], [0.05, 2.0, 0.01, 0.1]],
    "orde1": [[0.1, 0.3], [0.5, 0.1], [0.02, 0.6]],
    "logistik": [[0.3, 2.0], [1.0, 5.0], [0.05, 1.5]],
    "luruh": [[0.3, 0.5], [1.0, 0.2], [0.05, 0.8]],
}


# --------------------------------------------------------------------------- bentuk
def kurva_bentuk(bentuk, p, cod0, tss0, hari):
    """-> array (n_hari, 2) [cod, tss]; kolom yg tidak dimodelkan bentuk ini = NaN."""
    t = hari.astype(float)
    out = np.full((len(t), 2), np.nan)
    if bentuk == "monod":
        return M1.lintasan(p, cod0, tss0, hari)
    if bentuk == "monod_ks20":
        mu, Y, kd, f = p
        return M1.lintasan([mu, KS_PUSTAKA, Y, kd, f], cod0, tss0, hari)
    if bentuk == "orde1":
        k, f = p
        out[:, 0] = cod0 * (f + (1 - f) * np.exp(-k * t))
    elif bentuk == "logistik":
        r, q = p
        out[:, 1] = tss0 * q / (1 + (q - 1) * np.exp(-r * t))
    elif bentuk == "luruh":
        kd, a = p
        out[:, 1] = tss0 * (a + (1 - a) * np.exp(-kd * t))
    return out


def ke_theta(bentuk, p):
    return np.array([np.log(v) if pos else v for v, (_, _, pos) in zip(p, BATAS[bentuk].values())])


def ke_p(bentuk, th):
    return np.array([np.exp(v) if pos else v for v, (_, _, pos) in zip(th, BATAS[bentuk].values())])


def pasang(bentuk, H, ids, fitur):
    """least squares nRMSE harian (hari >= 1) di kultur ids, hanya kolom fitur (indeks 0 cod, 1 tss)."""
    B = BATAS[bentuk]
    lo = np.array([np.log(a) if pos else a for a, _, pos in B.values()])
    hi = np.array([np.log(b) if pos else b for _, b, pos in B.values()])

    def res(th):
        p = ke_p(bentuk, th)
        out = []
        for k in ids:
            h = H[k]
            y = kurva_bentuk(bentuk, p, h.cod.iloc[0], h.tss.iloc[0], h.index.to_numpy())
            for j in fitur:
                f = M1.FITUR[j]
                r = (y[1:, j] - h[f].to_numpy()[1:]) / max(h[f].std(), 1e-6)
                out.append(np.where(np.isfinite(r), r, 10.0))
        return np.concatenate(out)

    best = None
    for m in MULAI[bentuk]:
        x0 = np.clip(ke_theta(bentuk, m), lo + 1e-6, hi - 1e-6)
        r = least_squares(res, x0, bounds=(lo, hi), max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    n, q = len(best.fun), len(best.x)
    s2 = 2 * best.cost / max(n - q, 1)
    try:
        se = np.sqrt(np.diag(np.linalg.inv(best.jac.T @ best.jac)) * s2)
    except np.linalg.LinAlgError:
        se = np.full(q, np.inf)
    batas = (np.abs(best.x - lo) < 0.01 * (hi - lo)) | (np.abs(best.x - hi) < 0.01 * (hi - lo))
    return ke_p(bentuk, best.x), {"cost": best.cost, "n_res": n, "se_theta": se, "di_batas": batas}


# --------------------------------------------------------------------------- metode = gabungan bentuk COD & TSS
def metode_pred(nama, par, h, med):
    """par: {bentuk: p}. -> (n_hari, 2)."""
    hari = h.index.to_numpy()
    c0, x0 = h.cod.iloc[0], h.tss.iloc[0]
    if nama in ("monod", "monod_ks20"):
        return kurva_bentuk(nama, par[nama], c0, x0, hari)
    y = med.copy()
    y[:, 0] = kurva_bentuk("orde1", par["orde1"], c0, x0, hari)[:, 0]
    if nama == "orde1_tss":
        tb = "logistik" if "logistik" in par else "luruh"
        y[:, 1] = kurva_bentuk(tb, par[tb], c0, x0, hari)[:, 1]
    return y


def bentuk_untuk(nama, grup):
    tss = "logistik" if grup == "pulih" else "luruh"
    return {"monod": [("monod", [0, 1])], "monod_ks20": [("monod_ks20", [0, 1])], "orde1": [("orde1", [0])],
            "orde1_tss": [("orde1", [0]), (tss, [1])]}[nama]


METODE = ["monod", "orde1", "monod_ks20", "orde1_tss"]


def main():
    lembar_nama = ["parameter", "identifikasi", "per_kultur", "ringkasan", "kurva"]
    for n in lembar_nama:
        if os.path.exists(f"{PRE}_{n}.csv"):
            raise SystemExit(f"Menolak menimpa {PRE}_{n}.csv")
    if os.path.exists(jalur_excel(f"{PRE}.xlsx")):
        raise SystemExit(f"Menolak menimpa {jalur_excel(PRE + '.xlsx')}")
    data = load_cultures(DATASET_PATH)
    H = {k: M1.harian(d) for k, d in data.items()}
    grup = {"pulih": [k for k in PULIH if k in H], "tidak_pulih": [k for k in TIDAK_PULIH if k in H]}
    par_rows, id_rows, rows, kurva = [], [], [], []

    def catat(g, fold, bentuk, p, info):
        nama = list(BATAS[bentuk])
        par_rows.append({"kelompok": g, "fold": fold, "bentuk": bentuk, **dict(zip(nama, p)), "cost": info["cost"]})
        for i, n in enumerate(nama):
            id_rows.append({"kelompok": g, "fold": fold, "bentuk": bentuk, "parameter": n, "nilai": p[i],
                            "di_batas": bool(info["di_batas"][i]), "se_theta": info["se_theta"][i],
                            "skala": "log" if BATAS[bentuk][n][2] else "linear"})

    for g, ids in grup.items():
        semua_bentuk = {b for m in METODE for b, _ in bentuk_untuk(m, g)}
        for b in sorted(semua_bentuk):
            fit = dict(bentuk_untuk("orde1_tss", g) + bentuk_untuk("monod", g) + bentuk_untuk("monod_ks20", g))[b]
            p, info = pasang(b, H, ids, fit)
            catat(g, "semua", b, p, info)
            print(g, b, "semua:", dict(zip(BATAS[b], np.round(p, 4))), "di batas:", info["di_batas"].tolist(), flush=True)
        for k in ids:
            lain = [i for i in ids if i != k]
            h = H[k]
            hari = h.index.to_numpy()
            med = M1.median_tren(H, lain, hari)
            pk, ps = {}, {}
            for b in sorted(semua_bentuk):
                fit = dict(bentuk_untuk("orde1_tss", g) + bentuk_untuk("monod", g) + bentuk_untuk("monod_ks20", g))[b]
                pk[b], ik = pasang(b, H, lain, fit)
                ps[b], is_ = pasang(b, H, [k], fit)
                catat(g, f"tanpa K{k}", b, pk[b], ik)
                catat(g, f"sendiri K{k}", b, ps[b], is_)
            pred = {"median": med, "median_awal": med - med[0] + h[M1.FITUR].to_numpy()[0]}
            for m in METODE:
                pred[m] = metode_pred(m, pk, h, med)
                pred[f"{m}_sendiri"] = metode_pred(m, ps, h, med)
            for m, y in pred.items():
                for j, f in enumerate(M1.FITUR):
                    obs = h[f].to_numpy()
                    e = y[1:, j] - obs[1:]
                    rmse = float(np.sqrt(np.nanmean(e ** 2)))
                    rows.append({"kelompok": g, "kultur": k, "metode": m, "fitur": f, "n_hari": len(obs) - 1,
                                 "rmse": rmse, "nrmse_sd": rmse / max(obs.std(), 1e-6),
                                 "arah_benar": bool(np.sign(y[-1, j] - y[0, j]) == np.sign(obs[-1] - obs[0]))})
                    kurva += [{"kultur": k, "metode": m, "fitur": f, "hari": int(d), "nilai": float(v)}
                              for d, v in zip(hari, y[:, j])]
            for f in M1.FITUR:
                kurva += [{"kultur": k, "metode": "nyata", "fitur": f, "hari": int(d), "nilai": float(v)}
                          for d, v in zip(hari, h[f].to_numpy())]
            print(f"  K{k} selesai", flush=True)

    P, I, R, Kv = map(pd.DataFrame, (par_rows, id_rows, rows, kurva))
    # ringkasan nRMSE (+ n kultur lebih baik dari median) per kelompok & semua
    piv = R.pivot_table(index=["kelompok", "kultur", "fitur"], columns="metode", values="nrmse_sd")
    ring = []
    for (g, f), s in list(R.groupby(["kelompok", "fitur"])) + [(("semua", f), s) for f, s in R.groupby("fitur")]:
        q = piv[piv.index.get_level_values("fitur") == f]
        if g != "semua":
            q = q[q.index.get_level_values("kelompok") == g]
        for m, t in s.groupby("metode"):
            ring.append({"kelompok": g, "fitur": f, "metode": m, "n_kultur": len(t),
                         "median_nrmse": t.nrmse_sd.median(), "mean_nrmse": t.nrmse_sd.mean(),
                         "median_rmse": t.rmse.median(), "pct_arah_benar": 100 * t.arah_benar.mean(),
                         "n_kultur_lebih_baik_dari_median": int((q[m] < q["median"]).sum()) if m != "median" else np.nan})
    Rg = pd.DataFrame(ring)
    # identifiabilitas: per kelompok x bentuk x parameter
    I["jenis_fold"] = I.fold.str.split(" ").str[0]
    idr = []
    for (g, b, n), s in I.groupby(["kelompok", "bentuk", "parameter"], sort=False):
        sem = s[s.jenis_fold == "semua"].iloc[0]
        tk = s[s.jenis_fold == "tanpa"]
        sd = s[s.jenis_fold == "sendiri"]
        v = sd.nilai.to_numpy()
        lv = np.log(v) if sem.skala == "log" else v
        idr.append({"kelompok": g, "bentuk": b, "parameter": n, "nilai_semua": sem.nilai, "semua_di_batas": sem.di_batas,
                    "se_theta_semua": sem.se_theta,
                    "pct_tanpa_k_di_batas": 100 * tk.di_batas.mean(), "pct_sendiri_di_batas": 100 * sd.di_batas.mean(),
                    "min_tanpa_k": tk.nilai.min(), "max_tanpa_k": tk.nilai.max(),
                    "sendiri_median": np.median(v), "sendiri_p10": np.percentile(v, 10), "sendiri_p90": np.percentile(v, 90),
                    "sendiri_sd_skala": np.std(lv, ddof=1), "skala": sem.skala})
    Id = pd.DataFrame(idr)
    lembar = {"parameter": P, "identifikasi": Id, "per_kultur": R, "ringkasan": Rg, "kurva": Kv}
    for n, df in lembar.items():
        df.to_csv(f"{PRE}_{n}.csv", index=False)
    with pd.ExcelWriter(jalur_excel(f"{PRE}.xlsx")) as w:
        pd.DataFrame({"catatan": __doc__.splitlines()}).to_excel(w, sheet_name="Penjelasan", index=False)
        for n, df in lembar.items():
            df.to_excel(w, sheet_name=n, index=False)
    lihat = Rg[~Rg.metode.str.endswith("_sendiri")]
    print(lihat.pivot_table(index=["fitur", "kelompok"], columns="metode", values="median_nrmse").round(3).to_string())
    print(Id[["kelompok", "bentuk", "parameter", "nilai_semua", "semua_di_batas", "pct_tanpa_k_di_batas",
              "pct_sendiri_di_batas", "sendiri_median", "sendiri_p10", "sendiri_p90"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

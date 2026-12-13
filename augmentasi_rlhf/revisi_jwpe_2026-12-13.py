"""Analisis tambahan untuk revisi paper (review pembimbing 13 Des 2026, arah jurnal JWPE).

Data: 15-menit, pemuat sama dgn analisis LOCO (load_cultures). Event study mengulang definisi
notebooks/_buat_nb_eda_2026-12-09.py (sesi <= 30 mnt, respons = x[t+h] - rata2 1 jam sebelum, plasebo +-2 hari / +-1 jam).

Keluaran (outputs/revisi_jwpe_2026-12-13/):
  A kinetika_per_run.csv      COD orde-1 per run: S0, k (+CI 95% bootstrap residual), f, t1/2, efisiensi penyisihan,
                              hari pertama <= 350 mg/L, margin hari terakhir (+CI dari sebaran 15-mnt hari itu)
  B operasi_per_run.csv       jam lampu (tertimbang PWM) & jam aerasi per run dan per g COD tersisih (V = 2,5 L)
  C trend_berpasangan.csv     NRMSE LOCO per run: orde-1 vs median vs Monod penuh (Wilcoxon berpasangan)
  D ablation_berpasangan.csv  Monod-TimeVAE vs ablation (v5k5) per seed (5 seed): AUC, ACF, keragaman, beda/60
  E es_terisolasi.csv         event study hanya sesi tanpa dosis lain +-6 j (plasebo dilonggarkan +-3 hari / +-2 jam)
  F es_lp.csv                 local projection: 3 indikator dosis sekaligus + dosis berikutnya + dPWM + daerasi + jam
                              + hari, efek tetap run, SE cluster per run; MDE = (t.975 + t.80) * SE
  G es_mde_wilcoxon.csv       MDE uji lintas run (6 pasangan, 6 j) dari sd efek per run (satuan sensor & baku)
  H es_loro.csv               leave-one-run-out 6 pasangan 6 j (+ tanpa K10/K11/K12/K14 sekaligus)
  I es_k3.csv                 sensitivitas: event study 6 pasangan 6 j dgn K3 disertakan
  J kookurensi_aksi.csv       perubahan PWM lampu / aerasi di sekitar sesi dosis vs plasebo
  K pemulihan_od680.csv       kriteria kuantitatif label recovering dari OD680 lab harian
    python revisi_jwpe_2026-12-13.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.stats import t as tdist, wilcoxon  # noqa: E402

from timevae_similar import DATASET_PATH, PULIH, load_cultures  # noqa: E402

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
OUT = os.path.join(O, "revisi_jwpe_2026-12-13")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)
BPJ, BASE, HB = 4, 4, 48
DOSIS = {"nahco3": "nahco3_dose", "alga": "algae_dose", "molase": "molasses_dose"}
SENSOR = ["cod", "bod", "toc", "tss", "ph", "do", "tds", "nh3", "water_temp", "air_temp", "humidity", "solar_radiation"]
PAIRS = [("molase", "cod"), ("molase", "bod"), ("molase", "toc"), ("nahco3", "ph"), ("nahco3", "tds"), ("alga", "tss")]
V_L = 2.5          # volume awal reaktor (komposisi tim: 500 mL inokulum + 2000 mL POME)
LIMIT_COD = 350.0


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = ~np.isnan(p)
    q = p[ok]; o = np.argsort(q); m = len(q)
    adj = np.minimum(np.maximum.accumulate((m - np.arange(m)) * q[o]), 1.0)
    tmp = np.empty(m); tmp[o] = adj; out[ok] = tmp
    return out


def sesi(mask):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    return [(g[0], g[-1]) for g in np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1)]


def respons(x):
    n = len(x); R = np.full((n, HB + 1), np.nan)
    base = sliding_window_view(x, BASE).mean(axis=1); maju = sliding_window_view(x, HB + 1)
    j = np.arange(BASE, n - HB); R[j] = maju[j] - base[j - BASE][:, None]
    return R


def siapkan(cu):
    """per run: hari, jam, sesi (jenis, a, b), kandidat plasebo, respons per sensor."""
    D = {}
    for k, d in cu.items():
        n = len(d)
        hari = (d.timestamp - d.timestamp.iloc[0]).dt.total_seconds().to_numpy() / 86400
        jam = (d.timestamp.dt.hour + d.timestamp.dt.minute / 60).to_numpy()
        ada = (d[list(DOSIS.values())] > 0).any(axis=1).to_numpy().astype(int)
        cs = np.concatenate([[0], np.cumsum(ada)])
        j = np.arange(n)
        bersih = (cs[np.clip(j + HB + 1, 0, n)] - cs[np.clip(j - BASE, 0, n)] == 0) & (j >= BASE) & (j < n - HB)
        ss = [(jn, a, b) for jn, col in DOSIS.items() for a, b in sesi(d[col].to_numpy() > 0)]
        D[k] = dict(d=d, n=n, hari=hari, jam=jam, cs=cs, kand=np.flatnonzero(bersih), sesi=ss,
                    R={f: respons(d[f].to_numpy(float)) for f in SENSOR})
    return D


def efek_per_run(D, h_jam=6, terisolasi=False, ph=2.0, pj=1.0, pairs=PAIRS):
    """median efek sesi per (run, pasangan) pada horizon h; terisolasi = tanpa sesi lain (jenis apa pun) +-6 j."""
    h = h_jam * BPJ; rows = []
    for k, R in D.items():
        n, kand, hari, jam = R["n"], R["kand"], R["hari"], R["jam"]
        starts = np.array([a for _, a, _ in R["sesi"]]); ends = np.array([b for _, _, b in R["sesi"]])
        sb = (np.percentile(R["R"]["cod"][kand], 75, axis=0) if len(kand) else None)
        for jenis, f in pairs:
            E = []
            for jn, a, b in R["sesi"]:
                if jn != jenis or not (BASE <= a < n - HB):
                    continue
                if terisolasi:
                    lain = (np.abs(starts - a) <= 6 * BPJ) | ((starts > a) & (starts <= b + 6 * BPJ))
                    lain &= ~((starts == a) & (ends == b))
                    if lain.any():
                        continue
                dj = np.abs(jam[kand] - jam[a]); dj = np.minimum(dj, 24 - dj)
                c = kand[(np.abs(hari[kand] - hari[a]) <= ph) & (dj <= pj)]
                if len(c):
                    E.append(R["R"][f][a, h] - np.median(R["R"][f][c, h]))
            if E and len(kand):
                sp = (np.percentile(R["R"][f][kand, h], 75) - np.percentile(R["R"][f][kand, h], 25)) / 1.349
                rows.append(dict(kultur=k, jenis=jenis, sensor=f, n_sesi=len(E), efek=float(np.median(E)), sebaran=sp))
        del sb
    return pd.DataFrame(rows)


def uji_lintas_run(e):
    rows = []
    for (jenis, f), g in e.groupby(["jenis", "sensor"], sort=False):
        x = g.efek.to_numpy()
        p = wilcoxon(x).pvalue if len(x) >= 5 and np.any(x != 0) else np.nan
        sp = np.median(g.sebaran)
        rows.append(dict(pasangan=f"{jenis}->{f}", n_run=len(x), n_sesi=int(g.n_sesi.sum()), median_efek=np.median(x),
                         q1=np.percentile(x, 25), q3=np.percentile(x, 75), efek_baku=np.median(x) / sp if sp > 0 else np.nan,
                         searah=float(np.mean(x > 0)), p=p))
    r = pd.DataFrame(rows); r["p_holm"] = holm(r.p)
    return r


# ---------------------------------------------------------------------------------------------- A, B kinetika & operasi
def orde1(t, s0, k, f):
    return s0 * (f + (1 - f) * np.exp(-k * t))


def kinetika(cu):
    rows, ops = [], []
    for k, d in cu.items():
        hari = ((d.timestamp - d.timestamp.iloc[0]).dt.total_seconds() // 86400).astype(int)
        g = d.groupby(hari.values)
        cod = g.cod.mean(); sd = g.cod.std(); nn = g.cod.size()
        t = cod.index.to_numpy(float) + 0.5; y = cod.to_numpy()
        p0 = [y[0], 0.3, max(y.min() / y[0], 0.01)]
        bnd = ([0, 1e-3, 0], [5 * y.max(), 5, 1])
        p, _ = curve_fit(orde1, t, y, p0=p0, bounds=bnd, maxfev=20000)
        res = y - orde1(t, *p); boot = []
        for _ in range(1000):
            yb = orde1(t, *p) + RNG.choice(res, len(res), replace=True)
            try:
                boot.append(curve_fit(orde1, t, yb, p0=p, bounds=bnd, maxfev=20000)[0])
            except RuntimeError:
                pass
        boot = np.array(boot)
        r2 = 1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)
        lolos = np.flatnonzero(y <= LIMIT_COD)
        se_last = sd.iloc[-1] / np.sqrt(nn.iloc[-1])
        rows.append(dict(kultur=k, regime="recovering" if k in PULIH else "non-recovering", n_hari=len(y),
                         cod0=y[0], cod_akhir=y[-1], cod_min=y.min(), efisiensi_akhir=100 * (1 - y[-1] / y[0]),
                         efisiensi_maks=100 * (1 - y.min() / y[0]), S0=p[0], k=p[1],
                         k_lo=np.percentile(boot[:, 1], 2.5), k_hi=np.percentile(boot[:, 1], 97.5), f=p[2],
                         f_lo=np.percentile(boot[:, 2], 2.5), f_hi=np.percentile(boot[:, 2], 97.5),
                         t_paruh=np.log(2) / p[1], r2=r2, n_boot=len(boot),
                         laju_awal_mg_L_hari=(y[0] - y[min(8, len(y) - 1)]) / min(8, len(y) - 1),
                         hari_pertama_350=int(cod.index[lolos[0]]) if len(lolos) else np.nan,
                         margin_akhir=LIMIT_COD - y[-1], margin_akhir_lo=LIMIT_COD - (y[-1] + 1.96 * se_last),
                         margin_akhir_hi=LIMIT_COD - (y[-1] - 1.96 * se_last)))
        jam_lampu = (d.light_pwm.clip(0, 100) / 100).sum() / BPJ
        jam_aer = (d.aeration_level > 0).sum() / BPJ
        g_cod = (y[0] - y.min()) * V_L / 1000
        ops.append(dict(kultur=k, durasi_hari=len(d) / BPJ / 24, jam_lampu_ekuiv_penuh=jam_lampu, jam_aerasi=jam_aer,
                        aerasi_rata_L_s=d.aeration_level.mean(), g_cod_tersisih=g_cod,
                        jam_lampu_per_g_cod=jam_lampu / g_cod, jam_aerasi_per_g_cod=jam_aer / g_cod))
    return pd.DataFrame(rows), pd.DataFrame(ops)


# ---------------------------------------------------------------------------------------------- C, D uji berpasangan
def trend_berpasangan():
    d = pd.read_csv(os.path.join(O, "monod_tren_v2_2026-12-06_per_kultur.csv"))
    d = d[d.fitur == "cod"].pivot_table(index="kultur", columns="metode", values="nrmse_sd")
    rows = []
    for a, b in [("orde1", "median"), ("monod", "median"), ("orde1", "monod"), ("monod_ks20", "median")]:
        x = d[a] - d[b]
        rows.append(dict(banding=f"{a} vs {b}", n_run=len(x), median_a=d[a].median(), median_b=d[b].median(),
                         n_a_lebih_baik=int((x < 0).sum()), median_selisih=x.median(), p_wilcoxon=wilcoxon(x).pvalue))
    return pd.DataFrame(rows), d


def ablation_berpasangan():
    rows = []
    for s in range(5):
        for g in ["monodk", "v5k5"]:
            r = dict(seed=s, gen=g)
            r["auc"] = pd.read_csv(os.path.join(O, f"kualitas_sintetis_pembanding_{g}_m{s}_discriminator.csv")).query(
                "skala == '15 menit' and fitur_input == 'state+delta+jam'").auc.iloc[0]
            t = pd.read_csv(os.path.join(O, f"uji_temporal_pembanding_2026-12-07_m{s}_generator.csv")).set_index("generator")
            r["acf"] = t.loc[g].filter(like="jarak").iloc[0]
            r["beda60"] = t.loc[g].filter(like="bermakna").iloc[0]
            k = pd.read_csv(os.path.join(O, "kualitas_pembanding_2026-12-07_keragaman_sensor.csv" if s == 0
                                         else f"kualitas_pembanding_2026-12-07_s{s}_keragaman_sensor.csv"))
            r["div"] = k.set_index(k.columns[0]).loc[g].filter(like="12").iloc[0] if g in set(k[k.columns[0]]) else np.nan
            rows.append(r)
    w = pd.DataFrame(rows).pivot(index="seed", columns="gen")
    out = []
    for m in ["auc", "acf", "beda60", "div"]:
        x = w[m]["monodk"] - w[m]["v5k5"]
        out.append(dict(metrik=m, monod=w[m]["monodk"].mean(), monod_sd=w[m]["monodk"].std(), ablation=w[m]["v5k5"].mean(),
                        ablation_sd=w[m]["v5k5"].std(), n_seed_monod_lebih_tinggi=int((x > 0).sum()),
                        p_wilcoxon=wilcoxon(x).pvalue if np.any(x != 0) else np.nan))
    return pd.DataFrame(out), w


# ---------------------------------------------------------------------------------------------- F local projection
def local_projection(D, horizons=(1, 3, 6, 12)):
    import statsmodels.api as sm
    rows = []
    for H in horizons:
        h = H * BPJ; parts = []
        for k, R in D.items():
            d, n = R["d"], R["n"]
            t = np.arange(BASE, n - HB)
            X = pd.DataFrame({"kultur": k}, index=t)
            for jn in DOSIS:
                st = np.zeros(n); st[[a for j, a, _ in R["sesi"] if j == jn]] = 1; X[jn] = st[t]
                cs = np.concatenate([[0], np.cumsum(st)])
                X[f"lanjut_{jn}"] = cs[t + h + 1] - cs[t + 1]          # sesi jenis ini berikutnya dlm (t, t+h]
            for a in ["light_pwm", "aeration_level"]:
                x = d[a].to_numpy(float); c = np.concatenate([[0], np.cumsum(x)])
                X[f"d_{a}"] = (c[t + h + 1] - c[t + 1]) / h - (c[t] - c[t - BASE]) / BASE
            jam = R["jam"][t]; X["hari"] = R["hari"][t]; X["hari2"] = X.hari ** 2
            for m in (1, 2):
                X[f"s{m}"] = np.sin(2 * np.pi * m * jam / 24); X[f"c{m}"] = np.cos(2 * np.pi * m * jam / 24)
            for f in SENSOR:
                X[f"y_{f}"] = R["R"][f][t, h]
            parts.append(X)
        A = pd.concat(parts, ignore_index=True)
        reg = [c for c in A.columns if not c.startswith("y_") and c != "kultur"]
        Ad = A.copy()
        cols = reg + [c for c in A.columns if c.startswith("y_")]
        Ad[cols] = A[cols] - A.groupby("kultur")[cols].transform("mean")      # efek tetap run
        G = A.kultur.nunique(); tq = tdist.ppf(0.975, G - 1) + tdist.ppf(0.80, G - 1)
        for f in SENSOR:
            m = sm.OLS(Ad[f"y_{f}"], Ad[reg]).fit(cov_type="cluster", cov_kwds={"groups": A.kultur})
            sdy = A[f"y_{f}"].std()
            for jn in DOSIS:
                b, se = m.params[jn], m.bse[jn]
                p = 2 * tdist.sf(abs(b / se), G - 1)
                rows.append(dict(horizon_jam=H, dosis=jn, sensor=f, n_obs=len(A), n_dosis=int(A[jn].sum()), koef=b,
                                 se=se, ci_lo=b - tdist.ppf(0.975, G - 1) * se, ci_hi=b + tdist.ppf(0.975, G - 1) * se,
                                 p=p, mde=tq * se, koef_baku=b / sdy, mde_baku=tq * se / sdy))
    r = pd.DataFrame(rows); r["p_holm"] = np.nan
    for _, i in r.groupby(["horizon_jam", "dosis"]).groups.items():
        r.loc[i, "p_holm"] = holm(r.loc[i, "p"])
    return r


def mde_wilcoxon(e):
    rows = []
    for (jenis, f), g in e.groupby(["jenis", "sensor"], sort=False):
        x = g.efek.to_numpy(); n = len(x); sp = np.median(g.sebaran)
        # pendekatan uji-t satu sampel (efisiensi asimtotik Wilcoxon ~0,955): MDE = (t_{1-a/2} + t_{0,8}) sd / sqrt(n)
        for alpha, lab in [(0.05, "tanpa_koreksi"), (0.05 / 12, "holm_12_sensor")]:
            q = tdist.ppf(1 - alpha / 2, n - 1) + tdist.ppf(0.80, n - 1)
            mde = q * x.std(ddof=1) / np.sqrt(n * 0.955)
            rows.append(dict(pasangan=f"{jenis}->{f}", alpha=lab, n_run=n, sd_efek_run=x.std(ddof=1), mde=mde,
                             mde_baku=mde / sp if sp > 0 else np.nan, median_efek=np.median(x)))
    return pd.DataFrame(rows)


def loro(e):
    rows = []
    runs = sorted(e.kultur.unique())
    for drop in [[r] for r in runs] + [[10, 11, 12, 14]]:
        u = uji_lintas_run(e[~e.kultur.isin(drop)])
        for r in u.itertuples():
            rows.append(dict(dibuang="+".join(f"K{x}" for x in drop), pasangan=r.pasangan, n_run=r.n_run,
                             median_efek=r.median_efek, efek_baku=r.efek_baku, p=r.p, p_holm=r.p_holm))
    r = pd.DataFrame(rows)
    ring = r[r.dibuang.str.count("K") == 1].groupby("pasangan").agg(
        median_min=("median_efek", "min"), median_maks=("median_efek", "max"), p_min=("p", "min"),
        p_holm_min=("p_holm", "min"))
    return r, ring


def kookurensi(D):
    """perubahan |PWM| > 5 poin atau switch aerator dlm +-1 j sekitar mulai sesi vs titik plasebo."""
    rows = []
    for k, R in D.items():
        d = R["d"]; pwm = d.light_pwm.to_numpy(float); aer = (d.aeration_level.to_numpy() > 0).astype(int)
        def ubah(i):
            lo, hi = max(i - BPJ, 0), min(i + BPJ + 1, len(d))
            return (np.ptp(pwm[lo:hi]) > 5), (np.ptp(aer[lo:hi]) > 0)
        for jn, a, _ in R["sesi"]:
            l, ae = ubah(a); rows.append(dict(kultur=k, kelompok=jn, lampu=l, aerasi=ae))
        for i in RNG.choice(R["kand"], min(200, len(R["kand"])), replace=False) if len(R["kand"]) else []:
            l, ae = ubah(i); rows.append(dict(kultur=k, kelompok="plasebo", lampu=l, aerasi=ae))
    r = pd.DataFrame(rows)
    return r.groupby("kelompok")[["lampu", "aerasi"]].mean().mul(100).round(1).reset_index()


def pemulihan():
    """kriteria kuantitatif: rasio OD680 lab median 3 hari terakhir / minimum hari 2-6."""
    p = os.path.join(os.path.dirname(O), "..", "Data Kultivasi Mikroalga K1-16", "gabungan", "GABUNGAN_sensor_jam.csv")
    h = pd.read_csv(p, low_memory=False)
    kol_k = [c for c in h.columns if c.lower() in ("kultivasi", "kultur", "run_id", "kultivasi_ke")]
    kol_od = [c for c in h.columns if "od680" in c.lower() and "estim" not in c.lower()] or \
             [c for c in h.columns if "od680" in c.lower()]
    kol_h = [c for c in h.columns if c.lower() == "hari_ke"]
    if not (kol_k and kol_od and kol_h):
        return pd.DataFrame({"catatan": [f"kolom tidak ditemukan: {list(h.columns)[:40]}"]})
    rows = []
    for k, g in h.groupby(kol_k[0]):
        kk = int(str(k).split("_")[-1]) if not isinstance(k, (int, np.integer)) else int(k)
        if kk in (3, 15):
            continue
        dd = g.groupby(np.floor(g[kol_h[0]]).astype(int))[kol_od[0]].mean().dropna()
        if len(dd) < 7:
            continue
        lo = dd.loc[2:6].min(); akhir = dd.iloc[-3:].median()
        rows.append(dict(kultur=kk, label="recovering" if kk in PULIH else "non-recovering", od_hari0=dd.iloc[0],
                         od_min_h2_6=lo, od_3hari_akhir=akhir, rasio_pulih=akhir / lo, kolom=kol_od[0]))
    return pd.DataFrame(rows).sort_values("kultur")


def main():
    cu = load_cultures(DATASET_PATH)
    assert len(cu) == 14
    kin, ops = kinetika(cu)
    kin.to_csv(os.path.join(OUT, "kinetika_per_run.csv"), index=False)
    ops.to_csv(os.path.join(OUT, "operasi_per_run.csv"), index=False)
    print(kin.round(3).to_string()); print(ops.round(2).to_string())
    tb, _ = trend_berpasangan(); tb.to_csv(os.path.join(OUT, "trend_berpasangan.csv"), index=False); print(tb)
    try:
        ab, w = ablation_berpasangan(); ab.to_csv(os.path.join(OUT, "ablation_berpasangan.csv"), index=False)
        w.to_csv(os.path.join(OUT, "ablation_per_seed.csv")); print(ab)
    except Exception as ex:  # noqa: BLE001
        print("ablation_berpasangan gagal:", ex)
    D = siapkan(cu)
    e6 = efek_per_run(D, 6)
    print(uji_lintas_run(e6))
    iso = []
    for H in (1, 3, 6, 12):
        u = uji_lintas_run(efek_per_run(D, H, terisolasi=True, ph=3.0, pj=2.0)); u.insert(0, "horizon_jam", H); iso.append(u)
    iso = pd.concat(iso); iso.to_csv(os.path.join(OUT, "es_terisolasi.csv"), index=False); print(iso.round(3).to_string())
    mde = mde_wilcoxon(e6); mde.to_csv(os.path.join(OUT, "es_mde_wilcoxon.csv"), index=False); print(mde.round(3))
    lr, ring = loro(e6); lr.to_csv(os.path.join(OUT, "es_loro.csv"), index=False)
    ring.to_csv(os.path.join(OUT, "es_loro_ringkas.csv")); print(ring.round(3))
    print(lr[lr.dibuang.str.count("K") > 1].round(3))
    ko = kookurensi(D); ko.to_csv(os.path.join(OUT, "kookurensi_aksi.csv"), index=False); print(ko)
    lp = local_projection(D); lp.to_csv(os.path.join(OUT, "es_lp.csv"), index=False)
    print(lp[lp.p_holm < 0.05].round(4).to_string())
    print(lp[(lp.horizon_jam == 6) & lp.apply(lambda r: (r.dosis, r.sensor) in PAIRS, axis=1)].round(4).to_string())
    cu3 = load_cultures(DATASET_PATH, exclude={15})
    assert 3 in cu3
    D3 = siapkan({3: cu3[3]}); D3.update(D)
    e3 = efek_per_run(D3, 6); u3 = uji_lintas_run(e3)
    u3["k3_efek"] = [e3[(e3.kultur == 3) & (e3.jenis + "->" + e3.sensor == p)].efek.median() for p in u3.pasangan]
    u3.to_csv(os.path.join(OUT, "es_k3.csv"), index=False); print(u3.round(3))
    pm = pemulihan(); pm.to_csv(os.path.join(OUT, "pemulihan_od680.csv"), index=False); print(pm.round(3))
    return 0


if __name__ == "__main__":
    sys.exit(main())

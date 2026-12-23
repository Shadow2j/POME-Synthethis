"""Prediksi kualitas air ke depan + lengan "nyata dengan regularisasi disetel" (review pembimbing 22 Des 2026).

Bagian WQ (komentar T2 "Tugas hilir belum memuat prediksi kualitas air", Jalan A):
  Sampel = tiap jam t (setiap 4 bin 15 menit). Fitur HANYA sampai t (tanpa data sesudah t):
    12 sensor s[t]; perubahan s[t]-s[t-1 j], s[t]-s[t-6 j], s[t]-s[t-24 j]; jumlah dosis NaHCO3/alga/molase
    dlm 24 j terakhir; rata2 aerasi & PWM lampu 24 j terakhir  -> 53 fitur.
  Target: COD, DO, pH 24 j ke depan (kanal ini terjangkar titik lab harian -> hanya horizon harian bermakna);
          NH3 dan TSS 6 j ke depan (kanal tanpa padanan lab / turbiditas).
  Model: 5 regresor parameter bawaan (sama dgn prediksi_treatment_b.py) + 2 patokan tanpa belajar:
         persistence (y = s[t]) dan, utk COD, tren orde-1 Pers. (6) dgn k, f = median fit per run LATIH.
  Lengan latih: nyata (13 kultur); nyata_setel (regularisasi disetel lewat GroupKFold-4 per run di data latih nyata);
         nyata + sintetis 1:1 utk campur_copula (ensemble), copula, monodk (first-order TimeVAE), var; seed 0-4.
  Metrik: RMSE, MAE per target di kultur uji; per fold dirata2 lintas seed; Wilcoxon berpasangan 14 fold, Holm per
          (banding, model, metrik) lintas 5 target; selisih median % + CI 95% bootstrap lintas fold.
Bagian TR (komentar "pembanding regularisasi disetel"): regresi treatment (5 target, fitur 120 = prediksi_treatment_b)
  lengan nyata_setel saja; dibandingkan dgn per_fold 5 seed yang sudah ada.

Keluaran (outputs/revisi_jwpe_2026-12-22/, menolak menimpa):
  kualitas_air_per_fold.csv, kualitas_air_ringkasan.csv, kualitas_air_banding.csv, kualitas_air_setelan.csv
  treatment_setel_per_fold.csv, treatment_setel_banding.csv
    python alat/tanpa_ecoqos_jalankan.py prediksi_kualitas_air_2026-12-22.py wq
    python alat/tanpa_ecoqos_jalankan.py prediksi_kualitas_air_2026-12-22.py tr
    python prediksi_kualitas_air_2026-12-22.py banding        # hanya ringkasan/banding dari per_fold
    python prediksi_kualitas_air_2026-12-22.py wq --cepat     # uji asap: 1 fold, seed 0
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.linear_model import BayesianRidge, LinearRegression, Ridge  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from config import STATE_FEATURES  # noqa: E402
from timevae_similar import DATASET_PATH, load_cultures  # noqa: E402

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
OUT = os.path.join(O, "revisi_jwpe_2026-12-22")
os.makedirs(OUT, exist_ok=True)
FOLDS = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16]
SEEDS = [0, 1, 2, 3, 4]
GENS = ["campur_copula", "copula", "monodk", "var"]
AKSI = ["aeration_level", "nahco3_dose", "algae_dose", "molasses_dose", "light_pwm"]
TARGET = {"cod": 96, "do": 96, "ph": 96, "nh3": 24, "tss": 24}     # horizon (bin 15 mnt)
LAG = [4, 24, 96]
HIST = 96
LANGKAH = 4                                                        # sampel tiap jam
MODELS = ["linear", "ridge", "bayes", "xgboost", "lightgbm"]
JS = {c: i for i, c in enumerate(STATE_FEATURES)}


def _xgb(**kw):
    import xgboost as xgb
    return xgb.XGBRegressor(n_jobs=8, **kw)


def _lgbm(**kw):
    import lightgbm as lgb
    return lgb.LGBMRegressor(verbose=-1, n_jobs=8, **kw)


BAWAAN = {"linear": LinearRegression, "ridge": Ridge, "bayes": BayesianRidge, "xgboost": _xgb, "lightgbm": _lgbm}
# Grid regularisasi. Linear tidak punya parameter regularisasi -> versi disetel = Ridge dgn alpha disetel.
# BayesianRidge menyetel presisi priornya sendiri (evidence maximization) -> grid kosong = sama dgn bawaan.
GRID = {
    "linear": ("ridge", [{"alpha": a} for a in np.logspace(-3, 4, 8)]),
    "ridge": ("ridge", [{"alpha": a} for a in np.logspace(-3, 4, 8)]),
    "bayes": ("bayes", [{}]),
    "xgboost": ("xgboost", [{"max_depth": d, "reg_lambda": l} for d in (2, 4, 6) for l in (1, 10, 100)]),
    "lightgbm": ("lightgbm", [{"num_leaves": n, "reg_lambda": l} for n in (4, 15, 31) for l in (0, 10, 100)]),
}


def buat(m, kw=None):
    return BAWAAN[m](**(kw or {}))


# ------------------------------------------------------------------------------------------------ data
def _putus_waktu(ts):
    p = (ts.diff().dt.total_seconds() != 900).to_numpy()
    p[0] = True
    return p


def runs_nyata():
    out = {}
    for k, d in load_cultures(DATASET_PATH).items():
        d = d.sort_values("timestamp", kind="stable").reset_index(drop=True)
        out[k] = [(d[STATE_FEATURES].to_numpy(float), d[AKSI].to_numpy(float), _putus_waktu(d.timestamp))]
    return out


def runs_sintetis(gen, seed, fold):
    folder = f"loco_gen_gen_{gen}" + ("" if seed == 0 else f"_s{seed}")
    t = pd.read_csv(os.path.join(O, folder, f"synth_transitions_fold{fold}.csv"))
    t = t[t.run_id.str.endswith("_v0")]
    assert fold not in set(t.kultur_asli), f"BOCOR {folder} fold {fold}"
    S, D = [f"s_{c}" for c in STATE_FEATURES], [f"delta_{c}" for c in STATE_FEATURES]
    out = []
    for _, g in t.groupby("run_id", sort=False):
        s = g[S].to_numpy(float)
        lanjut = np.all(np.isclose(s[1:], (s + g[D].to_numpy(float))[:-1], rtol=1e-6, atol=1e-6), axis=1)
        out.append((s, g[[f"a_{a}" for a in AKSI]].to_numpy(float), np.r_[True, ~lanjut]))
    return out


def jendela_wq(state, aksi, putus):
    """-> X (n, 53), Y (n, 5 target), ref (n, 5) nilai s[t] target (persistence), cod0 (n,)."""
    seg = np.cumsum(putus)
    T = len(state)
    hmax = max(TARGET.values())
    t = np.arange(HIST, T - hmax, LANGKAH)
    t = t[(seg[t - HIST] == seg[t]) & (seg[t] == seg[t + hmax])]
    if len(t) == 0:
        return None
    blok = [state[t]] + [state[t] - state[t - L] for L in LAG]
    c = np.vstack([np.zeros((1, aksi.shape[1])), np.cumsum(aksi, axis=0)])
    jum = (c[t + 1] - c[t + 1 - HIST]) / np.array([HIST, 1, 1, 1, HIST])      # aerasi & PWM -> rata2; dosis -> jumlah
    X = np.hstack(blok + [jum])
    Y = np.column_stack([state[t + h, JS[c_]] for c_, h in TARGET.items()])
    ref = np.column_stack([state[t, JS[c_]] for c_ in TARGET])
    cod0 = np.full(len(t), state[0, JS["cod"]])          # COD awal run (diketahui pada waktu t)
    good = ~(np.isnan(X).any(1) | np.isnan(Y).any(1))
    return X[good], Y[good], ref[good], cod0[good]


def kumpul(runs):
    parts = [w for w in (jendela_wq(*r) for r in runs) if w is not None]
    return [np.vstack([p[i] for p in parts]) if i < 3 else np.concatenate([p[i] for p in parts]) for i in range(4)]


def data_sintetis(gen, seed, fold):
    if gen == "campur_copula":   # sama dgn prediksi_treatment_b.muat_sintetis: separuh dari tiap generator
        Xc, Yc, _, _ = data_sintetis("copula", seed, fold)
        Xm, Ym, _, _ = data_sintetis("monodk", seed, fold)
        rng = np.random.default_rng(1000 * seed + fold)
        n = (len(Xc) + len(Xm)) // 4
        ic = rng.choice(len(Xc), min(n, len(Xc)), replace=False)
        im = rng.choice(len(Xm), min(n, len(Xm)), replace=False)
        return np.vstack([Xc[ic], Xm[im]]), np.vstack([Yc[ic], Ym[im]]), None, None
    return kumpul(runs_sintetis(gen, seed, fold))


# ------------------------------------------------------------------------------------------------ penyetelan
def setel(m, X, y, grup, sub=1):
    """Pilih kw dari GRID[m] dgn GroupKFold-4 per run (RMSE). sub = ambil tiap sub baris (percepat)."""
    base, grid = GRID[m]
    if len(grid) == 1:
        return base, grid[0], np.nan
    idx = np.arange(0, len(X), sub)
    Xs, ys, gs = X[idx], y[idx], grup[idx]
    best, best_kw = np.inf, None
    for kw in grid:
        err = []
        for tr, te in GroupKFold(n_splits=4).split(Xs, ys, gs):
            sc = StandardScaler().fit(Xs[tr])
            p = buat(base, kw).fit(sc.transform(Xs[tr]), ys[tr]).predict(sc.transform(Xs[te]))
            err.append(np.mean((p - ys[te]) ** 2))
        e = float(np.mean(err))
        if e < best:
            best, best_kw = e, kw
    return base, best_kw, np.sqrt(best)


def met(y, p):
    e = p - y
    mse = float(np.mean(e ** 2))
    return {"rmse": np.sqrt(mse), "mae": float(np.mean(np.abs(e))), "r2": 1 - mse / np.var(y) if np.var(y) > 0 else np.nan}


# ------------------------------------------------------------------------------------------------ WQ
def jalankan_wq(args):
    out_pf = os.path.join(OUT, f"kualitas_air_per_fold{args.akhiran}.csv")
    if os.path.exists(out_pf):
        raise SystemExit(f"{out_pf} sudah ada")
    nyata = {k: kumpul(r) for k, r in runs_nyata().items()}
    kin = pd.read_csv(os.path.join(O, "revisi_jwpe_2026-12-13", "kinetika_per_run.csv")).set_index("kultur")
    rows, setelan = [], []
    t0 = time.time()
    for k in args.folds:
        latih = [j for j in FOLDS if j != k]
        Xn = np.vstack([nyata[j][0] for j in latih])
        Yn = np.vstack([nyata[j][1] for j in latih])
        gn = np.concatenate([np.full(len(nyata[j][0]), j) for j in latih])
        Xt, Yt, Rt, C0 = nyata[k]
        sc = StandardScaler().fit(Xn)
        dasar = {"fold_uji": k, "n_uji": len(Xt), "n_nyata_latih": len(Xn)}
        # patokan tanpa belajar
        kmed, fmed = kin.loc[latih, "k"].median(), kin.loc[latih, "f"].median()
        for i, tg in enumerate(TARGET):
            rows.append({**dasar, "lengan": "patokan", "generator": "persistence", "seed": 0, "target": tg,
                         "model": "persistence", **met(Yt[:, i], Rt[:, i])})
            if tg == "cod":
                dt = TARGET[tg] / 96
                p = fmed * C0 + (Rt[:, i] - fmed * C0) * np.exp(-kmed * dt)
                rows.append({**dasar, "lengan": "patokan", "generator": "orde1", "seed": 0, "target": tg,
                             "model": "orde1", **met(Yt[:, i], p)})
        lengan = [("nyata", "nyata", 0, Xn, Yn, None)]
        if not args.tanpa_setel:
            lengan.append(("nyata_setel", "nyata_setel", 0, Xn, Yn, gn))
        for gen in args.gen:
            for s in args.seeds:
                Xs, Ys, _, _ = data_sintetis(gen, s, k)
                lengan.append((f"{gen}_s{s}", gen, s, np.vstack([Xn, Xs]), np.vstack([Yn, Ys]), None))
        for nm, grp, s, X, Y, g in lengan:
            Xa, Xb = sc.transform(X), sc.transform(Xt)
            for i, tg in enumerate(TARGET):
                for m in args.models:
                    if g is not None:
                        base, kw, cv = setel(m, X, Y[:, i], g)
                        setelan.append({"fold_uji": k, "target": tg, "model": m, "dasar": base, "kw": str(kw),
                                        "cv_rmse": cv})
                        mdl = buat(base, kw)
                    else:
                        mdl = buat(m)
                    p = mdl.fit(Xa, Y[:, i]).predict(Xb)
                    rows.append({**dasar, "lengan": nm, "generator": grp, "seed": s, "target": tg, "model": m,
                                 "n_latih": len(X), **met(Yt[:, i], p)})
        pd.DataFrame(rows).to_csv(out_pf, index=False)
        pd.DataFrame(setelan).to_csv(os.path.join(OUT, f"kualitas_air_setelan{args.akhiran}.csv"), index=False)
        print(f"fold K{k} selesai ({time.time() - t0:.0f} s)", flush=True)
    if not args.akhiran:
        banding_wq()


# ------------------------------------------------------------------------------------------------ banding
def _holm(p):
    p = np.asarray(p, float)
    adj = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    run, m = 0.0, ok.sum()
    for r, i in enumerate(idx):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def _ci_median(x, rng, B=5000):
    b = np.median(rng.choice(x, (B, len(x)), replace=True), axis=1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def banding_umum(g, pasangan, metrik, naik):
    """g: per fold (rata2 seed) dgn kolom fold_uji, generator, target, model, metrik... -> tabel banding."""
    rng = np.random.default_rng(0)
    rows = []
    for a, b, model_b in pasangan:
        A = g[g.generator == a].set_index(["fold_uji", "target", "model"])
        B = g[g.generator == b]
        if model_b is not None:                        # patokan: model B tetap (persistence) utk semua model A
            B = B.drop(columns="model").merge(pd.DataFrame({"model": A.index.get_level_values("model").unique()}),
                                              how="cross")
        B = B.set_index(["fold_uji", "target", "model"])
        if A.empty or B.empty:
            continue
        j = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
        for (tg, m), d in j.groupby(level=["target", "model"]):
            for me in metrik:
                x = d[[f"{me}_a", f"{me}_b"]].dropna()
                dif = x[f"{me}_a"] - x[f"{me}_b"]
                pct = 100 * dif / x[f"{me}_b"].abs()
                p = wilcoxon(dif).pvalue if len(dif) > 1 and np.any(dif != 0) else np.nan
                lo, hi = _ci_median(pct.to_numpy(), rng)
                baik = (dif > 0) if me in naik else (dif < 0)
                rows.append({"banding": f"{a} vs {b}", "target": tg, "model": m, "metrik": me, "n_fold": len(dif),
                             "n_fold_lebih_baik": int(baik.sum()), "median_a": x[f"{me}_a"].median(),
                             "median_b": x[f"{me}_b"].median(), "median_selisih": dif.median(),
                             "median_selisih_persen": pct.median(), "ci95_lo_persen": lo, "ci95_hi_persen": hi,
                             "p_wilcoxon": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, idx in out.groupby(["banding", "model", "metrik"]).groups.items():
        out.loc[idx, "p_holm"] = _holm(out.loc[idx, "p_wilcoxon"])
    sig = out.p_holm < 0.05
    lebih = np.where(out.metrik.isin(naik), out.median_selisih > 0, out.median_selisih < 0)
    out["hasil"] = np.where(~sig, "sama", np.where(lebih, "lebih_baik", "lebih_buruk"))
    return out


def banding_wq():
    pf = pd.read_csv(os.path.join(OUT, "kualitas_air_per_fold.csv"))
    g = pf.groupby(["fold_uji", "generator", "target", "model"], as_index=False)[["rmse", "mae", "r2"]].mean()
    ring = g.groupby(["generator", "target", "model"])[["rmse", "mae", "r2"]].median().reset_index()
    ring.to_csv(os.path.join(OUT, "kualitas_air_ringkasan.csv"), index=False)
    pas = [(x, "nyata", None) for x in GENS + ["nyata_setel"]] + [(x, "nyata_setel", None) for x in GENS] \
        + [("campur_copula", x, None) for x in ("copula", "monodk", "var")] \
        + [(x, "persistence", "tetap") for x in ["nyata", "nyata_setel"] + GENS] \
        + [(x, "orde1", "tetap") for x in ["nyata", "nyata_setel"] + GENS]
    bd = banding_umum(g, pas, ["rmse", "mae"], set())
    bd.to_csv(os.path.join(OUT, "kualitas_air_banding.csv"), index=False)
    print(bd.groupby(["banding", "hasil"]).size().unstack(fill_value=0).to_string())
    print(ring.pivot_table(index=["target", "model"], columns="generator", values="rmse").round(3).to_string())


# ------------------------------------------------------------------------------------------------ TR
def jalankan_tr(args):
    import prediksi_treatment_b as ptb
    out_pf = os.path.join(OUT, f"treatment_setel_per_fold{args.akhiran}.csv")
    if os.path.exists(out_pf):
        raise SystemExit(f"{out_pf} sudah ada")
    nyata = ptb.muat_nyata()
    nf = ptb.nama_fitur()
    kol = [i for i, n in enumerate(nf) if n.rsplit("_", 1)[0] in STATE_FEATURES]
    rows, setelan = [], []
    t0 = time.time()
    for k in args.folds:
        latih = [j for j in FOLDS if j != k]
        Xn = np.vstack([nyata[j][0] for j in latih])[:, kol]
        Yn = np.vstack([nyata[j][1] for j in latih])
        gn = np.concatenate([np.full(len(nyata[j][0]), j) for j in latih])
        Xt, Yt = nyata[k][0][:, kol], nyata[k][1]
        sc = StandardScaler().fit(Xn)
        Xa, Xb = sc.transform(Xn), sc.transform(Xt)
        for tg, a in ptb.REGR.items():
            j = ptb.AKSI.index(a)
            for m in args.models:
                base, kw, cv = setel(m, Xn, Yn[:, j], gn, sub=4)
                setelan.append({"fold_uji": k, "target": tg, "model": m, "dasar": base, "kw": str(kw), "cv_rmse": cv})
                p = buat(base, kw).fit(Xa, Yn[:, j]).predict(Xb)
                rows.append({"fold_uji": k, "lengan": "nyata_setel", "generator": "nyata_setel", "seed": 0,
                             "varian": "lengkap", "tugas": "regresi", "target": tg, "model": m, **ptb.metrik_r(Yt[:, j], p)})
        pd.DataFrame(rows).to_csv(out_pf, index=False)
        pd.DataFrame(setelan).to_csv(os.path.join(OUT, f"treatment_setel_setelan{args.akhiran}.csv"), index=False)
        print(f"fold K{k} selesai ({time.time() - t0:.0f} s)", flush=True)
    if not args.akhiran:
        banding_tr()


def banding_tr():
    lama = pd.read_csv(os.path.join(O, "prediksi_treatment_b_2026-12-06_5seed_8gen_per_fold.csv"))
    lama = lama[(lama.varian == "lengkap") & (lama.tugas == "regresi") & (lama.model != "tebakan_patokan")]
    baru = pd.read_csv(os.path.join(OUT, "treatment_setel_per_fold.csv"))
    pf = pd.concat([lama, baru], ignore_index=True)
    g = pf.groupby(["fold_uji", "generator", "target", "model"], as_index=False)[["rmse", "mae", "r2"]].mean()
    pas = [(x, "nyata", None) for x in ["campur_copula", "copula", "monodk", "var", "nyata_setel"]] \
        + [(x, "nyata_setel", None) for x in ["campur_copula", "copula", "monodk", "var"]] \
        + [("campur_copula", "copula", None)]
    bd = banding_umum(g, pas, ["rmse", "mae", "r2"], {"r2"})
    bd.to_csv(os.path.join(OUT, "treatment_setel_banding.csv"), index=False)
    print(bd.groupby(["banding", "hasil"]).size().unstack(fill_value=0).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bagian", choices=["wq", "tr", "banding"])
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--gen", nargs="*", default=GENS)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--tanpa-setel", action="store_true")
    ap.add_argument("--cepat", action="store_true")
    args = ap.parse_args()
    args.akhiran = ""
    if args.cepat:
        args.folds, args.seeds, args.akhiran = [4], [0], "_uji"
    if args.bagian == "wq":
        jalankan_wq(args)
    elif args.bagian == "tr":
        jalankan_tr(args)
    else:
        banding_wq()
        if os.path.exists(os.path.join(OUT, "treatment_setel_per_fold.csv")):
            banding_tr()


if __name__ == "__main__":
    main()

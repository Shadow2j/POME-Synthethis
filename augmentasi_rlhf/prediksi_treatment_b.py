"""Prediksi treatment definisi B: "dosis apa yang baru diberikan di t?" dari jendela sensor (6 Des 2026).

Arah pembimbing 6 Des (docs/MASUKAN_PEMBIMBING_2026-12-06.md): input sensor -> output 5 treatment; 5 model ML biasa;
metrik RMSE, R2, MSE, MAE, MAPE, AUC, ROC; nyata saja vs nyata + sintetis. Rancangan: docs/RENCANA_MONOD_TIMEVAE_2026-12-06.md
langkah 5 (keputusan pengguna 6 Des).

Unit sampel = bin 15 menit t. Input = jendela sensor t-1 j .. t+6 j, 12 fitur state (TANPA kolom aksi):
  per fitur: nilai acuan s[t-1] (bin tepat sebelum t) + selisih s[t+h] - s[t-1] utk h (bin) di OFFSET.
Target di t (dari log aksi nyata; sintetis membawa salinan aksi nyata kultur asalnya):
  klasifikasi: NaHCO3 / alga / molase > 0, sesi = salah satu dosis > 0, aerasi mati (<= 0), lampu mati (<= 0)
    -> ROC-AUC, PR-AUC (positif sedikit; patokan PR-AUC = prevalensi), kurva ROC rata2 vertikal per fold.
  regresi: volume dosis (mL/bin), aerasi (L/s), PWM lampu (%) -> RMSE, MSE, MAE, R2 di semua bin uji;
    MAPE hanya di bin dgn nilai nyata > 0. Volume pompa diragukan (log pompa vs lembar lab).
5 model (makalah rujukan lampu & aerasi, parameter bawaan): regresi Linear, Ridge, BayesianRidge, XGBoost, LightGBM;
  klasifikasi padanannya: Logistic (tanpa penalti), RidgeClassifier, GaussianNB (padanan Bayes), XGBoost, LightGBM.
  Tanpa class_weight (AUC & PR-AUC tidak bergantung ambang). + patokan: regresi tebakan nol (dosis) / median latih.
LOCO 14 kultur (K3/K15 dibuang, K5 ikut): uji = 1 kultur NYATA; latih:
  nyata   : 13 kultur nyata lain
  v5k5_sS : nyata + sintetis v5k5 per fold (outputs/loco_gen_gen_v5k5[_sS], generator dilatih TANPA kultur uji), ronde v0
  v8_sS   : sama, v8 (kernel dosis LOCO tanpa kultur uji) -> uji tidak melingkar utk kernel
  (ronde v0 = 1 run per kultur latih ~ rasio 1 : 1; seed generator S = 0..4)
Varian fitur: lengkap; tanpa_irradiance (solar_radiation = sensor 1_irradiance, yg ikut membaca lampu -> kebocoran);
  sebelum_saja (KONTROL perancu: hanya s[t-1] & s[t-4]-s[t-1], tanpa jejak sesudah dosis; persetujuan pengguna 6 Des).
Jendela tidak melewati putusan deret (celah waktu nyata / baris sintetis yg dibuang filter fisika).

Keluaran (menolak menimpa): outputs/prediksi_treatment_b_2026-12-06_{per_fold,roc_per_fold,info_fold,data,ringkasan,
banding,roc}.csv (+ _log.txt)
    python prediksi_treatment_b.py                       # semua, 1 proses (~2,5 j)
    python prediksi_treatment_b.py --folds 4 --tag uji   # uji cepat 1 fold (nama keluaran diberi akhiran tag)
    # paralel: tiap bagian --folds ... --tag bagianN --tanpa-ringkasan, lalu:
    python prediksi_treatment_b.py --gabung bagian1 bagian2 bagian3 bagian4
    # Monod-TimeVAE (langkah 4, 6 Des): hanya lengan monod, lalu gabung dgn run utama -> banding monod vs nyata/v5k5/v8
    python prediksi_treatment_b.py --gen monod --tanpa-nyata --folds ... --tag monod_bagianN --tanpa-ringkasan
    python prediksi_treatment_b.py --gabung bagian1 bagian2 bagian3 bagian4 monod_bagian1 ... --tag dengan_monod
    # campuran 50 % VAR + 50 % Monod-TimeVAE (15 Des): --gen campur --seeds 0 --tanpa-nyata --varian lengkap --tag campur_bagianN
    # cadangan v8 + filter Monod (bila Monod-TimeVAE kurang bagus): sama, --gen v8fm --tag v8fm_bagianN
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import BayesianRidge, LinearRegression, LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

from config import STATE_FEATURES
from timevae_similar import ALWAYS_EXCLUDE, DATASET_PATH, RESERVED_TEST, load_cultures

TANGGAL = "2026-12-06"
FOLDS = sorted(set(range(1, 17)) - ALWAYS_EXCLUDE - RESERVED_TEST)
OFFSET = [-4, 0, 1, 2, 4, 8, 12, 16, 24]   # bin 15 mnt relatif t; acuan s[t-1]
KIRI, KANAN = 4, 24                         # jendela t-1 j .. t+6 j
DOSIS = ["nahco3_dose", "algae_dose", "molasses_dose"]
KLAS = {"nahco3": "nahco3_dose", "alga": "algae_dose", "molase": "molasses_dose", "sesi": None,
        "aerasi_mati": "aeration_level", "lampu_mati": "light_pwm"}
REGR = {"nahco3": "nahco3_dose", "alga": "algae_dose", "molase": "molasses_dose", "aerasi": "aeration_level",
        "lampu": "light_pwm"}
AKSI = list(dict.fromkeys(REGR.values()))
GEN = ["v5k5", "v8"]
PEMBANDING = ["var", "copula", "timevae_polos", "timegan", "difusi"]   # 7 Des: generator_pembanding.py, cache loco_gen_gen_<g>
GEN_SEMUA = GEN + ["monod", "v8fm", "monodk", "campur", "campur_copula"] + PEMBANDING   # monodk = Monod-TimeVAE + k dipotong (TIMEVAE_TREN_KLIP=1, 7 Des)   # monod = Monod-TimeVAE langkah 4 (TIMEVAE_TREN=orde1, cache loco_gen_gen_monod[_sS])
# v8fm = cache v8 + filter fisika Monod (filter_monod.py; pita dari kultur nyata latih fold itu) -- cadangan 6 Des
SEEDS = [0, 1, 2, 3, 4]
# varian fitur: (fitur state dipakai, akhiran kolom dipakai). sebelum_saja = KONTROL perancu: hanya s[t-1] & s[t-4]-s[t-1]
# (tanpa jejak sesudah dosis). AUC setara lengkap -> model mengenali fase/jam/kondisi kultur, bukan jejak dosis.
VARIAN = {"lengkap": (STATE_FEATURES, None),
          "tanpa_irradiance": ([f for f in STATE_FEATURES if f != "solar_radiation"], None),
          "sebelum_saja": (STATE_FEATURES, {"acuan", "d-4"})}
FPR = np.linspace(0, 1, 101)


def _lgbm(kind):
    import lightgbm as lgb
    return (lgb.LGBMClassifier if kind == "k" else lgb.LGBMRegressor)(verbose=-1)


def _xgb(kind):
    import xgboost as xgb
    return (xgb.XGBClassifier if kind == "k" else xgb.XGBRegressor)()


MODEL_K = {"linear": lambda: LogisticRegression(penalty=None, max_iter=2000), "ridge": RidgeClassifier,
           "bayes": GaussianNB, "xgboost": lambda: _xgb("k"), "lightgbm": lambda: _lgbm("k")}
MODEL_R = {"linear": LinearRegression, "ridge": Ridge, "bayes": BayesianRidge, "xgboost": lambda: _xgb("r"),
           "lightgbm": lambda: _lgbm("r")}


# --------------------------------------------------------------------------- data -> sampel jendela
def sampel(state: np.ndarray, aksi: np.ndarray, putus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """state (T, 12), aksi (T, 5 = AKSI), putus (T,) True = bin i tidak bersambung dgn i-1.
    -> fitur (n, 12 x (1 + len(OFFSET))) dgn urutan [fitur][acuan, d_off...], aksi di t (n, 5)."""
    seg = np.cumsum(putus)
    T = len(state)
    t = np.arange(KIRI, T - KANAN)
    t = t[seg[t - KIRI] == seg[t + KANAN]]   # NaN dibuang sesudah fitur dibentuk
    ref = state[t - 1]
    blok = [ref[:, :, None]] + [(state[t + h] - ref)[:, :, None] for h in OFFSET]
    X = np.concatenate(blok, axis=2).reshape(len(t), -1)
    good = ~np.isnan(X).any(axis=1)
    return X[good], aksi[t[good]]


def nama_fitur():
    return [f"{f}_{'acuan' if j == 0 else f'd{OFFSET[j - 1]:+d}'}" for f in STATE_FEATURES for j in range(len(OFFSET) + 1)]


def muat_nyata() -> dict:
    out = {}
    for k, d in load_cultures(DATASET_PATH).items():
        d = d.sort_values("timestamp", kind="stable").reset_index(drop=True)
        putus = (d.timestamp.diff().dt.total_seconds() != 900).to_numpy()
        putus[0] = True
        out[k] = sampel(d[STATE_FEATURES].to_numpy(float), d[AKSI].to_numpy(float), putus)
    return out


def muat_sintetis(gen: str, seed: int, fold: int) -> tuple[np.ndarray, np.ndarray, list]:
    if gen in ("campur", "campur_copula"):   # 15/19 Des: 50 % VAR atau Copula + 50 % Monod-TimeVAE, total ~ satu generator
        g1 = "var" if gen == "campur" else "copula"
        Xv, Yv, av = muat_sintetis(g1, seed, fold)
        Xm, Ym, am = muat_sintetis("monodk", seed, fold)
        rng = np.random.default_rng(1000 * seed + fold)
        n = (len(Xv) + len(Xm)) // 4                  # separuh dari rata2 ukuran -> tiap generator
        iv = rng.choice(len(Xv), min(n, len(Xv)), replace=False)
        im = rng.choice(len(Xm), min(n, len(Xm)), replace=False)
        return np.vstack([Xv[iv], Xm[im]]), np.vstack([Yv[iv], Ym[im]]), sorted(set(av) | set(am))
    folder = f"loco_gen_gen_{'v8' if gen == 'v8fm' else gen}" + ("" if seed == 0 else f"_s{seed}")
    t = pd.read_csv(os.path.join("outputs", folder, f"synth_transitions_fold{fold}.csv"))
    t = t[t.run_id.str.endswith("_v0")]
    if gen == "v8fm":
        from filter_monod import saring
        n0 = t.run_id.nunique()
        t, lap = saring(t, [j for j in FOLDS if j != fold])
        print(f"  [filter Monod] fold {fold} seed {seed}: lolos {t.run_id.nunique()}/{n0} run; dibuang "
              + ", ".join(f"{r.run_id}(k={r.k:.2f},f={r.f_inert:.2f},nrmse={r.nrmse:.2f})"
                          for r in lap[~lap.lolos].itertuples()), flush=True)
    asal = sorted(t.kultur_asli.unique())
    assert fold not in asal, f"BOCOR: sintetis {folder} fold {fold} memuat kultur uji"
    return (*sampel_transisi(t), asal)


def sampel_transisi(t: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Tabel transisi sintetis (run_id, s_*, delta_*, a_*) -> (X, Y) spt sampel(); putusan deret dari s + delta."""
    S = [f"s_{c}" for c in STATE_FEATURES]
    D = [f"delta_{c}" for c in STATE_FEATURES]
    Xs, Ys = [], []
    for _, g in t.groupby("run_id", sort=False):
        s = g[S].to_numpy(float)
        lanjut = np.all(np.isclose(s[1:], (s + g[D].to_numpy(float))[:-1], rtol=1e-6, atol=1e-6), axis=1)
        putus = np.r_[True, ~lanjut]
        X, Y = sampel(s, g[[f"a_{a}" for a in AKSI]].to_numpy(float), putus)
        Xs.append(X)
        Ys.append(Y)
    return np.vstack(Xs), np.vstack(Ys)


def label(Y: np.ndarray) -> dict:
    i = {a: j for j, a in enumerate(AKSI)}
    lab = {}
    for nm, a in KLAS.items():
        if nm == "sesi":
            lab[nm] = (Y[:, [i[d] for d in DOSIS]] > 0).any(axis=1)
        elif nm.endswith("_mati"):
            lab[nm] = Y[:, i[a]] <= 0
        else:
            lab[nm] = Y[:, i[a]] > 0
    return lab


# --------------------------------------------------------------------------- metrik
def skor(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def metrik_k(y, s):
    if y.all() or not y.any():
        return {"auc": np.nan, "pr_auc": np.nan}, None
    fpr, tpr, _ = roc_curve(y, s)
    return {"auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}, np.interp(FPR, fpr, tpr)


def metrik_r(y, p):
    e = p - y
    mse = float(np.mean(e ** 2))
    pos = y > 0
    return {"mse": mse, "rmse": np.sqrt(mse), "mae": float(np.mean(np.abs(e))),
            "r2": 1 - mse / np.var(y) if np.var(y) > 0 else np.nan,
            "mape": float(np.mean(np.abs(e[pos]) / y[pos]) * 100) if pos.any() else np.nan, "n_pos": int(pos.sum())}


# --------------------------------------------------------------------------- satu fold
def jalankan_fold(k, nyata, args, kolom):
    Xte_all, Yte = nyata[k]
    lab_te = label(Yte)
    latih_ids = [j for j in FOLDS if j != k]
    Xn = np.vstack([nyata[j][0] for j in latih_ids])
    Yn = np.vstack([nyata[j][1] for j in latih_ids])
    lengan = [] if args.tanpa_nyata else [("nyata", "nyata", 0, Xn, Yn)]
    for gen in args.gen:
        for s in args.seeds:
            Xs, Ys, asal = muat_sintetis(gen, s, k)
            assert set(asal) <= set(latih_ids)
            lengan.append((f"{gen}_s{s}", gen, s, np.vstack([Xn, Xs]), np.vstack([Yn, Ys])))
    baris, roc, info = [], [], []
    for nm_l, grup, seed, X, Y in lengan:
        info.append({"fold_uji": k, "lengan": nm_l, "n_latih": len(X), "n_nyata_latih": len(Xn),
                     "n_sintetis_latih": len(X) - len(Xn), "n_uji": len(Xte_all)})
        lab = label(Y)
        for var, cols in kolom.items():
            sc = StandardScaler().fit(Xn[:, cols])          # skala dari nyata latih saja
            Xa, Xt = sc.transform(X[:, cols]), sc.transform(Xte_all[:, cols])
            dasar = {"fold_uji": k, "lengan": nm_l, "generator": grup, "seed": seed, "varian": var}
            for tg in args.target_k:
                y, yt = lab[tg], lab_te[tg]
                for m in args.models:
                    if y.all() or not y.any():
                        continue
                    t0 = time.time()
                    mdl = MODEL_K[m]().fit(Xa, y)
                    met, tpr = metrik_k(yt, skor(mdl, Xt))
                    baris.append({**dasar, "tugas": "klasifikasi", "target": tg, "model": m, **met,
                                  "n_pos_uji": int(yt.sum()), "prevalensi_uji": yt.mean(), "detik": time.time() - t0})
                    if tpr is not None:
                        roc.append({**dasar, "target": tg, "model": m, **{f"tpr_{i}": v for i, v in enumerate(tpr)}})
            for tg in args.target_r:
                j = AKSI.index(REGR[tg])
                y, yt = Y[:, j], Yte[:, j]
                patokan = 0.0 if REGR[tg] in DOSIS else float(np.median(y))
                baris.append({**dasar, "tugas": "regresi", "target": tg, "model": "tebakan_patokan",
                              **metrik_r(yt, np.full(len(yt), patokan))})
                for m in args.models:
                    t0 = time.time()
                    mdl = MODEL_R[m]().fit(Xa, y)
                    baris.append({**dasar, "tugas": "regresi", "target": tg, "model": m,
                                  **metrik_r(yt, mdl.predict(Xt)), "detik": time.time() - t0})
    return baris, roc, info


# --------------------------------------------------------------------------- ringkasan & banding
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


METRIK = {"klasifikasi": ["auc", "pr_auc"], "regresi": ["rmse", "mse", "mae", "r2", "mape"]}
LEBIH_BAIK_NAIK = {"auc", "pr_auc", "r2"}


def per_grup(pf):
    """Rata2 seed per fold -> 1 nilai per (fold, generator)."""
    kunci = ["fold_uji", "generator", "varian", "tugas", "target", "model"]
    num = ["auc", "pr_auc", "rmse", "mse", "mae", "r2", "mape", "prevalensi_uji", "n_pos_uji"]
    return pf.groupby(kunci, as_index=False)[[c for c in num if c in pf]].mean()


def ringkas(g):
    rows = []
    for (gen, var, tugas, tg, m), d in g.groupby(["generator", "varian", "tugas", "target", "model"]):
        r = {"generator": gen, "varian": var, "tugas": tugas, "target": tg, "model": m}
        for me in METRIK[tugas]:
            v = d[me].dropna()
            r.update({f"n_fold_{me}": len(v), f"median_{me}": v.median(), f"mean_{me}": v.mean(),
                      f"min_{me}": v.min(), f"max_{me}": v.max()})
        if tugas == "klasifikasi":
            r["median_prevalensi_uji"] = d.loc[d.auc.notna(), "prevalensi_uji"].median()
        rows.append(r)
    return pd.DataFrame(rows)


def banding(g):
    rows = []
    piv_kunci = ["fold_uji", "varian", "tugas", "target", "model"]
    for a, b in ([("v5k5", "nyata"), ("v8", "nyata"), ("v8", "v5k5"), ("monod", "nyata"), ("monod", "v5k5"),
                 ("monod", "v8"), ("v8fm", "nyata"), ("v8fm", "v8"), ("v8fm", "monod"),
                 ("monodk", "nyata"), ("monodk", "monod"), ("monodk", "v8"),
                  ("campur", "nyata"), ("campur", "var"), ("campur", "monodk"),
                  ("campur_copula", "nyata"), ("campur_copula", "copula"), ("campur_copula", "monodk"),
                  ("campur_copula", "campur")]
                 + [(p, q) for p in PEMBANDING for q in ("nyata", "monodk")]):
        A = g[g.generator == a].set_index(piv_kunci)
        B = g[g.generator == b].set_index(piv_kunci)
        if A.empty or B.empty:
            continue
        j = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
        for (var, tugas, tg, m), d in j.groupby(level=["varian", "tugas", "target", "model"]):
            for me in METRIK[tugas]:
                x = d[[f"{me}_a", f"{me}_b"]].dropna()
                if x.empty:
                    continue
                dif = x[f"{me}_a"] - x[f"{me}_b"]
                naik = me in LEBIH_BAIK_NAIK
                p = wilcoxon(dif).pvalue if len(dif) > 1 and np.any(dif != 0) else np.nan
                rows.append({"banding": f"{a} vs {b}", "varian": var, "tugas": tugas, "target": tg, "model": m,
                             "metrik": me, "n_fold": len(dif), "n_lebih_baik": int(((dif > 0) if naik else (dif < 0)).sum()),
                             "median_a": x[f"{me}_a"].median(), "median_b": x[f"{me}_b"].median(),
                             "median_selisih": dif.median(), "mean_selisih": dif.mean(), "p_wilcoxon": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, idx in out.groupby(["banding", "varian", "tugas", "model", "metrik"]).groups.items():
        out.loc[idx, "p_holm"] = _holm(out.loc[idx, "p_wilcoxon"])
    return out


def selesaikan(awal_list, awal, seed_saja=None):
    """Gabung per_fold & roc_per_fold dari satu/lebih bagian -> ringkasan, banding, roc (rata2 vertikal).
    seed_saja (7 Des): hanya baris seed generator itu (lengan nyata tercatat seed 0) -> banding antar generator seed sama."""
    pf = pd.concat([pd.read_csv(f"{a}_per_fold.csv") for a in awal_list], ignore_index=True)
    rc = pd.concat([pd.read_csv(f"{a}_roc_per_fold.csv") for a in awal_list], ignore_index=True)
    if seed_saja is not None:
        pf = pf[pf.seed == seed_saja]
        if "seed" in rc:
            rc = rc[rc.seed == seed_saja]
    dup = pf.duplicated(["fold_uji", "lengan", "varian", "tugas", "target", "model"]).sum()
    assert dup == 0, f"{dup} baris ganda antar bagian"
    if len(awal_list) > 1 or seed_saja is not None:
        pf.to_csv(f"{awal}_per_fold.csv", index=False)
        pd.concat([pd.read_csv(f"{a}_info_fold.csv") for a in awal_list]).to_csv(f"{awal}_info_fold.csv", index=False)
    g = per_grup(pf)
    rk = ringkas(g)
    rk.to_csv(f"{awal}_ringkasan.csv", index=False)
    bd = banding(g)
    bd.to_csv(f"{awal}_banding.csv", index=False)
    tcol = [c for c in rc if c.startswith("tpr_")]
    rc = rc.groupby(["fold_uji", "generator", "varian", "target", "model"], as_index=False)[tcol].mean()
    agg = rc.groupby(["generator", "varian", "target", "model"])[tcol]
    out = agg.mean()
    out.columns = [f"tpr_fpr{FPR[int(c.split('_')[1])]:.2f}" for c in out.columns]
    out.insert(0, "n_fold", agg.size())
    out.reset_index().to_csv(f"{awal}_roc.csv", index=False)
    print(f"folds: {sorted(pf.fold_uji.unique())}")
    for var in rk.varian.unique():
        lihat = rk[(rk.varian == var) & (rk.tugas == "klasifikasi")]
        print(f"\n=== Klasifikasi, median AUC lintas fold ({var}) ===")
        print(lihat.pivot_table(index=["target", "model"], columns="generator", values="median_auc").round(3).to_string())
    b = bd[(bd.varian == "lengkap") & (bd.metrik == "auc")]
    print("\n=== Banding AUC (lengkap) ===")
    print(b[["banding", "target", "model", "n_fold", "n_lebih_baik", "median_selisih", "p_wilcoxon", "p_holm"]]
          .round(4).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    ap.add_argument("--gen", nargs="*", default=GEN, choices=GEN_SEMUA)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--models", nargs="+", default=list(MODEL_K), choices=list(MODEL_K))
    ap.add_argument("--target-k", nargs="+", default=list(KLAS), choices=list(KLAS))
    ap.add_argument("--target-r", nargs="*", default=list(REGR), choices=list(REGR))
    ap.add_argument("--varian", nargs="+", default=list(VARIAN), choices=list(VARIAN))
    ap.add_argument("--tag", default="")
    ap.add_argument("--gabung", nargs="+", default=None,
                    help="tag bagian yg sudah jalan -> gabung jadi keluaran bertag --tag (tanpa melatih)")
    ap.add_argument("--tanpa-ringkasan", action="store_true", help="bagian paralel: hanya per_fold/roc/info")
    ap.add_argument("--tanpa-nyata", action="store_true",
                    help="lewati lengan nyata (sudah ada di run lain; mis. --gen monod lalu --gabung dgn bagian1..4)")
    ap.add_argument("--seed-saja", type=int, default=None, help="7 Des, dgn --gabung: hanya seed generator ini")
    args = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "literatur_2026-11-15"))
    from tanpa_ecoqos import matikan   # job latar di PC lab dikurung E-core tanpa ini
    matikan()
    awal = os.path.join("outputs", f"prediksi_treatment_b_{TANGGAL}" + (f"_{args.tag}" if args.tag else ""))
    if args.gabung:
        if os.path.exists(f"{awal}_ringkasan.csv"):
            raise SystemExit(f"{awal}_ringkasan.csv sudah ada (tidak menimpa)")
        selesaikan([os.path.join("outputs", f"prediksi_treatment_b_{TANGGAL}_{t}") for t in args.gabung], awal, args.seed_saja)
        return 0
    if os.path.exists(f"{awal}_per_fold.csv"):
        raise SystemExit(f"{awal}_per_fold.csv sudah ada; pakai --tag lain (tidak menimpa)")
    nf = nama_fitur()
    kolom = {v: [i for i, n in enumerate(nf) if n.rsplit("_", 1)[0] in VARIAN[v][0]
                 and (VARIAN[v][1] is None or n.rsplit("_", 1)[1] in VARIAN[v][1])] for v in args.varian}
    for v, c in kolom.items():
        print(f"varian {v}: {len(c)} fitur")

    t0 = time.time()
    nyata = muat_nyata()
    data = []
    for k, (X, Y) in nyata.items():
        lab = label(Y)
        data.append({"kultur": k, "n_sampel": len(X), **{f"n_{t}": int(v.sum()) for t, v in lab.items()}})
    pd.DataFrame(data).to_csv(f"{awal}_data.csv", index=False)
    print(pd.DataFrame(data).to_string(index=False), flush=True)

    semua, roc, info = [], [], []
    for k in args.folds:
        t1 = time.time()
        b, r, i = jalankan_fold(k, nyata, args, kolom)
        semua += b
        roc += r
        info += i
        pd.DataFrame(semua).to_csv(f"{awal}_per_fold.csv", index=False)   # simpan berkala
        pd.DataFrame(roc).to_csv(f"{awal}_roc_per_fold.csv", index=False)
        pd.DataFrame(info).to_csv(f"{awal}_info_fold.csv", index=False)
        print(f"fold K{k} selesai {time.time() - t1:.0f} s (total {time.time() - t0:.0f} s)", flush=True)
    if not args.tanpa_ringkasan:
        selesaikan([awal], awal)
    print(f"\nselesai {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Uji treatment langkah 3, versi cek "efek palsu": apakah world model meramal efek dosis yang tidak ada di data?

Dipanggil lewat ``python uji_treatment.py --langkah 3 [...]`` (lihat argumen di ``main``). Butuh
``outputs/uji_treatment_l1_kejadian.csv`` (langkah 1).

Per fold LOCO k (``ml_loco.FOLDS``, kultur uji k tidak pernah dilihat model):
* Latih (sama dgn ``ml_loco.py``): ``nyata`` = transisi nyata 12 kultur lain; ``nyata+v5`` = nyata + sampel acak
  sintetis v5 rasio 1 (``random_state=k``) dari cache ``outputs/loco_gen_gen_v5[_sK]/`` (seed generator 0-4).
  Standardizer di-fit dari nyata latih. Model: LR/RF/HGB (``ml_general_utility.MODEL_FACTORIES``, satu model
  per fitur state, sama dgn ``_fit_eval_one``) dan opsional PETS (``pets_loco._train``: 90 % nyata latih,
  10 % validasi dalam, 35 epoch, seed latih 0; ``nyata+v5`` hanya seed generator 0). ``pets_seed_penuh``
  (``--pets-seed-penuh``, 15 Nov): PETS seed k = seed latih k utk ``nyata`` dan ``nyata+v5`` + seed generator k
  utk ``nyata+v5`` (pola ``pets_loco.py --train-seed k``); seed 0 sama persis dgn run lama.
* Kejadian dosis kultur k = kejadian langkah 1 (NaHCO3/molase/alga, horizon 1 & 4 jam, subset ``semua``).
  Rollout 15 menit dari state NYATA di awal kejadian s sampai e+16, aksi nyata utk semua langkah, kecuali
  aksi yg diuji di bin [s, e]: ``fakta`` (asli), ``nol`` (dinolkan), ``ganda`` (x2). Aksi lain ditahan.
      efek_model (nol)   = rata2(x_fakta - x_nol)[e+h-3 .. e+h]   -> padanan efek nyata langkah 1
      efek_model (ganda) = rata2(x_ganda - x_fakta)[e+h-3 .. e+h]
  z_model = efek_model / (1,4826 x MAD pembanding nyata kejadian itu, dari langkah 1 = efek / z).
* RMSE satu langkah (delta 15 menit) di jendela sekitar dosis [s-4, e+16] vs di luarnya, utk model dan
  tebakan nol (delta = 0).

Ringkasan per model x latih x skenario x aksi x generasi x fitur x horizon (``nyata+v5`` = rata2 efek 5 seed per
kejadian dulu): median efek model & nyata utk kejadian yg sama, median |z|, Wilcoxon unit kultur (median per
kultur) utk efek model != 0 dan efek model != efek nyata; Holm per model x latih x skenario.
``efek_palsu`` = efek model konsisten (p_holm_model < 0,05) DAN besar (median |z_model| >= 0,5) -- langkah 1
tidak menemukan efek nyata yg signifikan di sel mana pun.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import ACTION_FEATURES, STATE_FEATURES
from data.data_pipeline import TransitionStandardizer
from evaluation.ml_general_utility import MODEL_FACTORIES
from evaluation.ml_loco import A_COLS, D_COLS, FOLDS, S_COLS, _holm, _transitions

KODE = {"LinearRegression": "LR", "RandomForest": "RF", "HistGradientBoosting": "HGB", "PETS": "PETS"}
AKSI_KOLOM = {"NaHCO3": "nahco3_dose", "molase": "molasses_dose", "alga": "algae_dose"}
H_LANGKAH = {1: 4, 4: 16}
MAX_H = 16
SKENARIO = ["nol", "ganda"]
# cache sintetis utk latih "nyata+v5": gen_v5 (default) atau UJI_L3_GEN=gen_v5k5 (15 Nov, + K5, 14 fold)
GEN_BASE = os.environ.get("UJI_L3_GEN", "gen_v5")
GEN_TAGS = [GEN_BASE] + [f"{GEN_BASE}_s{i}" for i in range(1, 5)]


def _fit_sklearn(name, X, y_norm, std):
    models = []
    for i in range(len(STATE_FEATURES)):
        m = MODEL_FACTORIES[name]()
        m.fit(X, y_norm[:, i])
        models.append(m)

    def f(Xq):
        return std.inverse_transform_target(np.column_stack([m.predict(Xq) for m in models]))
    return f


def _fit_pets(fit_df, inner_val, std, seed, ckpt):
    from evaluation.pets_loco import _cfg, _train
    cfg = _cfg(35)
    ens = _train(fit_df, inner_val, std, cfg, seed, ckpt)

    def f(Xq):
        out = ens.predict(Xq[:, :cfg.state_dim], Xq[:, cfg.state_dim:], return_numpy=True)
        return std.inverse_transform_target(out["mean"])
    return f


def kejadian_l1(path: str) -> pd.DataFrame:
    l1 = pd.read_csv(path, parse_dates=["t_mulai"])
    l1 = l1[l1.aksi.isin(AKSI_KOLOM) & l1.horizon_jam.isin(H_LANGKAH)].copy()
    l1["mad_pembanding"] = np.where(l1.z.abs() > 0, l1.efek / l1.z, np.nan)
    return l1


def rollout(f, std, S, A, events):
    """events: list (s, e, kolom_aksi, skenario). Return x_hat (n_traj, MAX_H+maxL+1, 12)."""
    n = len(S)
    T = np.array([min(e - s + MAX_H, n - 1 - s) for s, e, _, _ in events])
    steps = int(T.max())
    x = np.zeros((len(events), steps + 1, S.shape[1]))
    acts = np.zeros((len(events), steps, A.shape[1]))
    for i, (s, e, col, sk) in enumerate(events):
        x[i, 0] = S[s]
        a = A[s:s + T[i]].copy()
        if col is not None:
            j = ACTION_FEATURES.index(col)
            a[:e - s + 1, j] *= 0.0 if sk == "nol" else 2.0
        acts[i, :T[i]] = a
        acts[i, T[i]:] = a[-1]
    for t in range(steps):
        x[:, t + 1] = x[:, t] + f(std.transform_input(x[:, t], acts[:, t]))
    return x


def efek_fold(f, std, S, A, ev: pd.DataFrame):
    """ev: kejadian unik kultur ini (aksi, s, e). Return baris efek model per kejadian x skenario x fitur x horizon."""
    if ev.empty:            # mis. K2: satu-satunya dosis ada di awal kultur (dibuang langkah 1)
        return []
    trajs = []
    for r in ev.itertuples():
        trajs.append((r.s, r.e, None, "fakta"))
        for sk in SKENARIO:
            trajs.append((r.s, r.e, AKSI_KOLOM[r.aksi], sk))
    x = rollout(f, std, S, A, trajs)
    fi = [STATE_FEATURES.index(c) for c in ["ph", "nh3", "tss", "do", "cod", "solar_radiation"]]
    rows = []
    for i, r in enumerate(ev.itertuples()):
        fakta, nol, ganda = x[3 * i], x[3 * i + 1], x[3 * i + 2]
        L = r.e - r.s
        for jam, h in H_LANGKAH.items():
            end = L + h
            if end > len(fakta) - 1 or (r.s + end) >= len(S):
                continue
            w = slice(end - 3, end + 1)
            for sk, d in [("nol", fakta - nol), ("ganda", ganda - fakta)]:
                for j in fi:
                    rows.append({"aksi": r.aksi, "t_mulai": r.t_mulai, "horizon_jam": jam, "skenario": sk,
                                 "fitur": STATE_FEATURES[j], "efek_model": float(d[w, j].mean())})
    return rows


def rmse_dosis(f, std, test_df: pd.DataFrame, S_len: int, ev: pd.DataFrame):
    pred = f(std.transform_input(test_df[S_COLS].values, test_df[A_COLS].values))
    y = test_df[D_COLS].values
    pos = test_df["_pos"].to_numpy()
    mask = np.zeros(S_len, bool)
    for r in ev.itertuples():
        mask[max(r.s - 4, 0):min(r.e + MAX_H + 1, S_len)] = True
    m = mask[pos]
    rows = []
    for j, feat in enumerate(STATE_FEATURES):
        for nama, sel in [("dosis", m), ("luar", ~m)]:
            rows.append({"fitur": feat, "jendela": nama, "n": int(sel.sum()),
                         "rmse_model": float(np.sqrt(np.mean((y[sel, j] - pred[sel, j]) ** 2))),
                         "rmse_nol": float(np.sqrt(np.mean(y[sel, j] ** 2)))})
    return rows


def _wil(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return wilcoxon(x).pvalue if len(x) > 1 and np.any(x != 0) else np.nan


def ringkas(kej: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "latih", "skenario", "aksi", "fitur", "horizon_jam"]
    ev = (kej.groupby(keys + ["kultur", "generasi", "t_mulai"], as_index=False)
             .agg(efek_model=("efek_model", "mean"), efek_nyata=("efek", "first"), z_nyata=("z", "first"),
                  mad=("mad_pembanding", "first"), harapan=("harapan_neraca_massa", "first"),
                  n_seed=("seed", "nunique")))
    ev["z_model"] = ev.efek_model / ev["mad"]
    rows = []
    for gen, gl in {"K1-9": ["K1-9"], "K10-16": ["K10-16"], "K1-16": ["K1-9", "K10-16"]}.items():
        for key, g in ev[ev.generasi.isin(gl)].groupby(keys):
            pk = g.groupby("kultur").agg(m=("efek_model", "median"), n=("efek_nyata", "median"))
            rows.append({**dict(zip(keys, key)), "generasi": gen, "n_kejadian": len(g), "n_kultur": len(pk),
                         "n_seed": int(g.n_seed.max()),
                         "median_efek_model": g.efek_model.median(), "median_efek_nyata": g.efek_nyata.median(),
                         "median_abs_z_model": g.z_model.abs().median(), "median_abs_z_nyata": g.z_nyata.abs().median(),
                         "median_rasio_model_harapan": (g.efek_model / g.harapan).median() if g.harapan.notna().any() else np.nan,
                         "n_kultur_model_naik": int((pk.m > 0).sum()), "n_kultur_model_turun": int((pk.m < 0).sum()),
                         "p_model_kultur": _wil(pk.m), "p_model_vs_nyata_kultur": _wil(pk.m - pk.n)})
    s = pd.DataFrame(rows)
    for col in ["p_model_kultur", "p_model_vs_nyata_kultur"]:
        s[col.replace("p_", "p_holm_")] = np.nan
        for _, idx in s.groupby(["model", "latih", "skenario"]).groups.items():
            sub = s.loc[idx, col]
            ok = sub.notna()
            s.loc[sub[ok].index, col.replace("p_", "p_holm_")] = _holm(sub[ok].to_numpy())
    s["efek_palsu"] = (s.p_holm_model_kultur < 0.05) & (s.median_abs_z_model >= 0.5)
    s["bukan_sinyal_logger"] = np.where(s.fitur.isin(["cod", "do"]),
                                        s.generasi.map({"K1-9": "ya", "K10-16": "tidak", "K1-16": "sebagian"}), "tidak")
    return s


def dosis_besar(kej: pd.DataFrame, batas: float = 20.0) -> pd.DataFrame:
    """Molase dgn harapan neraca massa COD >= batas mg/L (batas sama dgn uji_treatment_l1_dosis_besar):
    efek model (rata-rata seed per kejadian) vs harapan vs efek nyata."""
    m = kej[(kej.aksi == "molase") & (kej.fitur == "cod") & (kej.harapan_neraca_massa >= batas)]
    keys = ["model", "latih", "skenario", "horizon_jam"]
    ev = (m.groupby(keys + ["kultur", "generasi", "t_mulai"], as_index=False)
           .agg(efek_model=("efek_model", "mean"), efek_nyata=("efek", "first"), harapan=("harapan_neraca_massa", "first")))
    rows = []
    for gen, gl in {"K1-9": ["K1-9"], "K10-16": ["K10-16"], "K1-16": ["K1-9", "K10-16"]}.items():
        for key, g in ev[ev.generasi.isin(gl)].groupby(keys):
            rows.append({**dict(zip(keys, key)), "generasi": gen, "batas_harapan_mgL": batas, "n_kejadian": len(g),
                         "kultur": " ".join(str(k) for k in sorted(g.kultur.unique())),
                         "median_harapan": g.harapan.median(), "median_efek_model": g.efek_model.median(),
                         "maks_efek_model": g.efek_model.max(), "median_efek_nyata": g.efek_nyata.median(),
                         "median_rasio_model_harapan": (g.efek_model / g.harapan).median(),
                         "median_rasio_nyata_harapan": (g.efek_nyata / g.harapan).median(),
                         "n_model_min_separuh_harapan": int((g.efek_model >= 0.5 * g.harapan).sum())})
    return pd.DataFrame(rows)


def ringkas_rmse(r: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in r.groupby(["model", "latih", "jendela", "fitur"]):
        g = g.groupby("fold_uji").agg(rmse_model=("rmse_model", lambda v: float(np.exp(np.log(v).mean()))),
                                      rmse_nol=("rmse_nol", "first"))
        skill = 1 - g.rmse_model / g.rmse_nol
        rows.append({**dict(zip(["model", "latih", "jendela", "fitur"], key)), "n_fold": len(g),
                     "median_skill": skill.median(), "n_fold_model_lebih_baik": int((skill > 0).sum()),
                     "median_rmse_model": g.rmse_model.median(), "median_rmse_nol": g.rmse_nol.median(),
                     "p_wilcoxon": _wil(np.log(g.rmse_model / g.rmse_nol))})
    s = pd.DataFrame(rows)
    s["p_holm"] = np.nan
    for _, idx in s.groupby(["model", "latih", "jendela"]).groups.items():
        sub = s.loc[idx, "p_wilcoxon"]
        ok = sub.notna()
        s.loc[sub[ok].index, "p_holm"] = _holm(sub[ok].to_numpy())
    return s


def jalankan(cultures, pre: str, models, latih, seeds, folds, l1_path, pets_seed_penuh=False):
    l1 = kejadian_l1(l1_path)
    real = _transitions({f"kultivasi_{k}": df for k, df in cultures.items()})
    pos = {}
    for k, d in cultures.items():
        pos[k] = pd.Series(np.arange(len(d)), index=d["timestamp"])
    real["_k"] = real["run_id"].str.split("_").str[1].astype(int)
    real["_pos"] = [pos[k][t] for k, t in zip(real["_k"], pd.to_datetime(real["timestamp"]))]
    parts = f"{pre}_parts"
    os.makedirs(parts, exist_ok=True)

    for k in folds:
        d = cultures[k]
        S, A = d[STATE_FEATURES].to_numpy(float), d[ACTION_FEATURES].to_numpy(float)
        ev = l1[l1.kultur == k][["aksi", "t_mulai", "lama_bin"]].drop_duplicates()
        ev["s"] = [int(pos[k][t]) for t in ev.t_mulai]
        ev["e"] = ev.s + ev.lama_bin - 1
        test_df = real[real._k == k]
        train_real = real[real._k != k]
        assert train_real._k.nunique() == len(FOLDS) - 1 and k not in set(train_real._k)
        for lt in latih:
            for sd in (seeds if lt == "nyata+v5" or (pets_seed_penuh and "PETS" in models) else [0]):
                for name in models:
                    if name == "PETS" and sd != 0 and not pets_seed_penuh:
                        continue
                    if name != "PETS" and lt == "nyata" and sd != 0:
                        continue
                    tag = f"{KODE[name]}_{lt.replace('+', '_')}_s{sd}_fold{k}"
                    fk, fr = os.path.join(parts, f"{tag}_kej.csv"), os.path.join(parts, f"{tag}_rmse.csv")
                    if os.path.exists(fk) and os.path.exists(fr):
                        continue
                    t0 = time.time()
                    syn = None
                    if lt == "nyata+v5":
                        pool = pd.read_csv(os.path.join("outputs", f"loco_gen_{GEN_TAGS[sd]}", f"synth_transitions_fold{k}.csv"))
                        syn = pool.sample(n=min(len(train_real), len(pool)), random_state=k)
                        assert int((syn["kultur_asli"] == k).sum()) == 0, f"BOCOR fold K{k}"
                    if name == "PETS":
                        rng = np.random.default_rng(1000)
                        is_val = rng.random(len(train_real)) < 0.10
                        fit_real, inner_val = train_real.loc[~is_val], train_real.loc[is_val]
                        std = TransitionStandardizer()
                        std.fit(fit_real)
                        fit_df = fit_real if syn is None else pd.concat([fit_real, syn], ignore_index=True)
                        f = _fit_pets(fit_df, inner_val, std, sd if pets_seed_penuh else 0, os.path.join(parts, "pets_ckpt_tmp"))
                    else:
                        std = TransitionStandardizer()
                        std.fit(train_real)
                        tr = train_real if syn is None else pd.concat([train_real, syn], ignore_index=True)
                        f = _fit_sklearn(name, std.transform_input(tr[S_COLS].values, tr[A_COLS].values),
                                         std.transform_target(tr[D_COLS].values), std)
                    meta = {"model": KODE[name], "latih": lt, "seed": sd, "kultur": k}
                    pd.DataFrame([{**meta, **r} for r in efek_fold(f, std, S, A, ev)]).to_csv(fk, index=False)
                    pd.DataFrame([{**meta, "fold_uji": k, **r} for r in rmse_dosis(f, std, test_df, len(S), ev)]
                                 ).to_csv(fr, index=False)
                    print(f"K{k} {tag}: {len(ev)} kejadian, {time.time() - t0:.0f}s", flush=True)

    kej = pd.concat([pd.read_csv(os.path.join(parts, p), parse_dates=["t_mulai"])
                     for p in sorted(os.listdir(parts))
                     if p.endswith("_kej.csv") and os.path.getsize(os.path.join(parts, p)) > 5], ignore_index=True)
    kej = kej.merge(l1[["aksi", "kultur", "generasi", "t_mulai", "horizon_jam", "fitur", "efek", "z",
                        "mad_pembanding", "harapan_neraca_massa", "volume_ml"]],
                    on=["aksi", "kultur", "t_mulai", "horizon_jam", "fitur"], how="inner")
    rm = pd.concat([pd.read_csv(os.path.join(parts, p)) for p in sorted(os.listdir(parts)) if p.endswith("_rmse.csv")],
                   ignore_index=True)
    return kej, rm

"""Kualitas data sintetis itu SENDIRI (bukan kegunaan augmentasi): keluaran generator skala 2.007
kultivasi (``outputs/scale2000/synth_scale2000_m*_filtered.csv``) vs 13 kultur nyata latih.

Melengkapi ``evaluate_distribusi.py`` (mean/std/skew dipool) & ``evaluate_hafalan.py`` (DCR) dgn:
  1. Sebaran per fitur: KS, Wasserstein / std_nyata.
  2. Dinamika: std perubahan 15-menit (sintetis/nyata), autokorelasi lag-1 (15 mnt) & lag-96 (24 j)
     dihitung per run lalu dimedian.
  3. Struktur antar-fitur: |korelasi_nyata - korelasi_sintetis| per pasangan fitur.
  4. Per kultur (sintetis-dari-k vs nyata-k): KS per fitur, dibandingkan dgn ACUAN alami = median
     KS nyata-k vs kultur nyata lain. "lebih mirip dari kultur lain" = KS_sintetis < acuan.
  5. Uji pembeda (discriminator): HistGradientBoosting membedakan baris nyata vs sintetis (state +
     perubahan 15-mnt + jam), CV dikelompokkan per kultur. AUC 0,5 = tak bisa dibedakan.
  6. DCR dgn acuan yg adil: jarak terdekat sintetis-k -> nyata-k dibanding jarak terdekat nyata-k ->
     kultur nyata LAIN (bukan nyata->nyata dalam deret yg sama, yg jaraknya kecil krn tetangga
     waktu).

  7. Bentuk deret: % langkah "garis lurus sempurna" (selisih kedua ~0) & amplitudo siklus harian.
  8. Discriminator juga di skala PER JAM (rata2 per jam) -- utk COD/DO/TDS K1-9 yg di data nyata
     cuma interpolasi titik lab, detail < 1 jam memang tidak bisa dinilai.

Jalankan:
    python evaluate_kualitas_sintetis.py                                   # outputs/scale2000 (decoder lama)
    python evaluate_kualitas_sintetis.py --synth-glob "outputs/scale2000_v2/synth_*_filtered.csv" --tag v2
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from config import STATE_FEATURES
from evaluation.evaluate_hafalan import _min_dist_chunked
from models.timevae_similar import load_cultures, DATASET_PATH, fit_scaler

SYNTH_GLOB = os.path.join("outputs", "scale2000", "synth_scale2000_m*_filtered.csv")
STEP = pd.Timedelta(minutes=15)


def _real() -> pd.DataFrame:
    frames = []
    for k, df in load_cultures(DATASET_PATH).items():
        d = df[["timestamp"] + STATE_FEATURES].copy()
        d["run_id"], d["kultur"] = f"kultivasi_{k}", k
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def _synth(pattern: str = SYNTH_GLOB) -> pd.DataFrame:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    frames = [pd.read_csv(p, usecols=["timestamp", "run_id", "kultur_asli"] + STATE_FEATURES,
                          parse_dates=["timestamp"]) for p in paths]
    s = pd.concat(frames, ignore_index=True).rename(columns={"kultur_asli": "kultur"})
    return s


def _add_deltas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["run_id", "timestamp"]).reset_index(drop=True)
    g = df.groupby("run_id", sort=False)
    ok = g["timestamp"].diff() == STEP
    for c in STATE_FEATURES:
        df[f"d_{c}"] = g[c].diff().where(ok)
    return df


def _autocorr(df: pd.DataFrame, lag: int, max_runs: int = 300) -> pd.Series:
    runs = df["run_id"].unique()
    if len(runs) > max_runs:
        runs = np.random.default_rng(0).choice(runs, max_runs, replace=False)
    vals = []
    for _, g in df[df["run_id"].isin(runs)].groupby("run_id"):
        vals.append({c: g[c].autocorr(lag) for c in STATE_FEATURES})
    return pd.DataFrame(vals).median()


def _linear_pct(df: pd.DataFrame, c: str) -> float:
    """% langkah dgn selisih kedua ~0 (segmen garis lurus sempurna)."""
    g = df.groupby("run_id", sort=False)[c]
    d2 = g.diff().groupby(df["run_id"], sort=False).diff()
    m = d2.notna()
    return float((d2[m].abs() <= 1e-6 * (df.loc[m, c].abs() + 1)).mean() * 100)


def _diurnal_amp(df: pd.DataFrame, c: str) -> float:
    """Amplitudo profil jam rata2 (setelah buang rata2 per run-hari)."""
    day = df["timestamp"].dt.floor("D")
    x = df[c] - df.groupby([df["run_id"], day])[c].transform("mean")
    prof = x.groupby(df["timestamp"].dt.hour).mean()
    return float(prof.max() - prof.min())


def _discriminate(D: pd.DataFrame, cols) -> float:
    X, y, groups = D[cols].to_numpy(np.float64), D["y"].to_numpy(), D["kultur"].to_numpy()
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=len(np.unique(groups))).split(X, y, groups):
        pred[te] = HistGradientBoostingClassifier(random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, pred)


def _balanced(real: pd.DataFrame, synth: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for k in sorted(real["kultur"].unique()):
        rk = real[real.kultur == k]
        sk = synth[synth.kultur == k]
        parts += [rk.assign(y=0), sk.sample(min(len(rk), len(sk)), random_state=0).assign(y=1)]
    return pd.concat(parts, ignore_index=True)


def _hourly(df: pd.DataFrame) -> pd.DataFrame:
    h = (df.assign(timestamp=df["timestamp"].dt.floor("h"))
         .groupby(["run_id", "kultur", "timestamp"], as_index=False)[STATE_FEATURES].mean())
    h = h.sort_values(["run_id", "timestamp"]).reset_index(drop=True)
    g = h.groupby("run_id", sort=False)
    ok = g["timestamp"].diff() == pd.Timedelta(hours=1)
    for c in STATE_FEATURES:
        h[f"d_{c}"] = g[c].diff().where(ok)
    return h


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth-glob", default=SYNTH_GLOB)
    ap.add_argument("--tag", default="", help="akhiran nama file keluaran")
    args = ap.parse_args(argv)
    OUT_PREFIX = os.path.join("outputs", "kualitas_sintetis" + (f"_{args.tag}" if args.tag else ""))

    print(f"Memuat nyata (13 kultur) & sintetis ({args.synth_glob})...")
    real = _add_deltas(_real())
    synth = _add_deltas(_synth(args.synth_glob))
    print(f"  nyata {len(real)} baris / {real.run_id.nunique()} run; sintetis {len(synth)} baris / {synth.run_id.nunique()} run")
    rng = np.random.default_rng(0)

    # 1-2. sebaran & dinamika per fitur
    ac1_r, ac1_s = _autocorr(real, 1), _autocorr(synth, 1)
    ac96_r, ac96_s = _autocorr(real, 96), _autocorr(synth, 96)
    keep = rng.choice(synth["run_id"].unique(), min(300, synth["run_id"].nunique()), replace=False)
    synth_runs = synth[synth["run_id"].isin(keep)]
    rows = []
    for c in STATE_FEATURES:
        r, s = real[c].dropna().to_numpy(), synth[c].dropna().to_numpy()
        s_sub = s[rng.choice(len(s), min(len(s), 200_000), replace=False)]
        dr, ds = real[f"d_{c}"].dropna(), synth[f"d_{c}"].dropna()
        rows.append({
            "fitur": c,
            "gap_mean_persen": (s.mean() - r.mean()) / abs(r.mean()) * 100,
            "rasio_std": s.std() / r.std(),
            "ks": ks_2samp(r, s_sub).statistic,
            "wasserstein_per_std": wasserstein_distance(r, s_sub) / r.std(),
            "p1_nyata": np.percentile(r, 1), "p1_sintetis": np.percentile(s, 1),
            "p99_nyata": np.percentile(r, 99), "p99_sintetis": np.percentile(s, 99),
            "rasio_std_delta15": ds.std() / dr.std(),
            "ks_delta15": ks_2samp(dr, ds.sample(min(len(ds), 200_000), random_state=0)).statistic,
            "autocorr_lag1_nyata": ac1_r[c], "autocorr_lag1_sintetis": ac1_s[c],
            "autocorr_24j_nyata": ac96_r[c], "autocorr_24j_sintetis": ac96_s[c],
            "linier_persen_nyata": _linear_pct(real, c), "linier_persen_sintetis": _linear_pct(synth_runs, c),
            "amp_harian_nyata": _diurnal_amp(real, c), "amp_harian_sintetis": _diurnal_amp(synth_runs, c),
        })
    per_fitur = pd.DataFrame(rows)

    # 3. struktur korelasi
    cr, cs = real[STATE_FEATURES].corr(), synth[STATE_FEATURES].corr()
    iu = np.triu_indices(len(STATE_FEATURES), 1)
    diff = (cr - cs).abs().to_numpy()[iu]
    pairs = [(STATE_FEATURES[i], STATE_FEATURES[j]) for i, j in zip(*iu)]
    korelasi = pd.DataFrame({"fitur_a": [p[0] for p in pairs], "fitur_b": [p[1] for p in pairs],
                             "korelasi_nyata": cr.to_numpy()[iu], "korelasi_sintetis": cs.to_numpy()[iu],
                             "selisih_abs": diff}).sort_values("selisih_abs", ascending=False)

    # 4 & 6. per kultur
    center, scale = fit_scaler(real[STATE_FEATURES].to_numpy(np.float64))
    kultur_rows, dcr_rows = [], []
    for k in sorted(real["kultur"].unique()):
        rk = real[real.kultur == k]
        sk = synth[synth.kultur == k]
        others = real[real.kultur != k]
        for c in STATE_FEATURES:
            ks_syn = ks_2samp(rk[c], sk[c].sample(min(len(sk), 50_000), random_state=0)).statistic
            ks_ref = np.median([ks_2samp(rk[c], real.loc[real.kultur == j, c]).statistic
                                for j in real["kultur"].unique() if j != k])
            kultur_rows.append({"kultur": k, "fitur": c, "ks_sintetis_vs_nyata": ks_syn,
                                "ks_acuan_kultur_lain": ks_ref, "lebih_mirip_dari_kultur_lain": ks_syn < ks_ref})
        Xr = (rk[STATE_FEATURES].to_numpy(np.float64) - center) / scale
        Xo = (others[STATE_FEATURES].to_numpy(np.float64) - center) / scale
        Xs = (sk[STATE_FEATURES].to_numpy(np.float64) - center) / scale
        Xs = Xs[rng.choice(len(Xs), 800, replace=False)]
        Xq = Xr[rng.choice(len(Xr), 800, replace=False)]
        dcr_rows.append({"kultur": k, "n_run_sintetis": sk.run_id.nunique(),
                         "dcr_sintetis_ke_nyata_k": _min_dist_chunked(Xs, Xr).mean(),
                         "dcr_nyata_k_ke_kultur_lain": _min_dist_chunked(Xq, Xo).mean()})
    per_kultur = pd.DataFrame(kultur_rows)
    dcr = pd.DataFrame(dcr_rows)
    dcr["rasio"] = dcr["dcr_sintetis_ke_nyata_k"] / dcr["dcr_nyata_k_ke_kultur_lain"]

    # 5 & 8. discriminator, CV per kultur (15 menit & per jam)
    d_all = [f"d_{c}" for c in STATE_FEATURES]
    D = _balanced(real, synth)
    hour = D["timestamp"].dt.hour + D["timestamp"].dt.minute / 60
    D["jam_sin"], D["jam_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    Dh = _balanced(_hourly(real), _hourly(synth[synth["run_id"].isin(keep)]))
    disc = [
        {"skala": "15 menit", "fitur_input": "state_saja", "auc": _discriminate(D, STATE_FEATURES)},
        {"skala": "15 menit", "fitur_input": "state+delta+jam", "auc": _discriminate(D, STATE_FEATURES + d_all + ["jam_sin", "jam_cos"])},
        {"skala": "per jam", "fitur_input": "state_saja", "auc": _discriminate(Dh, STATE_FEATURES)},
        {"skala": "per jam", "fitur_input": "state+delta", "auc": _discriminate(Dh, STATE_FEATURES + d_all)},
    ]
    for c in STATE_FEATURES:  # fitur mana yg dinamikanya paling "membocorkan" sintetis
        disc.append({"skala": "15 menit", "fitur_input": f"{c}+d_{c}", "auc": _discriminate(D, [c, f"d_{c}"])})
    single = []  # AUC satu kolom saja
    for c in STATE_FEATURES + d_all:
        v = D[c].fillna(D[c].median()).to_numpy()
        a = roc_auc_score(D["y"], v)
        single.append({"fitur": c, "auc_satu_fitur": max(a, 1 - a)})
    disc = pd.DataFrame(disc)

    per_fitur.to_csv(f"{OUT_PREFIX}_per_fitur.csv", index=False)
    korelasi.to_csv(f"{OUT_PREFIX}_korelasi.csv", index=False)
    per_kultur.to_csv(f"{OUT_PREFIX}_per_kultur.csv", index=False)
    dcr.to_csv(f"{OUT_PREFIX}_dcr_per_kultur.csv", index=False)
    disc.to_csv(f"{OUT_PREFIX}_discriminator.csv", index=False)
    pd.DataFrame(single).to_csv(f"{OUT_PREFIX}_discriminator_satu_fitur.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", None):
        print("\n=== 1-2. Sebaran & dinamika per fitur ===")
        print(per_fitur.round(3).to_string(index=False))
        print(f"\n=== 3. Korelasi antar-fitur: rata2 |selisih| = {diff.mean():.3f}, maks = {diff.max():.3f} ===")
        print(korelasi.head(8).round(3).to_string(index=False))
        print("\n=== 4. Per kultur: proporsi (kultur x fitur) sintetis lebih mirip ke kultur asalnya drpd kultur nyata lain ===")
        print(f"  total: {per_kultur['lebih_mirip_dari_kultur_lain'].mean()*100:.1f}%")
        print(per_kultur.groupby("fitur")["lebih_mirip_dari_kultur_lain"].mean().mul(100).round(0).to_string())
        print(per_kultur.groupby("kultur")[["ks_sintetis_vs_nyata", "ks_acuan_kultur_lain"]].median().round(3).to_string())
        print("\n=== 5. Discriminator (AUC, CV per kultur; 0,5 = tak bisa dibedakan) ===")
        print(disc.round(3).to_string(index=False))
        print(pd.DataFrame(single).sort_values("auc_satu_fitur", ascending=False).head(8).round(3).to_string(index=False))
        print("\n=== 6. DCR per kultur (rasio < 1: sintetis lebih dekat ke kultur asalnya drpd kultur lain) ===")
        print(dcr.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

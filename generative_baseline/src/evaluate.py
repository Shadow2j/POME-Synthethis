"""Tahap 5 — evaluasi generatif (distribusi, struktur, fisis, hafalan, lab).

Menghasilkan tabel di ``outputs/`` dan gambar di ``outputs/figs/``:
  * ``metrics_distribution.csv`` — KS & Wasserstein per variabel (ruang skala)
  * ``metrics_structure.csv``    — jarak matriks korelasi (Frobenius) & ACF
  * ``metrics_physical.csv``     — kepatuhan fisik (DO<=DO_sat, pH, non-negatif,
    fraksi clip batas keras, rasio turunan)
  * ``metrics_memorization.csv`` — jarak ke record latih terdekat vs baseline nyata
  * ``metrics_lab.csv``          — acuan lab harian (bias lintas-modalitas, Spearman)
  * ``summary_all_models.csv``   — ringkasan satu baris per model
  * ``metrics_per_kultur.csv``   — metrik **per kultivasi** (bahan mentah uji
    berpasangan di ``src/stats_tests.py``; long: model, seed, kultivasi, metrik,
    variabel, nilai)

Jalankan: ``python -m src.evaluate``
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance, spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import features as F
from .baselines import base, copula as copula_mod, var as var_mod
from .load import load_config, load_lab
from .temporal import (dtw_baseline_by_variable, per_culture_dtw_psd,
                       temporal_metrics)

FIGS_DIR = os.path.join(base.OUTPUTS_DIR, "figs")

PH_LOW, PH_HIGH = 6.0, 10.5


# --------------------------------------------------------------------------- #
# Sumber sintetis
# --------------------------------------------------------------------------- #
def build_synthetics(cfg, df, pre, train) -> dict[str, dict[int, pd.DataFrame]]:
    """Kumpulkan sintetis per model -> per seed (memori ~moderat)."""
    out: dict[str, dict[int, pd.DataFrame]] = {"var": {}, "copula": {}}
    for seed in cfg["seeds"]:
        out["var"][seed] = var_mod.generate(cfg, df, pre, train, seed=seed)
        out["copula"][seed] = copula_mod.generate(cfg, df, pre, train, seed=seed)
    for kind in ("timevae", "timegan", "diffusion", "hybrid"):
        for path in sorted(glob.glob(os.path.join(base.OUTPUTS_DIR,
                                                  f"synth_{kind}_seed*.npz"))):
            seed = int(os.path.basename(path).split("seed")[-1].split(".")[0])
            out.setdefault(kind, {})[seed] = base.load_frame_npz(path)
    return out


# --------------------------------------------------------------------------- #
# Metrik
# --------------------------------------------------------------------------- #
def dist_metrics(real, synth, generated) -> dict:
    rows = {}
    for c in generated:
        r = real[c].to_numpy(dtype=float)
        s = synth[c].to_numpy(dtype=float)
        rows[c] = {"ks": float(ks_2samp(r, s).statistic),
                   "wasserstein": float(wasserstein_distance(r, s))}
    return rows


def _acf(x: np.ndarray, lag: int) -> float:
    x = x - x.mean()
    denom = np.dot(x, x)
    if denom <= 0:
        return 0.0
    return float(np.dot(x[lag:], x[:-lag]) / denom)


def _acf_per_culture(frame, col, lag) -> dict[int, float]:
    """ACF per kultivasi (kunci = nomor kultivasi)."""
    out: dict[int, float] = {}
    for k, d in frame.groupby("kultivasi"):
        if len(d) > lag:
            out[int(k)] = _acf(d[col].to_numpy(dtype=float), lag)
    return out


def _acf_by_culture(frame, col, lag):
    vals = list(_acf_per_culture(frame, col, lag).values())
    return np.mean(vals) if vals else np.nan


def structure_metrics(real, synth, generated, lags=(1, 2, 3, 6, 12)) -> dict:
    cr = real[generated].corr().to_numpy()
    cs = synth[generated].corr().to_numpy()
    fro = float(np.linalg.norm(cs - cr, ord="fro"))
    acf = {}
    for lag in lags:
        dr = np.mean([abs(_acf_by_culture(real, c, lag)
                          - _acf_by_culture(synth, c, lag)) for c in generated])
        acf[f"acf_lag{lag}_diff"] = float(dr)
    out = {"corr_frobenius": fro}
    out.update(acf)
    return out


def _molase_cod_values(frame) -> list[float]:
    """Kopling molase->COD **per kultivasi** (lihat ``_molase_cod_coupling``)."""
    vals = []
    for _, d in frame.groupby("kultivasi"):
        d = d.sort_values("hari_ke", kind="stable")
        if "pump2_cum" not in d.columns:
            return []
        cum = d["pump2_cum"].to_numpy(dtype=float)
        mol = np.diff(cum, prepend=cum[:1])
        cod = d["1_cod(mg/L)"].to_numpy(dtype=float)
        best = 0.0
        for h in range(1, 7):
            if len(cod) <= h:
                break
            dcod = cod[h:] - cod[:-h]
            m = mol[:-h]
            if m.std() < 1e-9 or dcod.std() < 1e-9:
                continue
            sp = spearmanr(m, dcod).correlation
            if sp == sp and abs(sp) > abs(best):
                best = float(sp)
        vals.append(best)
    return vals


def _molase_cod_coupling(frame, return_spread: bool = False):
    """Kopling neraca massa molase->COD (proksi neraca massa, tanpa asumsi).

    Untuk tiap kultivasi: korelasi rank (Spearman) antara **penambahan molase
    per jam** dan **perubahan COD h jam ke depan**, diambil |korelasi| terbesar
    pada h=1..6. Rata-rata antar-kultivasi. Nilai nyata vs sintetis yang mirip
    berarti generator menirukan kopling dosis molase terhadap COD.

    Penutupan neraca massa absolut tidak dapat diidentifikasi dari data yang ada
    (volume kultur & COD molase tidak tercatat) -> dilaporkan sebagai proksi.
    ``return_spread=True`` memberi ``(mean, sd)`` dengan sd = sebaran antar-kultur
    (ddof=1) supaya ketidakpastian ikut dilaporkan (untuk nyata: 14 kultur latih).
    """
    vals = _molase_cod_values(frame)
    if not vals:
        return (np.nan, np.nan) if return_spread else np.nan
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return (m, sd) if return_spread else m


def physical_metrics(real, synth, generated, clip: dict | None = None) -> dict:
    clip = clip or {}
    tds = synth["1_tds(ppm)"].to_numpy(dtype=float)
    do_sat = F.do_saturation_mgL(
        synth["1_temp_air(C)"].to_numpy(dtype=float),
        synth["2_pressure(hPa)"].to_numpy(dtype=float),
        F.salinity_from_tds(tds))
    do_ok = float(np.mean(synth["1_do(mg/L)"].to_numpy() <= do_sat * 1.02))
    ph = synth["1_ph"].to_numpy(dtype=float)
    ph_ok = float(np.mean((ph >= PH_LOW) & (ph <= PH_HIGH)))
    toc_err = float(np.mean(np.abs(
        synth["1_toc(mg/L)"] / synth["1_cod(mg/L)"].replace(0, np.nan)
        - F.TOC_PER_COD).dropna()))
    tss_err = float(np.mean(np.abs(
        synth["1_tss(mg/L)"] / synth["1_turbidity(NTU)"].replace(0, np.nan)
        - F.TSS_PER_TURBIDITY).dropna()))
    # bandingkan dengan data nyata (DO_sat real)
    do_sat_r = F.do_saturation_mgL(
        real["1_temp_air(C)"].to_numpy(dtype=float),
        real["2_pressure(hPa)"].to_numpy(dtype=float),
        F.salinity_from_tds(real["1_tds(ppm)"].to_numpy(dtype=float)))
    do_ok_real = float(np.mean(real["1_do(mg/L)"].to_numpy() <= do_sat_r * 1.02))
    if "_clip_violated" in synth.columns:
        # Fraksi BARIS yang harus dipaksa masuk batas fisik (≥1 kanal mustahil),
        # dihitung PADA subset baris yang benar-benar dievaluasi (bukan seluruh
        # tabel tersimpan). Bukan maksimum fraksi per-kanal — itu `clip_frac_cod`.
        clip_row = float(np.mean(synth["_clip_violated"].to_numpy(dtype=float)))
    else:
        clip_row = float(max(clip.values())) if clip else 0.0
    coup_m, coup_s = _molase_cod_coupling(synth, True)
    coup_r, coup_rs = _molase_cod_coupling(real, True)
    return {"do_leq_sat_frac": do_ok, "do_leq_sat_frac_real": do_ok_real,
            "ph_wajar_frac": ph_ok,
            "clip_row_frac": clip_row,
            "clip_frac_cod": float(clip.get("1_cod(mg/L)", 0.0)),
            "toc_ratio_mae": toc_err, "tss_ratio_mae": tss_err,
            "cod_molase_coupling": coup_m, "cod_molase_coupling_sd": coup_s,
            "cod_molase_coupling_real": coup_r,
            "cod_molase_coupling_real_sd": coup_rs}


def _min_dist_chunked(a, b, chunk: int = 1000) -> np.ndarray:
    """Jarak minimum tiap baris ``a`` ke himpunan ``b`` (dipecah agar hemat memori)."""
    out = np.full(len(a), np.inf)
    for i in range(0, len(b), chunk):
        bb = b[i:i + chunk]
        d = np.sqrt(((a[:, None, :] - bb[None, :, :]) ** 2).sum(-1))
        out = np.minimum(out, d.min(axis=1))
    return out


def _memorization_core(real, synth, pre, sample: int, seed: int):
    """(jarak synth->latih, jarak latih->latih) — **satu rng, urutan undian tetap**.

    Urutan undian (subsample synth dulu, lalu subsample real) dipertahankan persis
    seperti versi rilis sebelumnya supaya angka ``metrics_memorization.csv`` tidak
    berubah hanya karena refactor. ``synth=None`` melewati undian pertama.
    """
    rng = np.random.default_rng(seed)
    Xr = pre.transform(real)
    d_syn = np.nan
    if synth is not None:
        Xs = pre.transform(synth)
        if len(Xs) > sample:
            Xs = Xs[rng.choice(len(Xs), sample, replace=False)]
        d_syn = float(_min_dist_chunked(Xs, Xr).mean())
    # baseline latih->latih: buang jarak ke dirinya sendiri
    n = min(len(Xr), sample)
    idx = rng.choice(len(Xr), n, replace=False)
    A = Xr[idx]
    d = np.sqrt(((A[:, None, :] - Xr[None, :, :]) ** 2).sum(-1))
    d[np.arange(n), idx] = np.inf
    return d_syn, float(d.min(axis=1).mean())


def memorization_metrics(real, synth, pre, sample=800, seed=0) -> dict:
    """Jarak minimum synth->latih vs baseline latih->latih (ruang residual terskala)."""
    d_syn, d_real = _memorization_core(real, synth, pre, sample, seed)
    return {"min_dist_synth": d_syn, "min_dist_real": d_real,
            "ratio": float(d_syn / max(d_real, 1e-9))}


def lab_metrics(cfg, df) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bias lintas-modalitas lab vs sensor + Spearman (per kultur & variabel)."""
    try:
        lab = load_lab(cfg)
    except Exception as e:  # pragma: no cover
        print("  (lab tak tersedia:", e, ")")
        return pd.DataFrame(), pd.DataFrame()
    if lab.empty:
        return pd.DataFrame(), pd.DataFrame()

    pairs = [("cod_lab", "1_cod(mg/L)"), ("od680_lab", "od680_estimasi(AU)"),
             ("ph_lab", "1_ph"), ("do_lab", "1_do(mg/L)"),
             ("tds_lab", "1_tds(ppm)"), ("temp_air_lab", "1_temp_air(C)")]
    rows = []
    for k, dsen in df.groupby("kultivasi"):
        dlab = lab[lab["kultivasi"] == k]
        if dlab.empty:
            continue
        dsen = dsen.sort_values("hari_ke", kind="stable")
        for lcol, scol in pairs:
            if lcol not in dlab.columns:
                continue
            sub = dlab[[ "hari_ke" if "hari_ke" in dlab.columns else "hari",
                        lcol]].dropna()
            if sub.empty:
                continue
            # ambil hari dari kolom 'hari'
            hcol = "hari" if "hari" in dlab.columns else None
            if hcol is None:
                continue
            dv = dlab[[hcol, lcol]].dropna().rename(columns={hcol: "hari"})
            if len(dv) < 3:
                continue
            # sensor terdekat pada hari yang sama (pembulatan hari)
            ss = dsen.set_index(dsen["hari_ke"].round().astype(int))
            sv = [ss[ss.index == int(h)][scol].mean() if (ss.index == int(h)).any()
                  else np.nan for h in dv["hari"]]
            sv = np.array(sv, dtype=float)
            lv = dv[lcol].to_numpy(dtype=float)
            m = ~np.isnan(sv)
            if m.sum() < 3:
                continue
            sp = spearmanr(lv[m], sv[m]).correlation
            rows.append({"kultivasi": int(k), "pasangan": f"{lcol}~{scol}",
                         "n": int(m.sum()),
                         "rasio_lab_sensor_mean": float(np.mean(lv[m] / np.where(sv[m] == 0, np.nan, sv[m]))),
                         "spearman": float(sp) if sp == sp else np.nan})
    per_culture = pd.DataFrame(rows)
    if not per_culture.empty:
        cross = (per_culture.groupby("pasangan")
                 .agg(n_kultivasi=("kultivasi", "nunique"),
                      spearman_mean=("spearman", "mean"),
                      spearman_std=("spearman", "std"),
                      rasio_mean=("rasio_lab_sensor_mean", "mean"),
                      rasio_std=("rasio_lab_sensor_mean", "std"))
                 .reset_index())
    else:
        cross = pd.DataFrame()
    return per_culture, cross


# --------------------------------------------------------------------------- #
# Metrik per-kultur (bahan uji berpasangan)
# --------------------------------------------------------------------------- #
def per_culture_rows(real, synth, pre, generated, dtw_base: dict | None = None,
                     sample: int = 400, seed: int = 0) -> list[dict]:
    """Metrik kualitas **per kultivasi** untuk satu model-seed (Tahap 5b).

    Dipakai ``src/stats_tests.py``: setiap model dinilai pada kultur yang sama
    dengan acuan nyata yang sama, sehingga selisih antar-model dapat diuji
    berpasangan (Wilcoxon) tanpa tercemar oleh "kultur ini memang sulit".

    Definisi metrik sama dengan ``metrics_*`` terkumpul, tetapi dihitung pada
    subset baris satu kultur → nilainya **tidak identik** dengan estimator
    terkumpul di ``summary_all_models.csv`` (perbedaan itu dijelaskan di
    laporan); yang diuji adalah **model pada kultur yang sama**, dan itu tidak
    bergantung pada pemilihan estimator selama estimatornya sama untuk semua.

    Catatan: yang ditulis adalah jarak mentah ``min_dist_synth`` (bukan rasio),
    karena penyebut rasio — baseline latih→latih 0,216 — adalah satu angka global
    yang sudah ada di ``metrics_memorization.csv`` dan sama untuk semua model.
    """
    rows: list[dict] = []

    def add(kultivasi, metrik: str, nilai, variabel: str = "") -> None:
        rows.append({"kultivasi": int(kultivasi), "metrik": metrik,
                     "variabel": variabel, "nilai": float(nilai)})

    # DTW & PSD per kultur (penyebut = baseline nyata, sama untuk semua model)
    for row in per_culture_dtw_psd(real, synth, generated, baseline=dtw_base):
        add(row["kultivasi"], "dtw_ratio", row["dtw_ratio"], row["variabel"])
        add(row["kultivasi"], "psd_logdist", row["psd_logdist"], row["variabel"])

    rng = np.random.default_rng(seed)
    Xr = pre.transform(real)
    for k, s in synth.groupby("kultivasi"):
        r = real[real["kultivasi"] == k]
        if r.empty:
            continue
        for c in generated:
            rv = r[c].to_numpy(dtype=float)
            sv = s[c].to_numpy(dtype=float)
            add(k, "ks", ks_2samp(rv, sv).statistic, c)
            if len(rv) > 1 and len(sv) > 1:
                add(k, "acf_lag1_diff", abs(_acf(rv, 1) - _acf(sv, 1)), c)
        # struktur korelasi antar-variabel **di dalam** kultur ini
        cr = r[generated].corr().to_numpy()
        cs = s[generated].corr().to_numpy()
        add(k, "corr_frobenius", np.linalg.norm(cs - cr, ord="fro"))
        # kepatuhan fisik
        tds = s["1_tds(ppm)"].to_numpy(dtype=float)
        do_sat = F.do_saturation_mgL(s["1_temp_air(C)"].to_numpy(dtype=float),
                                     s["2_pressure(hPa)"].to_numpy(dtype=float),
                                     F.salinity_from_tds(tds))
        add(k, "do_leq_sat_frac",
            float(np.mean(s["1_do(mg/L)"].to_numpy(dtype=float) <= do_sat * 1.02)))
        ph = s["1_ph"].to_numpy(dtype=float)
        add(k, "ph_wajar_frac", float(np.mean((ph >= PH_LOW) & (ph <= PH_HIGH))))
        if "_clip_violated" in s.columns:
            add(k, "clip_row_frac",
                float(np.mean(s["_clip_violated"].to_numpy(dtype=float))))
        # kopling molase->COD: satu nilai per kultur (bila teridentifikasi)
        mv = _molase_cod_values(s)
        if mv:
            add(k, "cod_molase_coupling", mv[0])
        # hafalan: jarak baris sintetis kultur ini ke baris latih nyata
        Xs = pre.transform(s)
        if len(Xs) > sample:
            Xs = Xs[rng.choice(len(Xs), sample, replace=False)]
        if len(Xs):
            add(k, "min_dist_synth", float(_min_dist_chunked(Xs, Xr).mean()))
    return rows


# --------------------------------------------------------------------------- #
# Gambar
# --------------------------------------------------------------------------- #
def make_figures(real, synthetics, generated):
    os.makedirs(FIGS_DIR, exist_ok=True)
    # 1) heatmap korelasi nyata + tiap model (seed 0)
    n = 1 + len(synthetics)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.4))
    if n == 1:
        axes = [axes]
    cr = real[generated].corr().to_numpy()
    for ax, mat, title in [(axes[0], cr, "nyata")]:
        im = ax.imshow(mat, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_title(title)
        ax.set_xticks(range(len(generated)))
        ax.set_xticklabels([g.split("(")[0] for g in generated], rotation=90, fontsize=6)
        ax.set_yticks(range(len(generated)))
        ax.set_yticklabels([g.split("(")[0] for g in generated], fontsize=6)
    for i, (model, frames) in enumerate(synthetics.items(), start=1):
        fr = frames[sorted(frames)[0]]
        cs = fr[generated].corr().to_numpy()
        axes[i].imshow(cs, vmin=-1, vmax=1, cmap="RdBu_r")
        axes[i].set_title(model)
        axes[i].set_xticks(range(len(generated)))
        axes[i].set_xticklabels([g.split("(")[0] for g in generated], rotation=90, fontsize=6)
        axes[i].set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.02)
    fig.suptitle("Matriks korelasi (ruang skala)")
    fig.savefig(os.path.join(FIGS_DIR, "correlation_matrices.png"), dpi=140,
                bbox_inches="tight")
    plt.close(fig)

    # 2) ACF contoh untuk COD & DO
    for col in ["1_cod(mg/L)", "1_do(mg/L)", "od680_estimasi(AU)"]:
        fig, ax = plt.subplots(figsize=(5, 3))
        lags = np.arange(1, 25)
        for lab, fr in [("nyata", real)] + list(synthetics.items()):
            fr0 = fr[sorted(fr)[0]] if isinstance(fr, dict) else fr
            ax.plot(lags, [_acf_by_culture(fr0, col, l) for l in lags],
                    marker=".", label=lab)
        ax.set_title(f"ACF per kultivasi — {col}")
        ax.set_xlabel("lag (jam)")
        ax.legend(fontsize=7)
        fig.savefig(os.path.join(FIGS_DIR, f"acf_{col.split('(')[0]}.png"),
                    dpi=140, bbox_inches="tight")
        plt.close(fig)

    # 3) distribusi COD & OD680
    for col in ["1_cod(mg/L)", "od680_estimasi(AU)"]:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(real[col], bins=40, density=True, alpha=0.5, label="nyata")
        for model, fr in synthetics.items():
            fr0 = fr[sorted(fr)[0]]
            ax.hist(fr0[col], bins=40, density=True, alpha=0.35, label=model)
        ax.set_title(f"Distribusi {col}")
        ax.legend(fontsize=7)
        fig.savefig(os.path.join(FIGS_DIR, f"dist_{col.split('(')[0]}.png"),
                    dpi=140, bbox_inches="tight")
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Gambar ringkas hasil (dibaca dari CSV → gambar tak pernah beda dari angka)
# --------------------------------------------------------------------------- #
MODEL_ORDER = ["var", "copula", "timevae", "timegan", "diffusion", "hybrid"]


def _headroom(ax, top: float = 1.18) -> None:
    """Sisakan ruang di atas batang supaya label nilai tak menabrak judul panel."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * top)


def _labels(ax, bars, fmt: str = "{:.3f}", size: float = 7,
            rotation: float = 0) -> None:
    """Tulis nilai di atas tiap batang (desimal koma) supaya angka eksak tetap ada."""
    for b in bars:
        ax.annotate(fmt.format(b.get_height()).replace(".", ","),
                    (b.get_x() + b.get_width() / 2, b.get_height()),
                    textcoords="offset points", xytext=(0, 3),
                    ha="center", va="center" if rotation else "baseline",
                    rotation=rotation, fontsize=size)


def plot_fidelity_summary(out: str | None = None) -> str:
    """Bar 2×2 per model: KS, jarak korelasi, selisih ACF lag-1, DTW rasio.

    Dibaca dari ``summary_all_models.csv`` sehingga gambar selalu sinkron dengan
    CSV (satu sumber kebenaran). Tiap batang diberi nilai, jadi tabel tak diperlukan.
    Ukuran gambar disetel agar **pas ukuran slide** (5,3 × 2,6 inci) sehingga tidak
    perlu diskalakan dan teksnya tetap terbaca saat diproyeksikan.
    """
    df = pd.read_csv(os.path.join(base.OUTPUTS_DIR, "summary_all_models.csv"))
    order = [m for m in MODEL_ORDER if m in set(df["model"])]
    df = df.set_index("model").loc[order].reset_index()
    panels = [("ks_mean", "KS rata-rata (kecil = mirip)"),
              ("corr_frobenius", "Jarak matriks korelasi (kecil = mirip)"),
              ("acf_lag1_diff", "Selisih ACF lag-1 (kecil = mirip)"),
              ("dtw_ratio", "DTW rasio (1,0 = sebanding keragaman nyata)")]
    fig, axes = plt.subplots(2, 2, figsize=(5.3, 2.6))
    for ax, (col, title) in zip(axes.ravel(), panels):
        bars = ax.bar(df["model"], df[col], color="#4c72b0")
        _labels(ax, bars, size=7)
        _headroom(ax)
        ax.set_title(title, fontsize=8, pad=3)
        ax.tick_params(axis="x", labelrotation=18, labelsize=7)
        ax.tick_params(axis="y", labelsize=7, pad=1)
        if col == "dtw_ratio":
            ax.axhline(1.0, color="crimson", ls="--", lw=1)
    fig.suptitle("Fidelity statistik & struktur — sintetis vs nyata", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(FIGS_DIR, exist_ok=True)
    out = out or os.path.join(FIGS_DIR, "fidelity_summary.png")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_physical_clip(out: str | None = None) -> str:
    """Bar 1×2: fraksi baris dipotong (total & kanal COD) dan DO ≤ DOsat vs nyata.

    Dibaca dari ``metrics_physical.csv`` (yang juga memuat ``do_leq_sat_frac_real``
    sebagai acuan data nyata). Ukuran disetel pas slide (5,3 × 1,5 inci).
    """
    phys = pd.read_csv(os.path.join(base.OUTPUTS_DIR, "metrics_physical.csv"))
    piv = phys.pivot(index="model", columns="metrik", values="mean")
    models = [m for m in MODEL_ORDER if m in set(piv.index)]
    piv = piv.loc[models]
    real_do = float(piv["do_leq_sat_frac_real"].iloc[0])
    x = np.arange(len(models))
    w = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(5.3, 1.5))
    b1 = axes[0].bar(x - w / 2, piv["clip_row_frac"], w, label="semua kanal",
                     color="#4c72b0")
    b2 = axes[0].bar(x + w / 2, piv["clip_frac_cod"], w, label="kanal COD",
                     color="#dd8452")
    _labels(axes[0], b1, size=6.5, fmt="{:.2f}")
    _labels(axes[0], b2, size=6.5, fmt="{:.2f}", rotation=90)   # tegak: hindari tabrakan
    _headroom(axes[0], top=1.30)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=18, fontsize=7)
    axes[0].set_title("Fraksi baris dipotong ke rentang fisik", fontsize=8, pad=3)
    axes[0].tick_params(axis="y", labelsize=7, pad=1)
    axes[0].legend(fontsize=6.5, loc="upper right")

    b3 = axes[1].bar(models, piv["do_leq_sat_frac"], color="#55a868")
    _labels(axes[1], b3, size=7)
    _headroom(axes[1], top=1.45)
    axes[1].axhline(real_do, color="crimson", ls="--", lw=1)
    axes[1].text(0.98, 0.98, ("nyata = %.3f" % real_do).replace(".", ","),
                 transform=axes[1].transAxes, fontsize=6.5, va="top", ha="right",
                 color="crimson")
    axes[1].set_title("DO ≤ DOsat (acuan: data nyata)", fontsize=8, pad=3)
    axes[1].tick_params(axis="x", labelrotation=18, labelsize=7)
    axes[1].tick_params(axis="y", labelsize=7, pad=1)

    fig.tight_layout()
    os.makedirs(FIGS_DIR, exist_ok=True)
    out = out or os.path.join(FIGS_DIR, "physical_clip.png")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--figs-only" in argv:
        for fn in (plot_fidelity_summary, plot_physical_clip):
            print("->", fn())
        return 0
    cfg = load_config()
    df = base.load_prepared()[1]
    pre = base.load_artifact_preprocessor()
    train = list(cfg["splits"]["train"])
    generated = F.generated_columns(cfg)
    real = base.rows_for_cultures(df, train)

    print("Membangkitkan sintetis (var, copula) untuk evaluasi...")
    true_synthetics = build_synthetics(cfg, df, pre, train)
    # hanya model yang punya seed 0 untuk gambar
    fig_synth = {m: f for m, f in true_synthetics.items() if f}

    os.makedirs(base.OUTPUTS_DIR, exist_ok=True)
    dist_rows, struct_rows, phys_rows, memo_rows, temp_rows, summary = [], [], [], [], [], []

    for model, frames in true_synthetics.items():
        if not frames:
            continue
        d_all, s_all, p_all, m_all, t_all = [], [], [], [], []
        for seed, synth in sorted(frames.items()):
            clip = dict(getattr(synth, "attrs", {}).get("clip_report", {}) or {})
            # Metrik IN-DISTRIBUSI: sintetis deep disimpan untuk SELURUH baris tabel
            # (baris OOD hanya terisi nol, bukan hasil model — deep.py:256) sehingga
            # harus dibatasi ke kultur latih; kalau tidak, metrik "in-distribution"
            # ikut memuat baris OOD yang bukan generasi.
            synth = synth[synth["kultivasi"].isin(train)].reset_index(drop=True)
            d = dist_metrics(real, synth, generated)
            for c, v in d.items():
                dist_rows.append({"model": model, "seed": seed, "variabel": c,
                                  **v})
            s_all.append(structure_metrics(real, synth, generated))
            p_all.append(physical_metrics(real, synth, generated, clip=clip))
            m_all.append(memorization_metrics(real, synth, pre))
            t_scalar, t_var = temporal_metrics(real, synth, generated)
            t_all.append(t_scalar)
            for v in t_var:
                temp_rows.append({"model": model, "seed": seed, **v})
        sdf = pd.DataFrame(s_all)
        pdf = pd.DataFrame(p_all)
        mdf = pd.DataFrame(m_all)
        tdf = pd.DataFrame(t_all)
        for col in sdf.columns:
            struct_rows.append({"model": model, "metrik": col,
                                "mean": float(sdf[col].mean()),
                                "std": float(sdf[col].std())})
        for col in tdf.columns:
            struct_rows.append({"model": model, "metrik": col,
                                "mean": float(tdf[col].mean()),
                                "std": float(tdf[col].std())})
        for col in pdf.columns:
            phys_rows.append({"model": model, "metrik": col,
                              "mean": float(pdf[col].mean()),
                              "std": float(pdf[col].std())})
        for col in mdf.columns:
            memo_rows.append({"model": model, "metrik": col,
                              "mean": float(mdf[col].mean()),
                              "std": float(mdf[col].std())})
        summary.append({
            "model": model,
            "ks_mean": float(np.mean([r["ks"] for r in dist_rows
                                      if r["model"] == model])),
            "corr_frobenius": float(sdf["corr_frobenius"].mean()),
            "acf_lag1_diff": float(sdf["acf_lag1_diff"].mean()),
            "dtw_ratio": float(tdf["dtw_ratio"].mean()),
            "psd_logdist": float(tdf["psd_logdist"].mean()),
            "do_leq_sat_frac": float(pdf["do_leq_sat_frac"].mean()),
            "ph_wajar_frac": float(pdf["ph_wajar_frac"].mean()),
            "clip_row_frac": float(pdf["clip_row_frac"].mean()),
            "cod_molase_coupling": float(pdf["cod_molase_coupling"].mean()),
            "memorization_ratio": float(mdf["ratio"].mean()),
        })

    dist = pd.DataFrame(dist_rows)
    if not dist.empty:
        dist_sum = (dist.groupby(["model", "variabel"])
                    .agg(ks_mean=("ks", "mean"), ks_std=("ks", "std"),
                         wasserstein_mean=("wasserstein", "mean"),
                         wasserstein_std=("wasserstein", "std"))
                    .reset_index())
    else:
        dist_sum = pd.DataFrame()
    dist_sum.to_csv(os.path.join(base.OUTPUTS_DIR, "metrics_distribution.csv"),
                    index=False)
    pd.DataFrame(struct_rows).to_csv(os.path.join(base.OUTPUTS_DIR, "metrics_structure.csv"),
                                     index=False)
    pd.DataFrame(phys_rows).to_csv(os.path.join(base.OUTPUTS_DIR, "metrics_physical.csv"),
                                   index=False)
    pd.DataFrame(memo_rows).to_csv(os.path.join(base.OUTPUTS_DIR, "metrics_memorization.csv"),
                                   index=False)
    temp = pd.DataFrame(temp_rows)
    if not temp.empty:
        temp_sum = (temp.groupby(["model", "variabel"])
                    .agg(dtw_ratio_mean=("dtw_ratio", "mean"),
                         dtw_ratio_std=("dtw_ratio", "std"),
                         psd_logdist_mean=("psd_logdist", "mean"),
                         psd_logdist_std=("psd_logdist", "std"))
                    .reset_index())
    else:
        temp_sum = pd.DataFrame()
    temp_sum.to_csv(os.path.join(base.OUTPUTS_DIR, "metrics_temporal.csv"), index=False)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(base.OUTPUTS_DIR, "summary_all_models.csv"), index=False)

    # --- metrik per-kultur: bahan mentah uji berpasangan (stats_tests.py) --- #
    print("Menghitung metrik per-kultur (bahan uji berpasangan)...")
    dtw_base = dtw_baseline_by_variable(real, generated)
    pc_rows = []
    for model, frames in true_synthetics.items():
        for seed, synth in sorted(frames.items()):
            st = synth[synth["kultivasi"].isin(train)].reset_index(drop=True)
            for row in per_culture_rows(real, st, pre, generated, dtw_base):
                row.update(model=model, seed=seed)
                pc_rows.append(row)
    pd.DataFrame(pc_rows).to_csv(
        os.path.join(base.OUTPUTS_DIR, "metrics_per_kultur.csv"), index=False)

    per_cult, cross = lab_metrics(cfg, df)
    per_cult.to_csv(os.path.join(base.OUTPUTS_DIR, "metrics_lab_per_kultivasi.csv"),
                    index=False)
    cross.to_csv(os.path.join(base.OUTPUTS_DIR, "metrics_lab.csv"), index=False)

    try:
        make_figures(real, fig_synth, generated)
    except Exception as e:  # pragma: no cover
        print("  (gagal membuat gambar:", e, ")")

    for fn in (plot_fidelity_summary, plot_physical_clip):
        try:
            print("  ->", os.path.basename(fn()))
        except Exception as e:  # pragma: no cover
            print("  (gagal membuat gambar ringkas:", e, ")")

    pd.set_option("display.width", 200)
    print("\n== Ringkasan per model ==")
    print(summary_df.round(4).to_string(index=False))
    print("\n== Distribusi (ringkas KS) ==")
    if not dist_sum.empty:
        print(dist_sum.round(4).to_string(index=False))
    print("\n== Fisis ==")
    print(pd.DataFrame(phys_rows).round(4).to_string(index=False))
    print("\n-> outputs/metrics_*.csv, outputs/summary_all_models.csv, outputs/figs/")
    print("   (termasuk metrics_per_kultur.csv = bahan uji berpasangan "
          "src/stats_tests.py)")


if __name__ == "__main__":
    sys.exit(main())

"""Uji non-melingkar: bandingkan metode generatif terhadap **kebenaran dasar**.

Simulator mekanistik (``src/simulator.py``) dijadikan sumber kebenaran, dan
lintasan kebenarannya dibangkitkan dengan kinetika **Haldane** (ada suku inhibisi
substrat). Untuk setiap siklus:
  * **observed**  = kebenaran + noise sensor AR(1) — dianggap "data nyata".
  * tiap metode generatif menghasilkan **ensemble** lintasan (R sampel) untuk
    4 state inti (biomassa/COD/NH3/DO) dengan mengondisikan aktuator u(t) nyata.

Dua baris mekanistik dibandingkan, dan **keduanya dikalibrasi** ke ``observed``
(*system identification*) lebih dulu, supaya perbandingannya adil:
  * ``haldane(terkalibrasi)`` — bentuk kinetika **sama** dengan pembangkit
    kebenaran (ada suku inhibisi substrat);
  * ``monod(terkalibrasi)`` — bentuk kinetika **berbeda** (Monod, tanpa suku
    inhibisi) → inilah uji non-melingkar: model tanpa inhibisi tetap diberi
    kesempatan penuh mencocokkan data, jadi yang berbeda murni bentuk ``f_s``.

Kalibrasi memakai ``simulator.fit_params`` (hanya ``observed``, bukan kebenaran),
lalu lintasan hasil kalibrasi di-*ensemble*-kan dengan noise sensor AR(1) untuk
membentuk interval prediksi.

Metrik vs kebenaran:
  * ``nrmse`` — RMSE rata-rata ensemble, dinormalisasi std kebenaran;
  * ``dtw``   — DTW (bentuk lintasan) rata-rata ensemble;
  * ``coverage`` — fraksi titik kebenaran di dalam interval 5–95% ensemble
    (kalibrasi interval; target ~0.90).

Cara membacanya: ``observed`` **bukan** batas atas yang mustahil dilampaui; dan
baris mekanistik kini membentuk interval prediksi dengan cara yang sama seperti
``observed``, sehingga coverage-nya sebanding. Yang bermakna adalah seberapa jauh
``monod(terkalibrasi)`` tertinggal dari ``haldane(terkalibrasi)``.

Jalankan: ``python -m src.benchmark_sim [--cycles 24] [--ensemble 12]``
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .baselines import base
from .simulator import SHORT, add_noise, fit_params, simulate, simulate_cycle
from .temporal import _resample, dtw_distance

HOURS = 240


# --------------------------------------------------------------------------- #
# Metode generatif (ruang 4-state)
# --------------------------------------------------------------------------- #
def gen_observed(obs: dict, R: int, seed: int) -> np.ndarray:
    """Referensi: salinan observed + noise AR(1) baru (batas atas praktis)."""
    from .simulator import add_noise
    return np.stack([np.column_stack([add_noise(obs, seed=seed * 97 + r)[s]
                                      for s in SHORT]) for r in range(R)])


def gen_mechanistic_calibrated(truth: dict, obs: dict, R: int, seed: int,
                               kinetic: str) -> np.ndarray:
    """Metode mekanistik **terkalibrasi**: parameter di-fit ke ``observed``.

    Kalibrasi (*system identification*) hanya memakai ``observed`` — tersedia bagi
    praktisi, **bukan** kebenaran — sehingga tidak melingkar. Lintasan hasil
    kalibrasi lalu di-*ensemble*-kan dengan noise sensor AR(1) untuk membentuk
    interval prediksi. Kedua bentuk kinetika (Monod/Haldane) dikalibrasi dengan
    prosedur yang sama, jadi perbandingannya adil (bedanya hanya ``f_s``).
    """
    x0 = np.column_stack([obs[s] for s in SHORT])[0]
    p = fit_params(obs, truth["u"], len(truth["t"]), x0, kinetic=kinetic)
    sim = simulate(p, truth["u"], x0, len(truth["t"]), seed=seed)
    base_cycle = {"t": truth["t"], **{s: sim[s] for s in SHORT}}
    return np.stack([np.column_stack([add_noise(base_cycle, seed=seed * 31 + r)[s]
                                      for s in SHORT]) for r in range(R)])


def gen_var(obs_all: list[dict], i: int, R: int, seed: int,
            mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """VAR(1) pada state terstandardisasi (pooled)."""
    rng = np.random.default_rng(seed + 2)
    X = np.vstack([(np.column_stack([o[s] for s in SHORT]) - mu) / sd
                   for o in obs_all])
    X0, X1 = X[:-1], X[1:]
    A = np.linalg.solve(X0.T @ X0 + 1e-2 * np.eye(4), X0.T @ X1)
    resid = X1 - X0 @ A
    cov = np.cov(resid.T) + 1e-9 * np.eye(4)
    T = len(obs_all[i]["t"])
    out = []
    for _ in range(R):
        y = (np.column_stack([obs_all[i][s] for s in SHORT])[0] - mu) / sd
        ys = np.zeros((T, 4))
        ys[0] = y
        for t in range(1, T):
            y = A.T @ y + rng.multivariate_normal(np.zeros(4), cov)
            ys[t] = y
        out.append(np.clip(ys * sd + mu, 0, None))
    return np.stack(out)


def gen_gauss(obs_all: list[dict], i: int, R: int, seed: int,
              mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Baseline tanpa struktur temporal: iid multivariate normal."""
    rng = np.random.default_rng(seed + 3)
    X = np.vstack([(np.column_stack([o[s] for s in SHORT]) - mu) / sd
                   for o in obs_all])
    zmu, zcov = X.mean(0), np.cov(X.T) + 1e-9 * np.eye(4)
    T = len(obs_all[i]["t"])
    return np.stack([np.clip(rng.multivariate_normal(zmu, zcov, size=T) * sd + mu,
                             0, None) for _ in range(R)])


# --------------------------------------------------------------------------- #
# Metrik
# --------------------------------------------------------------------------- #
def score(ens: np.ndarray, truth: np.ndarray, norm: np.ndarray) -> dict:
    """ens (R,T,4), truth (T,4), norm (4,) -> nrmse/dtw/coverage (mean state)."""
    mean = ens.mean(0)
    nrmse, dtw, cov = [], [], []
    for j in range(4):
        nrmse.append(float(np.sqrt(np.mean((mean[:, j] - truth[:, j]) ** 2))
                           / (norm[j] + 1e-9)))
        dtw.append(dtw_distance(_resample(mean[:, j], 64), _resample(truth[:, j], 64)))
        lo = np.quantile(ens[:, :, j], 0.05, axis=0)
        hi = np.quantile(ens[:, :, j], 0.95, axis=0)
        cov.append(float(np.mean((truth[:, j] >= lo) & (truth[:, j] <= hi))))
    return {"nrmse": float(np.mean(nrmse)), "dtw": float(np.mean(dtw)),
            "coverage": float(np.mean(cov))}


# --------------------------------------------------------------------------- #
# Gambar untuk slide (ukuran disetel pas slide, dibaca dari hasil simulasi/CSV)
# --------------------------------------------------------------------------- #
def _bar_values(ax, bars, size: float = 7, fmt: str = "{:.3f}") -> None:
    for b in bars:
        ax.annotate(fmt.format(b.get_height()).replace(".", ","),
                    (b.get_x() + b.get_width() / 2, b.get_height()),
                    textcoords="offset points", xytext=(0, 2),
                    ha="center", fontsize=size)


def _headroom(ax, top: float = 1.18) -> None:
    """Sisakan ruang di atas batang supaya label nilai tak menabrak judul panel."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * top)


def plot_groundtruth_traj(truths, obs, i: int = 0, out: str | None = None) -> str:
    """1×2 lintasan COD & DO: kebenaran vs observed vs monod/haldane terkalibrasi.

    Butuh lintasan simulasi di memori (hanya tersedia saat menjalankan simulasi).
    Ukuran pas slide: 5,6 × 2,1 inci.
    """
    pick = [("COD", "1_cod(mg/L)"), ("DO", "1_do(mg/L)")]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.1), sharex=True)
    for ax, (short, col) in zip(axes, pick):
        j = SHORT.index(short)
        ax.plot(truths[i]["t"], truths[i][short], "k", lw=1.6, label="kebenaran")
        ax.plot(obs[i]["t"], obs[i][short], ".", ms=1.4, alpha=0.45, label="observed")
        for kin, ls in (("monod", "--"), ("haldane", ":")):
            ens = gen_mechanistic_calibrated(truths[i], obs[i], 8, seed=i, kinetic=kin)
            ax.plot(truths[i]["t"], ens.mean(0)[:, j], ls, lw=1.5,
                    label=f"{kin} (terkalibrasi)")
        ax.set_title(f"{short} — {col}", fontsize=8, pad=3)
        ax.set_ylabel(col, fontsize=7, labelpad=1)
        ax.set_xlabel("jam", fontsize=7)
        ax.tick_params(labelsize=7, pad=1)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=4, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    os.makedirs(os.path.join(base.OUTPUTS_DIR, "figs"), exist_ok=True)
    out = out or os.path.join(base.OUTPUTS_DIR, "figs", "groundtruth_traj.png")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_groundtruth_nrmse(out: str | None = None) -> str:
    """1×2 dari ``metrics_groundtruth.csv``: NRMSE (kecil = dekat kebenaran) & coverage.

    Dibaca dari CSV → selalu sinkron dengan angka laporan. Ukuran pas slide: 5,6 × 1,5.
    """
    df = pd.read_csv(os.path.join(base.OUTPUTS_DIR, "metrics_groundtruth.csv"))
    name = {"gauss": "Gaussian iid", "var": "VAR",
            "observed(kebenaran+noise)": "Observed",
            "monod(terkalibrasi)": "Monod*",
            "haldane(terkalibrasi)": "Haldane*"}
    df = df.sort_values("nrmse").reset_index(drop=True)
    labels = [name.get(m, m) for m in df["metode"]]

    fig, axes = plt.subplots(1, 2, figsize=(5.6, 1.6))
    bars = axes[0].bar(range(len(df)), df["nrmse"], color="#4c72b0")
    _bar_values(axes[0], bars)
    _headroom(axes[0])
    axes[0].set_title("NRMSE vs kebenaran (kecil = lebih dekat)", fontsize=8, pad=3)
    axes[0].set_xticks(range(len(df)))
    axes[0].set_xticklabels(labels, fontsize=6)
    axes[0].tick_params(axis="y", labelsize=7, pad=1)

    bars2 = axes[1].bar(range(len(df)), df["coverage"], color="#55a868")
    _bar_values(axes[1], bars2)
    _headroom(axes[1], top=1.22)
    axes[1].axhline(0.90, color="crimson", ls="--", lw=1)
    axes[1].text(0.02, 0.98, "target 0,90", transform=axes[1].transAxes,
                 fontsize=6.5, va="top", color="crimson")
    axes[1].set_title("Coverage interval 5\u201395% ensemble", fontsize=8, pad=3)
    axes[1].set_xticks(range(len(df)))
    axes[1].set_xticklabels(labels, fontsize=6)
    axes[1].tick_params(axis="y", labelsize=7, pad=1)

    fig.text(0.01, 0.005, "*Haldane & Monod dikalibrasi ke observed lebih dulu",
             fontsize=6, color="0.35")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = out or os.path.join(base.OUTPUTS_DIR, "figs", "groundtruth_nrmse.png")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=24)
    ap.add_argument("--ensemble", type=int, default=12)
    ap.add_argument("--hours", type=int, default=HOURS)
    args = ap.parse_args(argv)

    print(f"Simulasi {args.cycles} siklus kebenaran ({args.hours} jam) + noise ...")
    truths, obs = [], []
    for i in range(args.cycles):
        tr = simulate_cycle(seed=1000 + i, hours=args.hours)
        truths.append(tr)
        obs.append(add_noise(tr, seed=1000 + i))

    rows = []
    pooled = np.vstack([np.column_stack([o[s] for s in SHORT]) for o in obs])
    mu, sd = pooled.mean(0), pooled.std(0) + 1e-9
    for i in range(args.cycles):
        truth = np.column_stack([truths[i][s] for s in SHORT])
        methods = {
            "observed(kebenaran+noise)": gen_observed(obs[i], args.ensemble, seed=i),
            "haldane(terkalibrasi)": gen_mechanistic_calibrated(
                truths[i], obs[i], args.ensemble, seed=i, kinetic="haldane"),
            "monod(terkalibrasi)": gen_mechanistic_calibrated(
                truths[i], obs[i], args.ensemble, seed=i, kinetic="monod"),
            "var": gen_var(obs, i, args.ensemble, seed=i, mu=mu, sd=sd),
            "gauss": gen_gauss(obs, i, args.ensemble, seed=i, mu=mu, sd=sd),
        }
        for name, ens in methods.items():
            rows.append({"siklus": i, "metode": name, **score(ens, truth, sd)})

    df = pd.DataFrame(rows)
    agg = (df.groupby("metode")
             .agg(nrmse=("nrmse", "mean"), dtw=("dtw", "mean"),
                  coverage=("coverage", "mean"),
                  nrmse_std=("nrmse", "std"), dtw_std=("dtw", "std"),
                  coverage_std=("coverage", "std"))
             .reset_index()
             .sort_values("nrmse"))
    out_path = os.path.join(base.OUTPUTS_DIR, "metrics_groundtruth.csv")
    os.makedirs(base.OUTPUTS_DIR, exist_ok=True)
    agg.to_csv(out_path, index=False)

    # gambar: contoh satu siklus (monod vs haldane, keduanya terkalibrasi)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.2))
    i = 0
    for j, s in enumerate(SHORT):
        ax = axes[j]
        ax.plot(truths[i]["t"], truths[i][s], "k", lw=2, label="kebenaran")
        ax.plot(obs[i]["t"], obs[i][s], ".", ms=2, alpha=0.5, label="observed")
        mech = gen_mechanistic_calibrated(truths[i], obs[i], 8, seed=i, kinetic="monod")
        ax.plot(truths[i]["t"], mech.mean(0)[:, j], "--", label="monod (terkalibrasi)")
        ctrl = gen_mechanistic_calibrated(truths[i], obs[i], 8, seed=i, kinetic="haldane")
        ax.plot(truths[i]["t"], ctrl.mean(0)[:, j], ":", label="haldane (terkalibrasi)")
        ax.set_title(s, fontsize=10)
        if j == 0:
            ax.legend(fontsize=6)
    fig.suptitle("Kebenaran dasar (Haldane) vs observed vs monod(terkalibrasi) vs haldane(terkalibrasi)")
    fig.savefig(os.path.join(base.OUTPUTS_DIR, "figs", "groundtruth_cycle.png"),
                dpi=140, bbox_inches="tight")
    plt.close(fig)

    for fn in (lambda: plot_groundtruth_traj(truths, obs, i=0),
               plot_groundtruth_nrmse):
        try:
            print("  ->", os.path.basename(fn()))
        except Exception as e:  # pragma: no cover
            print("  (gagal membuat gambar slide:", e, ")")

    pd.set_option("display.width", 200)
    print(agg.round(3).to_string(index=False))
    print("Catatan: kedua baris mekanistik (monod & haldane) DIKALIBRASI ke 'observed'")
    print("lebih dulu (system identification memakai 'observed', bukan kebenaran),")
    print("sehingga perbandingannya adil: bedanya hanya suku inhibisi pada f_s.")
    print("-> outputs/metrics_groundtruth.csv, outputs/figs/groundtruth_cycle.png")


if __name__ == "__main__":
    sys.exit(main())

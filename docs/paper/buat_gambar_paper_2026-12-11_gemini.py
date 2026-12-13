"""Bangun 4 gambar berbahasa Inggris (300 DPI, gaya IEEE) untuk paper Monod-TimeVAE.

Membaca langsung dari CSV hasil final di augmentasi_rlhf/outputs/ (tanpa menghitung ulang):
  1. fig1_generator_benchmark.png    : Fidelity (AUC vs ACF + Diversity) & Downstream Utility (Tabular WM vs PETS)
  2. fig2_cod_per_cultivation_doses.png : Daily COD trajectories per cultivation + dosing strips (N/A/M)
  3. fig3_event_study_heatmap.png    : Standardized dose-response heatmap (12 sensors x 4 horizons)
  4. fig4_direction_alignment_6h.png : 6 h expected dose-response pairs split by ESP32 (K1-K9) vs Chemins (K10-K16)

Jalankan:
    python docs/paper/buat_gambar_paper_2026-12-11.py
"""
from __future__ import annotations

import colorsys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent.parent / "augmentasi_rlhf" / "outputs"
EDA_DIR = OUT_DIR / "eda_pola_dosis_2026-12-09"
FIG_DIR = HERE / "gambar"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Consistent palette (Rainbow Pastels sharpened, matching EDA notebook)
PASTEL = ["#FFADAD", "#FFD6A5", "#FDFFB6", "#CAFFBF", "#9BF6FF", "#A0C4FF", "#BDB2FF", "#FFC6FF"]


def sharpen(hex_: str, lim: float = 0.6, l_new: float = 0.42) -> str:
    r, g, b = mpl.colors.to_rgb(hex_)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    if l > lim:
        l, s = l_new, min(1.0, s * 1.1 + 0.15)
    return mpl.colors.to_hex(colorsys.hls_to_rgb(h, l, s))


SHARP = [sharpen(c) for c in PASTEL]
C_ESP32 = SHARP[0]    # Red
C_CHEM = SHARP[6]     # Blue-violet
C_DOSE = {"nahco3": SHARP[5], "alga": SHARP[3], "molase": SHARP[1]}
CMAP_DIV = mpl.colors.LinearSegmentedColormap.from_list("pastel_div", [SHARP[5], "#FFFFFF", SHARP[0]])

mpl.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

SENSOR_ORDER = ["cod", "bod", "toc", "tss", "ph", "do", "tds", "nh3", "water_temp", "air_temp", "humidity", "solar_radiation"]
SENSOR_EN = {
    "cod": "COD", "bod": "BOD", "toc": "TOC", "tss": "TSS", "ph": "pH", "do": "DO",
    "tds": "TDS", "nh3": "NH3", "water_temp": "Water temp.", "air_temp": "Air temp.",
    "humidity": "Humidity", "solar_radiation": "In-water light",
}
DOSE_EN = {"nahco3": "NaHCO3", "alga": "Algae", "molase": "Molasses"}
EXPECTED = {("molase", "cod"), ("molase", "bod"), ("molase", "toc"),
            ("nahco3", "ph"), ("nahco3", "tds"), ("alga", "tss")}


def make_fig1() -> None:
    g8 = pd.read_csv(OUT_DIR / "ringkasan_8_generator_5seed_2026-12-09.csv").set_index("generator")
    names = {
        "monodk": "Monod-TimeVAE", "v5k5": "TimeVAE (v5k5)", "v8": "TimeVAE+K (v8)",
        "var": "VAR", "copula": "Copula", "timevae_polos": "Plain TimeVAE",
        "timegan": "TimeGAN", "difusi": "Diffusion",
    }
    order = ["monodk", "v5k5", "v8", "var", "copula", "timevae_polos", "timegan", "difusi"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel (a): Discriminator AUC vs ACF distance (bubble size = diversity)
    offsets = {
        "monodk": (10, 8), "v5k5": (12, -13), "v8": (12, -2),
        "var": (-28, -14), "copula": (-42, 7), "timevae_polos": (-76, -3),
        "timegan": (-56, -4), "difusi": (-54, 7),
    }
    for k in order:
        r = g8.loc[k]
        is_ours = k == "monodk"
        col = C_ESP32 if is_ours else (C_CHEM if k in ("v5k5", "v8") else "0.45")
        sz = 40 + 260 * r.keragaman_12_sensor
        a1.scatter(r.auc_pembeda, r.jarak_acf, s=sz, color=col, alpha=0.88 if is_ours else 0.72,
                   edgecolors="0.15" if is_ours else "white", linewidths=1.4 if is_ours else 0.8, zorder=4 if is_ours else 3)
        dx, dy = offsets[k]
        a1.annotate(names[k], (r.auc_pembeda, r.jarak_acf), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.8, fontweight="bold" if is_ours else "normal", color="0.1" if is_ours else "0.25")
    a1.axvline(0.5, color="0.75", ls="--", lw=0.8)
    a1.set_xlim(0.47, 1.05)
    a1.set_ylim(0.12, 0.42)
    a1.set_xlabel("Discriminator ROC-AUC (0.50 = ideal)")
    a1.set_ylabel("Temporal ACF distance (lower = better)")
    a1.set_title("(a) Fidelity & temporal structure (size = 12-sensor diversity)")
    a1.grid(color="0.92", lw=0.6)

    # Panel (b): Tabular WM (+/-/=) across 8 generators (36 cells)
    y = np.arange(len(order))
    baik = np.array([g8.loc[k, "wm_5seed_baik"] for k in order])
    sama = np.array([g8.loc[k, "wm_5seed_sama"] for k in order])
    buruk = np.array([g8.loc[k, "wm_5seed_buruk"] for k in order])
    a2.barh(y, baik, color=SHARP[3], height=0.62, label="Significantly better")
    a2.barh(y, sama, left=baik, color="0.86", height=0.62, label="Unchanged (n.s.)")
    a2.barh(y, buruk, left=baik + sama, color=SHARP[0], height=0.62, label="Significantly worse")
    for i, k in enumerate(order):
        b_, w_ = int(baik[i]), int(buruk[i])
        if b_ >= 2:
            a2.text(b_ / 2, i, str(b_), ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
        if w_ >= 2:
            a2.text(baik[i] + sama[i] + w_ / 2, i, str(w_), ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
    a2.set_yticks(y, [names[k] for k in order])
    a2.invert_yaxis()
    a2.set_xlim(0, 36)
    a2.set_xticks([0, 9, 18, 27, 36])
    a2.set_xlabel("Number of model-sensor cells (out of 36, Holm p < 0.05)")
    a2.set_title("(b) Tabular world-model augmentation (5-seed LOCO)")
    a2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=7.8)

    fig.tight_layout()
    p = FIG_DIR / "fig1_generator_benchmark.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("->", p)


def make_fig2() -> None:
    harian = pd.read_csv(EDA_DIR / "pola_harian.csv")
    sesi_df = pd.read_csv(EDA_DIR / "sesi_dosis.csv")
    info = pd.read_csv(EDA_DIR / "info_kultur.csv")
    kulturs = sorted(info.kultur)
    per_k = {k: g.sort_values("hari") for k, g in harian.groupby("kultur")}
    sesi_k = {k: g for k, g in sesi_df.groupby("kultur")}
    y_dosis = {"nahco3": 0.955, "alga": 0.91, "molase": 0.865}
    kode = {"nahco3": "N", "alga": "A", "molase": "M"}

    ymin, ymax = float(harian["cod"].min()), float(harian["cod"].max())
    span = ymax - ymin
    ylo, yhi = 0.0, ymax + 0.28 * span

    fig, axs = plt.subplots(3, 5, figsize=(12.2, 6.4), sharex=True, sharey=True)
    for ax, k in zip(axs.flat, kulturs):
        for k2, g2 in per_k.items():
            if k2 != k:
                ax.plot(g2.hari, g2["cod"], color="0.87", lw=0.6, zorder=1)
        g = per_k[k]
        is_esp = "ESP32" in g.generasi.iloc[0]
        c = C_ESP32 if is_esp else C_CHEM
        ax.plot(g.hari, g["cod"], color=c, lw=1.7, marker="o", ms=1.8, zorder=3)
        ax.plot([0, 1], [0.83, 0.83], transform=ax.transAxes, color="0.90", lw=0.6, zorder=2)

        sk = sesi_k.get(k)
        cnt = {j: 0 for j in ("nahco3", "alga", "molase")}
        if sk is not None:
            for jenis, yp in y_dosis.items():
                sj = sk[sk.jenis == jenis]
                cnt[jenis] = len(sj)
                if len(sj):
                    ax.scatter(sj.hari, np.full(len(sj), yp), transform=ax.get_xaxis_transform(),
                               s=18, marker="|", color=C_DOSE[jenis], linewidths=1.0, alpha=0.85, zorder=4)
        ax.set_title(f"K{k} (N:{cnt['nahco3']} A:{cnt['alga']} M:{cnt['molase']})", color=c, fontweight="bold", fontsize=8.2)
        ax.set_ylim(ylo, yhi)
        ax.grid(axis="y", color="0.92", lw=0.5)
        ax.set_xticks([0, 5, 10, 15, 20, 25])

    leg_handles = [
        plt.Line2D([], [], color=C_ESP32, lw=2, label="K1–K9 (ESP32)"),
        plt.Line2D([], [], color=C_CHEM, lw=2, label="K10–K16 (Chemins)"),
        plt.Line2D([], [], color="0.80", lw=1.2, label="Other cultivations"),
        plt.Line2D([], [], color=C_DOSE["nahco3"], marker="|", ls="None", ms=8, mew=1.8, label="NaHCO3 dose (N)"),
        plt.Line2D([], [], color=C_DOSE["alga"], marker="|", ls="None", ms=8, mew=1.8, label="Algae dose (A)"),
        plt.Line2D([], [], color=C_DOSE["molase"], marker="|", ls="None", ms=8, mew=1.8, label="Molasses dose (M)"),
    ]
    axs.flat[-1].axis("off")
    axs.flat[-1].legend(handles=leg_handles, loc="center", fontsize=8.2)
    for ax in axs[:, 0]:
        ax.set_ylabel("COD (mg/L)")
    for ax in axs[2, :4]:
        ax.set_xlabel("Cultivation day")
    axs[1, 4].set_xlabel("Cultivation day")
    axs[1, 4].tick_params(labelbottom=True)

    fig.tight_layout()
    p = FIG_DIR / "fig2_cod_per_cultivation_doses.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("->", p)


def make_fig3() -> None:
    uji = pd.read_csv(EDA_DIR / "efek_dosis_ringkasan.csv")
    doses = ["nahco3", "alga", "molase"]
    horizons = [1, 3, 6, 12]

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 5.6), sharey=True)
    for ax, H in zip(axs.flat, horizons):
        t = uji[uji.horizon_jam == H].pivot(index="jenis", columns="sensor", values="efek_baku").reindex(index=doses, columns=SENSOR_ORDER)
        s = uji[uji.horizon_jam == H].pivot(index="jenis", columns="sensor", values="bermakna").reindex(index=doses, columns=SENSOR_ORDER)
        im = ax.imshow(t.values, cmap=CMAP_DIV, vmin=-1, vmax=1, aspect="auto")
        for i, jenis in enumerate(doses):
            for j, f in enumerate(SENSOR_ORDER):
                val = t.values[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.2f}" + ("*" if bool(s.values[i, j]) else ""), ha="center", va="center", fontsize=7.5)
                if (jenis, f) in EXPECTED:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="0.15", lw=1.6))
        ax.set_xticks(range(len(SENSOR_ORDER)), [SENSOR_EN[f] for f in SENSOR_ORDER], rotation=42, ha="right", fontsize=8)
        ax.set_yticks(range(len(doses)), [DOSE_EN[d] for d in doses], fontsize=8.5)
        ax.set_title(f"{H} h post-dose")
    fig.tight_layout()
    fig.colorbar(im, ax=axs, shrink=0.72, label="Standardized effect (median / placebo IQR)")
    p = FIG_DIR / "fig3_event_study_heatmap.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("->", p)


def make_fig4() -> None:
    kurva = pd.read_csv(EDA_DIR / "efek_dosis_kurva_per_kultur.csv")
    uji = pd.read_csv(EDA_DIR / "efek_dosis_ringkasan.csv")
    pairs = [
        ("molase", "cod"), ("molase", "bod"), ("molase", "toc"),
        ("nahco3", "ph"), ("nahco3", "tds"), ("alga", "tss"),
    ]
    H, LIM = 6, 6.0

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for y, (jenis, f) in enumerate(pairs):
        g = kurva[(kurva.jenis == jenis) & (kurva.sensor == f) & np.isclose(kurva.jam, H)].copy()
        g["eb"] = g.efek / g.sebaran_plasebo.replace(0, np.nan)
        for gen_label, col, dy in [("K1–K9 (ESP32)", C_ESP32, -0.14), ("K10–K16 (Chemins)", C_CHEM, 0.14)]:
            sub = g[g.generasi == gen_label]
            eb = sub.eb.dropna()
            yy = np.full(len(eb), y + dy) + np.random.default_rng(y * 10 + (0 if dy < 0 else 1)).uniform(-0.05, 0.05, len(eb))
            out = eb.abs() > LIM
            ax.scatter(eb[~out], yy[~out], s=26, color=col, alpha=0.82, edgecolors="white", linewidths=0.5, zorder=3)
            if out.any():
                ax.scatter(np.sign(eb[out]) * LIM * 0.97, yy[out], s=34, marker=">", color=col, zorder=3)
            ax.plot([eb.median()] * 2, [y + dy - 0.11, y + dy + 0.11], color=col, lw=2.4, zorder=4)
        u = uji[(uji.jenis == jenis) & (uji.sensor == f) & (uji.horizon_jam == H)].iloc[0]
        kc = g[g.generasi == "K10–K16 (Chemins)"].efek
        ax.text(1.02, y, f"All: {u.kesepakatan_arah:.0%} | Chemins: {(kc > 0).mean():.0%}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color="0.2")

    ax.axvline(0, color="0.4", lw=0.9, ls="--")
    ax.set_xlim(-LIM, LIM)
    ax.set_yticks(range(len(pairs)), [f"{DOSE_EN[a]} → {SENSOR_EN[b]}" for a, b in pairs])
    ax.invert_yaxis()
    ax.set_xlabel("Standardized effect per cultivation at 6 h (expected > 0)")
    ax.legend(
        handles=[
            plt.Line2D([], [], color=C_ESP32, marker="o", ls="None", ms=6, label="K1–K9 (ESP32, lab-interpolated)"),
            plt.Line2D([], [], color=C_CHEM, marker="o", ls="None", ms=6, label="K10–K16 (Chemins, native logger)"),
        ],
        loc="lower center", bbox_to_anchor=(0.45, -0.28), ncol=2, fontsize=8.2,
    )
    fig.tight_layout()
    p = FIG_DIR / "fig4_direction_alignment_6h.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("->", p)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()

"""Gambar naskah JWPE revisi 22 Des 2026 (review pembimbing: resolusi, subskrip, huruf panel, label bertumpuk).

Semua angka dibaca dari CSV (tidak menghitung ulang analisis):
  fig1_workflow.pdf/.png        alur kerja (vektor; tanpa angka hasil; sentence case)
  fig2_cod_runs.png             COD harian 14 run, urut rezim, fit Pers. (6), batas 350 mg/L, strip dosis
  fig3_benchmark.png            (a) AUC vs jarak ACF (5 seed), (b) regresi input operasi 75 perbandingan
  fig4_event_heatmap.png        efek dosis terstandar 12 sensor x 4 horizon, panel (a)-(d)
  figS1_kinetics.png            k per run (CI 95%) dan penyisihan vs hari pertama <= 350 mg/L
  figS2_direction_6h.png        efek terstandar 6 j per run, periode awal vs akhir
Dipanggil oleh buat_paper_jwpe_2026-12-22.py (fungsi semua(A, kin, tp_counts, real_all)).
"""
from __future__ import annotations

import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, "..", "..", "augmentasi_rlhf", "outputs")
EDA = os.path.join(O, "eda_pola_dosis_2026-12-09")
FIG = os.path.join(HERE, "gambar")
os.makedirs(FIG, exist_ok=True)

mpl.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 600, "pdf.fonttype": 42})
W = 6.5   # lebar cetak satu kolom penuh (inci)
C_REC, C_NON = "#2b6cb0", "#c05621"
C_DOSE = {"nahco3": "#3b82c4", "alga": "#3f9142", "molase": "#c77c11"}
KODE = {"nahco3": "N", "alga": "A", "molase": "M"}
DOSE_EN = {"nahco3": "NaHCO$_3$", "alga": "Algae", "molase": "Molasses"}
SENSOR_ORDER = ["cod", "bod", "toc", "tss", "ph", "do", "tds", "nh3", "water_temp", "air_temp", "humidity",
                "solar_radiation"]
SENSOR_EN = {"cod": "COD", "bod": "BOD", "toc": "TOC", "tss": "TSS", "ph": "pH", "do": "DO", "tds": "TDS",
             "nh3": "NH$_3$", "water_temp": "Water temp.", "air_temp": "Air temp.", "humidity": "Humidity",
             "solar_radiation": "In-water light"}
EXPECTED = {("molase", "cod"), ("molase", "bod"), ("molase", "toc"), ("nahco3", "ph"), ("nahco3", "tds"),
            ("alga", "tss")}
PULIH = [1, 10, 11, 12, 13, 14, 16]


def orde1(t, s0, k, f):
    return s0 * (f + (1 - f) * np.exp(-k * t))


# --------------------------------------------------------------------------------------------- Gambar 1
def fig_workflow():
    fig, ax = plt.subplots(figsize=(W, 3.3))
    ax.set_xlim(0, 130); ax.set_ylim(0, 66); ax.axis("off")
    FS = 6.6

    def kotak(x, y, w, h, teks, warna="#edf2f7", tebal=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc=warna, ec="#2d3748",
                                    lw=0.7))
        ax.text(x + w / 2, y + h / 2, teks, ha="center", va="center", fontsize=FS,
                fontweight="bold" if tebal else "normal", linespacing=1.3)

    def panah(x1, y1, x2, y2, teks=None, dy=1.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=0.7,
                                     color="#2d3748"))
        if teks:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, teks, ha="center", va="bottom", fontsize=6.2, style="italic")

    kotak(1, 27, 19, 16, "14 laboratory runs\n15-min logs\n12 sensors\n5 operating inputs", "#fefcbf")
    kotak(28, 46, 22, 16, "Screening of ten\ncandidate process\nlaws (first-order\nCOD decay kept)", "#e6fffa")
    kotak(28, 27, 22, 16, "Leave-one-\ncultivation-out split\n13 training runs\n1 held-out run")
    panah(20, 35, 28, 35)
    panah(11, 43, 28, 54)
    kotak(60, 46, 24, 16, "First-order TimeVAE\nCOD trend (Eq. 6)\nconditional TimeVAE\none-day real residuals",
          "#ebf8ff")
    kotak(60, 27, 24, 16, "Gaussian copula\nempirical marginals\nAR(1) scores", "#fffaf0")
    kotak(60, 4, 24, 15, "Operating inputs\nreplayed from the\nreal training run", "#f7fafc")
    panah(50, 54, 60, 54, "k and f")
    panah(50, 37, 60, 50)
    panah(50, 33, 60, 33)
    panah(72, 19, 72, 27)
    ax.plot([84, 88, 88], [11.5, 11.5, 50], color="#2d3748", lw=0.7)
    panah(88, 50, 84.3, 50)
    kotak(93, 36, 15, 16, "Pool in\nequal shares\n(ensemble)", "#e9d8fd", True)
    panah(84, 56, 93, 48)
    panah(84, 35, 93, 40)
    kotak(113, 46, 16, 16, "Realism\nmetrics\n(5 seeds)", "#f0fff4")
    kotak(113, 22, 16, 18, "Prediction with\nreal plus\nsynthetic\ntraining data", "#f0fff4")
    panah(108, 48, 113, 53)
    panah(108, 40, 113, 32)
    ax.text(121, 19, "tested on the\nheld-out real run", ha="center", va="top", fontsize=6.2, style="italic")
    p = os.path.join(FIG, "fig1_workflow")
    fig.savefig(p + ".pdf", bbox_inches="tight"); fig.savefig(p + ".png", bbox_inches="tight", dpi=600)
    plt.close(fig)
    return p + ".png"


# --------------------------------------------------------------------------------------------- Gambar 2
def fig_cod_runs(kin):
    harian = pd.read_csv(os.path.join(EDA, "pola_harian.csv"))
    sesi = pd.read_csv(os.path.join(EDA, "sesi_dosis.csv"))
    per = {k: g.sort_values("hari") for k, g in harian.groupby("kultur")}
    ses = {k: g for k, g in sesi.groupby("kultur")}
    kk = kin.set_index("kultur")
    urut = [k for k in PULIH] + [k for k in sorted(per) if k not in PULIH]
    yhi = harian.cod.max() * 1.32
    fig, axs = plt.subplots(3, 5, figsize=(W, 4.4), sharex=True, sharey=True)
    ypos = {"nahco3": 0.955, "alga": 0.91, "molase": 0.865}
    for ax, k in zip(axs.flat, urut):
        g = per[k]
        r = kk.loc[k]
        t = np.linspace(0, g.hari.max() + 0.5, 200)
        ax.axhline(350, color="0.35", ls="--", lw=0.7)
        ax.plot(g.hari, g.cod, color="black", lw=1.1, marker="o", ms=1.6, zorder=3)
        ax.plot(t, orde1(t, r.S0, r.k, r.f), color=C_REC, lw=1.1, zorder=2)
        cnt = {}
        sk = ses.get(k)
        for j, yp in ypos.items():
            sj = sk[sk.jenis == j] if sk is not None else sk
            cnt[j] = 0 if sj is None else len(sj)
            if cnt[j]:
                ax.scatter(sj.hari, np.full(cnt[j], yp), transform=ax.get_xaxis_transform(), s=12, marker="|",
                           color=C_DOSE[j], linewidths=0.9, zorder=4)
        ax.set_title(f"K{k}", fontsize=7.5, color=C_REC if k in PULIH else C_NON, fontweight="bold", pad=2)
        ax.text(0.97, 0.62, f"N {cnt['nahco3']}\nA {cnt['alga']}\nM {cnt['molase']}", transform=ax.transAxes,
                ha="right", va="center", fontsize=6.2, color="0.25", linespacing=1.15)
        ax.set_ylim(0, yhi); ax.set_xticks([0, 10, 20])
        ax.grid(axis="y", color="0.93", lw=0.5)
    axs.flat[-1].axis("off")
    axs.flat[-1].legend(handles=[
        Line2D([], [], color="black", lw=1.1, marker="o", ms=2, label="Daily mean COD"),
        Line2D([], [], color=C_REC, lw=1.1, label="Fit of Eq. (6)"),
        Line2D([], [], color="0.35", lw=0.7, ls="--", label="350 mg/L limit"),
        Line2D([], [], color=C_DOSE["nahco3"], marker="|", ls="", ms=7, mew=1.4, label="NaHCO$_3$ (N)"),
        Line2D([], [], color=C_DOSE["alga"], marker="|", ls="", ms=7, mew=1.4, label="Algae (A)"),
        Line2D([], [], color=C_DOSE["molase"], marker="|", ls="", ms=7, mew=1.4, label="Molasses (M)"),
        Line2D([], [], color=C_REC, lw=0, marker="s", ms=5, label="Recovering run (title)"),
        Line2D([], [], color=C_NON, lw=0, marker="s", ms=5, label="Non-recovering run (title)")],
        loc="center", fontsize=6.8)
    axs[1, 4].tick_params(labelbottom=True)
    fig.supxlabel("Day", fontsize=8, y=0.01); fig.supylabel("COD (mg/L)", fontsize=8, x=0.005)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    p = os.path.join(FIG, "fig2_cod_runs.png")
    fig.savefig(p, dpi=500); plt.close(fig)
    return p


# --------------------------------------------------------------------------------------------- Gambar 3
def fig_benchmark(real_all, tp_counts):
    order = ["campur_copula", "monodk", "v5k5", "copula", "var", "timevae_polos", "timegan", "difusi"]
    lbl = {"campur_copula": "Ensemble", "monodk": "First-order TimeVAE", "v5k5": "TimeVAE without kinetic trend",
           "copula": "Gaussian copula", "var": "VAR", "timevae_polos": "Plain TimeVAE", "timegan": "TimeGAN",
           "difusi": "Diffusion"}
    col = {"campur_copula": "#553c9a", "monodk": "#2b6cb0", "v5k5": "#63b3ed", "copula": "#d69e2e",
           "var": "#dd6b20", "timevae_polos": "#718096", "timegan": "#a0aec0", "difusi": "#c53030"}
    # posisi label (titik data) dlm satuan data, dgn garis penunjuk
    pos = {"campur_copula": (0.245, 0.69), "monodk": (0.235, 0.615), "v5k5": (0.215, 0.535),
           "copula": (0.255, 0.86), "var": (0.125, 0.995), "timevae_polos": (0.305, 1.06), "timegan": (0.395, 0.915),
           "difusi": (0.205, 1.06)}
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.05, 1]})
    for k in order:
        r = real_all.loc[k]
        mk = "*" if k == "campur_copula" else "o"
        sz = (380 if k == "campur_copula" else 220) * r.keragaman_12_sensor
        a.scatter(r.jarak_acf, r.auc_pembeda, s=sz, color=col[k], marker=mk, edgecolors="k", lw=0.5, zorder=4)
        tx, ty = pos[k]
        a.annotate(lbl[k], (r.jarak_acf, r.auc_pembeda), xytext=(tx, ty), fontsize=6.6, ha="left", va="center",
                   arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4", shrinkA=0, shrinkB=4))
    a.axhline(0.5, color="0.6", ls="--", lw=0.7)
    a.set_xlim(0.11, 0.47); a.set_ylim(0.46, 1.10); a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    a.set_xlabel("Median ACF distance (lower is better)")
    a.set_ylabel("Discriminator ROC-AUC (0.5 is ideal)")
    a.text(-0.2, 1.04, "(a)", transform=a.transAxes, fontsize=9, fontweight="bold")
    a.legend(handles=[Line2D([], [], marker="*", color="#553c9a", ls="", ms=9, mec="k", mew=0.5,
                             label="Ensemble (pooled discriminator)"),
                      Line2D([], [], marker="o", color="0.6", ls="", ms=6, mec="k", mew=0.5,
                             label="Single generator")], loc="center left", fontsize=6.4)
    y = np.arange(len(order))
    ups, dns, eqs = [], [], []
    for k in order:
        _, rb = tp_counts(f"{k} vs nyata")
        ups.append(rb[0]); dns.append(rb[1]); eqs.append(rb[2])
    tot = ups[0] + dns[0] + eqs[0]
    b.barh(y, ups, color="#2b6cb0", label="Better")
    b.barh(y, eqs, left=ups, color="#e2e8f0", label="Equal")
    b.barh(y, dns, left=np.array(ups) + np.array(eqs), color="#c53030", label="Worse")
    for i, (u, d) in enumerate(zip(ups, dns)):
        if u:
            b.text(u + 0.8, i, str(u), va="center", fontsize=7, fontweight="bold")
        if d:
            b.text(tot - d - 0.8, i, str(d), va="center", ha="right", fontsize=7, color="#c53030")
    b.set_yticks(y); b.set_yticklabels([lbl[k] for k in order], fontsize=7)
    b.invert_yaxis(); b.set_xlim(0, tot + 2)
    b.set_xlabel(f"Operating-input regression comparisons (of {tot})")
    b.text(-0.62, 1.04, "(b)", transform=b.transAxes, fontsize=9, fontweight="bold")
    b.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout(w_pad=1.0)
    p = os.path.join(FIG, "fig3_benchmark.png")
    fig.savefig(p, dpi=500); plt.close(fig)
    return p


# --------------------------------------------------------------------------------------------- Gambar 4
def fig_event_heatmap():
    uji = pd.read_csv(os.path.join(EDA, "efek_dosis_ringkasan.csv"))
    doses = ["nahco3", "alga", "molase"]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("div", ["#3b6fb6", "#ffffff", "#c0392b"])
    fig, axs = plt.subplots(4, 1, figsize=(W, 6.6), sharex=True)
    for ax, H, hur in zip(axs.flat, [1, 3, 6, 12], "abcd"):
        u = uji[uji.horizon_jam == H]
        t = u.pivot(index="jenis", columns="sensor", values="efek_baku").reindex(index=doses, columns=SENSOR_ORDER)
        s = u.pivot(index="jenis", columns="sensor", values="bermakna").reindex(index=doses, columns=SENSOR_ORDER)
        im = ax.imshow(t.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        for i, j_ in enumerate(doses):
            for j, f in enumerate(SENSOR_ORDER):
                v = t.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}".replace("-", "\u2212") + ("*" if bool(s.values[i, j]) else ""),
                            ha="center", va="center", fontsize=7)
                if (j_, f) in EXPECTED:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="0.1", lw=1.3))
        ax.set_xticks(range(len(SENSOR_ORDER)), [SENSOR_EN[f] for f in SENSOR_ORDER], rotation=30, ha="right",
                      fontsize=7.2)
        ax.set_yticks(range(3), [DOSE_EN[d] for d in doses], fontsize=7.2)
        ax.set_title(f"({hur}) {H} h after the dose", loc="left", fontsize=8)
    fig.tight_layout()
    cb = fig.colorbar(im, ax=axs, shrink=0.5, pad=0.02)
    cb.set_label("Standardized effect (placebo SD)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    p = os.path.join(FIG, "fig4_event_heatmap.png")
    fig.savefig(p, dpi=500, bbox_inches="tight"); plt.close(fig)
    return p


# --------------------------------------------------------------------------------------------- Gambar S1
def fig_kinetics(kin):
    k = kin.sort_values("k").reset_index(drop=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.2, 1]})
    warna = [C_REC if r == "recovering" else C_NON for r in k.regime]
    y = np.arange(len(k))
    a.errorbar(k.k, y, xerr=[k.k - k.k_lo, k.k_hi - k.k], fmt="none", ecolor="#999", capsize=2, lw=0.9)
    a.scatter(k.k, y, c=warna, zorder=3, s=18)
    a.set_yticks(y, [f"K{x}" for x in k.kultur])
    a.axvline(k.k.median(), color="#555", ls="--", lw=0.8)
    a.set_xlabel("Rate constant $k$ (d$^{-1}$)")
    a.text(-0.16, 1.02, "(a)", transform=a.transAxes, fontsize=9, fontweight="bold")
    NEVER = 25
    xs = k.efisiensi_akhir.to_numpy(); ys = k.hari_pertama_350.fillna(NEVER).to_numpy()
    b.scatter(xs, ys, c=warna, s=20, zorder=3)
    tpos = {1: (89.5, 14.3), 2: (96.5, 22.3), 5: (46.5, 24.6), 7: (73.5, 8.2), 11: (80.0, 5.2), 8: (86.0, 4.8),
            14: (90.5, 4.8), 16: (95.0, 4.8), 6: (100.0, 6.5), 4: (100.0, 8.3), 10: (87.5, 9.6), 13: (93.5, 10.5),
            12: (100.0, 11.3), 9: (94.5, 12.6)}
    for x_, y_, kul in zip(xs, ys, k.kultur):
        tx, ty = tpos[int(kul)]
        b.annotate(f"K{kul}", (x_, y_), xytext=(tx, ty), fontsize=6.4, va="center",
                   arrowprops=dict(arrowstyle="-", lw=0.4, color="0.5", shrinkA=0, shrinkB=3))
    b.set_ylim(4, 26.5)
    b.set_yticks([6, 10, 14, 18, 22, NEVER], ["6", "10", "14", "18", "22", "never"])
    b.set_xlim(40, 105)
    b.set_xlabel("COD removal, day 0 to last day (%)")
    b.set_ylabel("First day with COD $\\leq$ 350 mg/L")
    b.text(-0.2, 1.02, "(b)", transform=b.transAxes, fontsize=9, fontweight="bold")
    b.legend(handles=[Line2D([], [], marker="o", ls="", color=C_REC, label="Recovering"),
                      Line2D([], [], marker="o", ls="", color=C_NON, label="Non-recovering")], loc="center left")
    fig.tight_layout()
    p = os.path.join(FIG, "figS1_kinetics.png")
    fig.savefig(p, dpi=500); plt.close(fig)
    return p


# --------------------------------------------------------------------------------------------- Gambar S2
def fig_direction():
    import importlib.util
    spec = importlib.util.spec_from_file_location("g11", os.path.join(HERE, "buat_gambar_paper_2026-12-11.py"))
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    g.DOSE_EN.update(DOSE_EN); g.SENSOR_EN.update(SENSOR_EN)
    from pathlib import Path
    g.FIG_DIR = Path(FIG) / "_tmp_s2"; g.FIG_DIR.mkdir(exist_ok=True)
    g.make_fig4()
    src = g.FIG_DIR / "fig4_direction_alignment_6h.png"
    p = os.path.join(FIG, "figS2_direction_6h.png")
    os.replace(src, p)
    return p


def semua(kin, real_all, tp_counts):
    return {"workflow": fig_workflow(), "cod": fig_cod_runs(kin), "bench": fig_benchmark(real_all, tp_counts),
            "heat": fig_event_heatmap(), "kin": fig_kinetics(kin), "dir": fig_direction()}

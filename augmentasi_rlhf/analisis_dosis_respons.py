"""Analisis dosis -> respons, data NYATA (7 Des 2026; sketsa pembimbing: X1-X3 dosis, y1-y12 sensor, kurva respons vs menit
per tingkat dosis, kurva per kultur, grid alga x molase "9 eksperimen").

Kejadian = sesi dosis: bin 15 menit berdosis (alga/molase/NaHCO3 > 0) yg berjarak <= 30 menit digabung jadi satu sesi.
  X1 = alga, X2 = molase, X3 = NaHCO3 = jumlah mL (log pompa, DIRAGUKAN) dalam sesi; t0 = bin dosis terakhir sesi.
  Dasar = rata2 4 bin (1 jam) sebelum bin dosis pertama sesi. Respons y_f(m) = nilai f di t0 + m menit - dasar,
  m = 15, 30, ..., 360 (24 titik). "bersih" = tidak ada dosis lain dalam 2 jam setelah t0.
Korelasi Spearman dosis vs respons di 60 menit: (a) gabungan semua kultur, (b) median korelasi DALAM kultur (kultur dgn
>= 8 sesi berdosis jenis itu & variasi volume), krn skala volume antar kultur beda sampai ratusan kali.
Kurva per tingkat dosis: tersil volume DALAM kultur (rendah/sedang/tinggi), lalu rata2 kurva semua kultur.
Grid 3x3: tersil alga x tersil molase dalam sesi yg berisi keduanya (dalam 30 menit).
Keluaran (menolak menimpa): outputs/analisis_dosis_respons_2026-12-07_{kejadian,korelasi,kurva_tingkat,grid}.csv,
outputs/excels/analisis_dosis_respons_2026-12-07.xlsx, outputs/gambar_dosis_respons_2026-12-07/*.png
    python analisis_dosis_respons.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from timevae_similar import DATASET_PATH, load_cultures  # noqa: E402

PRE = os.path.join("outputs", "analisis_dosis_respons_2026-12-07")
XL = os.path.join("outputs", "excels", "analisis_dosis_respons_2026-12-07.xlsx")
GB = os.path.join("outputs", "gambar_dosis_respons_2026-12-07")
DOSIS = {"X1_alga": "algae_dose", "X2_molase": "molasses_dose", "X3_NaHCO3": "nahco3_dose"}
SENSOR = ["cod", "bod", "toc", "tss", "ph", "do", "tds", "nh3", "water_temp", "air_temp", "humidity", "solar_radiation"]
MENIT = list(range(15, 361, 15))
TINGKAT = ["rendah", "sedang", "tinggi"]


def sesi(d):
    ada = (d[list(DOSIS.values())] > 0).any(axis=1).to_numpy()
    idx = np.flatnonzero(ada)
    if not len(idx):
        return []
    grup, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= 2:
            cur.append(i)
        else:
            grup.append(cur)
            cur = [i]
    grup.append(cur)
    return grup


def kejadian(K):
    rows = []
    for k, d in sorted(K.items()):
        d = d.reset_index(drop=True)
        ts = pd.to_datetime(d.timestamp)
        g_all = sesi(d)
        awal_sesi = [g[0] for g in g_all]
        for j, g in enumerate(g_all):
            s, e = g[0], g[-1]
            if s < 4:
                continue
            dasar = d.loc[s - 4:s - 1, SENSOR].mean()
            nxt = awal_sesi[j + 1] if j + 1 < len(g_all) else len(d)
            r = {"kultur": f"K{k}", "waktu": ts[e], **{x: float(d.loc[s:e, c].sum()) for x, c in DOSIS.items()},
                 "bersih_2j": bool(nxt - e > 8)}
            for m in MENIT:
                t = e + m // 15
                ok = t < len(d) and (ts[t] - ts[e]) == pd.Timedelta(minutes=m)
                for f in SENSOR:
                    r[f"{f}_{m}"] = float(d.at[t, f] - dasar[f]) if ok else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def korelasi(ev):
    out = []
    for x in DOSIS:
        for f in SENSOR:
            y = f"{f}_60"
            sub = ev[(ev[x] > 0) & ev[y].notna()]
            rho, p = spearmanr(sub[x], sub[y]) if len(sub) >= 8 else (np.nan, np.nan)
            dalam = []
            for _, g in sub.groupby("kultur"):
                if len(g) >= 8 and g[x].nunique() > 2:
                    dalam.append(spearmanr(g[x], g[y])[0])
            dalam = [v for v in dalam if np.isfinite(v)]
            out.append({"dosis": x, "sensor": f, "n_sesi": len(sub), "rho_gabungan": rho, "p_gabungan": p,
                        "n_kultur_dalam": len(dalam), "median_rho_dalam_kultur": np.median(dalam) if dalam else np.nan,
                        "n_kultur_rho_positif": int(sum(v > 0 for v in dalam))})
    k = pd.DataFrame(out)
    m = k.p_gabungan.notna()
    order = k.loc[m, "p_gabungan"].sort_values().index
    n, prev = m.sum(), 0.0
    k["p_holm_gabungan"] = np.nan
    for i, ix in enumerate(order):
        prev = max(prev, min(1.0, (n - i) * k.at[ix, "p_gabungan"]))
        k.at[ix, "p_holm_gabungan"] = prev
    return k


def beri_tingkat(ev, x):
    sub = ev[ev[x] > 0].copy()
    sub["tingkat"] = None
    for kult, g in sub.groupby("kultur"):
        if len(g) >= 6 and g[x].nunique() >= 3:
            sub.loc[g.index, "tingkat"] = pd.qcut(g[x].rank(method="first"), 3, labels=TINGKAT).astype(str)
    return sub[sub.tingkat.notna()]


def kurva_tingkat(ev):
    rows = []
    for x in DOSIS:
        sub = beri_tingkat(ev, x)
        for t, g in sub.groupby("tingkat"):
            for f in SENSOR:
                for m in MENIT:
                    v = g[f"{f}_{m}"].dropna()
                    rows.append({"dosis": x, "tingkat": t, "sensor": f, "menit": m, "n": len(v), "rata2": v.mean(),
                                 "se": v.std() / np.sqrt(len(v)) if len(v) > 1 else np.nan,
                                 "n_kultur": g.loc[v.index, "kultur"].nunique()})
    return pd.DataFrame(rows)


def grid(ev):
    sub = ev[(ev.X1_alga > 0) & (ev.X2_molase > 0)].copy()
    rows = []
    for kult, g in sub.groupby("kultur"):
        for x, nm in (("X1_alga", "t_alga"), ("X2_molase", "t_molase")):
            sub.loc[g.index, nm] = (pd.qcut(g[x].rank(method="first"), 3, labels=TINGKAT).astype(str)
                                    if len(g) >= 6 and g[x].nunique() >= 3 else None)
    sub = sub[sub.t_alga.notna() & sub.t_molase.notna()]
    kol = [f"ph_{m}" for m in MENIT]
    for (a, mo), g in sub.groupby(["t_alga", "t_molase"]):
        kurva = g[kol].mean()
        rows.append({"tingkat_alga": a, "tingkat_molase": mo, "n_sesi": len(g), "n_kultur": g.kultur.nunique(),
                     "puncak_ph": kurva.max(), "menit_puncak_ph": MENIT[int(np.nanargmax(kurva.to_numpy()))] if kurva.notna().any() else np.nan,
                     "ph_60": g["ph_60"].mean()})
    return pd.DataFrame(rows), sub


def gambar(ev, kor, kt, gr, gsub):
    os.makedirs(GB)
    # 1 heatmap korelasi
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    for a, kol, jd in ((ax[0], "rho_gabungan", "gabungan semua kultur"), (ax[1], "median_rho_dalam_kultur", "median dalam kultur")):
        M = kor.pivot(index="dosis", columns="sensor", values=kol)[SENSOR]
        im = a.imshow(M.to_numpy(dtype=float), cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
        a.set_xticks(range(12), SENSOR, rotation=45, ha="right")
        a.set_yticks(range(3), M.index)
        for i in range(M.shape[0]):
            for j in range(12):
                v = M.iat[i, j]
                star = ""
                if kol == "rho_gabungan":
                    ph = kor[(kor.dosis == M.index[i]) & (kor.sensor == SENSOR[j])].p_holm_gabungan.iloc[0]
                    star = "*" if ph < 0.05 else ""
                a.text(j, i, "" if pd.isna(v) else f"{v:.2f}{star}", ha="center", va="center", fontsize=7)
        a.set_title(f"Spearman dosis vs perubahan 60 menit ({jd})", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(f"{GB}/1_korelasi_dosis_sensor.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    # 2 kurva respons per tingkat dosis, 12 sensor, per jenis dosis
    warna = {"rendah": "#9ecae1", "sedang": "#3182bd", "tinggi": "#08306b"}
    for x in DOSIS:
        fig, axs = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
        for a, f in zip(axs.flat, SENSOR):
            for t in TINGKAT:
                g = kt[(kt.dosis == x) & (kt.sensor == f) & (kt.tingkat == t)]
                if len(g):
                    a.plot(g.menit, g.rata2, color=warna[t], label=f"{t} (n={int(g.n.max())})")
                    a.fill_between(g.menit, g.rata2 - g.se, g.rata2 + g.se, color=warna[t], alpha=0.15)
            a.axhline(0, color="grey", lw=0.6)
            a.set_title(f, fontsize=9)
        axs[0, 0].legend(fontsize=7)
        for a in axs[-1]:
            a.set_xlabel("menit setelah dosis")
        fig.suptitle(f"Respons sensor setelah {x} per tingkat dosis (tersil dalam kultur), perubahan dari 1 jam sebelum dosis")
        fig.savefig(f"{GB}/2_kurva_tingkat_{x}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    # 3 kurva pH per kultur setelah NaHCO3 / alga / molase
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
    for a, x in zip(axs, DOSIS):
        sub = ev[ev[x] > 0]
        for i, (kult, g) in enumerate(sorted(sub.groupby("kultur"), key=lambda t: int(t[0][1:]))):
            y = g[[f"ph_{m}" for m in MENIT]].mean()
            a.plot(MENIT, y.to_numpy(), lw=1.2, color=plt.cm.tab20(i % 20), ls="-" if int(kult[1:]) >= 10 else "--",
                   label=f"{kult} (n={len(g)})")
        a.axhline(0, color="grey", lw=0.6)
        a.set_title(f"pH setelah {x}, per kultur", fontsize=10)
        a.set_xlabel("menit setelah dosis")
        a.legend(fontsize=6, ncol=2)
    axs[0].set_ylabel("perubahan pH")
    fig.savefig(f"{GB}/3_kurva_ph_per_kultur.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    # 4 grid 3x3 alga x molase
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    if len(gr):
        M = gr.pivot(index="tingkat_alga", columns="tingkat_molase", values="puncak_ph").reindex(index=TINGKAT[::-1], columns=TINGKAT)
        N = gr.pivot(index="tingkat_alga", columns="tingkat_molase", values="n_sesi").reindex(index=TINGKAT[::-1], columns=TINGKAT)
        im = axs[0].imshow(M.to_numpy(dtype=float), cmap="viridis")
        for i in range(3):
            for j in range(3):
                axs[0].text(j, i, "-" if pd.isna(M.iat[i, j]) else f"{M.iat[i, j]:.3f}\nn={int(N.iat[i, j])}", ha="center", va="center",
                            color="white", fontsize=8)
        axs[0].set_xticks(range(3), TINGKAT)
        axs[0].set_yticks(range(3), TINGKAT[::-1])
        axs[0].set_xlabel("tingkat molase (dalam kultur)")
        axs[0].set_ylabel("tingkat alga (dalam kultur)")
        axs[0].set_title("Puncak kenaikan pH (6 jam) per sel alga x molase", fontsize=9)
        fig.colorbar(im, ax=axs[0])
        for t, c in warna.items():
            g = gsub[(gsub.t_molase == "rendah") & (gsub.t_alga == t)]
            if len(g):
                axs[1].plot(MENIT, g[[f"ph_{m}" for m in MENIT]].mean().to_numpy(), color=c, label=f"alga {t} (n={len(g)})")
        axs[1].axhline(0, color="grey", lw=0.6)
        axs[1].set_title("pH vs menit, molase rendah, alga rendah/sedang/tinggi", fontsize=9)
        axs[1].set_xlabel("menit setelah dosis")
        axs[1].legend(fontsize=7)
    fig.savefig(f"{GB}/4_grid_alga_molase.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    for p in (f"{PRE}_kejadian.csv", XL, GB):
        if os.path.exists(p):
            raise SystemExit(f"Menolak menimpa {p}")
    K = load_cultures(DATASET_PATH)
    ev = kejadian(K)
    kor, kt = korelasi(ev), kurva_tingkat(ev)
    gr, gsub = grid(ev)
    ev.to_csv(f"{PRE}_kejadian.csv", index=False)
    kor.to_csv(f"{PRE}_korelasi.csv", index=False)
    kt.to_csv(f"{PRE}_kurva_tingkat.csv", index=False)
    gr.to_csv(f"{PRE}_grid.csv", index=False)
    gambar(ev, kor, kt, gr, gsub)
    tabel = ev[["kultur", "waktu", *DOSIS, "bersih_2j", *[f"{f}_60" for f in SENSOR]]]
    penj = pd.DataFrame({"Penjelasan": [l for l in __doc__.strip().splitlines()]})
    with pd.ExcelWriter(XL, engine="openpyxl") as xw:
        penj.to_excel(xw, sheet_name="Penjelasan", index=False)
        tabel.to_excel(xw, sheet_name="Tabel_X_y_60menit", index=False)
        kor.to_excel(xw, sheet_name="Korelasi", index=False)
        gr.to_excel(xw, sheet_name="Grid_alga_molase", index=False)
        kt.to_excel(xw, sheet_name="Kurva_per_tingkat", index=False)
    print("sesi:", len(ev), "| bersih_2j:", int(ev.bersih_2j.sum()))
    print(ev.groupby("kultur")[list(DOSIS)].apply(lambda g: (g > 0).sum()).T.to_string())
    print(kor.round(3).to_string(index=False))
    print(gr.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

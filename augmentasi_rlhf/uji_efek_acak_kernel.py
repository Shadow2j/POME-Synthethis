"""Kernel dosis berbobot presisi: meta-analisis efek acak antar kultur (30 Nov 2026). ANALISIS PASCA-HASIL.

Status: dirancang SESUDAH melihat U2 (validasi_kernel_dosis.py --loco, gagal) dan uji derau antar kultur. Rancangan
dikunci sebelum dijalankan (README 30 Nov): satu metode, tanpa varian lain; hasil dilaporkan sbg eksploratif, bukan
validasi. Validasi sebenarnya = kultur baru.

Data (tanpa hitung ulang):
- luas efek per kejadian: outputs/sebab_variasi_efek_dosis_2026-11-30_kejadian.csv (jam 1..D, cara 1, koreksi cuaca,
  placebo fase +-2 h, satuan fitur; pH <- NaHCO3 D 6, NH3 <- molase D 10, TSS <- sesi dosis D 3).
- derau 1 kejadian per kultur: outputs/uji_derau_antar_kultur_2026-11-30_per_kultur.csv kolom
  placebo_sd_luas_1_kejadian (SD luas placebo, kultur sama, jendela sama).

Per kultur k: y_k = rata-rata luas kejadian, v_k = sd_placebo_k^2 / n_k.
DerSimonian-Laird: w = 1/v; mu_FE; Q = sum w (y - mu_FE)^2, df = K - 1; tau^2 = max(0, (Q - df) / (sum w - sum w^2 / sum w));
w* = 1/(v + tau^2); mu = sum w* y / sum w*, SE = sqrt(1 / sum w*); I^2 = max(0, (Q - df) / Q); p_Q = chi2(df).

LOCO: utk tiap k, mu_-k, tau_-k, SE_-k dari kultur lain. Prediksi efek k = mu_-k. Galat absolut |y_k - prediksi|
vs tebakan nol (0) dan vs median tanpa bobot y kultur lain (padanan kernel U2). Wilcoxon satu sisi (unit = kultur),
Holm atas 3 pasangan x 2 pembanding. Kriteria (sama U2): menang vs nol di >= 8/11 kultur dan p_holm <= 0,05.
Cakupan interval prediksi 95 %: y_k dalam mu_-k +- 1,96 sqrt(tau_-k^2 + SE_-k^2 + v_k) (target ~95 %).

Keluaran (menolak menimpa): outputs/uji_efek_acak_kernel_2026-11-30_{ringkasan,loco_ringkasan,per_kultur,Penjelasan}.csv
+ outputs/excels/uji_efek_acak_kernel_2026-11-30.xlsx
    python uji_efek_acak_kernel.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2, wilcoxon

from jalur_excel import jalur_excel

O = "outputs"
PRE = os.path.join(O, "uji_efek_acak_kernel_2026-11-30")
KEJ = os.path.join(O, "sebab_variasi_efek_dosis_2026-11-30_kejadian.csv")
DERAU = os.path.join(O, "uji_derau_antar_kultur_2026-11-30_per_kultur.csv")


def dl(y, v):
    y, v = np.asarray(y, float), np.asarray(v, float)
    w = 1 / v
    mfe = np.sum(w * y) / np.sum(w)
    q = float(np.sum(w * (y - mfe) ** 2))
    df = len(y) - 1
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    t2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    ws = 1 / (v + t2)
    mu = float(np.sum(ws * y) / np.sum(ws))
    return {"mu": mu, "se": float(np.sqrt(1 / np.sum(ws))), "tau": float(np.sqrt(t2)), "mu_fe": float(mfe), "Q": q,
            "df": df, "p_Q": float(chi2.sf(q, df)) if df > 0 else np.nan, "I2": max(0.0, (q - df) / q) if q > 0 else 0.0}


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def main():
    xl = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xl) or os.path.exists(f"{PRE}_ringkasan.csv"):
        raise SystemExit(f"Menolak menimpa {PRE}*")
    T = pd.read_csv(KEJ)
    N = pd.read_csv(DERAU)
    ring, per, lr = [], [], []
    for f, g in T.groupby("fitur", sort=False):
        k = (g.groupby("kultur").luas.agg(y="mean", n="size").reset_index()
             .merge(N[N.fitur == f][["kultur", "n_kejadian", "placebo_sd_luas_1_kejadian"]], on="kultur"))
        assert (k.n == k.n_kejadian).all(), f"{f}: n kejadian beda antar CSV"
        k["v"] = k.placebo_sd_luas_1_kejadian ** 2 / k.n
        r = dl(k.y, k.v)
        ring.append({"fitur": f, "n_kultur": len(k), "n_kejadian": int(k.n.sum()), **r,
                     "mu_bagi_se": r["mu"] / r["se"], "tau_bagi_abs_mu": r["tau"] / abs(r["mu"]) if r["mu"] else np.nan,
                     "median_y_tanpa_bobot": float(k.y.median())})
        for i, row in k.iterrows():
            o = k.drop(index=i)
            rr = dl(o.y, o.v)
            pi = 1.96 * np.sqrt(rr["tau"] ** 2 + rr["se"] ** 2 + row.v)
            per.append({"fitur": f, "kultur": int(row.kultur), "n_kejadian": int(row.n), "y_kultur": row.y,
                        "sd_y_derau": float(np.sqrt(row.v)), "mu_tanpa_k": rr["mu"], "tau_tanpa_k": rr["tau"],
                        "median_tanpa_k_tanpa_bobot": float(o.y.median()),
                        "galat_efek_acak": abs(row.y - rr["mu"]), "galat_nol": abs(row.y),
                        "galat_median_tanpa_bobot": abs(row.y - o.y.median()),
                        "batas_bawah_pi95": rr["mu"] - pi, "batas_atas_pi95": rr["mu"] + pi,
                        "dalam_pi95": bool(abs(row.y - rr["mu"]) <= pi)})
    ring, per = pd.DataFrame(ring), pd.DataFrame(per)
    for f, g in per.groupby("fitur", sort=False):
        for pemb in ("galat_nol", "galat_median_tanpa_bobot"):
            dif = (g[pemb] - g.galat_efek_acak).to_numpy()
            p = float(wilcoxon(dif, alternative="greater").pvalue) if np.any(dif != 0) else 1.0
            lr.append({"fitur": f, "pembanding": pemb.replace("galat_", ""), "n_kultur": len(g),
                       "n_efek_acak_menang": int((dif > 0).sum()), "median_galat_efek_acak": float(g.galat_efek_acak.median()),
                       "median_galat_pembanding": float(g[pemb].median()), "p_wilcoxon_satu_sisi": p,
                       "pct_dalam_pi95": 100 * float(g.dalam_pi95.mean())})
    lr = pd.DataFrame(lr)
    lr["p_holm"] = holm(lr.p_wilcoxon_satu_sisi)
    lr["lolos_kriteria"] = (lr.pembanding == "nol") & (lr.n_efek_acak_menang >= np.ceil(8 / 11 * lr.n_kultur)) & (lr.p_holm <= 0.05)
    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:5]]})
    lembar = {"ringkasan": ring, "loco_ringkasan": lr, "per_kultur": per, "Penjelasan": penj}
    for nm, df in lembar.items():
        df.to_csv(f"{PRE}_{nm}.csv", index=False)
    with pd.ExcelWriter(xl, engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(5).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 130 if nm == "Penjelasan" else min(max(10, len(str(col)) + 2), 28)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(ring.round(4).T.to_string())
        print(lr.round(4).to_string(index=False))
        print(per.round(3).to_string(index=False))
    print("tersimpan", xl)
    return 0


if __name__ == "__main__":
    sys.exit(main())

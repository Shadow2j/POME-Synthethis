"""Excel ringkas bukti: gerak NH3/TSS & efek dosis tidak dapat dibedakan dari derau, data NYATA (30 Nov 2026).

Lembar ringkasan dibaca dari CSV analisis 30 Nov (tidak ada angka ditulis tangan):
  prediksi_gerak_alami_2026-11-30_ringkasan, uji_derau_antar_kultur_2026-11-30_ringkasan,
  uji_efek_acak_kernel_2026-11-30_ringkasan, langkah2_ph_pembanding_model_2026-11-30_{A_ringkasan,B_C_ringkasan},
  sebab_variasi_efek_dosis_2026-11-30_loco_ringkasan.
Uji baru (Uji_keacakan): perubahan per jam (x rata2 1 jam, diambil tiap jam) di jam tanpa dosis (tidak ada bin dosis
6 jam sebelumnya s.d. jam itu), per kultur x fitur. Autokorelasi lag 1, 2, 3, 6, 12, 24 jam (pasangan yg dua-duanya
ada) dan Ljung-Box Q(24) = n(n+2) sum rho_k^2 / (n - k), p dari chi2(24). Siklus harian / pola berulang -> rho_24
besar & p kecil. Catatan: tolak "derau putih" di perubahan per jam tidak berarti gerak 3-10 jam bisa ditebak (itu diuji
di prediksi_gerak_alami); lembar ini pelengkap.

Keluaran (menolak menimpa): outputs/bukti_data_acak_2026-11-30_uji_keacakan{,_ringkasan}.csv +
outputs/excels/bukti_data_acak_2026-11-30.xlsx
    python bukti_data_acak.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.stats import chi2

import analisis_sebelum_sesudah_dosis as A
from analisis_pola_treatment import siapkan_data
from jalur_excel import jalur_excel

O = "outputs"
PRE = os.path.join(O, "bukti_data_acak_2026-11-30")
FITUR = ["ph", "nh3", "tss"]
LAGS = [1, 2, 3, 6, 12, 24]


def baca(n):
    return pd.read_csv(os.path.join(O, n))


def acf(v, k):
    a, b = v[:-k], v[k:]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return np.nan, int(m.sum())
    a, b = a[m] - np.nanmean(v), b[m] - np.nanmean(v)
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b))), int(m.sum())


def uji_keacakan(data):
    A.FITUR = FITUR
    rows = []
    for k, d in data.items():
        Kk = A.Kultur(d)
        t = np.arange(24, Kk.n, 4)
        for f in FITUR:
            x = Kk.x[f][t]
            dx = np.diff(x)
            bersih = Kk.bebas(t[1:] - 24, t[1:])
            dx = np.where(bersih, dx, np.nan)
            n = int(np.isfinite(dx).sum())
            r = {"kultur": k, "fitur": f, "n_jam_bersih": n}
            q, ok = 0.0, True
            for L in range(1, 25):
                rho, m = acf(dx, L)
                if L in LAGS:
                    r[f"rho_{L}"] = rho
                if not np.isfinite(rho):
                    ok = False
                    break
                q += rho ** 2 / max(m, 1)
            r["Q24"] = n * (n + 2) * q if ok else np.nan
            r["p_ljung_box"] = float(chi2.sf(r["Q24"], 24)) if ok else np.nan
            rows.append(r)
    U = pd.DataFrame(rows)
    R = (U.groupby("fitur", sort=False)
         .agg(n_kultur=("p_ljung_box", lambda v: int(v.notna().sum())),
              n_kultur_p_lt_005=("p_ljung_box", lambda v: int((v < 0.05).sum())),
              median_rho_1=("rho_1", "median"), median_rho_6=("rho_6", "median"),
              median_rho_12=("rho_12", "median"), median_rho_24=("rho_24", "median")).reset_index())
    return U, R


def main():
    xl = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xl) or os.path.exists(f"{PRE}_uji_keacakan.csv"):
        raise SystemExit(f"Menolak menimpa {PRE}*")
    g = baca("prediksi_gerak_alami_2026-11-30_ringkasan.csv")
    g = g[(g.ukuran == "mad") & (g.pembanding.isin(["ridge", "hgb"]))]
    dr = baca("uji_derau_antar_kultur_2026-11-30_ringkasan.csv")
    ea = baca("uji_efek_acak_kernel_2026-11-30_ringkasan.csv")
    l2a = baca("langkah2_ph_pembanding_model_2026-11-30_A_ringkasan.csv")
    l2b = baca("langkah2_ph_pembanding_model_2026-11-30_B_C_ringkasan.csv")
    sv = baca("sebab_variasi_efek_dosis_2026-11-30_loco_ringkasan.csv")
    sv = sv[sv.pembanding == "konstan"]

    data = siapkan_data()
    U, R = uji_keacakan(data)

    ring = []
    for f in FITUR:
        gg = g[g.fitur == f]
        best = gg.loc[gg.median_rasio.idxmin()]
        d1 = dr[(dr.fitur == f) & (dr.statistik == "mad")].iloc[0]
        e1 = ea[ea.fitur == f].iloc[0]
        s1 = sv[sv.fitur == f]
        r1 = R[R.fitur == f].iloc[0]
        ring.append({
            "fitur": f,
            "1_gerak_alami_bisa_ditebak": "YA" if bool(gg.lolos_kriteria.any()) else "TIDAK",
            "1_rasio_derau_model_terbaik": float(best.median_rasio), "1_model_terbaik": best.pembanding,
            "1_n_kultur_derau_turun": int(best.n_kultur_derau_turun), "1_p_holm": float(best.p_holm),
            "2_sebaran_antar_kultur_per_derau": float(d1.rasio_teramati_per_null), "2_P_null": float(d1.P_null_ge_teramati),
            "3_I2_pembanding_lama": float(e1.I2), "3_p_Q": float(e1.p_Q),
            "4_I2_pembanding_model": float(l2a.I2.iloc[0]) if f == "ph" else np.nan,
            "4_mu_pembanding_model": float(l2a.mu.iloc[0]) if f == "ph" else np.nan,
            "4_se_pembanding_model": float(l2a.se.iloc[0]) if f == "ph" else np.nan,
            "5_penjelas_terbaik_n_menang_vs_konstan": int(s1.n_model_menang.max()), "5_n_kultur": int(s1.n_kultur.max()),
            "5_p_holm_min": float(s1.p_holm.min()),
            "6_n_kultur_ljung_box_p_lt_005": int(r1.n_kultur_p_lt_005), "6_n_kultur": int(r1.n_kultur),
            "6_median_rho_24": float(r1.median_rho_24)})
    ring = pd.DataFrame(ring)
    baca_ini = pd.DataFrame({"lembar": ["Ringkasan", "1 Gerak_alami", "2 Efek_vs_derau", "3 Efek_acak", "4 Efek_pH_model",
                                        "4b Uji_baru_K11_K16", "5 Penjelas", "6 Uji_keacakan", "6b Keacakan_per_kultur"],
                             "cara_baca": [
        "Satu baris per pola. Angka diambil dari lembar 1-6 (CSV analisis 30 Nov).",
        "Bisakah gerak TANPA dosis ditebak dari info tercatat (level, tren 24 j, jam, cuaca, hari)? rasio < 1 = derau turun. "
        "pH: YA (kontrol positif, metode mampu menemukan pola). NH3 & TSS: TIDAK -> geraknya tidak dapat ditebak.",
        "Sebaran besar efek dosis antar kultur dibagi sebaran yg diharapkan dari derau saja (1000 placebo). ~1 = bisa "
        "dijelaskan derau; P besar = tidak berbeda dari derau.",
        "Meta-analisis efek acak (pembanding lama). I2 = % variasi antar kultur yg BUKAN derau. Pasca-hasil.",
        "pH dgn pembanding model gerak alami: efek NaHCO3 ~0 dan I2 0 % -> kenaikan pH sesudah NaHCO3 = gerak alami.",
        "K11 & K16 tidak dipakai di analisis lain = uji baru. Efek rangkaian dosis NaHCO3 pada pH.",
        "Apakah kondisi tercatat (pH/NH3/TSS sebelum dosis, hari, volume, rezim, generasi) menebak besar efek lebih baik "
        "dari konstan? Tidak ada yg lolos.",
        "Perubahan per jam di jam tanpa dosis: autokorelasi & Ljung-Box per kultur. p < 0,05 = ada pola berulang (mis. "
        "siklus harian rho_24). Pelengkap lembar 1; bukan ukuran bisa-tidaknya gerak beberapa jam ditebak.",
        "Rincian lembar 6 per kultur."]})
    lembar = {"Ringkasan": ring, "Cara_baca": baca_ini, "1 Gerak_alami": g, "2 Efek_vs_derau": dr, "3 Efek_acak": ea,
              "4 Efek_pH_model": l2a, "4b Uji_baru_K11_K16": l2b, "5 Penjelas": sv, "6 Uji_keacakan": R,
              "6b Keacakan_per_kultur": U}
    U.to_csv(f"{PRE}_uji_keacakan.csv", index=False)
    R.to_csv(f"{PRE}_uji_keacakan_ringkasan.csv", index=False)
    ring.to_csv(f"{PRE}_ringkasan.csv", index=False)
    with pd.ExcelWriter(xl, engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(4).to_excel(xw, sheet_name=nm[:31], index=False)
            ws = xw.sheets[nm[:31]]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 110 if nm == "Cara_baca" and col == "cara_baca" else min(max(10, len(str(col)) + 2), 30)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(ring.round(3).T.to_string())
        print(R.round(3).to_string(index=False))
    print("tersimpan", xl)
    return 0


if __name__ == "__main__":
    sys.exit(main())

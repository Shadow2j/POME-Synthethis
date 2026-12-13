"""Tahap 2 — verifikasi relasi antar-kolom (§2.4) & ringkasan per kultivasi.

Menulis:
  * ``outputs/relations.csv``            — reproduksi tabel relasi + statistik
  * ``outputs/summary_per_kultivasi.csv`` — panjang, lampu, COD awal/akhir
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from . import features as F
from .load import (PROJECT_DIR, load_config, load_daftar, load_hourly, load_lab,
                   culture_lengths)

OUTPUTS_DIR = os.path.join(PROJECT_DIR, "outputs")


def _r(x, n=6):
    return float(np.round(x, n))


def verify(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_hourly(cfg)
    daftar = load_daftar(cfg)
    try:
        lab = load_lab(cfg)
    except Exception:
        lab = None
    df = F.attach_conditions(df, daftar, cfg, lab=lab)
    rows = []

    def add(rel, metric, value, note=""):
        rows.append({"relasi": rel, "metrik": metric, "nilai": value, "catatan": note})

    # --- TOC = 0.31746 * COD (eksak) -------------------------------------- #
    ratio = (df["1_toc(mg/L)"] / df["1_cod(mg/L)"]).replace([np.inf, -np.inf], np.nan)
    add("TOC/COD", "rasio_mean", _r(ratio.mean()), "target 0.31746")
    add("TOC/COD", "rasio_std", _r(ratio.std()), "eksak bila ~0")
    err = (df["1_toc(mg/L)"] - F.TOC_PER_COD * df["1_cod(mg/L)"]).abs()
    add("TOC/COD", "galat_maks", _r(err.max()), "mg/L")

    # --- TSS ~ 1.4908 * turbidity ----------------------------------------- #
    corr = df["1_tss(mg/L)"].corr(df["1_turbidity(NTU)"])
    ratio2 = (df["1_tss(mg/L)"] / df["1_turbidity(NTU)"]).replace([np.inf, -np.inf], np.nan)
    add("TSS/turbidity", "korelasi", _r(corr), "hampir eksak")
    add("TSS/turbidity", "rasio_mean", _r(ratio2.mean()), "target 1.4908")
    add("TSS/turbidity", "rasio_std", _r(ratio2.std()), "")
    err2 = (df["1_tss(mg/L)"] - F.TSS_PER_TURBIDITY * df["1_turbidity(NTU)"]).abs()
    add("TSS/turbidity", "galat_maks", _r(err2.max()), "mg/L")

    # --- biomassa = 1.2487*OD680 + 0.0156 (eksak) -------------------------- #
    err3 = (df["biomassa_estimasi(g/L)"]
            - (F.BIOMASS_A * df["od680_estimasi(AU)"] + F.BIOMASS_B)).abs()
    add("biomassa", "galat_maks", _r(err3.max()), "eksak")

    # --- berat kering / basah ---------------------------------------------- #
    err4 = (df["berat_kering_estimasi(g)"] - df["biomassa_estimasi(g/L)"] * 0.1).abs()
    add("berat_kering", "galat_maks", _r(err4.max()), "= biomassa x 0.1 L")
    err5 = (df["berat_basah_estimasi(g)"]
            - (F.BASah_A * df["od680_estimasi(AU)"] + F.BASah_B) * 0.1).abs()
    add("berat_basah", "galat_maks", _r(err5.max()), "")

    # --- BOD ~ COD/2 (perkiraan, bukan eksak) ------------------------------ #
    bod_ratio = (df["1_bod(mg/L)"] / df["1_cod(mg/L)"]).replace([np.inf, -np.inf], np.nan)
    dev = (df["1_bod(mg/L)"] - df["1_cod(mg/L)"] / 2.0).abs()
    add("BOD/COD", "rasio_mean", _r(bod_ratio.mean()), "perkiraan")
    add("BOD/COD", "rasio_std", _r(bod_ratio.std()), "")
    add("BOD/COD", "baris_menyimpang>1", int((dev > 1).sum()),
        f"dari {len(df)} baris")
    add("BOD/COD", "rasio_std_K3", _r(bod_ratio[df.kultivasi == 3].std()),
        "rusak di K3")

    # --- 2_o2 (offset kalibrasi) -------------------------------------------- #
    add("2_o2", "mean_ppm", _r(df["2_o2(ppm)"].mean(), 1), "~27.8% O2 -> dibuang")

    # --- lampu --------------------------------------------------------------- #
    add("Lampu (PWM%)", "fraksi_nol", _r((df["Lampu (PWM%)"] == 0).mean(), 4), "")
    # Catatan A9: jam-dalam-hari dipakai HANYA sebagai diagnostik siklus lampu
    # siang/malam DI SINI. Ia TIDAK pernah masuk fitur model (features.py:
    # CONDITION_ENGINEERED tidak memuat jam-dalam-hari) sehingga tidak ada
    # kebocoran siklus waktu ke model.
    hour = df["timestamp"].dt.hour
    day = (hour >= 6) & (hour < 18)
    add("Lampu (PWM%)", "menyala_siang", _r((df.loc[day, "Lampu (PWM%)"] > 0).mean(), 4), "")
    add("Lampu (PWM%)", "menyala_malam", _r((df.loc[~day, "Lampu (PWM%)"] > 0).mean(), 4), "")

    # --- iradiansi siang/malam (praktis datar) ------------------------------ #
    add("1_irradiance", "siang_W/m2", _r(df.loc[day, "1_irradiance(W/m2)"].mean(), 2), "")
    add("1_irradiance", "malam_W/m2", _r(df.loc[~day, "1_irradiance(W/m2)"].mean(), 2),
        "tidak ada siklus diurnal nyata")

    # --- kolom turunan yang induknya tersedia di data nyata ------------------ #
    # bukti A4: kolom turunan dihitung dari induk, BUKAN dibangkitkan. Perhatikan
    # `1_illuminance` hanya bisa ada bila induk `1_irradiance` ada di frame; pada
    # tabel sintetis induknya sengaja dikeluarkan (preprocess.assemble_synthetic
    # memakai keep-list yang tidak memuat irradiance) sehingga illuminance TIDAK
    # dimaterialisasi di sintetis = cakupan, bukan kegagalan.
    der = F.compute_derived(df.copy(), cfg, lampu_max=df["lux_max_pwm100"])
    add("1_illuminance", "galat_maks_vs_120x_irradiance",
        _r((der["1_illuminance(Lux)"] - 120.0 * df["1_irradiance(W/m2)"]).abs().max()),
        "lintasan penuh data nyata")
    add("1_illuminance", "n_baris_nyata",
        int(der["1_illuminance(Lux)"].notna().sum()), f"dari {len(df)} baris")
    add("Lampu (lux)", "galat_maks_vs_PWM_x_lux_max",
        _r((der["Lampu (lux)"] - df["Lampu (PWM%)"] / 100.0
            * df["lux_max_pwm100"]).abs().max()),
        "turunan nominal, bukan hasil generasi")

    # --- COD jam pertama (latih) -------------------------------------------- #
    tr = df[df["kultivasi"].isin(cfg["splits"]["train"])]
    first = tr.groupby("kultivasi")["1_cod(mg/L)"].first()
    add("COD jam pertama (latih)", "min", _r(first.min(), 1), "mg/L")
    add("COD jam pertama (latih)", "max", _r(first.max(), 1), "mg/L")

    # --- tekanan & TDS ------------------------------------------------------- #
    add("2_pressure", "min_hPa", _r(df["2_pressure(hPa)"].min(), 3), "eval_only")
    add("2_pressure", "max_hPa", _r(df["2_pressure(hPa)"].max(), 3), "")
    add("1_tds", "median_ppm", _r(df["1_tds(ppm)"].median(), 1), "payau")

    relations = pd.DataFrame(rows)

    # --- ringkasan per kultivasi -------------------------------------------- #
    summ = []
    lens = culture_lengths(df)
    for k, d in df.groupby("kultivasi"):
        d = d.sort_values("timestamp")
        summ.append({
            "kultivasi": int(k),
            "n_jam": int(len(d)),
            "hari": _r(lens[k] / 24.0, 2),
            "lux_max_pwm100": _r(daftar.loc[k, "lux_max_pwm100"], 1),
            "sumber_treatment": F.SUMBER_TREATMENT.get(int(k), ""),
            "cod_awal": _r(d["1_cod(mg/L)"].iloc[0], 1),
            "cod_median": _r(d["1_cod(mg/L)"].median(), 1),
            "cod_akhir": _r(d["1_cod(mg/L)"].iloc[-1], 1),
            "ph_median": _r(d["1_ph"].median(), 2),
            "do_median": _r(d["1_do(mg/L)"].median(), 2),
            "od680_akhir": _r(d["od680_estimasi(AU)"].iloc[-1], 3),
            "sumber_treatment_lab": (d["sumber_treatment_lab"].iloc[0]
                                     if "sumber_treatment_lab" in d else ""),
        })
    summary = pd.DataFrame(summ).sort_values("kultivasi").reset_index(drop=True)
    return relations, summary


def main():
    cfg = load_config()
    relations, summary = verify(cfg)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    relations.to_csv(os.path.join(OUTPUTS_DIR, "relations.csv"), index=False)
    summary.to_csv(os.path.join(OUTPUTS_DIR, "summary_per_kultivasi.csv"), index=False)
    pd.set_option("display.width", 160)
    print(relations.to_string(index=False))
    print()
    print(summary.to_string(index=False))
    print("\n-> outputs/relations.csv & outputs/summary_per_kultivasi.csv")


if __name__ == "__main__":
    sys.exit(main())

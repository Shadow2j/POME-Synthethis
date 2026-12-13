"""Tahap 1 — peran kolom, kolom turunan, transformasi kondisi treatment.

Dipisah dari ``preprocess.py`` agar definisi "apa yang dibangkitkan" dan
"apa yang dihitung" terkunci di satu tempat.

Prinsip: **kolom turunan tidak dibangkitkan** — selalu dihitung dari induknya
setelah generasi (lihat RENCANA_IMPLEMENTASI §2.4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Konstanta rumus turunan (terverifikasi terhadap data, lihat verify_relations)
# --------------------------------------------------------------------------- #
TOC_PER_COD = 0.31746          # 1_toc = 0.31746 * 1_cod
TSS_PER_TURBIDITY = 1.4908     # 1_tss ~= 1.4908 * 1_turbidity
BIOMASS_A, BIOMASS_B = 1.2487, 0.0156
BASah_A, BASah_B = 1.3042, 0.0152
VOLUME_L = 0.1                 # 0.1 L kultur

# anak turunan tiap target soft-sensor (dipakai untuk mencegah kebocoran fitur)
DERIVED_CHILDREN: dict[str, list[str]] = {
    "1_cod(mg/L)": ["1_toc(mg/L)", "1_bod(mg/L)"],
    "od680_estimasi(AU)": [
        "biomassa_estimasi(g/L)",
        "berat_kering_estimasi(g)",
        "berat_basah_estimasi(g)",
    ],
    "1_turbidity(NTU)": ["1_tss(mg/L)"],
}

# induk turunan (kebalikan DERIVED_CHILDREN). WAJIB dibuang dari fitur saat
# target = kolom turunan, jika tidak prediktor hanya mempelajari identitas
# (mis. biomassa = 1.2487*OD680 + 0.0156).
DERIVED_PARENTS: dict[str, list[str]] = {
    "1_toc(mg/L)": ["1_cod(mg/L)"],
    "1_bod(mg/L)": ["1_cod(mg/L)"],
    "1_tss(mg/L)": ["1_turbidity(NTU)"],
    "biomassa_estimasi(g/L)": ["od680_estimasi(AU)"],
    "berat_kering_estimasi(g)": ["od680_estimasi(AU)"],
    "berat_basah_estimasi(g)": ["od680_estimasi(AU)"],
}


def leaky_columns(target: str) -> list[str]:
    """Kolom yang harus dibuang dari fitur agar tidak bocor terhadap ``target``.

    = anak turunan target (agar kita tidak "menebak" turunan dari turunannya)
    + induk turunan target (agar tidak mempelajari rumus identitasnya).
    """
    return list(DERIVED_CHILDREN.get(target, [])) + list(DERIVED_PARENTS.get(target, []))


# --------------------------------------------------------------------------- #
# Provenans kolom — dideklarasikan, bukan disimpulkan dari nama
# --------------------------------------------------------------------------- #
# Kenapa penting: `od680_estimasi` lahir dari interpolasi titik lab harian, bukan
# dari sensor independen; memakainya sebagai target sah, tapi TIDAK boleh
# dilaporkan sebagai bukti kualitas generasi (sirkular dengan acuan lab).
TARGET_PROVENANCE: dict[str, str] = {
    "1_cod(mg/L)": "terukur (sensor COD)",
    "1_do(mg/L)": "terukur (sensor DO)",
    "1_ph": "terukur (sensor pH)",
    "1_tds(ppm)": "terukur (sensor TDS)",
    "1_nh3(mg/L)": "terukur (sensor NH3) — TANPA pasangan lab, tak bisa divalidasi titik lab",
    "1_bga(cells/mL)": "terukur (sensor BGA)",
    "1_turbidity(NTU)": "terukur (sensor turbidity)",
    "2_co2(ppm)": "terukur (sensor CO2 udara)",
    "1_temp_air(C)": "terukur (sensor suhu air)",
    "2_temp(C)": "terukur (sensor suhu udara)",
    "2_humidity(%)": "terukur (sensor kelembapan)",
    "od680_estimasi(AU)": "INTERPOLASI titik lab harian (PCHIP) — bukan pengukuran independen",
    "biomassa_estimasi(g/L)": "TURUNAN affine OD680 (1.2487*OD680+0.0156)",
    "1_toc(mg/L)": "TURUNAN 0.31746*COD",
    "1_bod(mg/L)": "TURUNAN COD/2",
    "1_tss(mg/L)": "TURUNAN 1.4908*turbidity",
    "berat_kering_estimasi(g)": "TURUNAN biomassa*0.1 L",
    "berat_basah_estimasi(g)": "TURUNAN (1.3042*OD680+0.0152)*0.1 L",
    "1_illuminance(Lux)": "TURUNAN irradiance*120",
    "Lampu (lux)": "TURUNAN PWM * lux_max_pwm100/100 (nominal)",
}

# --------------------------------------------------------------------------- #
# Batas fisik keras — nilai di luar ini MUSTAHIL, bukan sekadar "jarang".
# Sengaja TIDAK membatasi DO terhadap DO_sat: supersaturasi fotosintesis nyata
# (data nyata hanya 72,2% <= DO_sat) -> DO_sat dilaporkan sebagai PERBANDINGAN.
# Suhu tidak dibatasi (tidak ada dasar pembatas yang bisa dipertanggungjawabkan).
# --------------------------------------------------------------------------- #
PHYSICAL_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "1_cod(mg/L)": (0.0, None),
    "1_do(mg/L)": (0.0, None),
    "1_tds(ppm)": (0.0, None),
    "1_nh3(mg/L)": (0.0, None),
    "1_bga(cells/mL)": (0.0, None),
    "1_turbidity(NTU)": (0.0, None),
    "od680_estimasi(AU)": (0.0, None),
    "2_co2(ppm)": (0.0, None),
    "1_ph": (0.0, 14.0),
    "2_humidity(%)": (0.0, 100.0),
}


def enforce_bounds(df: pd.DataFrame, bounds: dict | None = None
                   ) -> tuple[pd.DataFrame, dict[str, float]]:
    """Clip nilai mustahil ke batas fisik; laporkan fraksi ter-clip per kolom.

    Mengembalikan ``(frame, laporan)``: laporan = {kolom: fraksi baris ter-clip}.
    Selain itu frame diberi kolom penanda ``_clip_violated`` (1 = baris memuat
    nilai mustahil) supaya fraksi pelanggaran bisa dihitung pada subset baris apa
    pun. Non-nol berarti generator menghasilkan nilai mustahil yang dipaksa sah —
    itu sendiri temuan yang harus dilaporkan, bukan disembunyikan.
    """
    b = PHYSICAL_BOUNDS if bounds is None else bounds
    out = df.copy()
    report: dict[str, float] = {}
    row_bad = np.zeros(len(out), dtype=bool)
    for col, (lo, hi) in b.items():
        if col not in out.columns:
            continue
        v = out[col].to_numpy(dtype=float)
        finite = np.isfinite(v)
        bad = np.zeros_like(v, dtype=bool)
        if lo is not None:
            bad |= finite & (v < lo)
        if hi is not None:
            bad |= finite & (v > hi)
        row_bad |= bad
        n = int(finite.sum())
        report[col] = float(bad.sum() / n) if n else 0.0
        if bad.any():
            if lo is not None:
                v = np.where(finite & (v < lo), lo, v)
            if hi is not None:
                v = np.where(finite & (v > hi), hi, v)
            out[col] = v
    # Penanda per-baris: nilai > 0 = baris ini HARUS dipaksa masuk batas fisik.
    # Disimpan sebagai kolom (bukan metadata) supaya fraksi bisa dihitung ulang
    # pada subset baris apa pun — konsisten dengan baris yang benar-benar dievaluasi.
    out["_clip_violated"] = row_bad.astype(np.int8)
    return out, report


# pemetaan sumber treatment terkoreksi (label lab K13-K15 bergeser -> jangan dipakai)
SUMBER_TREATMENT = {**{k: "manual" for k in range(1, 8)},
                    **{k: "ML" for k in range(8, 11)},
                    **{k: "profil" for k in range(11, 17)}}

TREATMENT_CATEGORIES = ["manual", "ML", "profil"]

# kolom kondisi hasil rekayasa (numerik, siap masuk matriks kondisi)
CONDITION_ENGINEERED = [
    "pump1_cum", "pump2_cum", "pump3_cum",
    "pump1_active", "pump2_active", "pump3_active",
    "lamp_off", "kelompok_lampu", "hari_ke_norm",
    "tr_manual", "tr_ML", "tr_profil",
]


def generated_columns(cfg: dict) -> list[str]:
    return list(cfg["columns"]["generated"])


def base_condition_columns(cfg: dict) -> list[str]:
    return list(cfg["columns"]["conditions"])


def computed_columns(cfg: dict) -> list[str]:
    return list(cfg["columns"]["computed"])


def eval_only_columns(cfg: dict) -> list[str]:
    return list(cfg["columns"]["eval_only"])


def condition_columns(cfg: dict) -> list[str]:
    """Semua kolom kondisi numerik = kondisi dasar + rekayasa."""
    return base_condition_columns(cfg) + CONDITION_ENGINEERED


# --------------------------------------------------------------------------- #
# Kolom turunan
# --------------------------------------------------------------------------- #
def compute_derived(df: pd.DataFrame, cfg: dict,
                    lampu_max: pd.Series | None = None) -> pd.DataFrame:
    """Hitung ulang seluruh kolom ``computed`` dari induknya (in-place copy).

    Sebelum menurunkan, nilai mustahil pada kolom hasil generasi di-clip ke
    ``PHYSICAL_BOUNDS`` (``enforce_bounds``) dan fraksinya disimpan di
    ``out.attrs["clip_report"]`` sebagai provenans artefak.

    ``lampu_max`` = seri ``lux_max_pwm100`` per kultivasi untuk ``Lampu (lux)``;
    bila ``None`` diambil dari kolom kultivasi (tidak ada) -> dilewati.
    ``1_illuminance`` butuh ``1_irradiance`` (kolom dropped, hanya ada di data
    nyata) -> dilewati bila induknya tak tersedia.
    """
    out, clip_report = enforce_bounds(df)
    out.attrs["clip_report"] = clip_report
    cod = out["1_cod(mg/L)"]
    od = out["od680_estimasi(AU)"]

    out["1_toc(mg/L)"] = TOC_PER_COD * cod
    out["1_bod(mg/L)"] = cod / 2.0
    out["1_tss(mg/L)"] = TSS_PER_TURBIDITY * out["1_turbidity(NTU)"]
    out["biomassa_estimasi(g/L)"] = BIOMASS_A * od + BIOMASS_B
    out["berat_kering_estimasi(g)"] = out["biomassa_estimasi(g/L)"] * VOLUME_L
    out["berat_basah_estimasi(g)"] = (BASah_A * od + BASah_B) * VOLUME_L

    if "1_irradiance(W/m2)" in out.columns:
        out["1_illuminance(Lux)"] = out["1_irradiance(W/m2)"] * 120.0
    if lampu_max is not None:
        out["Lampu (lux)"] = out["Lampu (PWM%)"] / 100.0 * lampu_max.values
    elif "Lampu (lux)" not in out.columns:
        out["Lampu (lux)"] = np.nan
    return out


# --------------------------------------------------------------------------- #
# Kondisi treatment
# --------------------------------------------------------------------------- #
def attach_conditions(df: pd.DataFrame, daftar: pd.DataFrame, cfg: dict,
                      lab: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tambahkan kondisi treatment + rekayasa (kumulatif pompa, kelompok lampu, dll).

    Pompa sparse -> di-encoding ke **kumulatif per kultivasi** dan **biner aktif**.
    """
    out = df.sort_values(["kultivasi", "timestamp"]).copy()
    pumps = ["Pump1_NaHCO3 (mL)", "Pump2_Molase (mL)", "Pump3_Microalgae (mL)"]
    for i, p in enumerate(pumps, start=1):
        grp = out.groupby("kultivasi")[p]
        out[f"pump{i}_cum"] = grp.cumsum().values
        out[f"pump{i}_active"] = (out[p] > 0).astype(float).values

    out["lamp_off"] = (out["Lampu (PWM%)"] == 0).astype(float)

    # kelompok lampu 0/1 dari daftar_kultivasi.lux_max_pwm100
    lux_max = out["kultivasi"].map(daftar["lux_max_pwm100"])
    out["lux_max_pwm100"] = lux_max.astype(float)
    out["kelompok_lampu"] = (lux_max > 1500).astype(float)

    # hari_ke mentah sudah ada; tambahkan ternormalisasi per kultivasi
    out["hari_ke_norm"] = out["hari_ke"] / (out.groupby("kultivasi")["hari_ke"]
                                            .transform("max").clip(lower=1) - 1).clip(lower=1)
    out["hari_ke_norm"] = out["hari_ke_norm"].fillna(0.0)

    # sumber treatment (peta terkoreksi §2.6)
    out["sumber_treatment"] = out["kultivasi"].map(SUMBER_TREATMENT)
    for cat in TREATMENT_CATEGORIES:
        out[f"tr_{cat}"] = (out["sumber_treatment"] == cat).astype(float)

    # label lab mentah (verifikasi, tidak dipakai sebagai fitur)
    if lab is not None and "sumber_treatment_lab" in lab.columns:
        lab_src = lab.groupby("kultivasi")["sumber_treatment_lab"].first()
        out["sumber_treatment_lab"] = out["kultivasi"].map(lab_src)
    else:
        out["sumber_treatment_lab"] = out["sumber_treatment"]
    return out


# --------------------------------------------------------------------------- #
# Fisika: saturasi DO
# --------------------------------------------------------------------------- #
def salinity_from_tds(tds_ppm: np.ndarray) -> np.ndarray:
    """Perkiraan salinitas (ppt) dari TDS (ppm).

    Rasio praktis laut: TDS ~ 1806 x salinitas(ppt) -> salinitas = TDS/1806.
    (TDS 6127 ppm -> ~3.4 ppt, konsisten rezim payau.)
    """
    return np.asarray(tds_ppm, dtype=float) / 1806.0


def do_saturation_mgL(temp_c, pressure_hpa=1013.25, salinity_ppt=0.0) -> np.ndarray:
    """DO jenuh (mg/L) — Benson & Krause (1984) pers. 32 (konstanta mg/L, APHA) + koreksi salinitas & tekanan.

    ``temp_c`` = suhu air (``1_temp_air(C)``), ``pressure_hpa`` = ``2_pressure``,
    ``salinity_ppt`` dari ``salinity_from_tds``.
    """
    t = np.asarray(temp_c, dtype=float)
    tk = t + 273.15
    ln_c = (-139.34411 + 1.575701e5 / tk - 6.642308e7 / tk ** 2
            + 1.243800e10 / tk ** 3 - 8.621949e11 / tk ** 4)
    c = np.exp(ln_c)                                  # freshwater, 1 atm
    c = c * np.exp(-np.asarray(salinity_ppt, dtype=float)
                   * (0.017674 - 10.754 / tk + 2140.7 / tk ** 2))
    p_mmhg = np.asarray(pressure_hpa, dtype=float) * 0.750062
    log_ph2o = 8.10765 - 1750.286 / (235.0 + t)       # mmHg, Gill
    ph2o = 10.0 ** log_ph2o
    c = c * (p_mmhg - ph2o) / (760.0 - ph2o)
    return c

"""Naskah JWPE revisi 22 Des 2026: menjawab review pembimbing (Irfan, 22 Des 2026, 59 anotasi pada PDF dua kolom).

Teks, tabel, gambar dan daftar pustaka. Angka dimuat dari CSV:
  - semua kunci lama dari buat_paper_jwpe_2026-12-13.py (diimpor sebagai modul B, tanpa menjalankan main)
  - analisis baru di augmentasi_rlhf/outputs/revisi_jwpe_2026-12-22/ (revisi_jwpe_2026-12-22_cepat.py dan
    prediksi_kualitas_air_2026-12-22.py)
Markup teks: $...$ = matematika LaTeX, *...* = miring (nama spesies), «x» = tanda kutip tipografis.
Aturan bahasa promotor diperiksa otomatis (cek_aturan): tanpa ';' dan ': ' di teks berjalan, tanpa em dash, tanpa
pembuka To/For/With/By, tanpa ekor ', verb-ing'.

    python buat_paper_jwpe_2026-12-22.py          -> cek aturan + JWPE_Manuscript_2026-12-22.docx (versi Word sederhana)
    python buat_latex_jwpe_2026-12-22.py          -> jwpe_latex_2026-12-22/*.tex (+ pdf)
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("jwpe_1213", os.path.join(HERE, "buat_paper_jwpe_2026-12-13.py"))
B = importlib.util.module_from_spec(_spec)
sys.modules["jwpe_1213"] = B
_spec.loader.exec_module(B)

O, R, EDA, FIG = B.O, B.R, B.EDA, B.FIG
R2 = os.path.join(O, "revisi_jwpe_2026-12-22")
csv = B.csv
kin, ops, g8, rc_ens, k10, uji, lp, iso = B.kin, B.ops, B.g8, B.rc_ens, B.k10, B.uji, B.lp, B.iso
A: dict[str, str] = dict(B.A)

# ================================================================================================ angka baru
# --- 75 perbandingan regresi (RMSE, MAE, R2; MSE dibuang) dan 60 klasifikasi
TB = B.TB_ALL


def hitung(banding, tugas="regresi", metrik=("rmse", "mae", "r2"), tb=None):
    t = TB if tb is None else tb
    t = t[(t.banding == banding) & (t.tugas == tugas)] if "tugas" in t else t[t.banding == banding]
    if tugas == "regresi":
        t = t[t.metrik.isin(metrik)]
    sig = t.p_holm < 0.05
    naik = t.median_selisih > 0
    lkb = ~t.metrik.isin(["r2", "auc", "pr_auc", "roc_auc"]) if tugas == "regresi" else pd.Series(False, t.index)
    baik = int((sig & np.where(lkb, ~naik, naik)).sum())
    buruk = int((sig & np.where(lkb, naik, ~naik)).sum())
    return baik, buruk, int(len(t) - baik - buruk)


GEN_ORDER = ["campur_copula", "monodk", "v5k5", "copula", "var", "timevae_polos", "timegan", "difusi"]
REG = {g: hitung(f"{g} vs nyata") for g in GEN_ORDER}
CLF = {g: hitung(f"{g} vs nyata", "klasifikasi") for g in GEN_ORDER}
assert sum(REG["campur_copula"]) == 75, REG
A["N_REG"], A["N_CLF"] = str(sum(REG["campur_copula"])), str(sum(CLF["campur_copula"]))
for g, kk in [("campur_copula", "ENS"), ("copula", "COP"), ("monodk", "MTV"), ("var", "VAR"), ("v5k5", "V5"),
              ("difusi", "DIF"), ("timegan", "TGAN"), ("timevae_polos", "PTV")]:
    A[f"{kk}_R_UP"], A[f"{kk}_R_DN"], A[f"{kk}_R_EQ"] = map(str, REG[g])
    A[f"{kk}_K_UP"], A[f"{kk}_K_DN"] = str(CLF[g][0]), str(CLF[g][1])
A["ENS_VS_COP_UP"], A["ENS_VS_COP_DN"], A["ENS_VS_COP_EQ"] = map(str, hitung("campur_copula vs copula"))
A["ENS_VS_MTV_UP"], A["ENS_VS_MTV_DN"], _ = map(str, hitung("campur_copula vs monodk"))
# banding langsung ensemble vs copula pada semua sel (60 klasifikasi + 125 regresi lama, seperti HASIL_EVALUASI_ML.md)
_ec_all = TB[TB.banding == "campur_copula vs copula"]
_sig = _ec_all.p_holm < 0.05
_lkb = _ec_all.metrik.isin(["rmse", "mse", "mae", "mape"])
_bt = int((_sig & np.where(_lkb, _ec_all.median_selisih < 0, _ec_all.median_selisih > 0)).sum())
_bk = int((_sig & np.where(_lkb, _ec_all.median_selisih > 0, _ec_all.median_selisih < 0)).sum())
A["EC185_UP"], A["EC185_DN"], A["EC185_EQ"], A["EC185_N"] = str(_bt), str(_bk), str(len(_ec_all) - _bt - _bk), str(len(_ec_all))

# --- lengan regularisasi disetel (data nyata saja)
TS_PATH = os.path.join(R2, "treatment_setel_banding.csv")
TS = csv(TS_PATH) if os.path.exists(TS_PATH) else None
if TS is not None:
    def hs(b):
        t = TS[TS.banding == b]
        return (int((t.hasil == "lebih_baik").sum()), int((t.hasil == "lebih_buruk").sum()), int((t.hasil == "sama").sum()))
    A["SET_VS_NY_UP"], A["SET_VS_NY_DN"], A["SET_VS_NY_EQ"] = map(str, hs("nyata_setel vs nyata"))
    for g, kk in [("campur_copula", "ENS"), ("copula", "COP"), ("monodk", "MTV"), ("var", "VAR")]:
        A[f"{kk}_VS_SET_UP"], A[f"{kk}_VS_SET_DN"], A[f"{kk}_VS_SET_EQ"] = map(str, hs(f"{g} vs nyata_setel"))
else:
    for k in ["SET_VS_NY_UP", "SET_VS_NY_DN", "SET_VS_NY_EQ"] + [f"{a}_VS_SET_{b}" for a in ["ENS", "COP", "MTV", "VAR"]
                                                                 for b in ["UP", "DN", "EQ"]]:
        A[k] = "(PENDING)"

# --- AUC per komponen di dalam replikat ensemble dan diskriminator terpisah
ak = csv(R2, "auc_komponen_ensemble.csv")
A["ENS_AUC_COPHALF"] = f"{ak.auc_separuh_copula.mean():.2f}"
A["ENS_AUC_COPHALF_R"] = f"{ak.auc_separuh_copula.min():.2f}–{ak.auc_separuh_copula.max():.2f}"
A["ENS_AUC_MTVHALF"] = f"{ak.auc_separuh_monodk.mean():.2f}"
A["ENS_AUC_MTVHALF_R"] = f"{ak.auc_separuh_monodk.min():.2f}–{ak.auc_separuh_monodk.max():.2f}"
A["ENS_AUC_POOLED"] = f"{ak.auc_gabungan.mean():.2f}"
aa = csv(R2, "auc_komponen_adil.csv")
A["AUC_COP_SINGLE"] = f"{aa.auc_copula_tunggal.mean():.2f}"
A["AUC_MTV_SINGLE"] = f"{aa.auc_monodk_tunggal.mean():.2f}"
A["AUC_COPHALF_SINGLE"] = f"{aa.auc_separuh_copula_diskriminator_tunggal.mean():.2f}"
A["AUC_MTVHALF_SINGLE"] = f"{aa.auc_separuh_monodk_diskriminator_tunggal.mean():.2f}"
A["AUC_ENS_FAIR"] = f"{aa.auc_ensemble_diskriminator_per_komponen.mean():.2f}"
A["AUC_ENS_FAIR_R"] = (f"{aa.auc_ensemble_diskriminator_per_komponen.min():.2f}–"
                       f"{aa.auc_ensemble_diskriminator_per_komponen.max():.2f}")
ke = csv(R2, "keragaman_ensemble.csv")
A["ENS_DIV10"] = f"{100 * ke.keragaman_10.mean():.0f}"

# --- realisme fisik dan kinetika data sintetis
rf = csv(R2, "realisme_fisik.csv").set_index("generator")
for g, kk in [("nyata", "REAL"), ("campur_copula", "ENS"), ("copula", "COP"), ("monodk", "MTV"), ("var", "VAR"),
              ("difusi", "DIF")]:
    if g in rf.index:
        A[f"DO100_{kk}"] = f"{rf.loc[g, 'persen_baris_do_di_atas_100_jenuh']:.0f}"
        A[f"DO130_{kk}"] = f"{rf.loc[g, 'persen_baris_do_di_atas_130_jenuh']:.1f}"
        A[f"BODSD_{kk}"] = f"{rf.loc[g, 'bod_cod_sd_dalam_run']:.3f}"
A["DOP99_REAL"] = f"{rf.loc['nyata', 'do_persen_jenuh_p99']:.0f}"
ks = csv(R2, "kinetika_sintetis_ringkas.csv").set_index("generator")
for g, kk in [("nyata", "REAL"), ("campur_copula", "ENS"), ("copula", "COP"), ("monodk", "MTV")]:
    r = ks.loc[g]
    A[f"KS_K_{kk}"] = f"{r.k_median:.2f}"
    A[f"KS_NEVER_{kk}"] = f"{r.tidak_pernah_350_per_seed:.1f}"
    A[f"KS_DAY_{kk}"] = f"{r.hari_350_median:.1f}".replace(".0", "")
    A[f"KS_EFF_{kk}"] = f"{r.efisiensi_median:.0f}"

# --- aturan pemantauan
at = csv(R2, "aturan_pemantauan.csv").set_index("hari_D")
for d in (8, 12, 14):
    r = at.loc[d]
    A[f"RULE{d}_N"] = str(int(r.n_alarm))
    A[f"RULE{d}_RUNS"] = ", ".join(r.alarm_kultur.split())
    A[f"RULE{d}_FA"] = str(int(r.n_alarm_palsu_akhirnya_lolos))
    A[f"RULE{d}_FAR"] = f"{100 * r.laju_alarm_palsu:.0f}"
A["RULE_NLOLOS"] = str(int(at.loc[8].n_run - 1))
A["RULE_END_ABOVE"] = str(int(at.loc[8].n_akhir_di_atas_batas))
A["RULE8_END_CAUGHT"] = str(int(at.loc[8].tangkap_akhir_di_atas_batas))

# --- rancangan dalam-run dari galat baku proyeksi lokal (MDE ∝ 1/sqrt(n))
lpm = lp[(lp.horizon_jam == 6) & (lp.dosis == "molase") & (lp.sensor == "cod")].iloc[0]
n_mol = int(lpm.n_dosis) if "n_dosis" in lpm else int((B.sesi.jenis == "molase").sum())
A["LP_NMOL"] = f"{n_mol:,}"
A["LP_MDE"] = f"{lpm.mde:.1f}"
A["N_EVT_50"] = f"{int(np.ceil(n_mol * (lpm.mde / 50) ** 2))}"
A["N_EVT_25"] = f"{int(np.ceil(n_mol * (lpm.mde / 25) ** 2))}"
A["N_RUN_EVT"] = {1:"one",2:"two",3:"three",4:"four",5:"five"}.get(int(np.ceil(int(A["N_EVT_50"]) / 14)), str(int(np.ceil(int(A["N_EVT_50"]) / 14))))
A["LP_MOLCOD"] = f"+{lpm.koef:.1f} mg/L (95% CI ${lpm.ci_lo:.1f}$ to {lpm.ci_hi:.1f})".replace("$-", "$-")
lpn = lp[(lp.horizon_jam == 6) & (lp.dosis == "nahco3") & (lp.sensor == "ph")].iloc[0]
A["LP_NAHPH"] = f"${lpn.koef:+.3f}$ (95% CI ${lpn.ci_lo:.3f}$ to ${lpn.ci_hi:.3f}$)"
_lps = lp[lp.p_holm < 0.05]
_nm = {"molase": "molasses", "alga": "algae", "nahco3": "NaHCO₃"}
A["LP_SIGTXT"] = " and ".join(
    f"{_nm[r.dosis]} on {r.sensor.upper() if len(r.sensor) <= 3 else r.sensor} at {int(r.horizon_jam)} h "
    f"(${r.koef:+.2g}$ mg/L, ${r.koef_baku:+.2f}$ SD)" for r in _lps.itertuples())
s1 = uji[uji.bermakna].iloc[0]
A["SIG1"] = (f"algae on TDS at {int(s1.horizon_jam)} h (+{s1.median_efek:.1f} mg/L, standardized effect "
             f"{s1.efek_baku:.2f}, Holm-adjusted $p$ = {s1.p_holm:.3f})")
A["K3_COD"] = A["K3_COD"].replace("+", "+")

# --- prediksi kualitas air
WQ_PATH = os.path.join(R2, "kualitas_air_banding.csv")
WQ_OK = os.path.exists(WQ_PATH)
TGT = ["cod", "do", "ph", "nh3", "tss"]
TGT_EN = {"cod": "COD", "do": "DO", "ph": "pH", "nh3": "NH₃", "tss": "TSS"}
HOR = {"cod": "24 h", "do": "24 h", "ph": "24 h", "nh3": "6 h", "tss": "6 h"}
MOD = ["linear", "ridge", "bayes", "xgboost", "lightgbm"]
NAMA_M = {"linear": "linear", "ridge": "ridge", "bayes": "Bayesian ridge", "xgboost": "XGBoost", "lightgbm": "LightGBM"}
WQ_ARMS = [("nyata_setel", "Real, tuned"), ("campur_copula", "Ensemble"), ("copula", "Copula"),
           ("monodk", "First-order TimeVAE"), ("var", "VAR")]
if WQ_OK:
    WQB = csv(WQ_PATH)
    WQR = csv(R2, "kualitas_air_ringkasan.csv")

    def wq_count(gen, ref, tg):
        t = WQB[(WQB.banding == f"{gen} vs {ref}") & (WQB.target == tg)]
        return int((t.hasil == "lebih_baik").sum()), int((t.hasil == "lebih_buruk").sum())

    def rm(gen, tg, model):
        x = WQR[(WQR.generator == gen) & (WQR.target == tg) & (WQR.model == model)]
        return float(x.rmse.iloc[0]) if len(x) else np.nan

    tot = {g: [0, 0] for g, _ in WQ_ARMS}
    for g, _ in WQ_ARMS:
        for tg in TGT:
            b, w = wq_count(g, "nyata", tg)
            tot[g][0] += b; tot[g][1] += w
    A["WQ_N"] = str(len(TGT) * len(MOD) * 2)
    for g, kk in [("campur_copula", "ENS"), ("copula", "COP"), ("monodk", "MTV"), ("var", "VAR"), ("nyata_setel", "SET")]:
        A[f"WQ_{kk}_UP"], A[f"WQ_{kk}_DN"] = str(tot[g][0]), str(tot[g][1])
    # beat persistence / orde1 ?
    per = {tg: rm("persistence", tg, "persistence") for tg in TGT}
    o1 = rm("orde1", "cod", "orde1")
    best_ml = {}
    for tg in TGT:
        v = {(g, m): rm(g, tg, m) for g in ["nyata", "nyata_setel", "campur_copula", "copula", "monodk", "var"] for m in MOD}
        best_ml[tg] = min(v.items(), key=lambda x: x[1] if np.isfinite(x[1]) else 1e18)
    A["WQ_PER_WINS"] = ", ".join(TGT_EN[tg] for tg in TGT if per[tg] <= best_ml[tg][1])
    A["WQ_PER_WINS_N"] = str(sum(per[tg] <= best_ml[tg][1] for tg in TGT))
    # referensi tanpa pembelajaran (persistence, atau tren orde-1 utk COD) terbaik
    ref_best = {tg: min(per[tg], o1 if tg == "cod" else np.inf) for tg in TGT}
    n_ref = sum(ref_best[tg] <= best_ml[tg][1] for tg in TGT)
    A["WQ_REF_WINS_W"] = ["none", "one", "two", "three", "four", "all"][n_ref]
    A["WQ_REF_WINS_TXT"] = ", ".join(TGT_EN[tg] for tg in TGT if ref_best[tg] <= best_ml[tg][1])
    A["WQ_O1_COD"] = f"{o1:.0f}"
    A["WQ_PER_COD"] = f"{per['cod']:.0f}"
    A["WQ_BEST_COD"] = f"{best_ml['cod'][1]:.0f}"
    A["WQ_REAL_COD_MED"] = f"{np.median([rm('nyata', 'cod', m) for m in MOD]):.0f}"
    A["WQ_ENS_COD_MED"] = f"{np.median([rm('campur_copula', 'cod', m) for m in MOD]):.0f}"
    # mediane % verandering ensemble vs nyata (RMSE) per target, median over modellen
    for tg in TGT:
        t = WQB[(WQB.banding == "campur_copula vs nyata") & (WQB.target == tg) & (WQB.metrik == "rmse")]
        A[f"WQ_ENS_PCT_{tg.upper()}"] = f"{t.median_selisih_persen.median():+.1f}"
        A[f"WQ_ENS_PCT_{tg.upper()}_R"] = f"{t.median_selisih_persen.min():+.1f} to {t.median_selisih_persen.max():+.1f}"
    o1v = WQB[(WQB.banding == "nyata vs orde1") & (WQB.target == "cod") & (WQB.metrik == "rmse")]
    A["WQ_O1_BEATS"] = str(int((o1v.hasil == "lebih_buruk").sum()))
else:
    print("PERINGATAN: kualitas_air_banding.csv belum ada")
    A["WQ_REF_WINS_W"] = "(PENDING)"

# ================================================================================================ jalur judul
# Jalan A hanya bila ensemble menurunkan galat (Holm) untuk suatu target pada >= 3 dari 5 model
# DAN model terbaik dengan data sintetis lebih baik dari persistence untuk target itu. Selain itu Jalan B (wajib).
JALAN = "B"
if WQ_OK:
    for tg in TGT:
        t = WQB[(WQB.banding == "campur_copula vs nyata") & (WQB.target == tg) & (WQB.metrik == "rmse")]
        ens_best = min(rm("campur_copula", tg, m) for m in MOD)
        if (t.hasil == "lebih_baik").sum() >= 3 and ens_best < per[tg]:
            JALAN = "A"
            A["WQ_A_TARGET"] = TGT_EN[tg]
            A["WQ_A_PCT"] = f"{-t[t.hasil == 'lebih_baik'].median_selisih_persen.median():.0f}"
            A["WQ_A_N"] = str(int((t.hasil == "lebih_baik").sum()))
            A["WQ_A_P"] = f"{t[t.hasil == 'lebih_baik'].p_holm.max():.3f}"
            break

# Keputusan penulis 22 Des 2026: judul Jalan A dipakai walau syarat otomatis tidak terpenuhi. Kalimat hasil lalu
# menyebut model dan pembanding persistence secara eksplisit agar tidak melebih-lebihkan.
JALAN_OTOMATIS = JALAN
JALAN_PAKSA = "A"
if JALAN_PAKSA == "A" and JALAN_OTOMATIS == "B" and WQ_OK:
    JALAN = "A"
    _c = WQB[(WQB.banding == "campur_copula vs nyata") & (WQB.metrik == "rmse") & (WQB.hasil == "lebih_baik")]
    _c = _c.sort_values("median_selisih_persen").iloc[0]
    A["WQ_A_TARGET"] = TGT_EN[_c.target]
    A["WQ_A_MODEL"] = NAMA_M[_c.model]
    A["WQ_A_PCT"] = f"{-_c.median_selisih_persen:.0f}"
    A["WQ_A_P"] = f"{_c.p_holm:.3f}"
    A["WQ_A_ENS"] = f"{rm('campur_copula', _c.target, _c.model):.2f}"
    A["WQ_A_PER"] = f"{per[_c.target]:.2f}"
LEMAH = JALAN == "A" and JALAN_OTOMATIS == "B"

if JALAN == "A":
    JUDUL = ("Copula and first-order TimeVAE ensemble for synthetic data generation to improve water quality "
             "prediction in microalgae-based treatment of palm oil mill effluent")
else:
    JUDUL = ("Copula and first-order TimeVAE ensemble for realistic synthetic data generation in microalgae-based "
             "treatment of palm oil mill effluent")

# ================================================================================================ highlights, abstrak
HIGHLIGHTS = ["Copula and first-order TimeVAE ensemble augments small POME reactor datasets"]
if JALAN == "A":
    HIGHLIGHTS.append("Synthetic logs reduce {WQ_A_TARGET} prediction error of {WQ_A_MODEL} under LOCO validation"
                      if LEMAH else "Synthetic logs reduce the error of {WQ_A_TARGET} prediction under LOCO validation")
HIGHLIGHTS += ["Only first-order COD decay had identifiable parameters among ten process laws",
               "Realism of the synthetic logs comes from resampled blocks of real residuals",
               "Dose effects lie below the minimum detectable effect of the campaign"]

_abs_wq = {
    "A": ("Training on real plus synthetic data reduced the error of {WQ_A_TARGET} prediction by {WQ_A_PCT}% for "
          "{WQ_A_MODEL} (Holm-adjusted $p$ = {WQ_A_P}), but persistence or a first-order trend remained the most accurate predictor for "
          "{WQ_REF_WINS_W} of five targets. ") if LEMAH else
         ("Training on real plus synthetic data reduced the error of {WQ_A_TARGET} prediction by {WQ_A_PCT}% in "
          "{WQ_A_N} of five models (Holm-adjusted $p$ ≤ {WQ_A_P}) relative to training on real data alone. "),
    "B": ("Synthetic data barely changed the error of water quality prediction, and persistence or a first-order "
          "trend was the most accurate predictor for {WQ_REF_WINS_W} of five targets. "),
}[JALAN]
_abs_end = {"A": "The ensemble therefore provides realistic logs for developing water quality prediction from small "
                 "datasets, and dose-response prediction requires experiments with isolated doses." if LEMAH else
                 "The ensemble therefore supports water quality prediction from small datasets, and dose-response "
                 "prediction requires experiments with isolated doses.",
            "B": "The ensemble therefore provides realistic logs for method development, and dose-response prediction "
                 "requires experiments with isolated doses."}[JALAN]
ABSTRAK = (
    "Machine-learning models that predict water quality in microalgae-based treatment of palm oil mill effluent "
    "(POME) are trained on few cultivation runs. This paper proposes an ensemble that pools synthetic sensor logs from "
    "a Gaussian copula and a first-order TimeVAE in equal shares. The first-order TimeVAE combines a first-order decay "
    "trend of chemical oxygen demand (COD) with a conditional variational autoencoder and one-day blocks of resampled "
    "real residuals. We used 14 laboratory runs of *Chlorella "
    "vulgaris* (22,205 records of 12 sensors at 15-min resolution) and leave-one-cultivation-out "
    "validation. First-order COD decay was the only one of ten candidate process laws with identifiable parameters "
    "(median $k$ = {K_MED} d⁻¹, {EFF_MED}% COD removal), although it was no more accurate than a median "
    "trend. A classifier separated the ensemble from real data with an area under the curve (AUC) of {ENS_AUC}, "
    "against 0.88 to 1.00 for five standard generators. Without residual resampling the same model was fully "
    "detectable (AUC {NN_AUC}). " + _abs_wq +
    "The synthetic data did not improve dose detection, because {PCT_LAIN}% of the doses overlapped within 6 h and the "
    "dose effects lay below the minimum detectable effect. A run-level test would need about {N_RUN_50} runs with "
    "isolated doses. " + _abs_end)
KATA_KUNCI = (["Palm oil mill effluent", "Microalgae", "Synthetic data generation", "Water quality prediction",
               "Data augmentation", "First-order COD kinetics"] if JALAN == "A" else
              ["Palm oil mill effluent", "Microalgae", "Synthetic data generation", "Time-series generation",
               "Data augmentation", "First-order COD kinetics"])

# ================================================================================================ teks WQ (hasil)
if WQ_OK:
    _sig = WQB[(WQB.banding == "campur_copula vs nyata") & (WQB.hasil != "sama")]
    _nh = _sig[(_sig.target == "nh3") & (_sig.metrik == "rmse")]
    A["WQ_ENS_NH3_PCT"] = f"{-_nh.median_selisih_persen.iloc[0]:.0f}" if len(_nh) else "0"
    A["WQ_ENS_NH3_RM"] = f"{rm('campur_copula', 'nh3', 'lightgbm'):.2f}"
    A["WQ_PER_NH3"] = f"{per['nh3']:.2f}"
    A["WQ_PER_DO"] = f"{per['do']:.2f}"
    A["WQ_SET_DO"] = f"{rm('nyata_setel', 'do', 'lightgbm'):.2f}"
    A["WQ_BEST_COD_ARM"] = {"monodk": "first-order TimeVAE", "campur_copula": "the ensemble", "var": "VAR",
                            "copula": "the copula", "nyata": "real-only", "nyata_setel": "tuned real-only"}[best_ml["cod"][0][0]]
    A["WQ_BEST_COD_MOD"] = NAMA_M[best_ml["cod"][0][1]]
    A["WQ_ENS_VS_SET_DN"] = str(int(((WQB.banding == "campur_copula vs nyata_setel") & (WQB.hasil == "lebih_buruk")).sum()))
    WQ_HASIL = (
        "Table 5 compares the water quality forecasts. A reference without learning was the most accurate predictor "
        "for {WQ_REF_WINS_W} of five targets. Persistence was best for {WQ_PER_WINS}, where no model with or without "
        "synthetic data beat it. One day ahead, the first-order trend of Eq. (6) with the median $k$ and $f$ of the "
        "training runs predicted COD with an RMSE of {WQ_O1_COD} mg/L, against {WQ_PER_COD} mg/L for persistence and "
        "{WQ_BEST_COD} mg/L for the best learned model ({WQ_BEST_COD_MOD} with {WQ_BEST_COD_ARM}). Only for DO did a "
        "learned model edge out persistence (tuned LightGBM, RMSE {WQ_SET_DO} against {WQ_PER_DO} mg/L). Of the {WQ_N} "
        "comparisons (five targets, five models, RMSE and MAE), the ensemble arm was better than untuned real-only "
        "training in {WQ_ENS_UP} and worse in {WQ_ENS_DN} (Holm-adjusted $p$ < 0.05). The largest gain was a "
        "{WQ_ENS_NH3_PCT}% lower RMSE of LightGBM for NH₃ ({WQ_ENS_NH3_RM} mg/L), which remained far above the "
        "{WQ_PER_NH3} mg/L of persistence. The copula alone gave {WQ_COP_UP} better and {WQ_COP_DN} worse comparisons, "
        "first-order TimeVAE alone {WQ_MTV_UP} and {WQ_MTV_DN}, and VAR {WQ_VAR_UP} and {WQ_VAR_DN}. Tuned "
        "regularization of real-only training gave {WQ_SET_UP} better and {WQ_SET_DN} worse comparisons, all for the "
        "tree models, and the ensemble was worse than this tuned arm in {WQ_ENS_VS_SET_DN} comparisons. Table S10 lists "
        "every model with the median change and its 95% CI.")
else:
    WQ_HASIL = "(PENDING)"

# ================================================================================================ badan naskah
# (jenis, isi). H1/H2 judul, P paragraf, EQ persamaan, TAB tabel, FIG gambar
BAGIAN: list[tuple[str, str]] = [
    ("H1", "1. Introduction"),
    ("P", "Palm oil mill effluent (POME) carries a high organic load, and its chemical oxygen demand (COD) must be "
          "reduced before discharge. Microalgae grown on POME remove part of this load while producing biomass. "
          "Immobilized *Nannochloropsis* sp. removed up to 72% of COD from treated POME within 9 days [emparan2021]. "
          "Free and immobilized cells were compared for phycoremediation and biomass production in POME media "
          "[emparan2020]. Acclimatized *Chlorella sorokiniana* reached a specific growth rate of 0.57 d⁻¹ in 40% POME "
          "[khalid2018], and microalgae–fungal pellets removed 57% of COD in repeated batch treatment [mekpan2024]. "
          "Algae and bacteria remove organic matter jointly. The algae supply oxygen, and bacteria, or the algae "
          "themselves in mixotrophic mode, consume the carbon [casagli, manhaeghe]. Operators of such reactors adjust "
          "aeration and lamp output and add sodium bicarbonate (NaHCO₃), molasses or fresh inoculum when a culture "
          "appears weak. Molasses can raise *Chlorella* biomass because it adds organic carbon [atia]. Experience "
          "still decides when and how much to dose."),
    ("P", "Low-cost online sensors for COD, total suspended solids (TSS), pH, dissolved oxygen (DO), total dissolved "
          "solids (TDS), ammonia (NH₃) and temperature make continuous monitoring of microalgal treatment possible, "
          "and they support soft sensors and data-driven control [porras, syed, freitas]. Machine-learning (ML) soft "
          "sensors have estimated the biological oxygen demand (BOD) of industrial wastewater [hassnain], optimized "
          "microalgal biomass production on wastewater [singh], and supported algal treatment of pharmaceutical "
          "wastewater [phukan]. At the facility studied here, an earlier study predicted lamp intensity and aeration "
          "from hourly sensor data with $R^2$ of 0.99 and 0.96 [mirda], and imputation of missing sensor values "
          "improved COD prediction in the same reactor type [mirda2025]. Forecasts of COD, NH₃, pH and DO a few hours "
          "or one day ahead would let an operator act before a run fails the discharge limit. A dosing recommender "
          "needs more than such regressions. It needs a model of the reactor response to a candidate dose in a run "
          "that the model has not seen, and ML models can learn that response only if the data contain it."),
    ("P", "The data are the bottleneck. After two runs are set aside (Section 2.1), 14 runs of 14–25 days remain. Doses "
          "are sparse. In the median run only {DOSE_MED}% of the 15-min intervals contain a dose (0–{DOSE_MAX}% across "
          "runs). Synthetic data have helped soft sensors in small-data settings [paepae, reggan, garcia, adlc]. "
          "Generative interpolation [putri2026] and synthetic noise injection [kamilah2026] have also changed the "
          "accuracy of ML models for electrochemical water quality sensors, with gains that depend on the target. "
          "Synthetic runs help water quality and dosing models only if they behave as the reactor "
          "does."),
    ("P", "Mechanistic knowledge is the obvious way to keep generated runs plausible. A cultivation model would combine "
          "Monod-type substrate removal [monod, henze], growth limited by light and temperature [bechet, bernard], and "
          "balances for oxygen and nitrogen including free-ammonia inhibition [emerson, azov]. Such models are hard to "
          "identify from data. Outdoors, Monod, Haldane and exponential growth models fitted within a few percent of "
          "one another [taborda]. Models of *Chlorella vulgaris* have needed stepwise fitting [kuhfuss] or response "
          "surfaces [pietri], and universal differential equations, which embed a neural network in the model, improve "
          "the fit but not identifiability [rackauckas]. Physics has been added to generators [prism] and to the "
          "evaluation of synthetic data [jia], and synthetic series are usually judged by training on synthetic and "
          "testing on real data (TSTR) [esteban]."),
    ("P", "García-Domínguez et al. [garcia] compare variational autoencoders (VAEs), generative adversarial networks "
          "(GANs) and copula-based models for *Nannochloropsis oculata* cultivation, but they evaluate realism without "
          "a process-law screening, without leave-one-cultivation-out validation, and without a test of whether "
          "realism transfers to a downstream task. The present study adds all three elements and reports the "
          "downstream targets for which augmentation does not help. Studies that use synthetic data or physics-guided "
          "generators for bioprocess monitoring also rarely test which process laws routine photobioreactor logs "
          "support. This choice matters for process engineering. An unidentifiable law distorts the generated "
          "trajectories, whereas an unrealistic statistical generator may improve regression scores only because it "
          "shrinks the predictions."),
    ("P", "We therefore asked three questions. (RQ1) Which candidate process laws do the logs of 14 POME photobioreactor "
          "runs support as a kinetic prior for synthetic data generation? (RQ2) How close to real logs are the "
          "synthetic logs of the copula and first-order TimeVAE ensemble, compared with seven individual generators? "
          "(RQ3) By how much does training on real plus synthetic logs change the error of water quality prediction "
          "under leave-one-cultivation-out validation, and why does it not improve dose prediction?"),
    ("P", "This paper makes three contributions. First, we propose an ensemble that pools a Gaussian copula and a "
          "first-order TimeVAE in equal shares for 15-min logs of microalgae-based POME treatment, and we benchmark it "
          "against seven individual generators and two ablations. Second, we provide a screening protocol for ten "
          "candidate process laws and report per-run first-order COD kinetics with uncertainty, removal efficiency "
          "and compliance with the Indonesian discharge standard. Third, we quantify the effect of the synthetic logs "
          "on water quality prediction and bound the real dose effects, which explains why augmentation does not "
          "improve dose prediction and yields a design for dosing experiments. All data come from one laboratory, and "
          "we trained no dosing controller. Section 3.11 discusses the limitations."),

    ("H1", "2. Materials and methods"),
    ("H2", "2.1. Cultivation system and POME medium"),
    ("P", "The cultivation team carried out sixteen batch runs of *Chlorella vulgaris* (K1–K16) in a laboratory "
          "photobioreactor with artificial lighting (lamp driven by pulse-width modulation, PWM) and an aerator. "
          "According to the start recipe of the team, each run started with 500 mL of inoculum and 2,000 mL of POME "
          "(1,850 mL of sterilized POME and 150 mL from the de-oiling pond of the mill). The total volume was 2.5 L, "
          "supplemented with stock solutions of Bold's basal medium, 7 g of NaHCO₃ and 5 g of molasses. The median "
          "day-0 COD was {COD0_MED} mg/L (range {COD0_MIN}–{COD0_MAX} mg/L), about one order of magnitude below "
          "typical raw POME. The POME had therefore been diluted or partly treated in the pond system of the mill "
          "before use. The cultivation team did not record the source point and the dilution factor of the POME stock. "
          "All compliance statements below therefore refer to this diluted medium. During cultivation, pumps dosed "
          "NaHCO₃, molasses and fresh algae, and the team withdrew about 50 mL per day for laboratory analysis."),
    ("P", "We excluded K3 because it ended after 3.7 days following a molasses overdose, and K15 because it lasted 1.9 "
          "days. K3 contains the only large dose response in the campaign, so a sensitivity analysis of the event "
          "study reinstates it (Section 2.11). The remaining 14 runs give 22,205 records at 15-min resolution. We refer "
          "to runs K1–K9 as earlier and to K10–K16 as later runs, which describes their chronological order only."),
    ("H2", "2.2. Measurements, data provenance and preprocessing"),
    ("P", "Table 1 lists the 12 sensor channels and the 5 operating inputs and how each enters the dataset. The team "
          "supplied a per-minute file aggregated from logs recorded every few seconds, and the file has no missing "
          "minutes for the 14 runs. We aggregated the file to 15-min bins (sensor values averaged, dose volumes "
          "summed). We planned to interpolate gaps of up to 1 h linearly, but no 15-min bin was empty. We applied no "
          "further outlier removal or drift correction, so the analysis sees what a monitoring system would see."),
    ("P", "Three provenance facts limit what the channels can show. First, BOD and total organic carbon (TOC) are fixed "
          "fractions of COD, and TSS equals 1.5 × turbidity, so they are not independent measurements. Second, the "
          "online COD, DO, TDS, pH and water-temperature series are anchored to the daily laboratory and hand-held "
          "(analog) readings supplied with the dataset. At the sampling times the online values equal the laboratory "
          "values within 1% in all 14 runs. A linear interpolation between the daily laboratory points leaves only "
          "{PV_COD}% of the variance of the hourly COD series unexplained ({PV_DO}% for DO, {PV_TDS}% for TDS, "
          "{PV_PH}% for pH and {PV_TW}% for water temperature, medians over runs). The sub-daily dynamics of these "
          "channels therefore carry little information beyond the daily laboratory values, and we do not treat them "
          "as process evidence. NH₃, in-water light and the room sensors have no laboratory counterpart and could not "
          "be checked. Third, the dose volumes in the pump log disagree with the treatment volumes in the laboratory "
          "sheets. Of the {DP_NRUN_LAB} runs whose sheets list volumes, only {DP_COCOK} agrees (in K1 the pump log "
          "records 280 mL of molasses against 3.5 mL in the sheet), and the later sheets record treatments as text. "
          "We therefore treat a dose only as present or absent. The dataset release does not include the instrument "
          "models and the calibration records of the online probes."),
    ("TAB", "T1"),
    ("H2", "2.3. Recovery regime"),
    ("P", "We labeled the runs as recovering (K1, K10–K14, K16) or non-recovering (K2, K4–K9) from their daily "
          "laboratory optical density at 680 nm (OD₆₈₀). All runs fall to a trough around days 3–5, and recovering runs "
          "then rebound to a new plateau. The ratio of the median OD₆₈₀ over the last three days to the minimum over "
          "days 2–6 is {REC_LO}–{REC_HI} for recovering and {NON_LO}–{NON_HI} for non-recovering runs, so a threshold "
          "of 1.3 reproduces the labels exactly. The labels nearly coincide with the earlier and later runs (13 of 14 "
          "runs). The label is a final outcome. The generator uses the label only for training runs, but the held-out "
          "evaluation of kinetic trends in Section 2.5 uses the label of the held-out run to select its regime trend, "
          "which leaks outcome information and favors all trend comparators equally."),
    ("H2", "2.4. Screening of candidate process laws"),
    ("P", "Table 2 lists the ten laws that a cultivation model would normally contain, including mixotrophic growth "
          "[manhaeghe]. We checked laws that involve a single quantity directly on hourly data around dosing or "
          "switching events. We fitted the coupled laws with a hybrid ordinary differential equation (ODE) model, "
          "Eqs. (1)–(4), whose states are biomass as OD₆₈₀ ($X$, absorbance units, AU), COD ($S$), total ammonia "
          "nitrogen ($N$) and DO ($O$)."),
    ("EQ", "(1)"), ("EQ", "(2)"), ("EQ", "(3)"), ("EQ", "(4)"),
    ("P", "In Eq. (1), $f_I$ is Steele's light function of the depth-averaged irradiance $I_{\\mathrm{avg}}$, $f_T$ is "
          "the cardinal temperature model with inflection (CTMI), $\\varphi$ is the free-ammonia fraction [emerson], "
          "and NN denotes a 4–16–16–1 feed-forward network of light, temperature, ammonia and pH whose output layer is "
          "initialized at zero, as in universal differential equations [rackauckas]. In Eq. (4), $Q$ is the aeration "
          "rate and $k_{La}$ the oxygen transfer coefficient. Table S1 lists every symbol with its unit, bounds and "
          "source. Doses enter as volume mixing in the reactor. We integrated the model by fourth-order Runge–Kutta "
          "with a 1-h step and trained it with AdamW (learning rate 0.01, 300 epochs, 72-h windows). Physical "
          "parameters were bounded between literature or data-derived limits."),
    ("P", "A law is supported when the predicted direction occurs in at least 80% of runs or events and the law beats a "
          "reference without the law (median trend or constant) on held-out runs, with parameters inside their bounds. "
          "A law is consistent in direction only when the direction criterion holds and the reference is not beaten. "
          "A law is not supported when the direction criterion fails, or when the reference is as good as the law, on "
          "channels that are independent sub-daily measurements. A law is not testable when it depends on a channel "
          "or input that cannot resolve it (Section 2.2). Separately, we asked whether the growth-limiting factors "
          "(light, temperature, pH and free ammonia [emerson, azov]) predict which runs recover better than a cohort "
          "baseline that separates earlier from later runs. We tested 44 candidate predictors with Holm [holm] and "
          "Benjamini–Hochberg [bh] corrections."),
    ("TAB", "T2"),
    ("H2", "2.5. COD kinetics"),
    ("P", "We fitted three COD models to the daily mean COD per regime and left one run out at a time. The Monod model "
          "is"),
    ("EQ", "(5)"),
    ("P", "Model (i) is Eq. (5) with five free parameters ($\\mu_{\\max}$, $K_s$, $Y$, $k_d$ and $f$). Model (ii) is "
          "Eq. (5) with $K_s$ fixed at 20 mg/L, the activated-sludge value [henze]. Model (iii) is a first-order decay "
          "toward an inert fraction $f$,"),
    ("EQ", "(6)"),
    ("P", "We treat Eq. (6) as an empirical, identifiable model and not as a limit of Eq. (5) (Section 3.3). We judged "
          "identifiability by the share of fits in which a parameter ended on its bound. Accuracy is the normalized "
          "root mean square error (NRMSE), the RMSE divided by the standard deviation (SD) of the daily COD of the "
          "held-out run. We compared each model with the median trend of the regime by a paired Wilcoxon signed-rank "
          "test over runs [wilcoxon]. We also fitted Eq. (6) to each run separately for engineering use ($\\mathrm{COD}_0$, "
          "$k$ and $f$ free, $t$ = day + 0.5). The 95% confidence intervals (CI) come from 1,000 residual-bootstrap "
          "refits."),
    ("H2", "2.6. First-order TimeVAE, the ensemble and the comparison generators"),
    ("P", "First-order TimeVAE represents each run as a trend plus a residual. COD follows Eq. (6), with $k$ and $f$ "
          "drawn from the training runs of the fold, jittered ($\\log k \\sim \\mathcal{N}(0, 0.1^2)$) and clipped to "
          "the training range. Section 3.3 shows that Eq. (6) is not a limiting case of the fitted Monod model and "
          "justifies its use on identifiability grounds. BOD and TOC follow from COD with the median training ratios, "
          "as in the dataset, and the other channels take the median trend of their regime. A conditional TimeVAE "
          "[desai, kingma] models the residual with 24-h windows (96 steps), 64 hidden units and an 8-dimensional "
          "latent space, conditioned at every step on hour-of-day encodings and the scaled operating inputs. We trained "
          "the model for 200 epochs on windows with stride 8 and sampled it with a latent scale of 0.3. Generated "
          "windows overlap by half (stride 48) and are blended with Hann weights. The decoder output is smoother than "
          "the logs, so the generator adds sub-daily variation by resampling 1-day blocks of real training residuals "
          "from the same run time (±2 days) and hour. The generator produces three synthetic runs per training run."),
    ("P", "The operating inputs are replayed from the corresponding real run and are not generated. The generator "
          "produces the twelve sensor channels conditioned on the replayed inputs. We remove rows with negative values "
          "or pH outside 6.0–10.5 and discard runs in which COD rises overall. The filter removed no rows and no whole "
          "run for first-order TimeVAE and {REJ_V5}% of the runs for the ablation."),
    ("P", "We also evaluate an ensemble that pools the Gaussian copula and first-order TimeVAE in equal shares (Fig. 1), "
          "which combines the distributional regularization of a statistical generator with the trajectory realism of "
          "first-order TimeVAE. Both generators are trained and sampled independently within each fold of the "
          "leave-one-cultivation-out (LOCO) split, and equal halves of their synthetic samples are pooled, so the total "
          "synthetic sample size equals that of a single generator. Six generators serve as comparisons (Table S2 gives "
          "their settings). The main ablation, TimeVAE without kinetic trend, is the same conditional TimeVAE with the "
          "median regime trend instead of Eq. (6). A second ablation removes the residual resampling from first-order "
          "TimeVAE (seed 0). The generators from the literature are a vector autoregression of order 2, VAR(2), with "
          "ridge penalty and exogenous operating inputs [lutkepohl], a Gaussian copula with empirical marginals and "
          "first-order autoregressive scores [patki], plain TimeVAE [desai], TimeGAN [yoon] and a conditional "
          "denoising diffusion model (100 steps, 80 epochs) [ho]. VAR and copula use our own NumPy implementations of "
          "the cited methods. All comparators work on the same detrended, robust-scaled 15-min data with 96-step "
          "windows. Their outputs were clipped to the training range of each channel instead of row-filtered. This "
          "treatment differs from the row filter of the TimeVAE family, and neither procedure removed a run. We "
          "retrained every generator in each of the 14 LOCO folds for seeds 0–4 using only the 13 training runs, and "
          "an automatic audit confirmed that no row from the held-out run reached the synthetic data."),
    ("FIG", "F1"),
    ("H2", "2.7. Evaluation of synthetic data"),
    ("P", "We scored realism in five ways. (a) Discriminability is the area under the receiver operating characteristic "
          "curve (ROC-AUC) of a histogram gradient-boosting classifier that separates real from synthetic 15-min rows "
          "(12 states, their 15-min changes and hour of day) under group cross-validation by run, where 0.5 means "
          "indistinguishable. (b) Memorization is the distance to the closest record (DCR) from synthetic to real rows "
          "divided by the real-to-real nearest-neighbor distance [park], and values well above 1 indicate no copying "
          "of rows. (c) Diversity is the between-run SD of run means in the synthetic data divided by that of the real "
          "runs, over 12 channels and over the 10 independent channels (without BOD and TOC). (d) Temporal structure is "
          "the autocorrelation function (ACF) at lags of 1, 6, 12 and 24 h and the Ljung–Box $Q(24)$ statistic "
          "[ljungbox], compared per channel and run in 60 Wilcoxon tests with Holm correction. (e) Finally, we compared "
          "first-order TimeVAE and its ablation per seed with exact Wilcoxon signed-rank tests ($n$ = 5 seeds). The "
          "smallest attainable $p$ is 0.0625, so we also report the number of seeds that favor each model."),
    ("P", "Each seed replicate of the ensemble combines 7 synthetic runs from the Gaussian copula and 7 from first-order "
          "TimeVAE (14 runs in total, one per cultivation). We report the AUC of each half within the pooled "
          "replicate, and we repeated the discrimination with one classifier per component. We also checked physical "
          "properties that the filter does not enforce. These checks are the share of rows with DO above 100% and 130% "
          "of saturation at the logged water temperature and the within-run SD of the BOD/COD ratio. At the process "
          "level we fitted Eq. (6) to every synthetic run with the code used for Table 3 and compared the rate "
          "constant, the COD removal and the first day with COD ≤ 350 mg/L with the real runs. OD₆₈₀ is not one of "
          "the generated channels, so the relation between COD removal and biomass growth cannot be checked in the "
          "synthetic data."),
    ("H2", "2.8. Water quality prediction"),
    ("P", "We tested whether synthetic data improve water quality forecasts. The targets are the daily mean COD, DO and "
          "pH one day ahead and NH₃ and TSS 6 h ahead. COD, DO and pH follow the daily laboratory points (Section 2.2), "
          "so only a daily horizon is meaningful for them. The features at time $t$ use data up to $t$ only. They are "
          "the 12 sensor values, their changes over 1 h, 6 h and 24 h, the dose counts of the past 24 h and the mean "
          "aeration and lamp PWM of the past 24 h (53 features at hourly steps). Five regressors (linear, ridge, "
          "Bayesian ridge, XGBoost and LightGBM) with default settings were trained on real data alone, on real data "
          "with regularization tuned inside the training folds, and on real plus synthetic data in a 1:1 ratio for the "
          "ensemble, the copula, first-order TimeVAE and VAR (seeds 0–4, averaged per fold). The tuned arm searched the "
          "ridge penalty $\\alpha$ over eight values from $10^{-3}$ to $10^{4}$ (the linear model became ridge), the "
          "depth and L2 penalty of XGBoost and the number of leaves and L2 penalty of LightGBM by four-fold group "
          "cross-validation over the training runs. Two predictors without learning serve as references. Persistence "
          "repeats the current value, and the first-order trend predicts COD from Eq. (6) with the median $k$ and $f$ "
          "of the training runs and the day-0 COD of the held-out run. We compared RMSE and mean absolute error (MAE) "
          "per target with paired Wilcoxon tests over the 14 folds and Holm correction over the five targets, and we "
          "report the median difference with a bootstrap 95% CI."),
    ("H2", "2.9. Retrospective detection and regression of operating inputs"),
    ("P", "We tested usefulness also on the operating inputs. The features are the 12 states from 1 h before to 6 h after "
          "a 15-min bin (operating inputs excluded, 120 features). These features include data after the bin, so the "
          "task is retrospective detection and not prediction. Five standard ML models with default settings were "
          "used for regression (linear, ridge, Bayesian ridge, XGBoost and LightGBM) and five for classification "
          "(logistic, ridge, Gaussian naive Bayes, XGBoost and LightGBM). The classifiers detected whether NaHCO₃, "
          "algae, molasses or any dose was given and whether aeration or the lamp was off (ROC-AUC and the area under "
          "the precision–recall curve, PR-AUC, {N_CLF} comparisons). The regressors estimated the volumes of the three dose "
          "types, the aeration rate and the lamp PWM (RMSE, MAE and $R^2$, {N_REG} comparisons). MSE is omitted because it is a "
          "monotone transform of RMSE and would count the same comparison twice. The mean absolute percentage error, "
          "computed only on non-zero bins, is in the supplement and not in the counts. Dose volume is regressed for "
          "completeness, but Section 2.2 shows that the logged volumes disagree with the laboratory sheets in six of "
          "the seven runs for which both exist. We trained the models under 14-fold LOCO on real data alone, on real "
          "data with tuned regularization (as in Section 2.8) or on real plus synthetic data (1:1 ratio, seeds 0–4, "
          "averaged per fold). We compared folds on the same model with paired Wilcoxon tests and Holm correction "
          "($p$ < 0.05)."),
    ("H2", "2.10. Planted-effect test"),
    ("P", "We added dose effects modeled on dose chemistry to the real runs and asked whether a known dose effect can be "
          "recovered. Molasses raises COD (and BOD and TOC) and lowers DO, NaHCO₃ raises pH (saturating) and TDS, algae "
          "raise TSS, and every dose dilutes the reactor. Three magnitudes (molasses 5,000–50,000 mg COD/L, NaHCO₃ "
          "0.01–0.2 pH per mL/L, algae 500–8,000 mg TSS/L) were crossed with three decay half-lives (2 h, 12 h and "
          "persistent). We used eight of the nine scenarios and dropped the high persistent scenario, which moves the "
          "channels outside their observed range. The planted effects had a median of {T_Z_MED} SD of the 15-min change "
          "(range {T_Z_RANGE}). Gradient-boosting and random-forest models were trained under LOCO on the planted real "
          "data, alone or with synthetic runs from a generator retrained on the planted data or from a generator "
          "without the effect, and rolled out with and without the dose. An effect counted as recovered when the "
          "planted effect was at least 0.25 SD, the effect in the model was significant (Holm $p$ < 0.05) and within a "
          "factor of two of the planted size, over {T_PAIRS} dose–sensor–period pairs."),
    ("H2", "2.11. Event study of real dose effects"),
    ("P", "We merged dose bins less than 30 min apart into sessions. The response of a session at horizon $h$ (1, 3, 6 "
          "and 12 h) is the value $h$ hours after its start minus the mean over the preceding hour. Placebo windows come "
          "from the same run with no dose from 1 h before to 12 h after, matched on run day (±2 days) and hour (±1 h). "
          "The session effect is the response minus the median placebo response. We summarized the effects per run, "
          "tested them across runs with the Wilcoxon signed-rank test (Holm correction over the 12 sensors) and "
          "standardized them by the placebo interquartile range (IQR) divided by 1.349. Air temperature and humidity "
          "outside the reactor serve as negative controls."),
    ("P", "Five extensions address the overlap of doses. (a) Isolated sessions have no other dose of any type within "
          "±6 h, with placebo matching relaxed to ±3 days and ±2 h. (b) Local projections (LP) [jorda] regress the "
          "response of each sensor and horizon on indicators of the three dose types at once, the number of later doses "
          "of each type within the horizon, the change in lamp PWM and aeration, two daily harmonics, run day and its "
          "square, with run fixed effects and standard errors (SE) clustered by run. We use a $t$ distribution with 13 "
          "degrees of freedom, because few clusters make cluster-robust errors optimistic [cameron]. (c) Minimum "
          "detectable effects (MDE) at 80% power and $\\alpha$ = 0.05 come from the LP standard errors, "
          "$\\mathrm{MDE} = (t_{0.975} + t_{0.80}) \\times \\mathrm{SE}$, and from the between-run SD of effects for the "
          "run-level test. (d) Leave-one-run-out repetitions and the removal of the four most heavily dosed runs test "
          "the robustness. (e) The reinstatement of K3 tests an overdosed run. Finally, we compared the share of "
          "sessions with a lamp PWM change (more than 5 points) or an aerator switch within ±1 h with that of placebo "
          "windows."),
    ("H2", "2.12. Effluent quality, operating intensity and computation"),
    ("P", "We compared the daily mean concentrations with the Indonesian discharge standard for palm oil mills "
          "[permenlh]. The comparison uses concentrations only. The regulation also limits loads per tonne of product, "
          "which do not apply to a laboratory reactor. We expressed lamp use as full-power-equivalent hours (weighted "
          "by PWM) and aeration as hours on, per gram of COD removed, $2.5\\,\\mathrm{L} \\times (\\mathrm{COD}_0 - "
          "\\mathrm{COD}_{\\min})$. The cultivation team did not record the electrical ratings of the lamp and the "
          "aerator, so we give the energy per kilogram of COD as a formula of these hours."),
    ("P", "All analyses ran in Python 3.13 (NumPy 2.3, pandas 2.3, scikit-learn 1.7, SciPy 1.16, statsmodels 0.14, "
          "XGBoost 3.4, LightGBM 4.7 and PyTorch 2.15 on the CPU) on a desktop computer with an Intel Core i7-12700 "
          "processor and 32 GB of memory. Generating one fold of first-order TimeVAE took about 20 min, and the water "
          "quality experiment took about 30 min for all folds and arms. The data availability statement lists the "
          "commands that regenerate Tables 4 and 5."),

    ("H1", "3. Results and discussion"),
    ("H2", "3.1. COD removal kinetics and process performance"),
    ("P", "COD fell in all 14 runs (Fig. 2). Fitted to each run, Eq. (6) gave a median rate constant of {K_MED} d⁻¹ "
          "(IQR {K_Q1}–{K_Q3}, range {K_MIN}–{K_MAX}), a half-life of {THALF_MED} days and an inert fraction of "
          "{F_MED} (Table 3, Fig. S1). Recovering and non-recovering runs had similar constants (median {K_REC} and "
          "{K_NON} d⁻¹). The fit was good in most runs (median $R^2$ {R2_MED}) but poor in {R2_LOW}, where COD started "
          "low (K1) or stalled (K5). The median COD removal from day 0 to the last day was {EFF_MED}% (range "
          "{EFF_MIN}–{EFF_MAX}%), and the mean removal rate over the first eight days was {RATE_MED} mg L⁻¹ d⁻¹. These "
          "values are in the range reported for microalgal POME treatment (72% COD removal in 9 days with immobilized "
          "cells [emparan2021] and 57% with microalgae–fungal pellets [mekpan2024]), although different dilutions and "
          "pre-treatment limit a direct comparison. Heavily dosed runs (K11 and K14) and the almost undosed K2 show the "
          "same overall decline (Fig. 2), which anticipates the event-study result in Section 3.7."),
    ("FIG", "F2"),
    ("TAB", "T3"),
    ("P", "COD fell below 350 mg/L in {BM_COD_N} of 14 runs, at a median of day {BM_COD_DAY}. {BM_COD_LAST_W} runs were "
          "still below the limit on their last day, and the lower 95% bound of the final-day margin was positive in "
          "{MARGIN_POS} runs (Table 3). Only {COD_NEVER} never reached the limit. The other parameters did not meet "
          "their limits (Table S5). TSS met its limit in only {BM_TSS_N} runs because it is estimated from turbidity "
          "and includes the algal biomass, which would be harvested before discharge. The pH was within 6–9 on only "
          "{PH_PCT}% of run-days (median {PH_MED}), raised by photosynthesis and bicarbonate dosing. BOD₅ is not "
          "assessed because it is a fixed fraction of COD in the dataset, and nobody measured total nitrogen (limit "
          "50 mg/L) or oil and grease. The diluted POME medium thus reaches the COD standard in about a week, but the "
          "effluent would still need biomass separation and pH correction."),
    ("P", "Per gram of COD removed, the runs used a median of {OPS_LAMP} full-power lamp hours (IQR {OPS_LAMP_Q}) and "
          "{OPS_AER} aeration hours (Table S3). The specific energy is $E = {OPS_LAMP}\\,P_L + {OPS_AER}\\,P_A$ Wh per g "
          "COD (numerically equal to kWh per kg COD), where $P_L$ and $P_A$ are the ratings of the lamp and the aerator "
          "in W. The aerator ran almost continuously, and switching it changed DO by only 0.05 mg/L (Table 2). The "
          "lamp ran near full power throughout. Both are candidates for energy savings that the present logs cannot "
          "evaluate."),
    ("H2", "3.2. Process laws supported by the logs"),
    ("P", "Under the common rule, the logs fully support none of the ten laws (Table 2). COD removal was consistent in "
          "direction (COD fell in 14 of 14 runs), but its held-out accuracy did not beat the regime median (Section "
          "3.3). A Spearman correlation of 0.79 with the Monod term says little, because almost any decreasing function "
          "correlates with a COD series that declines in every run. Carbonate buffering moved pH in the expected "
          "direction but by a median of +0.005. Temperature was not limiting (CTMI factor 0.86–1.00)."),
    ("P", "The laws that couple several quantities fall into the not-testable class and are not refuted. A 280-mL "
          "molasses dose in the pump log should have raised COD by about 343 mg/L, yet COD rose by 2 mg/L. The 3.5 mL "
          "recorded in the laboratory sheet implies a rise of about 7 mg/L, which is below the natural variation of the "
          "sensor. The ODE needed only 0.02 g O₂ per g COD removed, where stoichiometry implies about 0.33, and DO "
          "ranged from 33% to 129% of saturation with a 0.05 mg/L response to aerator switching. DO and COD follow the "
          "daily laboratory points, so sub-daily oxygen balances cannot be evaluated, and supersaturation from "
          "photosynthesis or probe fouling are further possible causes. A constant predicted NH₃ as well as the "
          "nitrogen model did. Five runs grew although the in-water light sensor read only 0.16 µmol m⁻² s⁻¹, far below "
          "the compensation point. This reading points to sensor placement or calibration (or to mixotrophic growth) "
          "and does not indicate a failure of light limitation. The cohort baseline classified the recovery of 13 of "
          "14 runs correctly, and none of the 44 growth-limitation predictors survived Holm or Benjamini–Hochberg "
          "correction. Physics therefore enters the generator only through the COD trend."),
    ("H2", "3.3. Identifiable form of the COD trend"),
    ("P", "The full Monod model could not be identified. In 85.7% of the leave-one-out fits $K_s$ ended on a bound in "
          "both regimes, at 1 mg/L for recovering runs (a zero-order regime) and at 20,000 mg/L for the others, and "
          "$k_d$ sat on its lower bound in every recovering fit. Fixing $K_s$ at 20 mg/L did not help (held-out NRMSE "
          "{NR_KS20}). The recovering fits sit in the zero-order limit and not in the large-$K_s$ limit, so Eq. (6) is "
          "not a limit of the fitted Monod model. Eq. (6) is an empirical model whose parameters did not reach a bound. "
          "Its held-out NRMSE ({NR_O1}) was close to that of the full Monod model ({NR_MON}) and of the regime median "
          "({NR_MED}). It beat the median in {NR_WIN} of 14 runs, and the paired test found no difference ($p$ = "
          "{NR_P}, Monod against median $p$ = {NR_MON_P}). The kinetic trend is thus quantitatively equivalent to the "
          "empirical median trend. We kept it for its stable, interpretable parameters (Table 3). The regime label "
          "used to select the trend is derived from the whole run and therefore leaks outcome information. The leak "
          "favors all trend comparators equally, but the absolute NRMSE values of this section are optimistic. TSS "
          "received no kinetic trend, since neither Monod (NRMSE 1.174) nor first-order decay (0.996) beat the median "
          "(0.911)."),
    ("H2", "3.4. Realism of the synthetic data"),
    ("P", "Table 4 and Fig. 3 show first-order TimeVAE, its ablation and the ensemble well apart from the five "
          "generators from the literature. The classifier separated first-order TimeVAE from real data with an AUC of "
          "{AUC_M} (0.54–0.64 across seeds), against 0.88 for the copula, 0.94 for VAR, 0.99 for TimeGAN and 1.00 for "
          "plain TimeVAE and diffusion. The ensemble stayed close to the real data. Its AUC was {ENS_AUC} "
          "({ENS_AUC_LO}–{ENS_AUC_HI}) against 0.88 for the copula alone, its temporal deviations were {ENS_D60} of 60 "
          "tests against 31.8 (ACF distance {ENS_ACF} against 0.22), its diversity was {ENS_DIV12}% over 12 channels and "
          "{ENS_DIV10}% over 10 channels against 62% and 60%, and its DCR of {ENS_DCR} indicates no copying of individual "
          "rows. First-order TimeVAE alone is more realistic than the ensemble on three of four metrics (AUC {AUC_M}, "
          "{D60_M} temporal deviations and {DIV10_M}% diversity over 10 channels). The ensemble is a compromise that "
          "retains most of the regression benefit of the copula and restores realism close to that of first-order "
          "TimeVAE, and it is not the most realistic generator."),
    ("P", "The pooled AUC of {ENS_AUC} lies close to the better component, and we checked it for an aggregation error. "
          "Within the pooled replicates the copula half is detected with an AUC of {ENS_AUC_COPHALF} "
          "({ENS_AUC_COPHALF_R}) and the first-order TimeVAE half with {ENS_AUC_MTVHALF} ({ENS_AUC_MTVHALF_R}), and the "
          "pooled value is reproduced exactly from the same predictions. The pooled value is lower than the average of "
          "the two runs alone because one classifier must learn two different kinds of synthetic run from only about "
          "six runs of each kind per fold, which weakens it against the copula half. A classifier trained on each "
          "component separately detects copula runs with an AUC of {AUC_COP_SINGLE} and first-order TimeVAE runs with "
          "{AUC_MTV_SINGLE}. Scored with these two classifiers, the ensemble reaches an AUC of {AUC_ENS_FAIR} "
          "({AUC_ENS_FAIR_R}), between its components (Table S11). The value of {ENS_AUC} therefore describes a "
          "discriminator that sees a mixture, and {AUC_ENS_FAIR} is the stricter estimate of the realism of the "
          "ensemble."),
    ("P", "Against the ablation, the kinetic prior brought no measurable gain (Table S6). The ablation had a slightly "
          "lower AUC ({AUC_A} against {AUC_M}, first-order TimeVAE higher in {AUC_N} of 5 seeds, $p$ = {AUC_P}) and a "
          "lower ACF distance in all 5 seeds ($p$ = {ACF_P}, the smallest attainable), while first-order TimeVAE had "
          "fewer temporal deviations ({D60_M} against {D60_A}, fewer in {D60_N} of 5 seeds, {D60_TIE} tie, $p$ = "
          "{D60_P}). First-order TimeVAE is therefore statistically equivalent to its ablation. The prior shapes the "
          "COD trajectory by construction but does not make the data more realistic overall. Nearly all of the realism "
          "of both models comes from the resampled real residuals. Without resampling, first-order TimeVAE reached an "
          "AUC of {NN_AUC}, an ACF distance of {NN_ACF} and {NN_D60} temporal deviations (seed 0, Table S6), as "
          "detectable as plain TimeVAE, while the diversity ({NN_DIV}%) and the DCR ({NN_DCR}) were unchanged. The "
          "decoder therefore reproduces the slow structure between runs (trend and level), and the sub-daily texture "
          "that makes the runs hard to detect is borrowed from real data. The DCR is computed on rows. Whole 1-day "
          "residual blocks are reused, so the DCR does not exclude copying of residual blocks. The low AUC of the "
          "resampling models is therefore a property of the real residuals and not a capability of the generator."),
    ("P", "The kinetic prior does not improve statistical realism, but it replaces an opaque median trend by two "
          "interpretable parameters per run. The same two parameters, taken as the training medians, gave one-day COD "
          "forecasts at least as accurate as every learned model (Section 3.5), and they define the monitoring rule of "
          "Section 3.9. A generator parameterized by $k$ and $f$ can also produce runs with a prescribed rate constant, "
          "which the ablation cannot do, but we did not evaluate such controlled runs here."),
    ("P", "The synthetic runs also behave like the reactor at the process level (Table 4). Fitted to each "
          "synthetic run, Eq. (6) gave a median $k$ of {KS_K_ENS} d⁻¹ for the ensemble, {KS_K_COP} for the copula and "
          "{KS_K_MTV} for first-order TimeVAE against {KS_K_REAL} for the real runs. The median first day with COD ≤ "
          "350 mg/L was day {KS_DAY_ENS}, {KS_DAY_COP} and {KS_DAY_MTV} against day {KS_DAY_REAL}. The synthetic data "
          "are slightly pessimistic, since {KS_NEVER_ENS} ensemble runs per seed of 14 never reached the limit "
          "({KS_NEVER_COP} for the copula and {KS_NEVER_MTV} for first-order TimeVAE) against {KS_NEVER_REAL} real run. "
          "Physical checks that the filter does not enforce agree as well (Table S12). DO exceeded saturation in "
          "{DO100_REAL}% of the real rows and in {DO100_ENS}% of the ensemble rows, and it exceeded 130% of saturation "
          "in {DO130_REAL}% and {DO130_ENS}%. The within-run SD of the BOD/COD ratio was {BODSD_REAL} in the real data "
          "and {BODSD_ENS} in the ensemble. No generator produced negative values or a pH outside 6.0–10.5, and for "
          "the TimeVAE family this result is a consequence of the filter."),
    ("TAB", "T4"),
    ("FIG", "F3"),
    ("H2", "3.5. Water quality prediction"),
    ("P", WQ_HASIL),
    ("P", "The learned models did not exploit the synthetic data for forecasting because the forecast targets depend "
          "mostly on the current level, which persistence and the first-order trend capture directly. The synthetic "
          "runs reproduce the slow trend and replay the real operating inputs, so they add few new combinations of "
          "level and change to the training set."),
    ("TAB", "T5"),
    ("H2", "3.6. Retrospective detection and regression of operating inputs"),
    ("P", "Dose detection from the sensors remained near chance for all generators (Tables 4, S8 and S9). Across the "
          "five classifiers, the median ROC-AUC for dosing sessions was {DET_REAL} with real data alone, {DET_ENS} with "
          "the ensemble and {DET_MTV} with first-order TimeVAE alone. The four dose targets gave {TP_AUC_LO}–{TP_AUC_HI}, "
          "and the targets for aeration or lamp off gave {TP_SW_LO}–{TP_SW_HI}. Only {ENS_K_UP} of {N_CLF} "
          "classification comparisons improved significantly for the ensemble ({ENS_K_DN} worse), {COP_K_UP} for the "
          "copula alone and {MTV_K_UP} for first-order TimeVAE alone ({MTV_K_DN} worse)."),
    ("P", "On the regression of operating inputs ({N_REG} target–model–metric comparisons, seeds 0–4), the ensemble "
          "improved {ENS_R_UP} comparisons and worsened {ENS_R_DN} relative to untuned real-only training on the same "
          "model. First-order TimeVAE alone improved {MTV_R_UP}, VAR {VAR_R_UP} and the copula alone {COP_R_UP}. In "
          "direct paired tests the ensemble was better than first-order TimeVAE alone in {ENS_VS_MTV_UP} of {N_REG} "
          "comparisons and better than the copula alone in {ENS_VS_COP_UP} ({ENS_VS_COP_DN} worse). Over all "
          "{EC185_N} metric cells of the earlier protocol, including MSE and the mean absolute percentage error, the "
          "ensemble was better than the copula in {EC185_UP}, worse in {EC185_DN} and equal in {EC185_EQ}. We keep the "
          "ensemble because it matches most of the regression benefit of the copula with far more realistic runs "
          "(AUC {ENS_AUC} against 0.88), not because it predicts better than the copula."),
    ("P", "Tuning the regularization of real-only training is the stricter reference. Augmentation with the ensemble "
          "improved {ENS_R_UP} of {N_REG} comparisons over untuned real-only training, but only {ENS_VS_SET_UP} over "
          "real-only training with tuned regularization. Tuned real-only training alone was better than untuned "
          "real-only training in {SET_VS_NY_UP} of {N_REG} comparisons and worse in {SET_VS_NY_DN}. Against the tuned reference the ensemble improved {ENS_VS_SET_UP} comparisons and worsened "
          "{ENS_VS_SET_DN}, the copula {COP_VS_SET_UP} and {COP_VS_SET_DN}, first-order TimeVAE {MTV_VS_SET_UP} and "
          "{MTV_VS_SET_DN}, and VAR {VAR_VS_SET_UP} and {VAR_VS_SET_DN}. A zero or median guess remained at least as "
          "accurate as the best regression model for {TP_BASE_WIN} of 5 continuous targets, and the dose-volume $R^2$ "
          "stayed negative for every model and generator (Table S9). A negative $R^2$ on this target reflects label "
          "noise as much as model capability, and we do not interpret it as evidence about dose-response learnability. "
          "The regression improvements therefore reflect regularization, which damps extreme predictions on sparse "
          "targets, and do not reflect learned causal dose responses. Sections 3.7 and 3.8 give the evidence on dose "
          "responses, which does not depend on the logged volumes."),
    ("H2", "3.7. Dose effects in the real logs"),
    ("P", "The logs contain {N_SESI} dose sessions ({N_NAH} NaHCO₃, {N_MOL} molasses and {N_ALG} algae), but doses are "
          "often given together and collapse into {N_EVENT} distinct events. In total, {CODOSE}% of the molasses "
          "sessions start in the same bin as a NaHCO₃ dose, and four runs ({TOP4}) hold {TOP4_PCT}% of all sessions. "
          "Only {N_PAKAI} sessions could be matched to a placebo window, and {PCT_LAIN}% of those were followed by "
          "another dose within 6 h. NH₃, TDS and pH vary far more between runs than within them (ratios of the "
          "between-run to the within-run SD of 5.66, 4.01 and 1.76, against 0.51 for COD)."),
    ("P", "One of the {N_TEST} dose–sensor–horizon tests was significant after Holm correction, namely {SIG1} (Fig. 4). "
          "None of the six physically expected pairs reached significance, and only 46–62% of runs moved in the "
          "expected direction (Table 6). The three molasses pairs amount to a single test, because BOD and TOC are "
          "proportional to COD. Water temperature and TDS rose 6–12 h after every type of dose (standardized effects "
          "0.51–0.67 and 0.89). Lamp changes occurred within ±1 h of {KO_LAMP}% of the sessions against {KO_LAMP_P}% of "
          "the placebo windows, and aerator switches within ±1 h of at most {KO_AER}% against {KO_AER_P}%, so lamp or "
          "aeration actions do not explain these rises. Handling during dosing and sampling (the reactor is opened, and "
          "liquid at room temperature is added) remains a plausible but unverified cause."),
    ("P", "Isolated sessions were rare ({ISO_NSESI} sessions in {ISO_NRUN} runs per expected pair at 6 h), and none of "
          "the 24 isolated pair–horizon tests was significant (smallest Holm-adjusted $p$ = {ISO_PMIN}). The local "
          "projections use all sessions and adjust for co-dosing, later doses, lamp and aeration. They found "
          "{LP_NSIG} of {LP_NTEST} coefficients significant after Holm correction, namely {LP_SIGTXT}. Both effects are "
          "below 0.1 SD. The DO decrease has the sign expected from respiration of the added carbon, and COD, of which "
          "BOD is a run-specific fixed fraction, does not match the BOD coefficient. We therefore do not interpret "
          "either coefficient as a usable dose effect. The local projections turn the non-significant results of the "
          "expected pairs into bounds. The 6-h response of COD to a molasses session was {LP_MOLCOD} with an MDE of "
          "{LP_MOLCOD_MDE} mg/L, which rules out the +343 mg/L implied by the pump log but not the +7 mg/L implied by "
          "the laboratory sheet. The 6-h pH response to NaHCO₃ was {LP_NAHPH}. The run-level test is far less "
          "sensitive. Its MDE for molasses on COD at 6 h is {MDE_COD} mg/L ({MDE_COD_SD} placebo SD, {MDE_SD_RANGE} SD "
          "across the six pairs). No pair became significant when any single run was left out (smallest Holm-adjusted "
          "$p$ = {LORO_PMIN}) or when K10, K11, K12 and K14 were removed together. Reinstating K3 shows the only large "
          "response in the campaign, a 6-h COD effect of {K3_COD} mg/L after its molasses overdose, but the pooled test "
          "stays non-significant (Holm $p$ = {K3_P}). The COD channel can therefore register a large molasses "
          "addition, and the routine doses were small, overlapped with other doses, or both."),
    ("P", "The later runs (K10–K16, $n$ = 6) had the expected sign at 6 h in 67–83% of runs for all six pairs (Table S13 "
          "and Fig. S2), unlike the earlier runs, but the effects were small and not significant ($p$ > 0.2), and the "
          "two periods also differ in dosing frequency and growth. We treat this pattern as a hypothesis for designed "
          "experiments."),
    ("FIG", "F4"),
    ("TAB", "T6"),
    ("H2", "3.8. Recovery of a planted dose effect"),
    ("P", "In the planted-effect test (Table S7), a gradient-boosting model trained on real data alone recovered "
          "{T_HGB_NYATA} of {T_PAIRS} planted pairs. Adding synthetic runs from a TimeVAE retrained on the planted data "
          "gave {T_HGB_GEN}, and adding synthetic runs without the effect gave {T_HGB_POLOS} ({T_RF_NYATA}, {T_RF_GEN} "
          "and {T_RF_POLOS} for the random forest). Only about 15% of the pairs were recovered from real data although "
          "the effect was known to be present, which is consistent with the MDEs above. Effects of a few tenths of an "
          "SD per 15-min step cannot be learned from 14 runs with overlapping doses. Synthetic data without the effect "
          "dilute it, and retraining the generator restores it only in part. This test used the ablation generator, "
          "which handles doses in the same way as first-order TimeVAE."),
    ("H2", "3.9. A monitoring rule derived from the identified kinetics"),
    ("P", "COD in this diluted POME follows first-order decay with a median $k$ of {K_MED} d⁻¹ (IQR {K_Q1}–{K_Q3}), and "
          "{BM_COD_N} of 14 runs reached 350 mg/L, at a median of day {BM_COD_DAY}. A run that has not fallen below "
          "350 mg/L by day 8 therefore deviates from the typical trajectory and should be inspected. Applied to the 14 "
          "runs, the day-8 rule raised {RULE8_N} alarms ({RULE8_RUNS}). {RULE8_FA_W} of these runs later reached the "
          "limit, a false-alarm rate of {RULE8_FAR}% among the {RULE_NLOLOS} runs that eventually complied, and the rule "
          "caught {RULE8_END_CAUGHT} of the {RULE_END_ABOVE} runs that ended above the limit. A later check is more "
          "specific. At day 12 the rule raised {RULE12_N} alarms ({RULE12_FAR}% false), and at day 14 it raised "
          "{RULE14_N} ({RULE14_FAR}% false). The rule is a screening aid for the operator and does not replace the "
          "daily laboratory COD."),
    ("H2", "3.10. Implications for synthetic data generation and experiment design"),
    ("P", "Augmentation lowered soft-sensor RMSE by 21–63% in earlier studies [paepae, reggan], and a VAE was the best "
          "generator on 17 microalgal runs [garcia]. Our results show a trade-off between realism and downstream "
          "utility. First-order TimeVAE alone produced highly realistic logs (AUC {AUC_M}) but barely moved the "
          "regression of operating inputs ({MTV_R_UP} of {N_REG} comparisons improved), whereas the copula alone gave "
          "comparable regression gains ({COP_R_UP} of {N_REG}) from unrealistic, low-diversity trajectories (AUC 0.88, "
          "31.8 temporal deviations, 62% diversity). The ensemble reduces this trade-off. It retains most of the "
          "regression benefit ({ENS_R_UP} of {N_REG} comparisons improved, {ENS_R_DN} worse) and restores realism "
          "close to that of first-order TimeVAE (AUC {ENS_AUC}, {ENS_D60} of 60 temporal deviations, {ENS_DIV12}% "
          "diversity). Tuned regularization of real-only training achieves as much without any synthetic data "
          "({SET_VS_NY_UP} improved comparisons against {ENS_R_UP}), so the regression gains of augmentation are a "
          "regularization effect. Synthetic generators for "
          "bioprocess monitoring should therefore be judged jointly on trajectory realism, process-level kinetics, "
          "downstream prediction against tuned and naive references, and placebo-checked dose responses."),
    ("P", "The operating inputs are replayed, so the augmented training set contains no dose pattern that is absent "
          "from the real logs. Synthetic data of this form can regularize a model but cannot supply new dose-response "
          "information. This property is a structural reason for the negative result on dose prediction, independent "
          "of the effect-size bounds in Section 3.7. Soft sensors map concurrent signals, whereas dosing prediction "
          "requires isolated, verified dose responses."),
    ("P", "The logs suggest a design for dose-response learning with four elements. First, one dose type is given at a "
          "time, with at least 6–12 h between doses and no concurrent lamp or aeration changes. Second, dose times and "
          "volumes are randomized or staggered, so that doses are not confounded with run day or hour. Third, dose "
          "volumes are verified against laboratory sheets, and the online COD, DO and TDS probes are checked against "
          "standard methods (APHA) several times per day. Fourth, the design includes enough replication. The observed "
          "between-run SD of the effect of molasses on COD is {SD_COD_RUN} mg/L. A run-level test would therefore need "
          "about {N_RUN_50} runs with isolated doses to detect a 50 mg/L step at 80% power. Designed within-run "
          "replication with event-level analysis needs far fewer runs. The LP standard error from {LP_NMOL} molasses "
          "sessions gives an MDE of {LP_MDE} mg/L, so about {N_EVT_50} isolated molasses events would detect a 50 mg/L "
          "step and about {N_EVT_25} events a 25 mg/L step. One isolated event per day in {N_RUN_EVT} runs of 14 days "
          "would supply the former. Such data would allow dose terms to be added to the generator and "
          "tested."),
    ("H2", "3.11. Limitations"),
    ("P", "All data come from one laboratory and one strain, with 14 runs. Three channels (BOD, TOC and TSS) are "
          "derived, and the COD, DO, TDS, pH and water-temperature series are anchored to daily laboratory readings, so "
          "sub-daily conclusions rest mainly on NH₃, light and the dose and operating logs. Dose volumes are uncertain, "
          "which is why doses are binary. The cultivation team did not document the source and dilution of the POME, "
          "the probe models and their calibration, and the electrical ratings of the lamp and the aerator. The recovery "
          "label coincides with the cohort and leaks outcome information into the held-out trend comparison (Section "
          "2.3). The paired comparison of generators has only five seeds, and the ablation without resampling ran for "
          "one seed. The row-level DCR cannot exclude the reuse of residual blocks. The kinetic trend covers COD only, "
          "and OD₆₈₀ is not generated. We tested usefulness with standard ML models only. We trained no dosing "
          "controller and no reinforcement-learning world model, and we leave both for the time when designed dosing "
          "data are available."),

    ("H1", "4. Conclusions"),
    ("P", "CONCLUSION"),
]

_concl_wq = {
    "A": ("Training on real plus synthetic logs reduced the error of {WQ_A_TARGET} prediction by {WQ_A_PCT}% for "
          "{WQ_A_MODEL} under leave-one-cultivation-out validation, but persistence or the first-order trend remained "
          "the most accurate predictor for {WQ_REF_WINS_W} of five targets. ") if LEMAH else
         ("Training on real plus synthetic logs reduced the error of {WQ_A_TARGET} prediction by {WQ_A_PCT}% in "
          "{WQ_A_N} of five models under leave-one-cultivation-out validation. "),
    "B": ("The synthetic logs barely changed the error of water quality forecasts, and persistence or the first-order "
          "trend was the most accurate predictor for {WQ_REF_WINS_W} of five targets. "),
}[JALAN]
KESIMPULAN = (
    "We proposed an ensemble that pools a Gaussian copula and a first-order TimeVAE in equal shares to generate "
    "synthetic 15-min logs of microalgae-based POME treatment. A screening of ten candidate process laws against 14 "
    "laboratory photobioreactor runs retained first-order COD decay as the only law with identifiable parameters "
    "(median $k$ of {K_MED} d⁻¹, {EFF_MED}% removal, {BM_COD_N} of 14 runs below the 350 mg/L limit by median day "
    "{BM_COD_DAY}). A classifier separated the ensemble from real data with an AUC of {ENS_AUC}, against 0.88 to 1.00 "
    "for five standard generators, and this realism came from resampled blocks of real residuals. " + _concl_wq +
    "The synthetic logs did not improve dose prediction. The dose-volume $R^2$ remained negative and dose detection "
    "remained near chance, because the real dose effects are small, overlap within 6 h in {PCT_LAIN}% of the sessions "
    "and lie below the minimum detectable effect of the campaign. Dose-response prediction therefore requires "
    "randomized trials with isolated doses, verified volumes and probes validated several times per day.")
BAGIAN = [(j, KESIMPULAN if t == "CONCLUSION" else t) for j, t in BAGIAN]

# kata bilangan di awal kalimat
_W = {i: w for i, w in enumerate("Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen "
                                  "Fourteen".split())}
A["BM_COD_LAST_W"] = _W.get(int(A["BM_COD_LAST"]), A["BM_COD_LAST"])
if "RULE8_FA" in A:
    A["RULE8_FA_W"] = _W.get(int(A["RULE8_FA"]), A["RULE8_FA"])

# ================================================================================================ deklarasi
DEKLARASI = [
    ("CRediT authorship contribution statement",
     "Raymond Julius Pardosi: Conceptualization, Methodology, Software, Formal analysis, Visualization, Writing – "
     "original draft. Irfan Mirda: Conceptualization, Methodology, Resources, Data curation, Validation, Supervision, Writing – review & editing."),
    ("Declaration of competing interest",
     "The authors declare that they have no known competing financial interests or personal relationships that could "
     "have appeared to influence the work reported in this paper."),
    ("Data availability",
     "The analysis code and all result tables are available at https://github.com/Shadow2j/POME-Synthethis. The commands python "
     "ringkasan_8_generator_5seed.py, python realisme_ensemble.py and python prediksi_treatment_b.py regenerate Table 4, "
     "and python prediksi_kualitas_air_2026-12-22.py wq regenerates Table 5. The 15-min dataset of the 14 runs belongs "
     "to the cultivation laboratory and is available from the corresponding author on reasonable request."),
    ("Declaration of generative AI and AI-assisted technologies in the manuscript preparation process",
     "During the preparation of this work the authors used Claude (Anthropic) to help write analysis code and to edit "
     "the language of the manuscript. After using this tool, the authors reviewed and edited the content as needed and "
     "take full responsibility for the content of the published article."),
    ("Funding", "This research did not receive any specific grant from funding agencies in the public, commercial, or "
                "not-for-profit sectors."),
    ("Acknowledgements", "The authors thank the laboratory team who operated the cultivation runs and recorded the data."),
]

# ================================================================================================ pustaka
REF = dict(B.REF)
REF["phukan"] = ("D. Phukan, V. Kumar, Machine learning assisted algal bioprocess engineering framework for sustainable "
                 "treatment and resource recovery from acetaminophen laden wastewater, J. Water Process Eng. 92 (2026) "
                 "110647. https://doi.org/10.1016/j.jwpe.2026.110647.")
REF["kuhfuss"] = (REF["kuhfuss"].rstrip(".") + ". Correction: Bioprocess Biosyst. Eng. 45 (2022) 1089. "
                  "https://doi.org/10.1007/s00449-022-02687-y.")
REF["monod"] = ("J. Monod, The growth of bacterial cultures, Annu. Rev. Microbiol. 3 (1949) 371–394. "
                "https://doi.org/10.1146/annurev.mi.03.100149.002103.")
REF["henze"] = ("M. Henze, W. Gujer, T. Mino, M.C.M. van Loosdrecht (Eds.), Activated Sludge Models ASM1, ASM2, ASM2d "
                "and ASM3, IWA Scientific and Technical Report No. 9, IWA Publishing, London, 2000. "
                "https://doi.org/10.2166/9781780402369.")
REF["emerson"] = ("K. Emerson, R.C. Russo, R.E. Lund, R.V. Thurston, Aqueous ammonia equilibrium calculations: Effect "
                  "of pH and temperature, J. Fish. Res. Board Can. 32 (1975) 2379–2383. https://doi.org/10.1139/f75-274.")
REF["azov"] = ("Y. Azov, J.C. Goldman, Free ammonia inhibition of algal photosynthesis in intensive cultures, Appl. "
               "Environ. Microbiol. 43 (1982) 735–739. https://doi.org/10.1128/aem.43.4.735-739.1982.")
REF["esteban"] = ("C. Esteban, S.L. Hyland, G. Rätsch, Real-valued (medical) time series generation with recurrent "
                  "conditional GANs, arXiv:1706.02633, 2017. https://doi.org/10.48550/arXiv.1706.02633.")
REF["holm"] = ("S. Holm, A simple sequentially rejective multiple test procedure, Scand. J. Stat. 6 (1979) 65–70. "
               "https://www.jstor.org/stable/4615733.")
REF["bh"] = ("Y. Benjamini, Y. Hochberg, Controlling the false discovery rate: A practical and powerful approach to "
             "multiple testing, J. R. Stat. Soc. Ser. B 57 (1995) 289–300. "
             "https://doi.org/10.1111/j.2517-6161.1995.tb02031.x.")
REF["wilcoxon"] = ("F. Wilcoxon, Individual comparisons by ranking methods, Biometrics Bull. 1 (1945) 80–83. "
                   "https://doi.org/10.2307/3001968.")
REF["desai"] = ("A. Desai, C. Freeman, Z. Wang, I. Beaver, TimeVAE: A variational auto-encoder for multivariate time "
                "series generation, arXiv:2111.08095, 2021. https://doi.org/10.48550/arXiv.2111.08095.")
REF["kingma"] = ("D.P. Kingma, M. Welling, Auto-encoding variational Bayes, in: Proc. Int. Conf. Learn. Represent. "
                 "(ICLR), 2014. https://doi.org/10.48550/arXiv.1312.6114.")
REF["lutkepohl"] = ("H. Lütkepohl, New Introduction to Multiple Time Series Analysis, Springer, Berlin, 2005. "
                    "https://doi.org/10.1007/978-3-540-27752-1.")
REF["yoon"] = ("J. Yoon, D. Jarrett, M. van der Schaar, Time-series generative adversarial networks, in: Adv. Neural "
               "Inf. Process. Syst. 32, 2019, pp. 5508–5518.")
REF["park"] = ("N. Park, M. Mohammadi, K. Gorde, S. Jajodia, H. Park, Y. Kim, Data synthesis based on generative "
               "adversarial networks, Proc. VLDB Endow. 11 (2018) 1071–1083. https://doi.org/10.14778/3231751.3231757.")
REF["ljungbox"] = ("G.M. Ljung, G.E.P. Box, On a measure of lack of fit in time series models, Biometrika 65 (1978) "
                   "297–303. https://doi.org/10.1093/biomet/65.2.297.")
REF["jorda"] = ("Ò. Jordà, Estimation and inference of impulse responses by local projections, Am. Econ. Rev. 95 (2005) "
                "161–182. https://doi.org/10.1257/0002828053828518.")
REF["cameron"] = ("A.C. Cameron, J.B. Gelbach, D.L. Miller, Bootstrap-based improvements for inference with clustered "
                  "errors, Rev. Econ. Stat. 90 (2008) 414–427. https://doi.org/10.1162/rest.90.3.414.")
REF["putri2026"] = ("R.A. Putri, R. Sarno, W. Utomo, F. Taufany, K.R. Sungkono, S. Sholiq, R. Anggraini, T.C. Amri, et "
                    "al., Generative interpolation of voltammetric feature distributions for lead (Pb²⁺) concentration "
                    "prediction: A CF-WGI approach with deep learning, Chem. Eng. J. Adv. 28 (2026) 101565. "
                    "https://doi.org/10.1016/j.ceja.2026.101565.")
REF["kamilah2026"] = ("A. Kamilah, R. Sarno, K.R. Sungkono, R.A. Putri, T.C. Amri, F. Taufany, A.A. Sagran, S.-S. Lee, "
                      "Synthetic noise injection asymmetrically affects machine-learning quantification of Cd²⁺ and "
                      "Pb²⁺ in multi-scan cyclic voltammetry, Chem. Eng. J. Adv. 27 (2026) 101356. "
                      "https://doi.org/10.1016/j.ceja.2026.101356.")
REF["mirda2025"] = ("I. Mirda, R. Sarno, A. Afriani, K.R. Sungkono, A. Faqih Septiyanto, T.C. Amri, S.-S. Lee, Machine "
                    "learning-based COD prediction enhancement in microalgae cultivation with POME using imputation "
                    "techniques, in: Proc. 2nd Beyond Technol. Summit Inform. Int. Conf. (BTS-I2C), 2025, pp. 453–458. "
                    "https://doi.org/10.1109/BTS-I2C67944.2025.11399363.")
# nama spesies miring di daftar pustaka
for _k, _v in list(REF.items()):
    for sp in ["Nannochloropsis sp.", "Chlorella vulgaris", "Chlorella sorokiniana", "Capsicum annuum",
               "Nannochloropsis oculata", "Nannochloropsis"]:
        if sp in _v and f"*{sp}" not in _v:
            _v = _v.replace(sp, f"*{sp}*")
    REF[_k] = _v.replace("*Nannochloropsis* sp.", "*Nannochloropsis* sp.")

# ================================================================================================ tabel
NOTASI = [("k_La", "$k_{La}$"), ("f_T", "$f_T$"), ("f_I", "$f_I$"), ("mu_max", r"$\mu_{\max}$"), ("I_avg",
          r"$I_{\mathrm{avg}}$"), ("COD_min", r"$\mathrm{COD}_{\min}$"), ("P_L", "$P_L$"), ("K_s", "$K_s$")]


def _min(x: str) -> str:
    """tanda minus tipografis utk angka negatif (bukan tanda hubung di '15-min')."""
    x = re.sub(r"(?<![\w.])-(?=\d)", "−", str(x))
    x = re.sub(r"(?<=\d)-(?=\d)", "–", x)
    for u, v in NOTASI:
        x = re.sub(r"(?<![$\w])" + re.escape(u) + r"(?![\w}])", lambda m: v, x)
    return x


NAMA_GEN = {"campur_copula": "Copula and first-order TimeVAE ensemble", "monodk": "First-order TimeVAE",
            "v5k5": "TimeVAE without kinetic trend", "copula": "Gaussian copula", "var": "VAR(2)",
            "timevae_polos": "Plain TimeVAE", "timegan": "TimeGAN", "difusi": "Conditional diffusion"}
SUMBER = {"campur_copula": "This study", "monodk": "This study, after [desai, kingma]", "v5k5": "This study (ablation)",
          "copula": "[patki]", "var": "[lutkepohl]", "timevae_polos": "[desai]", "timegan": "[yoon]",
          "difusi": "[ho]"}


def tabel() -> dict:
    T = {}
    c, h, rows, n = B.tabel()["T1"]
    hdr = ["Channel", "Unit", "Origin in the dataset", "Sub-daily signal", "Generated or replayed"]
    kat = {"No": "No", "No (derived)": "Derived", "Partly (turbidity)": "Partly", "Weak": "Weak", "Yes": "Yes",
           "Action": "–", "Action (binary)": "–"}
    asal = {"COD": "Online probe anchored to laboratory COD", "BOD, TOC": "Fixed fractions of COD",
            "TSS": "1.5 × turbidity (online probe)", "pH": "Online probe anchored to analog pH",
            "DO": "Online probe anchored to analog DO", "TDS": "Online probe anchored to analog TDS",
            "NH₃ (total NH₃-N)": "Online ion-selective probe",
            "Water temperature": "Online probe anchored to analog value",
            "Air temperature, humidity": "Room sensor outside the reactor", "In-water light": "Irradiance sensor in "
            "the culture", "Aeration": "Aerator setting (on almost always)", "Lamp": "Lamp duty cycle (near full power)",
            "NaHCO₃, algae, molasses doses": "Pump log, used as binary"}
    rows2 = []
    for r in rows:
        pv = re.search(r"([\d.]+)% (?:variance )?beyond", r[2])
        rows2.append([r[0], r[1], asal[r[0]] + (f" ({pv.group(1)}%)" if pv else ""), kat.get(r[3], r[3]),
                      "Replayed" if r[3].startswith("Action") else "Generated"])
    T["T1"] = ("Table 1. Sensor channels and operating inputs at 15-min resolution, their provenance and their role in "
               "the generator.", hdr, rows2,
               "Percentages give the median share of the variance of the hourly series that a linear interpolation of "
               "the daily laboratory or analog values does not explain. Sub-daily signal. Yes, no laboratory "
               "counterpart. Weak, 1–3% of the variance beyond interpolation. No, below 1%. Derived, computed from "
               "another channel. Partly, turbidity is measured but includes biomass. Replayed inputs are copied from "
               "the real run that the synthetic run imitates.")
    c, h, rows, n = B.tabel()["T2"]
    obs = [r[3] for r in rows]
    rows2 = [[r[0], r[1], r[2].replace("; ", ", "), r[4] + f" ({chr(97 + i)})"] for i, r in enumerate(rows)]
    T["T2"] = ("Table 2. Candidate process laws, checks, pass criteria and verdicts.",
               ["Law", "Check", "Pass criterion", "Verdict (observation)"], [[_min(x) for x in r] for r in rows2],
               _min("Observations. " + " ".join(f"({chr(97 + i)}) {o.replace('; ', ', ')}." for i, o in enumerate(obs))) +
               " Recovery prediction from growth-limiting factors gave 0 of 44 significant predictors after Holm or "
               "Benjamini–Hochberg correction, and the cohort baseline classified 13 of 14 runs. NRMSE is the RMSE "
               "divided by the SD of the held-out run (Section 2.5).")
    c, h, rows, n = B.tabel()["T3"]
    rows = [[_min(x) for x in r] for r in rows]
    T["T3"] = ("Table 3. Per-run first-order COD kinetics (Eq. 6), removal and compliance margin.",
               ["Run", "Regime", "COD₀ (mg/L)", "COD last (mg/L)", "Removal (%)", "k, d⁻¹ (95% CI)", "f", "R²",
                "First day ≤ 350", "Margin, last day (mg/L)"], rows,
               "R, recovering. N, non-recovering. CI from 1,000 residual-bootstrap refits. Margin = 350 − COD on the "
               "last day (daily mean), so negative values exceed the limit. Table 4 gives the same kinetics for the "
               "synthetic runs.")

    def kin_sint(g):
        r = ks.loc[g]
        return [f"{r.k_median:.2f} ({r.k_q1:.2f}–{r.k_q3:.2f})", f"{r.tidak_pernah_350_per_seed:.1f}"]
    # Tabel 4: realisme + hitungan, dengan kolom sumber
    real_all = pd.concat([rc_ens.to_frame().T, g8], sort=False)
    grp = [("Proposed in this study", ["campur_copula"]),
           ("Components and ablations (this study)", ["monodk", "v5k5"]),
           ("Generators from the literature", ["copula", "var", "timevae_polos", "timegan", "difusi"])]
    rows = []
    for jud, gs in grp:
        rows.append([jud, "", "", "", "", "", "", "", "", ""])
        for g in gs:
            r = real_all.loc[g]
            d10 = A["ENS_DIV10"] if g == "campur_copula" else f"{100 * k10.loc[g, 'mean']:.0f}"
            rows.append([NAMA_GEN[g], SUMBER[g], f"{100 * r.keragaman_12_sensor:.0f} / {d10}",
                         f"{r.auc_pembeda:.2f} ({r.auc_pembeda_min:.2f}–{r.auc_pembeda_maks:.2f})", f"{r.dcr_rasio:.1f}",
                         f"{r.jarak_acf:.2f}", f"{r.temporal_beda_bermakna:.1f}",
                         *kin_sint(g), f"{CLF[g][0]}/{CLF[g][1]} · {REG[g][0]}/{REG[g][1]}"])
        if jud.startswith("Components"):
            rows.append(["First-order TimeVAE without residual resampling (seed 0)", "This study (ablation)",
                         f"{A['NN_DIV']} / –", A["NN_AUC"], A["NN_DCR"], A["NN_ACF"], A["NN_D60"], "–", "–", "–"])
    if TS is not None:
        rows.append(["Real data with tuned regularization (no synthetic data)", "Reference", "–", "–", "–", "–", "–",
                     "–", "–", f"– · {A['SET_VS_NY_UP']}/{A['SET_VS_NY_DN']}"])
    rows.append(["Real runs (reference for k)", "–", "–", "–", "–", "–", "–", *kin_sint("nyata"), "–"])
    T["T4"] = ("Table 4. Realism of the ensemble, its components and ablations, and five generators from the literature "
               "under 14-fold LOCO validation, with the effect of each on the detection and regression of operating "
               "inputs.",
               ["Generator", "Source", "Diversity (%), 12 / 10 ch.", "AUC (0.5 ideal)", "DCR", "ACF distance",
                "Temporal deviations of 60", "k, d⁻¹ (IQR)", "Runs never ≤ 350", f"Better/worse, clf. of {A['N_CLF']} · reg. of {A['N_REG']}"], rows,
               "Rows under «Generators from the literature» use published methods with the settings of Table S2, and VAR "
               "and copula use our own NumPy implementations. Realism metrics are means over seeds 0–4, with the range "
               "of the AUC over seeds. Diversity is the synthetic over real between-run SD, median over 12 channels and "
               "over the 10 independent channels. AUC of the pooled discriminator. A discriminator per component gives "
               f"{A['AUC_ENS_FAIR']} for the ensemble (Section 3.4). DCR is the synthetic-to-real over the real-to-real "
               "nearest distance. Temporal deviations are Holm-significant differences in autocorrelation and the "
               "Ljung–Box statistic. k is the median rate constant of Eq. (6) fitted to every synthetic run with the code of "
               "Table 3, and «runs never ≤ 350» is the mean number of runs per seed (of 14) whose daily COD never reaches "
               "350 mg/L. The last column counts comparisons better/worse than untuned real-only training on "
               "the same model (paired Wilcoxon over 14 folds, Holm $p$ < 0.05). Regression uses RMSE, MAE and R² for "
               "five targets and five models.")
    # Tabel 5: efek dosis tanpa kolom K10-K16
    c, h, rows, n = B.tabel()["T8"]
    keep = [0, 1, 2, 3, 6, 7, 8]
    T["T6"] = ("Table 6. Effects of doses on the six physically expected pairs at 6 h (sensor units).",
               [["Pair (expected increase)", "All runs, median [IQR] (n runs)", "Runs in expected direction", "Holm p",
                 "Isolated sessions, median", "Local projection, coef. [95% CI]", "LP MDE"][i] for i in range(7)],
               [[_min(r[i]).replace(" → ", " on ") for i in keep] for r in rows],
               "All pairs are expected to increase after the dose. Run-level effects are the median session effect minus "
               "the median placebo response. Isolated sessions have no other dose within ±6 h (s, sessions. r, runs). "
               "The local projection uses the three dose indicators jointly with later doses, lamp and aeration changes, "
               "daily harmonics, run day and run fixed effects, with SE clustered by run (13 degrees of freedom). MDE at "
               "80% power and α = 0.05. Table S13 gives the effects of the later runs K10–K16.")
    T["T5_K10"] = ("Table S13. Effects of doses on the six expected pairs at 6 h in the later runs K10–K16.",
                   ["Pair (expected increase)", "K10–K16, median [IQR] (n)", "K10–K16 p"],
                   [[_min(r[0]).replace(" → ", " on "), _min(r[4]), r[5]] for r in rows],
                   "Wilcoxon signed-rank test over runs without correction. Treated as a hypothesis (Section 3.7).")
    # Tabel 6: kualitas air
    if WQ_OK:
        rows = []
        for tg in TGT:
            reals = [rm("nyata", tg, m) for m in MOD]
            ib = int(np.nanargmin(reals))
            ens = rm("campur_copula", tg, MOD[ib])
            row = [TGT_EN[tg], HOR[tg], f"{per[tg]:.3g}", f"{o1:.3g}" if tg == "cod" else "–",
                   f"{reals[ib]:.3g} ({NAMA_M[MOD[ib]]})", f"{ens:.3g}"]
            for g, _ in WQ_ARMS:
                b, w = wq_count(g, "nyata", tg)
                row.append(f"{b}/{w}")
            rows.append(row)
        T["T5"] = ("Table 5. Water quality prediction under 14-fold LOCO validation. RMSE of the references and of the "
                   "best real-only model, and the number of comparisons better or worse than untuned real-only training.",
                   ["Target", "Horizon", "Persistence", "Eq. (6) trend", "Best real-only (model)",
                    "Same model with ensemble"] + [f"{lbl} (b/w)" for _, lbl in WQ_ARMS], rows,
                   "Columns 3–6 give the RMSE in mg/L (pH unitless), median over the 14 held-out runs, and b/w gives the number of "
                   "comparisons better/worse than untuned real-only training. Features use data up to the forecast "
                   "time only. Counts are over five models and two metrics (RMSE, MAE), 10 comparisons per target and "
                   "arm, with paired Wilcoxon tests over folds and Holm correction over the five targets ($p$ < 0.05). "
                   "Synthetic arms use a 1:1 ratio and seeds 0–4 averaged per fold. Table S10 gives every model with the "
                   "median change and its 95% CI.")
    return T



def tabel_wq_suplemen():
    if not WQ_OK:
        return None
    rows = []
    for tg in TGT:
        for m in MOD:
            t = WQB[(WQB.banding == "campur_copula vs nyata") & (WQB.target == tg) & (WQB.model == m) &
                    (WQB.metrik == "rmse")].iloc[0]
            rows.append([TGT_EN[tg], NAMA_M[m]] + [f"{rm(g, tg, m):.3g}" for g in
                                                    ["nyata", "nyata_setel", "campur_copula", "copula", "monodk", "var"]]
                        + [_min(f"{t.median_selisih_persen:+.1f} [{t.ci95_lo_persen:+.1f}, {t.ci95_hi_persen:+.1f}]"),
                           f"{t.p_holm:.3f}"])
    return ("Table S10. Water quality prediction per target and model, median RMSE over LOCO folds.",
            ["Target", "Model", "Real", "Real, tuned", "Ensemble", "Copula", "First-order TimeVAE", "VAR",
             "Ensemble vs real, median change (%) [95% CI]", "Holm p"], rows,
            "Synthetic arms average seeds 0–4 per fold. Change = (ensemble − real) / real per fold, so negative values "
            "favor the ensemble. CI from 5,000 bootstrap resamples of the folds.")


def tabel_auc_suplemen():
    rows = []
    for (_, r), (_, q) in zip(ak.iterrows(), aa.iterrows()):
        rows.append([str(int(r.seed)), f"{r.auc_gabungan:.3f}", f"{r.auc_separuh_copula:.3f}", f"{r.auc_separuh_monodk:.3f}",
                     f"{q.auc_copula_tunggal:.3f}", f"{q.auc_monodk_tunggal:.3f}",
                     f"{q.auc_ensemble_diskriminator_per_komponen:.3f}"])
    return ("Table S11. Discriminator AUC of the ensemble and of its components per seed.",
            ["Seed", "Pooled", "Copula half (pooled discriminator)", "First-order TimeVAE half (pooled)",
             "Copula alone (own discriminator)", "First-order TimeVAE alone (own)", "Ensemble, one discriminator per "
             "component"], rows,
            "Pooled AUC from the same out-of-fold predictions, split by the origin of the synthetic run. «Own "
            "discriminator» trains one classifier per component on 14 runs of that component.")


def tabel_fisik_suplemen():
    rows = []
    for g in ["nyata", "campur_copula", "copula", "monodk", "v5k5", "var", "timevae_polos", "timegan", "difusi"]:
        if g not in rf.index:
            continue
        r = rf.loc[g]
        rows.append(["Real" if g == "nyata" else NAMA_GEN[g], f"{r.persen_baris_do_di_atas_100_jenuh:.1f}",
                     f"{r.persen_baris_do_di_atas_130_jenuh:.1f}", f"{r.do_persen_jenuh_p99:.0f}",
                     f"{r.bod_cod_sd_dalam_run:.3f}", f"{r.persen_baris_ph_luar_6_10_5:.1f}",
                     f"{r.persen_baris_negatif:.1f}", "–" if g == "nyata" else f"{r.persen_baris_dibuang:.1f}"])
    return ("Table S12. Physical checks of real and synthetic rows (5 seeds pooled).",
            ["Data", "DO > 100% sat. (% rows)", "DO > 130% sat. (% rows)", "DO, 99th pct. (% sat.)",
             "BOD/COD within-run SD", "pH outside 6–10.5 (% rows)", "Negative values (% rows)", "Rows removed (%)"],
            rows, "Saturation from the logged water temperature. The TimeVAE family is row-filtered for negative values "
                  "and pH outside 6.0–10.5, and the other generators are clipped to the training range, so the last "
                  "three columns are zero by construction.")


# ================================================================================================ gambar
def figures() -> dict:
    spec = importlib.util.spec_from_file_location("gbr", os.path.join(HERE, "buat_gambar_jwpe_2026-12-22.py"))
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    real_all = pd.concat([rc_ens.to_frame().T, g8], sort=False)
    p = g.semua(kin, real_all, lambda b: (None, REG[b.split(" vs ")[0]]))
    return {
        "F1": (p["workflow"], "Fig. 1. Workflow of the study. The 14 runs are split by leave-one-cultivation-out. In "
               "each fold the Gaussian copula and the first-order TimeVAE are trained separately, their synthetic logs "
               "are pooled in equal shares, and the pooled logs are evaluated for realism and for prediction with real "
               "plus synthetic training data. Operating inputs are replayed from the real training runs."),
        "F2": (p["cod"], "Fig. 2. Daily mean COD of the 14 runs. The black line is the daily mean COD, the blue line is "
               "the fit of Eq. (6), and the dashed line is the 350 mg/L discharge limit. The strips above each panel "
               "mark dosing sessions (N, NaHCO₃. A, algae. M, molasses), and the numbers are session counts. Runs K1, "
               "K10–K14 and K16 (blue titles) are recovering runs, and the other runs (orange titles) are "
               "non-recovering. The heavily dosed runs K11 and K14 and the almost undosed run K2 show the same overall "
               "decline."),
        "F3": (p["bench"], "Fig. 3. Comparison of the ensemble and seven individual generators under LOCO validation. "
               "(a) Discriminator ROC-AUC against ACF distance (mean of 5 seeds). The marker area is proportional to "
               "the 12-channel diversity, and the star marks the ensemble. (b) Number of comparisons in the regression "
               f"of operating inputs ({A['N_REG']} cells, seeds 0–4) that are better than, equal to or worse than "
               "untuned real-only training."),
        "F4": (p["heat"], "Fig. 4. Placebo-matched standardized dose effects for 12 sensors. (a) 1 h, (b) 3 h, (c) 6 h "
               "and (d) 12 h after the dose. Bold boxes mark the six physically expected pairs, and an asterisk marks "
               "Holm-adjusted p < 0.05 (algae on TDS at 1 h only). Water temperature and TDS rise 6–12 h after all dose "
               "types. The rows of NaHCO₃ and molasses are similar because the two are mostly dosed together."),
        "S1": (p["kin"], "Fig. S1. First-order COD kinetics of the 14 runs. (a) Rate constant k of each run (Eq. 6) with "
               "95% bootstrap confidence interval. The dashed line is the median. (b) COD removal against the first day "
               "on which the daily COD was at or below 350 mg/L. Run K5 never reached the limit and is plotted at "
               "«never»."),
        "S2": (p["dir"], "Fig. S2. Run-level standardized effects 6 h after a dose for the six expected pairs, by period "
               "(earlier runs K1–K9, later runs K10–K16). Vertical bars mark group medians, and triangles mark effects "
               "beyond ±6 clipped to the axis."),
    }


# ================================================================================================ isi & cek aturan
def isi(t: str) -> str:
    """ganti {KUNCI} dengan angka, kecuali di dalam $...$ (kurung kurawal LaTeX)."""
    bag = re.split(r"(\$[^$]*\$)", t)
    return "".join(b if b.startswith("$") else re.sub(r"\{([A-Z_0-9]+)\}", lambda m: A[m.group(1)], b) for b in bag)


ATURAN = [(r";", "titik koma"), (r"(?<!\d):\s", "titik dua"), ("—", "em dash"),
          (r"(?:^|\.\s)(?:To|For|With|By)\s", "pembuka To/For/With/By"),
          (r",\s+\w+ing\b(?! (?:to|on|of|in))", "ekor , verb-ing (periksa)"),
          (r"\bnot \w+ but\b", "not X but Y"), (r"[A-Za-z]_[A-Za-z]", "garis bawah literal"),
          (r"modelled|labelled|favour|neighbour|towards", "ejaan British"),
          (r"First-Order|FO-TimeVAE|\+ First", "istilah lama")]
PENGECUALIAN_ING = {"including", "during", "according", "following", "remaining", "using", "regarding"}


def cek_aturan(verbose=True) -> int:
    n = 0
    teks = [("ABSTRAK", ABSTRAK)] + [(j, t) for j, t in BAGIAN if j in ("P", "H1", "H2")]
    for j, t in teks:
        s = re.sub(r"\$[^$]*\$", "MATH", isi(t))
        for pola, nama in ATURAN:
            for m in re.finditer(pola, s):
                if nama.startswith("ekor"):
                    w = m.group(0).split()[-1].lower()
                    if w in PENGECUALIAN_ING or w.endswith("thing") or w in {"spring", "string", "ring"}:
                        continue
                n += 1
                if verbose:
                    print(f"  [{nama}] {j}: ...{s[max(0, m.start() - 50):m.end() + 30]}...")
    for h in HIGHLIGHTS:
        assert len(isi(h)) <= 85, (len(isi(h)), isi(h))
    return n


def main():
    print("Jalan:", JALAN, "|", JUDUL)
    nk = len(re.sub(r"\$[^$]*\$", "x", isi(ABSTRAK)).split())
    print("abstrak", nk, "kata")
    pend = [k for k, v in A.items() if "PENDING" in str(v)]
    print("kunci PENDING:", pend)
    print("pelanggaran aturan:", cek_aturan())
    return 0


if __name__ == "__main__":
    main()

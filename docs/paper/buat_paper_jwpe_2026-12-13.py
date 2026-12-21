"""Naskah revisi untuk Journal of Water Process Engineering (JWPE), 13 Des 2026.

Menjawab review pembimbing (Irfan, 13 Des 2026; Raymond-20261213T142058Z-1-001/) dan saran jurnal (A1 JWPE):
format Elsevier satu kolom, spasi ganda, nomor baris; Highlights (<= 85 karakter), abstrak <= 250 kata, kata kunci;
bagian bernomor (1. ... 4.); deklarasi (CRediT, konflik kepentingan, ketersediaan data, penggunaan AI generatif).

Semua angka hasil dibaca dari CSV (augmentasi_rlhf/outputs/...; analisis baru: outputs/revisi_jwpe_2026-12-13/ dari
augmentasi_rlhf/revisi_jwpe_2026-12-13.py dan revisi_jwpe_ablation_2026-12-13.py). Angka tabel penyaringan hukum
(Tabel 2) sama dgn buat_paper_lengkap_2026-12-11.py (dicocokkan 11 Des dgn generative_baseline/outputs/analisis_hukum/).
Butir bertanda [TBC] menunggu data/konfirmasi tim (sumber POME, faktor pengenceran, merek sensor, daya lampu/aerator).

    python buat_paper_jwpe_2026-12-13.py   -> JWPE_Manuscript_2026-12-13.docx (+ gambar/jwpe_*.png)
"""
from __future__ import annotations

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402,F401
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, "..", "..", "augmentasi_rlhf", "outputs")
R = os.path.join(O, "revisi_jwpe_2026-12-13")
EDA = os.path.join(O, "eda_pola_dosis_2026-12-09")
FIG = os.path.join(HERE, "gambar")
OUT = os.path.join(HERE, "JWPE_Manuscript_2026-12-13.docx")
csv = lambda *p: pd.read_csv(os.path.join(*p))  # noqa: E731

# ------------------------------------------------------------------------------------------------ angka dari CSV
A: dict[str, str] = {}
kin = csv(R, "kinetika_per_run.csv")
ops = csv(R, "operasi_per_run.csv")
A["K_MED"] = f"{kin.k.median():.2f}"
A["K_Q1"], A["K_Q3"] = f"{kin.k.quantile(.25):.2f}", f"{kin.k.quantile(.75):.2f}"
A["K_MIN"], A["K_MAX"] = f"{kin.k.min():.2f}", f"{kin.k.max():.2f}"
A["THALF_MED"] = f"{np.log(2) / kin.k.median():.1f}"
A["F_MED"] = f"{kin.f.median():.2f}"
A["EFF_MED"] = f"{kin.efisiensi_akhir.median():.0f}"
A["EFF_MIN"], A["EFF_MAX"] = f"{kin.efisiensi_akhir.min():.0f}", f"{kin.efisiensi_akhir.max():.0f}"
A["EFFMAX_MED"] = f"{kin.efisiensi_maks.median():.0f}"
A["COD0_MED"] = f"{kin.cod0.median():,.0f}"
A["COD0_MIN"], A["COD0_MAX"] = f"{kin.cod0.min():,.0f}", f"{kin.cod0.max():,.0f}"
A["R2_MED"] = f"{kin.r2.median():.2f}"
A["R2_LOW"] = ", ".join(f"K{int(r.kultur)} ({r.r2:.2f})" for r in kin[kin.r2 < 0.8].itertuples())
A["RATE_MED"] = f"{kin.laju_awal_mg_L_hari.median():.0f}"
for reg, key in [("recovering", "REC"), ("non-recovering", "NON")]:
    A[f"K_{key}"] = f"{kin[kin.regime == reg].k.median():.2f}"
A["NRUN_350"] = str(int(kin.hari_pertama_350.notna().sum()))
A["DAY_350"] = f"{kin.hari_pertama_350.median():.0f}"
A["MARGIN_POS"] = str(int((kin.margin_akhir_lo > 0).sum()))
A["OPS_LAMP"] = f"{ops.jam_lampu_per_g_cod.median():.0f}"
A["OPS_AER"] = f"{ops.jam_aerasi_per_g_cod.median():.0f}"
A["OPS_LAMP_Q"] = f"{ops.jam_lampu_per_g_cod.quantile(.25):.0f}–{ops.jam_lampu_per_g_cod.quantile(.75):.0f}"
A["G_COD_MED"] = f"{ops.g_cod_tersisih.median():.1f}"

tb = csv(R, "trend_berpasangan.csv").set_index("banding")
r = tb.loc["orde1 vs median"]
A["NR_O1"], A["NR_MED"], A["NR_WIN"], A["NR_P"] = (f"{r.median_a:.3f}", f"{r.median_b:.3f}", str(int(r.n_a_lebih_baik)),
                                                   f"{r.p_wilcoxon:.2f}")
A["NR_MON"] = f"{tb.loc['monod vs median'].median_a:.3f}"
A["NR_MON_P"] = f"{tb.loc['monod vs median'].p_wilcoxon:.2f}"
A["NR_KS20"] = f"{tb.loc['monod_ks20 vs median'].median_a:.3f}"

g8 = csv(O, "ringkasan_8_generator_5seed_2026-12-09.csv").set_index("generator")
ab = csv(R, "ablation_berpasangan.csv").set_index("metrik")
k10 = csv(R, "keragaman_10_kanal.csv").set_index("generator")
A["AUC_M"], A["AUC_A"] = f"{ab.loc['auc_pembeda'].monod_mean:.2f}", f"{ab.loc['auc_pembeda'].ablation_mean:.2f}"
A["AUC_P"] = f"{ab.loc['auc_pembeda'].p_wilcoxon_exact:.2f}"
A["AUC_N"] = str(int(ab.loc["auc_pembeda"].n_seed_monod_lebih_tinggi))
A["ACF_N"] = str(int(ab.loc["jarak_acf"].n_seed_monod_lebih_tinggi))
A["ACF_P"] = f"{ab.loc['jarak_acf'].p_wilcoxon_exact:.3f}"
A["D60_M"], A["D60_A"] = f"{ab.loc['temporal_beda_bermakna'].monod_mean:.1f}", f"{ab.loc['temporal_beda_bermakna'].ablation_mean:.1f}"
A["D60_P"] = f"{ab.loc['temporal_beda_bermakna'].p_wilcoxon_exact:.3f}"
_ps = pd.read_csv(os.path.join(R, "ablation_per_seed.csv"), header=[0, 1], index_col=0)
_pv = pd.read_csv(os.path.join(R, "provenans_ringkas.csv")).set_index("kanal")
for _k, _n in [("COD", "COD"), ("DO", "DO"), ("TDS", "TDS"), ("pH", "PH"), ("Suhu air", "TW")]:
    A[f"PV_{_n}"] = f"{100 * _pv.median_porsi_sisa[_k]:.1f}"
    A[f"PVSAMA_{_n}"] = str(int(_pv.run_sama_ge_80pct[_k]))
_dp = pd.read_csv(os.path.join(R, "dosis_pompa_vs_lab.csv"))
_dl = _dp[_dp.lab_mL > 0]
A["DP_NRUN_LAB"] = str(_dp[_dp.lab_mL.notna()].run.nunique())
A["DP_COCOK"] = ", ".join(f"K{r}" for r, g in _dl.groupby("run") if (abs(g.rasio_pompa_lab - 1) <= 0.05).all())
A["D60_N"] = str(int((_ps["temporal_beda_bermakna"]["monodk"] < _ps["temporal_beda_bermakna"]["v5k5"]).sum()))
A["D60_TIE"] = str(int((_ps["temporal_beda_bermakna"]["monodk"] == _ps["temporal_beda_bermakna"]["v5k5"]).sum()))
A["DIV10_M"] = f"{100 * k10.loc['monodk', 'mean']:.0f}"
A["DIV10_STD"] = (f"{100 * k10.loc[['copula', 'timevae_polos', 'timegan', 'difusi'], 'mean'].min():.0f}–"
                  f"{100 * k10.loc[['copula', 'timevae_polos', 'timegan', 'difusi'], 'mean'].max():.0f}")

# ablation tanpa resampling residual (opsional: diisi bila evaluasinya sudah selesai)
NN = os.path.join(R, "ablation_tanpa_derau.csv")
nn_ok = os.path.exists(NN)
if nn_ok:
    nn = csv(NN).iloc[0]
    A["NN_AUC"], A["NN_ACF"], A["NN_D60"] = f"{nn.auc_pembeda:.2f}", f"{nn.jarak_acf:.2f}", f"{nn.temporal_beda_bermakna:.0f}"
    A["NN_DCR"], A["NN_DIV"] = f"{nn.dcr_rasio:.1f}", f"{100 * nn.keragaman_12_sensor:.0f}"
else:
    for k in ["NN_AUC", "NN_ACF", "NN_D60", "NN_DCR", "NN_DIV"]:
        A[k] = "(PENDING)"

# event study
uji = csv(EDA, "efek_dosis_ringkasan.csv")
sesi = csv(EDA, "sesi_dosis.csv")
log = csv(EDA, "efek_dosis_log_sesi.csv")
pakai = log[log.status == "dipakai"]
A["N_SESI"] = f"{len(sesi):,}"
A["N_NAH"], A["N_MOL"], A["N_ALG"] = [str(int((sesi.jenis == j).sum())) for j in ("nahco3", "molase", "alga")]
A["N_EVENT"] = f"{sesi.groupby(['kultur', 'i_mulai']).ngroups:,}"
A["N_PAKAI"] = str(len(pakai))
A["PCT_LAIN"] = f"{100 * pakai.dosis_lain_6j.mean():.0f}"
mol = sesi[sesi.jenis == "molase"].merge(sesi[sesi.jenis == "nahco3"], on=["kultur", "i_mulai"])
A["CODOSE"] = f"{100 * len(mol) / (sesi.jenis == 'molase').sum():.0f}"
top4 = sesi.kultur.value_counts().head(4)
A["TOP4"] = ", ".join(f"K{k}" for k in sorted(top4.index))
A["TOP4_PCT"] = f"{100 * top4.sum() / len(sesi):.0f}"
sig = uji[uji.bermakna]
A["N_SIG"], A["N_TEST"] = str(len(sig)), str(len(uji))
s1 = sig.iloc[0]
A["SIG1"] = (f"algae → TDS at {int(s1.horizon_jam)} h (+{s1.median_efek:.1f} mg/L, standardized effect "
             f"{s1.efek_baku:.2f}, Holm-adjusted p = {s1.p_holm:.3f})")
# realisme 5 seed ensemble Copula + First-Order TimeVAE (19 Des 2026)
rc_ens = csv(O, "realisme_campur_copula_5seed_2026-12-19.csv").set_index("generator").loc["campur_copula"]
A["ENS_AUC"] = f"{rc_ens.auc_pembeda:.2f}"
A["ENS_AUC_LO"], A["ENS_AUC_HI"] = f"{rc_ens.auc_pembeda_min:.2f}", f"{rc_ens.auc_pembeda_maks:.2f}"
A["ENS_DCR"] = f"{rc_ens.dcr_rasio:.1f}"
A["ENS_ACF"] = f"{rc_ens.jarak_acf:.2f}"
A["ENS_D60"] = f"{rc_ens.temporal_beda_bermakna:.1f}"
A["ENS_DIV12"] = f"{100 * rc_ens.keragaman_12_sensor:.0f}"

# prediksi treatment (5 model ML, LOCO 14 fold, seed 0-4 dirata-rata per fold; 20 Des) — 8 generator Tabel 5
TP_ALL = csv(O, "prediksi_treatment_b_2026-12-06_5seed_8gen_ringkasan.csv")
TP_ALL = TP_ALL[TP_ALL.varian == "lengkap"]
TP = TP_ALL[TP_ALL.generator.isin(["nyata", "campur_copula", "monodk", "copula"])]
_d = TP[(TP.target == "sesi") & (TP.tugas == "klasifikasi")].groupby("generator").median_auc
A["DET_REAL"] = f"{_d.min()['nyata']:.2f}–{_d.max()['nyata']:.2f}"
A["DET_ENS"] = f"{_d.min()['campur_copula']:.2f}–{_d.max()['campur_copula']:.2f}"
A["DET_MTV"] = f"{_d.min()['monodk']:.2f}–{_d.max()['monodk']:.2f}"
_c = TP[(TP.tugas == "klasifikasi") & (TP.model != "tebakan_patokan") & TP.generator.isin(["nyata", "campur_copula"])]
_cd = _c[_c.target.isin(["nahco3", "alga", "molase", "sesi"])]
_cs = _c[_c.target.isin(["aerasi_mati", "lampu_mati"])]
A["TP_AUC_LO"], A["TP_AUC_HI"] = f"{_cd.median_auc.min():.2f}", f"{_cd.median_auc.max():.2f}"
A["TP_SW_LO"], A["TP_SW_HI"] = f"{_cs.median_auc.min():.2f}", f"{_cs.median_auc.max():.2f}"
_r = TP[(TP.tugas == "regresi") & (TP.generator == "nyata")].set_index(["target", "model"]).median_rmse
_ml = _r.drop("tebakan_patokan", level="model").groupby(level="target").min()
A["TP_BASE_WIN"] = str(int((_r.xs("tebakan_patokan", level="model") <= _ml).sum()))

TB_ALL = csv(O, "prediksi_treatment_b_2026-12-06_5seed_8gen_banding.csv")
TB_ALL = TB_ALL[(TB_ALL.varian == "lengkap") & (TB_ALL.model != "tebakan_patokan")]
_LKB = {"rmse", "mse", "mae", "mape"}
def _tp_counts(banding_name):
    t = TB_ALL[TB_ALL.banding == banding_name]
    def _cnt(sub, lkb):
        sig = sub.p_holm < 0.05
        naik = sub.median_selisih > 0
        b = int((sig & (~naik if lkb else naik)).sum())
        w = int((sig & (naik if lkb else ~naik)).sum())
        return b, w, int((~sig).sum())
    kb = _cnt(t[t.tugas == "klasifikasi"], False)
    rb = [0, 0, 0]
    for met, tr in t[t.tugas == "regresi"].groupby("metrik"):
        x = _cnt(tr, met in _LKB)
        rb = [a + y for a, y in zip(rb, x)]
    return kb, tuple(rb)

_ens_k, _ens_r = _tp_counts("campur_copula vs nyata")
_cop_k, _cop_r = _tp_counts("copula vs nyata")
_mtv_k, _mtv_r = _tp_counts("monodk vs nyata")
_var_k, _var_r = _tp_counts("var vs nyata")
_ev_k, _ev_r = _tp_counts("campur_copula vs campur")
_em_k, _em_r = _tp_counts("campur_copula vs monodk")
_ec_k, _ec_r = _tp_counts("campur_copula vs copula")
A["ENS_K_UP"], A["ENS_K_DN"], A["ENS_K_EQ"] = map(str, _ens_k)
A["ENS_R_UP"], A["ENS_R_DN"], A["ENS_R_EQ"] = map(str, _ens_r)
A["COP_K_UP"], A["COP_R_UP"] = str(_cop_k[0]), str(_cop_r[0])
A["MTV_K_UP"], A["MTV_K_DN"], A["MTV_R_UP"] = str(_mtv_k[0]), str(_mtv_k[1]), str(_mtv_r[0])
A["VAR_R_UP"] = str(_var_r[0])
A["ENS_VS_MTV_R"] = str(_em_r[0])
A["ENS_VS_COP_R"], A["COP_VS_ENS_R"] = str(_ec_r[0]), str(_ec_r[1])
A["ENS_VS_VAR_R"] = str(_ev_r[0])
assert (TP[(TP.tugas == "regresi") & (TP.model != "tebakan_patokan") & TP.target.isin(["nahco3", "alga", "molase"])].median_r2 < 0).all(), "teks 'R² below zero' tidak berlaku"
data_t = csv(O, "prediksi_treatment_b_2026-12-06_bagian1_data.csv")
pct = 100 * data_t.n_sesi / data_t.n_sampel
A["DOSE_MED"], A["DOSE_MAX"] = f"{pct.median():.1f}", f"{pct.max():.0f}"
iso = csv(R, "es_terisolasi.csv")
i6 = iso[iso.horizon_jam == 6]
A["ISO_NSESI"] = f"{i6.n_sesi.min()}–{i6.n_sesi.max()}"
A["ISO_NRUN"] = f"{i6.n_run.min()}–{i6.n_run.max()}"
A["ISO_PMIN"] = f"{iso.p_holm.min():.2f}"
lp = csv(R, "es_lp.csv")
lps = lp[lp.p_holm < 0.05]
A["LP_NSIG"] = str(len(lps))
A["LP_NTEST"] = str(len(lp))
lpm = lp[(lp.horizon_jam == 6) & (lp.dosis == "molase") & (lp.sensor == "cod")].iloc[0]
A["LP_MOLCOD"] = f"{lpm.koef:+.1f} mg/L (95% CI {lpm.ci_lo:.1f} to {lpm.ci_hi:.1f})"
A["LP_MOLCOD_HI"] = f"{lpm.ci_hi:.0f}"
A["LP_MOLCOD_MDE"] = f"{lpm.mde:.0f}"
lpn = lp[(lp.horizon_jam == 6) & (lp.dosis == "nahco3") & (lp.sensor == "ph")].iloc[0]
A["LP_NAHPH"] = f"{lpn.koef:+.3f} (95% CI {lpn.ci_lo:.3f} to {lpn.ci_hi:.3f})"
A["LP_SIGTXT"] = "; ".join(f"{r.dosis.replace('molase', 'molasses').replace('alga', 'algae')} → "
                           f"{r.sensor.upper() if len(r.sensor) <= 3 else r.sensor} at {int(r.horizon_jam)} h "
                           f"({r.koef:+.2g} {'mg/L' if r.sensor in ('bod', 'do') else ''}, {r.koef_baku:+.2f} SD)" for r in lps.itertuples())
mde = csv(R, "es_mde_wilcoxon.csv")
m0 = mde[(mde.alpha == "tanpa_koreksi") & (mde.pasangan == "molase->cod")].iloc[0]
A["MDE_COD"], A["MDE_COD_SD"] = f"{m0.mde:.0f}", f"{m0.mde_baku:.1f}"
mp = mde[(mde.alpha == "tanpa_koreksi") & (mde.pasangan == "nahco3->ph")].iloc[0]
A["MDE_PH"] = f"{mp.mde:.2f}"
A["MDE_SD_RANGE"] = f"{mde[mde.alpha == 'tanpa_koreksi'].mde_baku.min():.1f}–{mde[mde.alpha == 'tanpa_koreksi'].mde_baku.max():.1f}"
# rancangan percobaan: jumlah run utk mendeteksi langkah COD 50 mg/L (uji run-level, 80 %, alfa 0,05)
sd_cod = m0.sd_efek_run
A["SD_COD_RUN"] = f"{sd_cod:.0f}"
A["N_RUN_50"] = f"{int(np.ceil(((1.96 + 0.84) * sd_cod / 50) ** 2 / 0.955))}"
loro = csv(R, "es_loro_ringkas.csv").set_index("pasangan")
A["LORO_PMIN"] = f"{loro.p_holm_min.min():.2f}"
A["LORO_RAWMIN"] = f"{loro.p_min.min():.3f}"
k3 = csv(R, "es_k3.csv").set_index("pasangan")
A["K3_COD"] = f"{k3.loc['molase->cod'].k3_efek:+,.0f}"
A["K3_P"] = f"{k3.loc['molase->cod'].p_holm:.2f}"
ko = csv(R, "kookurensi_aksi.csv").set_index("kelompok")
A["KO_LAMP"] = f"{ko.loc[['alga', 'molase', 'nahco3'], 'lampu'].min():.0f}–{ko.loc[['alga', 'molase', 'nahco3'], 'lampu'].max():.0f}"
A["KO_LAMP_P"] = f"{ko.loc['plasebo', 'lampu']:.0f}"
A["KO_AER"] = f"{ko.loc[['alga', 'molase', 'nahco3'], 'aerasi'].max():.1f}"
A["KO_AER_P"] = f"{ko.loc['plasebo', 'aerasi']:.1f}"
pm = csv(R, "pemulihan_od680.csv")
A["REC_LO"] = f"{pm[pm.label == 'recovering'].rasio_pulih.min():.2f}"
A["REC_HI"] = f"{pm[pm.label == 'recovering'].rasio_pulih.max():.2f}"
A["NON_LO"] = f"{pm[pm.label == 'non-recovering'].rasio_pulih.min():.2f}"
A["NON_HI"] = f"{pm[pm.label == 'non-recovering'].rasio_pulih.max():.2f}"
rl = csv(R, "run_lolos.csv").set_index("gen")
A["REJ_V5"] = f"{rl.loc['v5k5', 'persen_run_ditolak']:.1f}"

# VAR pada model tabular (pembimbing 14 Des: evaluasi ML saja, tanpa PETS/RLHF)
va = csv(O, "ml_loco_antar_seed_gen_var.csv")
A["VAR_LR_SIG"] = str(int(va[va.model == "LinearRegression"].n_seed_membaik_sig.sum()))
# campuran 50 % VAR + 50 % Monod-TimeVAE (ml_loco_campur.py, 5 seed)
cp = csv(O, "ml_loco_campur_2026-12-07_ringkasan.csv")
def _n(b, j, tanda):
    t = cp[(cp.banding == b) & (cp.jendela == j)]
    return int(((t.p_holm < 0.05) & (np.sign(t.median_selisih_persen) == tanda)).sum())
A["MIX_UP"] = str(_n("campur vs nyata", "semua", -1))
A["MIX_DN"] = str(_n("campur vs nyata", "semua", 1))
A["MIX_UP6"] = str(_n("campur vs nyata", "dosis_0_6j", -1))
_cv = cp[cp.banding == "campur vs var"]
A["MIX_VS_VAR"] = str(int((_cv.p_holm < 0.05).sum()))
A["MIX_VS_VAR_N"] = str(len(_cv))
_cl = cp[(cp.banding == "campur vs nyata") & (cp.model == "LinearRegression")]
A["MIX_LR"] = str(int(((_cl.p_holm < 0.05) & (_cl.median_selisih_persen < 0)).sum()))

# uji tanam (planted effect), sama dgn buat_paper_lengkap_2026-12-11.py
for lengan, kunci in [("nyata", "NYATA"), ("sint_gen", "GEN"), ("sint_polos", "POLOS")]:
    t = csv(O, f"uji_tanam_realistis_2026-11-18_{lengan}_ringkasan.csv")
    t = t[t.ditanam & (t.skenario != "tinggi_menetap")]
    g = t.groupby(["model", "skenario", "aksi", "fitur", "generasi"]).ditemukan.any().groupby("model").agg(["sum", "count"])
    A[f"T_HGB_{kunci}"], A[f"T_RF_{kunci}"] = str(int(g.loc["HGB", "sum"])), str(int(g.loc["RF", "sum"]))
    A["T_PAIRS"] = str(int(g.loc["HGB", "count"]))
tz = csv(O, "uji_tanam_realistis_2026-11-18_nyata_ringkasan.csv")
tz = tz[tz.ditanam & (tz.skenario != "tinggi_menetap")]
A["T_Z_MED"] = f"{tz.median_abs_z_tanam.median():.2f}"
A["T_Z_RANGE"] = f"{tz.median_abs_z_tanam.min():.2f}–{tz.median_abs_z_tanam.max():.1f}"

# baku mutu (sama dgn buat_paper_lengkap_2026-12-11.baku_mutu)
h = csv(EDA, "pola_harian.csv")
per = {k: g.sort_values("hari") for k, g in h.groupby("kultur")}
def hitung(f, ok):
    pertama = [g.hari[ok(g[f])].min() for g in per.values() if ok(g[f]).any()]
    akhir = sum(bool(ok(g[f].iloc[-1:]).iloc[0]) for g in per.values())
    return len(pertama), float(np.median(pertama)), akhir
BM = []
for f, nama, lim, ket in [("cod", "COD", 350, "Sensor series (tracks daily laboratory COD)"),
                          ("tss", "TSS", 250, "1.5 × turbidity; includes algal biomass")]:
    n, med, akhir = hitung(f, lambda v, lim=lim: v <= lim)
    BM.append([nama, f"≤ {lim} mg/L", f"{n}/14", f"{med:.0f}", f"{akhir}/14", ket])
    A[f"BM_{nama}_N"], A[f"BM_{nama}_DAY"], A[f"BM_{nama}_LAST"] = str(n), f"{med:.0f}", str(akhir)
n, med, akhir = hitung("ph", lambda v: v.between(6, 9))
A["PH_PCT"], A["PH_MED"] = f"{100 * h.ph.between(6, 9).mean():.0f}", f"{h.ph.median():.1f}"
BM.append(["pH", "6–9", f"{n}/14", f"{med:.0f}", f"{akhir}/14", f"Within range on {A['PH_PCT']}% of run-days"])
BM += [["BOD₅", "≤ 100 mg/L", "not assessed", "—", "—", "Fixed fraction of COD in the dataset"],
       ["Total nitrogen", "≤ 50 mg/L", "not assessed", "—", "—", "Not measured (only NH₃-N)"],
       ["Oil and grease", "≤ 25 mg/L", "not assessed", "—", "—", "Not measured"]]
A["COD_NEVER"] = ", ".join(f"K{k}" for k, g in per.items() if not (g.cod <= 350).any())

# ------------------------------------------------------------------------------------------------ teks
JUDUL = ("Copula + First-Order TimeVAE Ensemble: Synthetic Data Generation for Improving Treatment Prediction Models "
         "in Microalgae Cultivation Using POME-Based Media")

HIGHLIGHTS = [
    "50/50 Copula + First-Order TimeVAE ensemble generates 15-min POME microalgae logs",
    "Ensemble keeps near-real realism (AUC {ENS_AUC}, diversity {ENS_DIV12}%, DCR {ENS_DCR}×)",
    "Treatment regression improved in {ENS_R_UP}/125 LOCO comparisons (0 worse) vs real",
    "Only first-order COD decay passed physics screening (k {K_MED} d⁻¹, {EFF_MED}% rem.)",
    "Overlapping doses left R² < 0 and bounded 6-h molasses COD < {LP_MOLCOD_HI} mg/L",
]

ABSTRAK = (
    "Machine-learning models for predicting dosing and operating treatments in microalgal palm oil mill effluent (POME) "
    "cultivation are limited by small, sparse datasets. We develop a 50/50 Copula + First-Order TimeVAE ensemble to "
    "generate synthetic 15-min sensor-and-action logs for 14 laboratory Chlorella vulgaris photobioreactor runs "
    "(22,205 records, 12 sensors, 5 treatments). Screening ten candidate process laws showed that only first-order "
    "chemical oxygen demand (COD) decay was identifiable (median k = {K_MED} d⁻¹, {EFF_MED}% removal, {BM_COD_N}/14 "
    "runs below 350 mg/L by median day {BM_COD_DAY}); coupled laws were not testable because several channels track "
    "daily laboratory values and pump logs disagree with laboratory sheets. Using this first-order trend as a prior "
    "with conditional TimeVAE and 1-day residual resampling (First-Order TimeVAE) yielded realistic trajectories "
    "(classifier AUC {AUC_M} vs 0.88–1.00 for five standard generators), but improved only {MTV_R_UP}/125 treatment-"
    "regression comparisons under leak-free 14-fold leave-one-cultivation-out (LOCO) validation across five ML models. "
    "Pooling First-Order TimeVAE 50/50 with a Gaussian copula preserved near-real realism (AUC {ENS_AUC}, diversity "
    "{ENS_DIV12}%, {ENS_D60}/60 temporal deviations vs AUC 0.88 and 31.8/60 for copula alone) while improving "
    "{ENS_R_UP}/125 treatment-regression comparisons (0 worse) over real-only training. However, dose-volume R² "
    "remained negative and detection stayed near chance ({ENS_K_UP}/60): {PCT_LAIN}% of doses overlapped within 6 h, "
    "bounding the 6-h molasses COD response below {LP_MOLCOD_HI} mg/L. The ensemble effectively regularizes sparse "
    "treatment regression, while true dose-response prediction requires isolated-dose experiments."
)
KATA_KUNCI = ["Synthetic data generation", "Treatment prediction", "Copula + First-Order TimeVAE ensemble",
              "Microalgae", "Palm oil mill effluent", "First-order COD kinetics", "Data augmentation"]

# (jenis, isi). jenis: H1/H2/H3 judul, P paragraf, EQ persamaan, TAB kunci tabel, FIG kunci gambar, B butir
BAGIAN: list[tuple[str, str]] = [
    ("H1", "1. Introduction"),
    ("H2", "1.1. Microalgal treatment of palm oil mill effluent"),
    ("P", "Palm oil mill effluent (POME) carries a high organic load, and its chemical oxygen demand (COD) must be reduced "
          "before discharge. Microalgae grown on POME remove part of this load while producing biomass. Immobilized "
          "Nannochloropsis sp. removed up to 72% of COD from treated POME within 9 days [emparan2021], free and "
          "immobilized cells were compared for phycoremediation and biomass production in POME media [emparan2020], "
          "acclimatized Chlorella sorokiniana reached a specific growth rate of 0.57 d⁻¹ in 40% POME [khalid2018], and "
          "microalgae–fungal pellets removed 57% of COD in repeated batch treatment [mekpan2024]. Organic matter is "
          "removed jointly by algae and bacteria: the algae supply oxygen, and bacteria, or the algae themselves in "
          "mixotrophic mode, consume the carbon [casagli, manhaeghe]. Operators of such reactors adjust aeration and lamp "
          "output and add sodium bicarbonate (NaHCO₃), molasses or fresh inoculum when a culture appears weak; molasses "
          "can raise Chlorella biomass because it adds organic carbon [atia]. When and how much to dose is still decided "
          "by experience."),
    ("H2", "1.2. Sensor-based monitoring and dosing decision support"),
    ("P", "Low-cost online sensors for COD, total suspended solids (TSS), pH, dissolved oxygen (DO), total dissolved solids "
          "(TDS), ammonia (NH₃) and temperature make it possible to monitor microalgal treatment continuously and to "
          "build soft sensors and data-driven control [porras, syed, freitas]. Machine-learning soft sensors have "
          "estimated biological oxygen demand in industrial wastewater [hassnain], optimized microalgal biomass "
          "production on wastewater [singh], and supported algal treatment of pharmaceutical wastewater [phukan]. At the "
          "facility studied here, an earlier study predicted lamp intensity and aeration from hourly sensor data with "
          "R² of 0.99 and 0.96 [mirda]. A dosing recommender needs more than such regressions: it needs a model of how "
          "the reactor responds to a candidate dose on a run it has not seen, which machine-learning models can learn only "
          "if the data contain that response."),
    ("P", "The data are the bottleneck. After two runs are set aside (Section 2.1), 14 runs of 14–25 days remain. Doses are "
          "sparse: in the median run only {DOSE_MED}% of the 15-min intervals contain one (0–{DOSE_MAX}% across runs). "
          "Synthetic data have helped soft sensors in small-data settings [paepae, reggan, garcia, adlc], but for dosing "
          "decisions they are useful only if the generated runs respond to a dose as the reactor does."),
    ("H2", "1.3. Mechanistic knowledge and its identifiability"),
    ("P", "Mechanistic knowledge is the obvious way to keep generated runs plausible. A cultivation model would combine "
          "Monod-type substrate removal [monod, henze], growth limited by light and temperature [bechet, bernard], and "
          "balances for oxygen and nitrogen including free-ammonia inhibition [emerson, azov]. Such models are hard to "
          "identify from data. Outdoors, Monod, Haldane and exponential growth models fitted within a few percent of one "
          "another [taborda], Chlorella vulgaris models have needed stepwise fitting [kuhfuss] or response surfaces "
          "[pietri], and universal differential equations, which embed a neural network in the model, improve the fit "
          "but not identifiability [rackauckas]. Physics has been added to generators [prism] and to the evaluation of "
          "synthetic data [jia], and synthetic series are usually judged by training on synthetic and testing on real "
          "data (TSTR) [esteban]."),
    ("H2", "1.4. Research gap, questions and contributions"),
    ("P", "Studies that use synthetic data or physics-guided generators for bioprocess monitoring rarely test first "
          "which process laws routine photobioreactor logs actually support, or whether realism translates into better "
          "downstream treatment prediction. This matters for process engineering: imposing an unidentifiable law "
          "distorts generated trajectories, whereas an unrealistic statistical generator may improve regression scores "
          "solely by shrinking predictions. We therefore asked three questions. (RQ1) Which candidate process laws are "
          "supported by 14 POME photobioreactor logs and suitable as a kinetic prior for synthetic data generation? "
          "(RQ2) Can a 50/50 Copula + First-Order TimeVAE ensemble combine near-real trajectory realism with significant "
          "gains in downstream treatment prediction across five ML models under leak-free 14-fold LOCO, compared with "
          "seven individual generators? (RQ3) What limits treatment prediction on the present logs (including why dose-"
          "volume R² remains negative), and what dosing-experiment design is required to learn true causal dose responses?"),
    ("P", "The paper makes three contributions:"),
    ("B", "(1) A leak-free 50/50 Copula + First-Order TimeVAE ensemble for 15-min microalgal POME logs, benchmarked "
          "against seven individual generators and two ablations (no kinetic prior, no residual resampling) on both "
          "5-seed realism and 5-model treatment prediction (classification and regression)."),
    ("B", "(2) A reusable physics-screening protocol over ten candidate process laws, plus per-run first-order COD "
          "kinetics with uncertainty, removal efficiency and Indonesian discharge-standard compliance for Chlorella "
          "vulgaris on POME."),
    ("B", "(3) Quantitative bounds on the real dose effects (placebo-matched event study, isolated doses, local "
          "projections, minimum detectable effects and a planted-effect test) that explain the gap between regression "
          "regularization and causal dose-response learning, together with a concrete experimental design."),
    ("P", "All data come from one laboratory, and no dosing controller is trained here; limitations are discussed in "
          "Section 3.9."),

    ("H1", "2. Materials and methods"),
    ("H2", "2.1. Cultivation system and POME medium"),
    ("P", "Sixteen batch runs of Chlorella vulgaris (K1–K16) were carried out in a laboratory photobioreactor with "
          "artificial lighting (pulse-width-modulated lamp) and an aerator. According to the team's start recipe, each "
          "run started with 500 mL inoculum and 2000 mL POME (1850 mL sterilized POME and 150 mL from the mill's "
          "de-oiling pond), giving 2.5 L, supplemented with Bold's basal medium stock solutions, 7 g NaHCO₃ and 5 g "
          "molasses. Day-0 COD was {COD0_MED} mg/L (median; {COD0_MIN}–{COD0_MAX} mg/L), roughly an order of "
          "magnitude below typical raw POME, so the POME used had been diluted and/or partly treated in the mill's "
          "pond system before use. The exact source point and dilution factor of the POME stock were not recorded "
          "[TBC with the cultivation team]; all compliance statements below therefore refer to this diluted medium. "
          "During cultivation, NaHCO₃, molasses and fresh algae were dosed by pumps, and about 50 mL per day were "
          "withdrawn for laboratory analysis."),
    ("P", "K3 was excluded because it ended after 3.7 days following a molasses overdose, and K15 because it lasted "
          "1.9 days. Because K3 contains the only large dose response in the campaign, it is reinstated in a "
          "sensitivity analysis of the event study (Section 2.8). The remaining 14 runs give 22,205 records at 15-min "
          "resolution. Runs K1–K9 are referred to as earlier and K10–K16 as later runs (chronological order only)."),
    ("H2", "2.2. Measurements, data provenance and preprocessing"),
    ("P", "Table 1 lists the 12 state channels and 5 action channels and how each enters the dataset. The team supplied "
          "a per-minute file aggregated from logs recorded every few seconds; it has no missing minutes for the 14 runs. "
          "We aggregated it to 15-min bins (sensor values averaged, dose volumes summed); gaps of up to 1 h would have "
          "been interpolated linearly, but no 15-min bin was empty. No further outlier removal or drift correction was "
          "applied, so that the analysis sees what a monitoring system would see."),
    ("P", "Three provenance facts limit what the channels can show. First, BOD and TOC are fixed fractions of COD, and "
          "TSS equals 1.5 × turbidity, so they are not independent measurements. Second, the online COD, DO, TDS, pH and "
          "water-temperature series are anchored to the daily laboratory and hand-held (analog) readings supplied with "
          "the dataset: at the sampling times their values equal the laboratory values (within 1%) in all 14 runs, and "
          "a linear interpolation between the daily laboratory points leaves only {PV_COD}% of the variance of the "
          "hourly COD series unexplained ({PV_DO}% for DO, {PV_TDS}% for TDS, {PV_PH}% for pH and {PV_TW}% for water "
          "temperature; medians over runs). Sub-daily dynamics of these channels therefore carry little information "
          "beyond the daily laboratory values and are not treated as process evidence; NH₃, in-water light and the "
          "room sensors have no laboratory counterpart and could not be checked. Third, the dose volumes in the pump "
          "log disagree with the treatment volumes in the laboratory sheets: of the {DP_NRUN_LAB} runs whose sheets "
          "list volumes, only {DP_COCOK} agrees (in K1, 280 mL of molasses in the pump log against 3.5 mL in the "
          "sheet), and the later sheets record treatments as text. A dose is therefore treated only as present or "
          "absent. The instrument models and calibration records of the online probes were not part of the dataset "
          "release [TBC]."),
    ("TAB", "T1"),
    ("H2", "2.3. Recovery regime"),
    ("P", "Runs were labelled recovering (K1, K10–K14, K16) or non-recovering (K2, K4–K9) from their daily laboratory "
          "OD₆₈₀ (optical density at 680 nm) trajectories. All runs fall to a trough around days 3–5; recovering runs "
          "then rebound to a new plateau. Quantitatively, the ratio of the median OD₆₈₀ over the last three days to the "
          "minimum over days 2–6 is {REC_LO}–{REC_HI} for recovering and {NON_LO}–{NON_HI} for non-recovering runs, so "
          "a threshold of 1.3 reproduces the labels exactly. The labels nearly coincide with the earlier/later split "
          "(13 of 14 runs). The label is a final outcome: the generator uses it only for training runs (it imitates "
          "training runs), but the held-out evaluation of kinetic trends in Section 2.5 uses the held-out run's label "
          "to pick its regime trend, which leaks outcome information and favours the trend comparators equally."),
    ("H2", "2.4. Screening of candidate process laws"),
    ("P", "Table 2 lists the ten laws a cultivation model would normally contain, including mixotrophic growth "
          "[manhaeghe]. Laws involving a single quantity were checked directly on hourly data around dosing or "
          "switching events. Coupled laws were fitted with a hybrid ordinary differential equation (ODE) model whose "
          "states are biomass as OD₆₈₀ (X, AU), COD (S), total ammonia nitrogen (N) and DO (O):"),
    ("EQ", "dX/dt = (μ − k_d) X,   μ = μ_max · f_I(I_avg) · f_T(T) · N/(K_N + N) · K_iA/(K_iA + φN) · exp(tanh(NN))   (1)"),
    ("EQ", "dS/dt = −r_S,   r_S = k_S · S/(K_S + S) · O/(K_O + O)   (2)"),
    ("EQ", "dN/dt = −Y_N μ X − k_strip φ N   (3)"),
    ("EQ", "dO/dt = Y_O μ X − k_r X − Y_OS r_S + (k_La0 + k_La,a Q/Q_ref)(O_sat − O)   (4)"),
    ("P", "Here f_I is Steele's light function of the depth-averaged irradiance I_avg, f_T the cardinal temperature model "
          "with inflection (CTMI), φ the free-ammonia fraction [emerson], Q the aeration rate and k_La the oxygen "
          "transfer coefficient. NN is a 4–16–16–1 network of light, temperature, ammonia and pH whose last layer is "
          "initialized at zero, as in universal differential equations [rackauckas]. Doses enter as volume mixing in the "
          "reactor. The model was integrated by fourth-order Runge–Kutta with a 1-h step and trained with AdamW "
          "(learning rate 0.01, 300 epochs, 72-h windows); physical parameters were bounded between literature or "
          "data-derived limits (Table S1 lists all 20 parameters, bounds and sources)."),
    ("P", "A law was classified with a common rule. Supported: the predicted direction occurs in at least 80% of runs or "
          "events and the law beats a reference without the law (median trend or constant) on held-out runs, with "
          "parameters inside their bounds. Consistent in direction only: the direction criterion holds but the "
          "reference is not beaten. Not supported: the direction criterion fails, or the reference is as good as the "
          "law, on channels that are independent sub-daily measurements. Not testable: the law depends on a channel "
          "or input that Section 2.2 shows cannot resolve it. Separately, we asked whether the growth-limiting "
          "factors (light, temperature, pH and free ammonia [emerson, azov]) predict which runs recover better than a "
          "cohort baseline that separates earlier from later runs; 44 candidate predictors were tested with Holm "
          "[holm] and Benjamini–Hochberg [bh] corrections."),
    ("TAB", "T2"),
    ("H2", "2.5. COD kinetics"),
    ("P", "Three COD models were fitted to daily mean COD per regime, leaving one run out at a time:"),
    ("EQ", "Full Monod: dX/dt = (μ_max S/(K_s + S) − k_d) X,  dS/dt = −(μ_max/Y) S/(K_s + S) X,  COD = S + f COD₀   (5)"),
    ("P", "(i) with five free parameters (μ_max, K_s, Y, k_d, f), (ii) with K_s fixed at 20 mg/L, the activated-sludge "
          "value [henze], and (iii) first-order decay towards an inert fraction f:"),
    ("EQ", "COD(t) = COD₀ [f + (1 − f) exp(−k t)]   (6)"),
    ("P", "Eq. (6) is treated as an empirical, identifiable model rather than as a limit of Eq. (5) (Section 3.3). "
          "Identifiability was judged by how often a parameter ended on its bound. Accuracy is the normalized root mean "
          "square error, NRMSE = RMSE / SD of the held-out run's daily COD, compared with the median trend of the "
          "regime by a paired Wilcoxon signed-rank test over runs [wilcoxon]. For engineering use, Eq. (6) was also "
          "fitted to each run on its own (COD₀, k, f free; t = day + 0.5); 95% confidence intervals come from 1000 "
          "residual-bootstrap refits."),
    ("H2", "2.6. First-Order TimeVAE, Copula + First-Order TimeVAE ensemble, and comparison generators"),
    ("P", "First-Order TimeVAE represents each run as a trend plus a residual. COD follows Eq. (6)—the first-order "
          "limit of Monod kinetics when substrate concentration is well below K_s or biomass is approximately "
          "constant—with k and f drawn from "
          "the training runs of the fold, jittered (log k ~ N(0, 0.1²)) and clipped to the training range. BOD and TOC "
          "are computed from COD with the median training ratios, as in the dataset, and the other channels take the "
          "median trend of their regime. The residual is modelled by a conditional TimeVAE [desai, kingma] with 24-h "
          "windows (96 steps), 64 hidden units and an 8-dimensional latent space, conditioned at every step on "
          "hour-of-day encodings and the scaled actions; it was trained for 200 epochs on windows with stride 8 and "
          "sampled with latent scale 0.3. Generated windows overlap by half (stride 48) and are blended with Hann "
          "weights. Because the decoder output is smoother than the logs, sub-daily variation is added by resampling "
          "1-day blocks of real training residuals from the same run time (±2 days) and hour. Three synthetic runs are "
          "generated per training run. Rows with negative values or pH outside 6.0–10.5 are removed, and runs in which "
          "COD rises overall are discarded; this removed no whole run for First-Order TimeVAE and {REJ_V5}% for the ablation."),
    ("P", "To combine the distributional regularization of a statistical generator with the trajectory realism of "
          "First-Order TimeVAE, we also evaluate a 50/50 Copula + First-Order TimeVAE ensemble (Fig. 0): both generators are "
          "trained and sampled independently within each LOCO fold, and equal halves of their synthetic samples are "
          "pooled so the total synthetic sample size equals that of a single generator. Six generators serve as "
          "comparisons (Table S2 gives their settings). The main ablation is the same conditional "
          "TimeVAE with the median regime trend instead of Eq. (6). A second ablation removes the residual resampling "
          "from First-Order TimeVAE (seed 0). The standard generators are VAR(2) with ridge penalty and exogenous actions "
          "[lutkepohl], a Gaussian copula with empirical marginals and AR(1) scores [patki], plain TimeVAE [desai], "
          "TimeGAN [yoon] and a conditional denoising diffusion model (100 steps, 80 epochs) [ho], all on the same "
          "detrended, robust-scaled 15-min data with 96-step windows. Their outputs were clipped to the training range "
          "of each channel instead of row-filtered, which also removed no run. Every generator was retrained in each "
          "of the 14 leave-one-cultivation-out (LOCO) folds for seeds 0–4 using only the 13 training runs, and an "
          "automatic audit confirmed that no row from the held-out run reached the synthetic data. Generating one fold "
          "of First-Order TimeVAE took about 20 min on a CPU."),
    ("FIG", "F0"),
    ("H2", "2.7. Evaluation of synthetic data"),
    ("P", "Realism was scored in five ways. (a) Discriminability: a histogram gradient-boosting classifier separates real "
          "from synthetic 15-min rows (12 states, their 15-min changes and hour of day) under group cross-validation "
          "by run, giving a ROC-AUC (0.5 = indistinguishable). (b) Memorization: the distance to the closest record "
          "(DCR) from synthetic to real rows divided by the real-to-real nearest-neighbour distance [park]; values well "
          "above 1 indicate no copying. (c) Diversity: the between-run standard deviation of run means in synthetic "
          "data divided by that of the real runs, over 12 channels and over the 10 independent channels (without BOD "
          "and TOC). (d) Temporal structure: autocorrelation at lags of 1, 6, 12 and 24 h and the Ljung–Box Q(24) "
          "[ljungbox] compared per channel and run, giving 60 Wilcoxon tests with Holm correction. (e) First-Order TimeVAE "
          "and its ablation were compared per seed with exact Wilcoxon signed-rank tests (n = 5 seeds; the smallest "
          "attainable p is 0.0625, so the number of seeds favouring each model is also reported). For the 50/50 Copula + "
          "First-Order TimeVAE ensemble, each seed replicate combines 7 synthetic runs from Gaussian copula and 7 from "
          "First-Order TimeVAE (14 runs total, 1 per cultivation)."),
    ("P", "Usefulness was tested on treatment prediction from the sensors: from the 12 states 1 h before to 6 h after a "
          "15-min bin (actions excluded, 120 features), five standard machine-learning models with default settings "
          "(linear, ridge, Bayesian ridge, XGBoost and LightGBM regression; logistic, ridge, Gaussian naive Bayes, "
          "XGBoost and LightGBM classification) predicted whether NaHCO₃, algae, molasses or any dose was given and "
          "whether aeration or the lamp was off (ROC-AUC, PR-AUC; 60 comparisons), and the dose volume, aeration rate "
          "and lamp PWM (RMSE, MSE, MAE, R², and MAPE on non-zero bins; 125 comparisons). Models were trained under "
          "14-fold LOCO on real data alone or on real plus synthetic data (1:1 ratio, seeds 0–4 for all generators and "
          "the ensemble; per fold, results were averaged over the five seeds before testing). Folds were compared on the same model with paired Wilcoxon tests and Holm correction (p < 0.05)."),
    ("P", "Planted-effect test. To ask whether a known dose effect can be recovered at all, dose effects modelled on dose "
          "chemistry were added to the real runs: molasses raises COD (and BOD, TOC) and lowers DO, NaHCO₃ raises pH "
          "(saturating) and TDS, algae raise TSS, and every dose dilutes the reactor. Three magnitudes (molasses "
          "5,000–50,000 mg COD/L; NaHCO₃ 0.01–0.2 pH per mL/L; algae 500–8,000 mg TSS/L) were crossed with three decay "
          "half-lives (2 h, 12 h, persistent); eight scenarios were used. The planted effects had a median of "
          "{T_Z_MED} SD of the 15-min change (range {T_Z_RANGE}). Gradient-boosting and random-forest models were "
          "trained under LOCO on the planted real data, alone or with synthetic runs from a generator retrained on the "
          "planted data or from a generator without the effect, and rolled out with and without the dose. An effect "
          "counted as recovered when the planted effect was at least 0.25 SD, the model's effect was significant "
          "(Holm p < 0.05) and within a factor of two of the planted size, over {T_PAIRS} dose–sensor–period pairs."),
    ("H2", "2.8. Event study of real dose effects"),
    ("P", "Dose bins less than 30 min apart were merged into sessions. The response of a session at horizon h (1, 3, 6, "
          "12 h) is the value h hours after its start minus the mean over the preceding hour. Placebo windows were "
          "taken from the same run with no dose from 1 h before to 12 h after, matched on run day (±2 days) and hour "
          "(±1 h). The session effect is the response minus the median placebo response; effects were summarized per "
          "run, tested across runs with the Wilcoxon signed-rank test (Holm over the 12 sensors) and standardized by "
          "the placebo IQR/1.349. Air temperature and humidity outside the reactor serve as negative controls. Five "
          "extensions address the overlap of doses: (a) isolated sessions with no other dose of any type within ±6 h, "
          "with placebo matching relaxed to ±3 days and ±2 h; (b) local projections [jorda]: for each sensor and "
          "horizon, the response was regressed on indicators of the three dose types at once, the number of later "
          "doses of each type within the horizon, the change in lamp PWM and aeration, two daily harmonics, run day "
          "and its square, with run fixed effects and standard errors clustered by run (t distribution with 13 degrees "
          "of freedom, because few clusters make cluster-robust errors optimistic [cameron]); (c) minimum detectable "
          "effects (MDE) at 80% power and α = 0.05, from the local-projection standard errors (MDE = (t₀.₉₇₅ + t₀.₈₀) "
          "× SE) and, for the run-level test, from the between-run SD of effects; (d) leave-one-run-out repetitions and "
          "removal of the four most heavily dosed runs; and (e) reinstatement of K3. Finally, the share of sessions "
          "with a lamp PWM change (> 5 points) or an aerator switch within ±1 h was compared with that of placebo "
          "windows."),
    ("H2", "2.9. Effluent quality and operating intensity"),
    ("P", "Daily mean concentrations were compared with the Indonesian discharge standard for palm oil mills [permenlh]. "
          "The comparison uses concentrations only; the regulation also limits loads per tonne of product, which do "
          "not apply to a laboratory reactor. Lamp use was expressed as full-power-equivalent hours (PWM-weighted) and "
          "aeration as hours on, per gram of COD removed (2.5 L × (COD₀ − COD_min)). Electrical ratings of the lamp "
          "and aerator were not recorded [TBC], so energy per kilogram of COD is given as a formula of these hours."),

    ("H1", "3. Results and discussion"),
    ("H2", "3.1. COD removal kinetics and process performance"),
    ("P", "COD fell in all 14 runs (Fig. 1). Fitted to each run, Eq. (6) gave a median rate constant of {K_MED} d⁻¹ "
          "(interquartile range {K_Q1}–{K_Q3}; range {K_MIN}–{K_MAX}), a half-life of {THALF_MED} days and an inert "
          "fraction of {F_MED} (Table 3, Fig. 2). Recovering and non-recovering runs had similar constants (median "
          "{K_REC} and {K_NON} d⁻¹). The fit was good in most runs (median R² {R2_MED}) but poor in {R2_LOW}, where COD "
          "started low (K1) or stalled (K5). COD removal from day 0 to the last day was {EFF_MED}% (median; "
          "{EFF_MIN}–{EFF_MAX}%), and the mean removal rate over the first eight days was {RATE_MED} mg L⁻¹ d⁻¹. These "
          "values are in the range reported for microalgal POME treatment (72% COD removal in 9 days with immobilized "
          "cells [emparan2021]; 57% with microalgae–fungal pellets [mekpan2024]), although direct comparison is limited "
          "by different dilutions and pre-treatment. Heavily dosed runs (K11, K14) and the almost undosed K2 show the "
          "same overall decline (Fig. 1), which anticipates the event-study result in Section 3.6."),
    ("FIG", "F1"),
    ("FIG", "F2"),
    ("TAB", "T3"),
    ("P", "COD fell below 350 mg/L in {BM_COD_N} of 14 runs, at a median of day {BM_COD_DAY}; {BM_COD_LAST} runs were "
          "still below the limit on their last day, and the lower 95% bound of the final-day margin was positive in "
          "{MARGIN_POS} runs (Table 3). Only {COD_NEVER} never reached the limit. The other parameters tell a different "
          "story (Table 4). TSS met its limit in only {BM_TSS_N} runs because it is estimated from turbidity and "
          "includes the algal biomass, which would be harvested before discharge. pH was within 6–9 on only "
          "{PH_PCT}% of run-days (median {PH_MED}), raised by photosynthesis and bicarbonate dosing. BOD₅ is not "
          "assessed because it is a fixed fraction of COD in the dataset, and total nitrogen (limit 50 mg/L) and oil "
          "and grease were not measured. The diluted POME medium thus reaches the COD standard in about a week, but "
          "the effluent would still need biomass separation and pH correction."),
    ("P", "Per gram of COD removed, the runs used a median of {OPS_LAMP} full-power lamp hours (IQR {OPS_LAMP_Q}) and "
          "{OPS_AER} aeration hours (Table S3). For lamp and aerator ratings P_L and P_A (W), the specific energy is "
          "E = {OPS_LAMP}·P_L + {OPS_AER}·P_A Wh per g COD, i.e. kWh per kg COD numerically. Because the aerator ran "
          "almost continuously and switching it changed DO by only 0.05 mg/L (Table 2), and the lamp ran near full power "
          "throughout, both are candidates for energy savings that the present logs cannot evaluate."),
    ("H2", "3.2. Which laws the logs support"),
    ("P", "Under the common rule, no law was fully supported (Table 2). COD removal was consistent in direction (COD fell "
          "in 14/14 runs), but its held-out accuracy did not beat the regime median (Section 3.3), and a Spearman "
          "correlation of 0.79 with the Monod term says little, because almost any decreasing function correlates "
          "with a COD series that declines in every run. Carbonate buffering moved pH in the expected direction but by "
          "a median of +0.005. Temperature was not limiting (CTMI factor 0.86–1.00)."),
    ("P", "The laws that couple several quantities fall into the not-testable class rather than being refuted. A 280-mL "
          "molasses dose in the pump log should have raised COD by about 343 mg/L, yet COD rose by 2 mg/L; with the "
          "3.5 mL recorded in the laboratory sheet the expected rise is about 7 mg/L, below the sensor's natural "
          "variation. The ODE needed only 0.02 g O₂ per g COD removed, where stoichiometry implies about 0.33, and DO "
          "ranged from 33% to 129% of saturation with a 0.05 mg/L response to aerator switching; with DO and COD levels "
          "that follow daily laboratory points, sub-daily oxygen balances cannot be evaluated, and supersaturation from "
          "photosynthesis or probe fouling are further possible causes. A constant predicted NH₃ as well as the "
          "nitrogen model. Five runs grew although the in-water light sensor read only 0.16 µmol m⁻² s⁻¹, far below the "
          "compensation point; this points to sensor placement or calibration (or to mixotrophic growth) rather than "
          "to a failure of light limitation. For recovery, the cohort baseline classified 13 of 14 runs correctly, and "
          "none of the 44 growth-limitation predictors survived either Holm or Benjamini–Hochberg correction. Physics "
          "therefore enters the generator only through the COD trend."),
    ("H2", "3.3. Identifiable form of the COD trend"),
    ("P", "Full Monod could not be identified. In 85.7% of the leave-one-out fits K_s ended on a bound in both regimes, "
          "at 1 mg/L for recovering runs (a zero-order regime) and at 20,000 mg/L for the others, and k_d sat on its "
          "lower bound in every recovering fit. Fixing K_s at 20 mg/L did not help (held-out NRMSE {NR_KS20}). Because "
          "the recovering fits sit in the zero-order rather than the large-K_s limit, Eq. (6) is not a limit of the "
          "fitted Monod model; it is an empirical model that never touched a bound. Its held-out NRMSE ({NR_O1}) was "
          "close to that of full Monod ({NR_MON}) and of the regime median ({NR_MED}); it beat the median in "
          "{NR_WIN} of 14 runs, and the paired test found no difference (p = {NR_P}; Monod vs median p = {NR_MON_P}). "
          "Quantitatively, the kinetic trend is thus equivalent to the empirical median trend; it was kept for its "
          "stable, interpretable parameters (Table 3). TSS received no kinetic trend, since neither Monod (NRMSE 1.174) "
          "nor first-order decay (0.996) beat the median (0.911)."),
    ("H2", "3.4. Realism of the synthetic data"),
    ("P", "Table 5 and Fig. 3 show First-Order TimeVAE, its ablation, and the 50/50 Copula + First-Order TimeVAE "
          "ensemble well apart from the five standard generators. The classifier separated First-Order TimeVAE from "
          "real data with an AUC of {AUC_M} (0.54–0.64 across seeds), against 0.88 for the copula, 0.94 for VAR, "
          "0.99 for TimeGAN and 1.00 for plain TimeVAE and diffusion. The 50/50 Copula + First-Order TimeVAE ensemble "
          "kept near-real realism: its AUC dropped from 0.88 (copula alone) to {ENS_AUC} ({ENS_AUC_LO}–{ENS_AUC_HI}), "
          "its temporal deviations fell by half from 31.8 to {ENS_D60} of 60 tests (ACF distance {ENS_ACF} vs 0.22), "
          "its 12-channel diversity rose from 62% to {ENS_DIV12}%, and its DCR of {ENS_DCR}× confirms no copying of "
          "individual rows. First-Order TimeVAE alone differed in {D60_M} of 60 temporal tests, kept {DIV10_M}% of "
          "the between-run diversity over the 10 independent channels ({DIV10_STD}% for diffusion, TimeGAN, copula "
          "and plain TimeVAE), and had a DCR of 10.1×."),
    ("P", "Against the ablation, the kinetic prior brought no measurable gain (Table 6). The ablation had a slightly "
          "lower AUC ({AUC_A} vs {AUC_M}; First-Order TimeVAE higher in {AUC_N} of 5 seeds, p = {AUC_P}) and a lower ACF "
          "distance in all 5 seeds (p = {ACF_P}, the smallest attainable), while First-Order TimeVAE had fewer temporal "
          "deviations ({D60_M} vs {D60_A}; fewer in {D60_N} of 5 seeds, {D60_TIE} tie, p = {D60_P}). First-Order TimeVAE is therefore "
          "statistically equivalent to its ablation; the prior shapes the COD trajectory (by construction) but does "
          "not make the data more realistic overall. Nearly all of the realism of both models comes from the resampled "
          "real residuals: without resampling, First-Order TimeVAE reached an AUC of {NN_AUC}, an ACF distance of {NN_ACF} and "
          "{NN_D60} temporal deviations (seed 0, Table 6), as detectable as plain TimeVAE, while between-run diversity "
          "({NN_DIV}%) and DCR ({NN_DCR}×) were unchanged. The decoder therefore reproduces the slow, between-run "
          "structure (trend and level), and the sub-daily texture that makes the runs hard to detect is borrowed from "
          "real data. The DCR is computed on rows; because whole 1-day residual blocks are reused, it does not exclude "
          "copying of residual blocks, so the low AUC of the resampling models should be read as a property of the "
          "real residuals rather than as a capability of the generator. Agreement with descriptive post-dose patterns is "
          "reported in Table S4 for completeness only."),
    ("FIG", "F3"),
    ("TAB", "T5"),
    ("H2", "3.5. Effect on treatment prediction"),
    ("P", "Dose detection from the sensors remained near chance for all generators (Table 5, Table S8 and Table S9): across the "
          "five classifiers, dosing sessions were detected with a median ROC-AUC of {DET_REAL} from real data alone, "
          "{DET_ENS} with the Copula + First-Order TimeVAE ensemble, and {DET_MTV} with First-Order TimeVAE alone; "
          "the four dose targets gave {TP_AUC_LO}–{TP_AUC_HI} (aeration or lamp off: {TP_SW_LO}–{TP_SW_HI}). Only "
          "{ENS_K_UP} of 60 classification comparisons improved significantly for the ensemble ({ENS_K_DN} worse), "
          "{COP_K_UP} for copula alone, and {MTV_K_UP} for First-Order TimeVAE alone ({MTV_K_DN} worse)."),
    ("P", "On continuous treatment regression (125 target–model–metric comparisons, seeds 0–4), the Copula + First-Order "
          "TimeVAE ensemble improved {ENS_R_UP} comparisons with {ENS_R_DN} worse relative to real-only training on the "
          "same model, outperforming First-Order TimeVAE alone ({MTV_R_UP} improved; {ENS_VS_MTV_R} of 125 better in "
          "direct paired testing) and VAR ({VAR_R_UP} improved). Gaussian copula alone improved a similar number of regression cells ({COP_R_UP}/125) and was better "
          "than the ensemble in {COP_VS_ENS_R} of 125 direct paired comparisons ({ENS_VS_COP_R} the other way), "
          "but from substantially less realistic trajectories (AUC 0.88, 31.8 temporal deviations, 62% diversity); "
          "the 50/50 ensemble kept a comparable regression gain while restoring realism close to First-Order "
          "TimeVAE (AUC {ENS_AUC}). Crucially, a zero or median guess remained at least as accurate as the best "
          "regression model for {TP_BASE_WIN} of 5 continuous targets, and dose-volume R² stayed negative for every "
          "model and generator (Table S9). The regression improvements therefore reflect regularization—damping "
          "extreme predictions on sparse dosing targets—rather than learned causal dose responses."),
    ("H2", "3.6. Dose effects in the real logs"),
    ("P", "The logs contain {N_SESI} dose sessions ({N_NAH} NaHCO₃, {N_MOL} molasses, {N_ALG} algae), but doses are often "
          "given together, so they collapse into {N_EVENT} distinct events; {CODOSE}% of molasses sessions start in the "
          "same bin as a NaHCO₃ dose, and four runs ({TOP4}) hold {TOP4_PCT}% of all sessions. Only {N_PAKAI} sessions "
          "could be matched to a placebo window, and {PCT_LAIN}% of those were followed by another dose within 6 h. "
          "NH₃, TDS and pH vary far more between runs than within them (between-to-within SD ratios of 5.66, 4.01 and "
          "1.76, against 0.51 for COD)."),
    ("P", "One of the {N_TEST} dose–sensor–horizon tests was significant after Holm correction: {SIG1} (Fig. 4). None "
          "of the six physically expected pairs reached significance, and only 46–62% of runs moved in the expected "
          "direction (Table 8). The three molasses pairs amount to a single test, because BOD and TOC are proportional "
          "to COD. Water temperature and TDS rose 6–12 h after every type of dose (standardized effects 0.51–0.67 and "
          "0.89). Lamp changes occurred within ±1 h of {KO_LAMP}% of sessions against {KO_LAMP_P}% of placebo windows, "
          "and aerator switches within ±1 h of at most {KO_AER}% against {KO_AER_P}%, so these rises are not explained "
          "by lamp or aeration actions; handling during dosing and sampling (opening the reactor, adding liquid at room "
          "temperature) remains a plausible but unverified cause."),
    ("P", "Isolated sessions were rare: {ISO_NSESI} sessions in {ISO_NRUN} runs per expected pair at 6 h, and none of the "
          "24 isolated pair–horizon tests was significant (smallest Holm-adjusted p = {ISO_PMIN}). The local "
          "projections, which use all sessions while adjusting for co-dosing, later doses, lamp and aeration, found "
          "{LP_NSIG} of {LP_NTEST} coefficients significant after Holm correction: {LP_SIGTXT}. Both are below 0.1 SD; the DO decrease has the sign expected from respiration of added carbon, and the BOD coefficient is not matched by COD, of which BOD is a run-specific fixed fraction, so we do not interpret either as a usable dose effect. "
          "For the expected pairs they turn \"not significant\" into bounds: the 6-h response of COD to a molasses "
          "session was {LP_MOLCOD} with an MDE of {LP_MOLCOD_MDE} mg/L, which rules out the +343 mg/L implied by the "
          "pump log but not the +7 mg/L implied by the laboratory sheet, and the 6-h pH response to NaHCO₃ was "
          "{LP_NAHPH}. The run-level test is far less sensitive: its MDE for molasses → COD at 6 h is {MDE_COD} mg/L "
          "({MDE_COD_SD} placebo SD; {MDE_SD_RANGE} SD across the six pairs). No pair became significant when any "
          "single run was left out (smallest Holm-adjusted p = {LORO_PMIN}) or when K10, K11, K12 and K14 were removed "
          "together. Reinstating K3 shows the only large response in the campaign, a 6-h COD effect of {K3_COD} mg/L "
          "after its molasses overdose, but the pooled test stays non-significant (Holm p = {K3_P}). The COD channel "
          "can therefore register a large molasses addition; the routine doses were small, overlapping, or both."),
    ("P", "The later runs (K10–K16, n = 6) had the expected sign at 6 h in 67–83% of runs for all six pairs (Fig. 5), "
          "unlike the earlier runs, but the effects were small and not significant (p > 0.2), and the two periods also "
          "differ in dosing frequency and growth. We treat this as a hypothesis for designed experiments, not as a "
          "finding."),
    ("FIG", "F4"),
    ("TAB", "T8"),
    ("H2", "3.7. Can a known dose effect be recovered?"),
    ("P", "In the planted-effect test (Table 9), a gradient-boosting model trained on real data alone recovered "
          "{T_HGB_NYATA} of {T_PAIRS} planted pairs. Adding synthetic runs from a TimeVAE retrained on the planted data "
          "gave {T_HGB_GEN}, and adding synthetic runs without the effect gave {T_HGB_POLOS} (random forest: "
          "{T_RF_NYATA}, {T_RF_GEN} and {T_RF_POLOS}). Even with the effect known to be present, only about 15% of "
          "pairs were recovered from real data, consistent with the MDEs above: effects of a few tenths of an SD per "
          "15-min step are not learnable from 14 runs with overlapping doses. Synthetic data without the effect dilute "
          "it, and retraining the generator restores it only in part. This test used the ablation generator, which "
          "handles doses in the same way as First-Order TimeVAE."),
    ("H2", "3.8. Implications for synthetic data generation, treatment prediction, and experiment design"),
    ("P", "Compared with studies in which augmentation lowered soft-sensor RMSE by 21–63% [paepae, reggan] or in which a "
          "VAE was the best generator on 17 microalgal runs [garcia], our results show a sharp trade-off between "
          "realism and downstream utility when the target is treatment prediction. First-Order TimeVAE alone produced "
          "highly realistic logs (AUC {AUC_M}) but barely moved treatment regression ({MTV_R_UP}/125 improved), whereas "
          "Gaussian copula alone gave comparable regression gains ({COP_R_UP}/125) from unrealistic, low-diversity "
          "trajectories (AUC 0.88, 31.8 temporal deviations, 62% diversity). The 50/50 Copula + First-Order TimeVAE "
          "ensemble offers a compromise: it keeps a comparable treatment-regression benefit ({ENS_R_UP}/125 "
          "improved, {ENS_R_DN} worse) while restoring "
          "realism close to First-Order TimeVAE (AUC {ENS_AUC}, {ENS_D60}/60 temporal deviations, {ENS_DIV12}% diversity). "
          "At the same time, the negative dose-volume R² underscores why synthetic data for treatment prediction cannot "
          "create a causal dose signal that is absent from the real logs: soft sensors map concurrent signals, whereas "
          "accurate dosing prediction requires isolated, verified dose responses. Synthetic generators for bioprocess "
          "control should therefore be judged jointly on trajectory realism, downstream treatment prediction and "
          "placebo-checked dose responses."),
    ("P", "For operation, the logs support a simple monitoring rule: COD in this diluted POME follows first-order "
          "decay with k ≈ {K_MED} d⁻¹, so a run that has not fallen below 350 mg/L by about day 8 deviates from the "
          "typical trajectory and warrants inspection. For dose-response learning, the logs suggest a design: (i) one "
          "dose type at a time, with at least 6–12 h between doses and no concurrent lamp or aeration changes; (ii) "
          "randomized or staggered dose times and volumes so that doses are not confounded with run day or hour; "
          "(iii) dose volumes verified against laboratory sheets, and online COD, DO and TDS probes checked against "
          "standard methods (APHA) at several times per day rather than daily; and (iv) enough replication. With the "
          "observed between-run SD of molasses → COD effects ({SD_COD_RUN} mg/L), detecting a 50 mg/L step at 80% "
          "power in a run-level test would need about {N_RUN_50} runs with isolated doses; designed within-run "
          "replication with event-level analysis would need fewer. Such data would allow dose terms to be added to the "
          "generator and tested."),
    ("H2", "3.9. Limitations"),
    ("P", "All data come from one laboratory and one strain, with 14 runs. Three channels (BOD, TOC, TSS) are derived, and "
          "the COD, DO, TDS, pH and water-temperature series are anchored to daily laboratory readings, so sub-daily "
          "conclusions rest mainly on NH₃, light and the dose and action logs. Dose volumes are uncertain, which is why doses are binary. "
          "The source and dilution of the POME, the probe models and their calibration, and the electrical ratings of "
          "lamp and aerator were not documented [TBC]. The recovery label coincides with the cohort and leaks outcome "
          "information into the held-out trend comparison (Section 2.3). The paired comparison of generators has only "
          "five seeds, and the no-resampling ablation was run for one seed. The kinetic trend covers COD only. Usefulness was tested with "
          "standard machine-learning models only; no dosing controller or reinforcement-learning world model was "
          "trained, which is left for when designed dosing data are available."),

    ("H1", "4. Conclusions"),
    ("P", "We proposed and evaluated a 50/50 Copula + First-Order TimeVAE ensemble for generating synthetic 15-min "
          "microalgae–POME cultivation logs to augment treatment prediction models. Screening ten candidate process "
          "laws against 14 laboratory photobioreactor runs left one identifiable kinetic prior: first-order COD decay "
          "(median k {K_MED} d⁻¹, {EFF_MED}% removal, reaching the 350 mg/L discharge limit in {BM_COD_N}/14 runs by "
          "median day {BM_COD_DAY}), whereas coupled laws could not be tested due to daily laboratory anchoring and "
          "pump-log discrepancies. Under leak-free 14-fold LOCO validation, the 50/50 Copula + First-Order TimeVAE "
          "ensemble achieved the best balance between realism and downstream utility: it preserved near-real realism "
          "(AUC {ENS_AUC}, {ENS_D60}/60 temporal deviations, {ENS_DIV12}% diversity, DCR {ENS_DCR}×) while significantly "
          "improving {ENS_R_UP} of 125 treatment-regression comparisons (0 worse) over real-only training across five ML "
          "models—outperforming First-Order TimeVAE alone ({MTV_R_UP}/125) and VAR ({VAR_R_UP}/125) while avoiding the "
          "poor realism of Gaussian copula alone (AUC 0.88). Nevertheless, dose-volume R² remained negative and dose "
          "detection remained near chance because real dose effects are small, overlapping ({PCT_LAIN}% within 6 h) and "
          "below the campaign's minimum detectable effects. The ensemble thus serves as an effective, realistic "
          "regularizer for sparse treatment regression, while accurate causal dosing prediction awaits randomized, "
          "isolated-dose trials with verified volumes and sub-daily validated probes."),
]

DEKLARASI = [
    ("CRediT authorship contribution statement",
     "Raymond Julius Pardosi: Conceptualization, Methodology, Software, Formal analysis, Visualization, Writing – "
     "original draft. [Supervisor(s) and cultivation team: roles to be agreed, e.g. Supervision, Resources, Data "
     "curation, Writing – review & editing.]"),
    ("Declaration of competing interest",
     "The authors declare that they have no known competing financial interests or personal relationships that could "
     "have appeared to influence the work reported in this paper."),
    ("Data availability",
     "The analysis code and all result tables are available at [repository link, e.g. Zenodo DOI, to be added before "
     "submission]. The 15-min dataset of the 14 runs belongs to the cultivation laboratory and is deposited in the same "
     "repository with its permission [to be agreed; otherwise: available from the corresponding author on reasonable "
     "request]."),
    ("Declaration of generative AI and AI-assisted technologies in the manuscript preparation process",
     "During the preparation of this work the author used Claude (Anthropic) to help write analysis code and to edit "
     "the language of the manuscript. After using this tool, the author reviewed and edited the content as needed and "
     "takes full responsibility for the content of the published article."),
    ("Funding", "This research did not receive any specific grant from funding agencies in the public, commercial, or "
                "not-for-profit sectors."),
    ("Acknowledgements", "[To be completed: cultivation team, laboratory, permission to use the data.]"),
]

REF = {
    "emparan2021": "Q. Emparan, R. Harun, Y. Sing Jye, Efficiency of pollutants removal in treated palm oil mill effluent "
                   "(TPOME) using different concentrations of sodium alginate-immobilized Nannochloropsis sp. cells, Int. "
                   "J. Phytoremediation 23 (2021) 454–461. https://doi.org/10.1080/15226514.2020.1825327.",
    "emparan2020": "Q. Emparan, Y.S. Jye, M.K. Danquah, R. Harun, Cultivation of Nannochloropsis sp. microalgae in palm oil mill effluent (POME) "
                   "media for phycoremediation and biomass production: Effect of microalgae cells with and without beads, J. Water "
                   "Process Eng. 33 (2020) 101043. https://doi.org/10.1016/j.jwpe.2019.101043.",
    "khalid2018": "A.A.H. Khalid, Z. Yaakob, S.R.S. Abdullah, M.S. Takriff, Growth improvement and metabolic profiling of "
                  "native and commercial Chlorella sorokiniana strains acclimatized in recycled agricultural "
                  "wastewater, Bioresour. Technol. 247 (2018) 930–939. https://doi.org/10.1016/j.biortech.2017.09.195.",
    "mekpan2024": "W. Mekpan, B. Cheirsilp, W. Maneechote, S. Srinuanpan, Microalgae-fungal pellets as novel "
                  "dual-bioadsorbents for dye and their practical applications in bioremediation of palm oil mill "
                  "effluent, Bioresour. Technol. 413 (2024) 131519. https://doi.org/10.1016/j.biortech.2024.131519.",
    "casagli": "F. Casagli, G. Zuccaro, O. Bernard, J.-P. Steyer, E. Ficara, ALBA: A comprehensive growth model to optimize "
               "algae-bacteria wastewater treatment in raceway ponds, Water Res. 190 (2021) 116734. "
               "https://doi.org/10.1016/j.watres.2020.116734.",
    "manhaeghe": "D. Manhaeghe, T. Blomme, S.W.H. Van Hulle, D.P.L. Rousseau, Experimental assessment and mathematical "
                 "modelling of the growth of Chlorella vulgaris under photoautotrophic, heterotrophic and mixotrophic "
                 "conditions, Water Res. 184 (2020) 116152. https://doi.org/10.1016/j.watres.2020.116152.",
    "atia": "A.M. Atia, Y.M. Heikal, A.R. El-Rokh, E. Eltanahy, Valorization of sugar industry byproducts for "
            "cost-effective Chlorella vulgaris MU-22 production: assessment of bioactive extracts and biofertilizer "
            "potential on bell pepper (Capsicum annuum), BMC Plant Biol. 26 (2026) 1749. "
            "https://doi.org/10.1186/s12870-026-09964-y.",
    "porras": "L. Porras Reyes, I. Havlik, S. Beutel, Software sensors in the monitoring of microalgae cultivations, Rev. "
              "Environ. Sci. Biotechnol. 23 (2024) 67–92. https://doi.org/10.1007/s11157-023-09679-8.",
    "syed": "T. Syed, F. Krujatz, Y. Ihadjadene, G. Mühlstädt, H. Hamedi, J. Mädler, L. Urbas, A review on machine learning approaches "
            "for microalgae cultivation systems, Comput. Biol. Med. 172 (2024) 108248. https://doi.org/10.1016/j.compbiomed.2024.108248.",
    "freitas": "G.R. Freitas, S. Badenes, R. Oliveira, F.G. Martins, A review of intelligent modeling for microalgae "
               "systems: Integrating data mining, machine learning, and hybrid approaches, Processes 13 (2025) 2956. "
               "https://doi.org/10.3390/pr13092956.",
    "hassnain": "M. Hassnain, S.M.W. Lee, M.R. Azhar, Soft sensing of biological oxygen demand in industrial wastewater using machine "
                "learning models, J. Water Process Eng. 78 (2025) 108699. https://doi.org/10.1016/j.jwpe.2025.108699.",
    "singh": "V. Singh, M. Verma, M.S. Chivate, V. Mishra, Machine learning-based optimisation of microalgae biomass production by using "
             "wastewater, J. Environ. Chem. Eng. 11 (2023) 111387. https://doi.org/10.1016/j.jece.2023.111387.",
    "phukan": "D. Phukan, V. Kumar, Machine learning assisted algal bioprocess engineering framework for sustainable "
              "treatment and resource recovery from acetaminophen laden wastewater, J. Water Process Eng. (2026) 110647. "
              "https://doi.org/10.1016/j.jwpe.2026.110647. [complete volume]",
    "mirda": "I. Mirda, R. Sarno, A. Afriani, K.R. Sungkono, A. Faqih Septiyanto, T.C. Amri, S.-S. Lee, Machine learning prediction of "
             "light intensity and aeration treatment for microalgae-based POME remediation with edge inference evaluation, in: "
             "Proc. 2026 IEEE Int. Conf. Industry 4.0, Artif. Intell., Commun. Technol. (IAICT), 2026, pp. 603–608. "
             "https://doi.org/10.1109/IAICT71158.2026.11620915.",
    "chua": "K. Chua, R. Calandra, R. McAllister, S. Levine, Deep reinforcement learning in a handful of trials using "
            "probabilistic dynamics models, in: Adv. Neural Inf. Process. Syst. 31, 2018, pp. 4754–4765.",
    "christiano": "P.F. Christiano, J. Leike, T.B. Brown, M. Martic, S. Legg, D. Amodei, Deep reinforcement learning from "
                  "human preferences, in: Adv. Neural Inf. Process. Syst. 30, 2017, pp. 4299–4307.",
    "paepae": "T. Paepae, P.N. Bokoro, K. Kyamakya, Data augmentation for a virtual-sensor-based nitrogen and phosphorus "
              "monitoring, Sensors 23 (2023) 1061. https://doi.org/10.3390/s23031061.",
    "reggan": "Y. Wang, P. Yan, RegGAN: A virtual sample generative network for developing soft sensors with small data, "
              "ACS Omega 9 (2024) 5954–5965. https://doi.org/10.1021/acsomega.3c09762.",
    "garcia": "A. García-Domínguez, H.C. Correa-Aguado, C.E. Galván-Tejada, G.V. Cerrillo-Rojas, J.S. Ortiz-Letechipía, "
              "J.I. Galván-Tejada, Synthetic data generation for microalgal cultivation using variational autoencoders, "
              "GANs, and copula-based models: A case study on Nannochloropsis oculata, IEEE Access 13 (2025) "
              "216069–216084. https://doi.org/10.1109/ACCESS.2025.3642197.",
    "adlc": "D. Sunaryono, R. Sarno, S.I. Sabilla, R.A. Putri, T.C. Amri, I. Mirda, J. Siswantoro, Augmented Data Low Confidence (ADLC): "
            "A confidence-driven data augmentation framework with ensemble optimization for enhanced machine learning "
            "performance, IEEE Access 13 (2025) 201439–201459. https://doi.org/10.1109/ACCESS.2025.3636729.",
    "monod": "J. Monod, The growth of bacterial cultures, Annu. Rev. Microbiol. 3 (1949) 371–394.",
    "henze": "M. Henze, W. Gujer, T. Mino, M.C.M. van Loosdrecht (Eds.), Activated Sludge Models ASM1, ASM2, ASM2d and "
             "ASM3, IWA Scientific and Technical Report No. 9, IWA Publishing, London, 2000.",
    "bechet": "Q. Béchet, A. Shilton, B. Guieysse, Modeling the effects of light and temperature on algae growth: State of "
              "the art and critical assessment for productivity prediction during outdoor cultivation, Biotechnol. Adv. "
              "31 (2013) 1648–1663. https://doi.org/10.1016/j.biotechadv.2013.08.014.",
    "bernard": "O. Bernard, B. Rémond, Validation of a simple model accounting for light and temperature effect on "
               "microalgal growth, Bioresour. Technol. 123 (2012) 520–527. https://doi.org/10.1016/j.biortech.2012.07.022.",
    "emerson": "K. Emerson, R.C. Russo, R.E. Lund, R.V. Thurston, Aqueous ammonia equilibrium calculations: Effect of pH "
               "and temperature, J. Fish. Res. Board Can. 32 (1975) 2379–2383.",
    "azov": "Y. Azov, J.C. Goldman, Free ammonia inhibition of algal photosynthesis in intensive cultures, Appl. Environ. "
            "Microbiol. 43 (1982) 735–739.",
    "taborda": "T. Taborda, J.C.M. Pires, S.M. Badenes, F. Lemos, Comparing growth models dependent on irradiation and "
               "nutrient consumption on closed outdoor cultivations of Nannochloropsis sp., Bioengineering 12 (2025) 272. "
               "https://doi.org/10.3390/bioengineering12030272.",
    "kuhfuss": "F. Kuhfuß, V. Gassenmeier, S. Deppe, G. Ifrim, T. Hernández Rodríguez, B. Frahm, View on a mechanistic "
               "model of Chlorella vulgaris in incubated shake flasks, Bioprocess Biosyst. Eng. 45 (2022) 15–30. "
               "https://doi.org/10.1007/s00449-021-02627-2.",
    "pietri": "M. Pietri, T. Rodet, B. Le Pioufle, T. Nowak, M. Függer, S. Bensalem, Embedding response surfaces in "
              "kinetic models predicts microalgae growth across light and nutrient gradients, Bioresour. Technol. 461 "
              "(2026) 135364. https://doi.org/10.1016/j.biortech.2026.135364.",
    "rackauckas": "C. Rackauckas, Y. Ma, J. Martensen, C. Warner, K. Zubov, R. Supekar, D. Skinner, A. Ramadhan, A. Edelman, Universal "
                  "differential equations for scientific machine learning, arXiv preprint arXiv:2001.04385, 2020. "
                  "https://doi.org/10.48550/arXiv.2001.04385.",
    "prism": "K.R. Sungkono, B.L. Muna, R. Sarno, I. Mirda, A. Afriani, R.A. Putri, A.A. Sagran, Physics-informed cross-domain image "
             "synthesis for microalgae growth phase classification in turbid media, Ecol. Inform. 99 (2026) 104069. "
             "https://doi.org/10.1016/j.ecoinf.2026.104069.",
    "jia": "M. Jia, Q. Cheng, C. Tao, Y. Hu, Q. Hong, W. Cheng, Z. Liu, A physics-informed train on synthetic and test on real method "
           "for evaluating large language model-generated safety-critical traffic scenarios, Comput.-Aided Civ. Infrastruct. "
           "Eng. 40 (2025) 5153–5169. https://doi.org/10.1111/mice.70071.",
    "esteban": "C. Esteban, S.L. Hyland, G. Rätsch, Real-valued (medical) time series generation with recurrent "
               "conditional GANs, arXiv:1706.02633, 2017.",
    "holm": "S. Holm, A simple sequentially rejective multiple test procedure, Scand. J. Stat. 6 (1979) 65–70.",
    "bh": "Y. Benjamini, Y. Hochberg, Controlling the false discovery rate: A practical and powerful approach to multiple "
          "testing, J. R. Stat. Soc. Ser. B 57 (1995) 289–300.",
    "wilcoxon": "F. Wilcoxon, Individual comparisons by ranking methods, Biometrics Bull. 1 (1945) 80–83.",
    "desai": "A. Desai, C. Freeman, Z. Wang, I. Beaver, TimeVAE: A variational auto-encoder for multivariate time series "
             "generation, arXiv:2111.08095, 2021.",
    "kingma": "D.P. Kingma, M. Welling, Auto-encoding variational Bayes, in: Proc. Int. Conf. Learn. Represent. (ICLR), "
              "2014. arXiv:1312.6114.",
    "lutkepohl": "H. Lütkepohl, New Introduction to Multiple Time Series Analysis, Springer, Berlin, 2005.",
    "patki": "N. Patki, R. Wedge, K. Veeramachaneni, The synthetic data vault, in: Proc. IEEE Int. Conf. Data Sci. Adv. "
             "Anal. (DSAA), 2016, pp. 399–410. https://doi.org/10.1109/DSAA.2016.49.",
    "yoon": "J. Yoon, D. Jarrett, M. van der Schaar, Time-series generative adversarial networks, in: Adv. Neural Inf. "
            "Process. Syst. 32, 2019.",
    "ho": "J. Ho, A. Jain, P. Abbeel, Denoising diffusion probabilistic models, in: Adv. Neural Inf. Process. Syst. 33, "
          "2020, pp. 6840–6851.",
    "park": "N. Park, M. Mohammadi, K. Gorde, S. Jajodia, H. Park, Y. Kim, Data synthesis based on generative adversarial "
            "networks, Proc. VLDB Endow. 11 (2018) 1071–1083.",
    "ljungbox": "G.M. Ljung, G.E.P. Box, On a measure of lack of fit in time series models, Biometrika 65 (1978) 297–303.",
    "jorda": "Ò. Jordà, Estimation and inference of impulse responses by local projections, Am. Econ. Rev. 95 (2005) "
             "161–182.",
    "cameron": "A.C. Cameron, J.B. Gelbach, D.L. Miller, Bootstrap-based improvements for inference with clustered "
               "errors, Rev. Econ. Stat. 90 (2008) 414–427.",
    "permenlh": "Ministry of Environment of the Republic of Indonesia, Peraturan Menteri Lingkungan Hidup Nomor 5 Tahun "
                "2014 tentang Baku Mutu Air Limbah [Regulation on wastewater quality standards], Berita Negara Republik "
                "Indonesia Tahun 2014 Nomor 1815, Jakarta, 2014.",
}

# ------------------------------------------------------------------------------------------------ tabel
def tabel() -> dict[str, tuple[str, list[str], list[list[str]], str]]:
    T = {}
    T["T1"] = ("Table 1. State and action channels at 15-min resolution and their provenance.",
               ["Channel", "Unit", "Origin in the dataset", "Independent sub-daily signal?"],
               [["COD", "mg/L", "Online probe; equals laboratory COD at sampling times; {PV_COD}% variance beyond lab interpolation", "No"],
                ["BOD, TOC", "mg/L", "Fixed fractions of COD", "No (derived)"],
                ["TSS", "mg/L", "1.5 × turbidity (online turbidity probe)", "Partly (turbidity)"],
                ["pH", "–", "Online probe; equals analog pH at sampling times; {PV_PH}% beyond interpolation", "Weak"],
                ["DO", "mg/L", "Online probe; equals analog DO at sampling times; {PV_DO}% beyond interpolation", "No"],
                ["TDS", "mg/L", "Online probe; equals analog TDS at sampling times; {PV_TDS}% beyond interpolation", "No"],
                ["NH₃ (total NH₃-N)", "mg/L", "Online ion-selective probe", "Yes"],
                ["Water temperature", "°C", "Online probe; equals analog value at sampling times; {PV_TW}% beyond interpolation", "Weak"],
                ["Air temperature, humidity", "°C, %", "Room sensor outside the reactor (negative controls)", "Yes"],
                ["In-water light", "W/m²", "Irradiance sensor in the culture", "Yes"],
                ["Aeration", "L/s", "Aerator setting (on almost always)", "Action"],
                ["Lamp", "% PWM", "Lamp duty cycle (near full power)", "Action"],
                ["NaHCO₃, algae, molasses doses", "mL", "Pump log; volumes disagree with laboratory sheets → binary",
                 "Action (binary)"]],
               "'Beyond interpolation': median share of the variance of the hourly series not explained by a linear "
               "interpolation of the daily laboratory/analog values (lab analog sheets of the dataset). Instrument models, ranges and calibration records were not part of the "
               "dataset release [TBC].")
    _c, _h, _r, _n = T["T1"]
    T["T1"] = (_c, _h, [[x.format(**A) for x in row] for row in _r], _n)
    T["T2"] = ("Table 2. Candidate process laws, checks, pass criterion and verdict.",
               ["Law", "Check", "Pass criterion", "Observation", "Verdict"],
               [["COD removal (Monod form)", "Daily COD, LOCO", "Direction ≥ 80% of runs and held-out NRMSE < median "
                 "trend", f"COD fell in 14/14 runs; NRMSE {A['NR_O1']} vs {A['NR_MED']} (p = {A['NR_P']})",
                 "Consistent in direction only"],
                ["Carbonate buffering (NaHCO₃)", "pH after dose", "Direction ≥ 80% and effect > placebo", "Median ΔpH "
                 "+0.005; 54% of runs in expected direction", "Not supported (negligible)"],
                ["Temperature limitation (CTMI)", "Growth factor", "Factor < 0.8 in some runs", "f_T 0.86–1.00",
                 "Not limiting"],
                ["Light-limited autotrophic growth", "OD₆₈₀ trend", "Growth only above compensation", "In-water light "
                 "0.16 µmol m⁻² s⁻¹ (compensation 25–30), yet 5 runs grew", "Not testable (light sensor)"],
                ["Mixotrophic growth", "OD₆₈₀, O₂ balance", "Held-out fit > reference", "Yield 0.07–0.21 g/g; literature "
                 "model OD₆₈₀ Spearman 0.02", "Not supported"],
                ["Dosing mass balance", "COD step after dose", "Observed step within CI of expected", "+343 mg/L expected "
                 "(pump log) vs +2 observed; +7 expected from laboratory sheet", "Not testable (dose volumes)"],
                ["O₂ stoichiometry of COD oxidation", "DO consumption", "Fitted O₂/COD within literature range",
                 "0.02 vs 0.33 g/g", "Not testable (DO, COD follow laboratory points)"],
                ["DO balance with aeration (k_La)", "DO level, aerator switching", "DO ≤ saturation; switching effect > "
                 "noise", "33–129% saturation; switching changes DO by 0.05 mg/L", "Not testable (DO provenance)"],
                ["Nitrogen (free NH₃, stripping, uptake)", "NH₃ trajectory", "Held-out MAE < constant", "Spearman −0.35; "
                 "MAE 25.0 vs 23.8 mg/L for a constant", "Not supported"],
                ["Lamp light proportional to PWM", "Light vs PWM", "r > 0.5", "r = −0.10", "Not supported (sensor or "
                 "placement)"]],
               "Recovery prediction from growth-limiting factors: 0 of 44 predictors significant after Holm or "
               "Benjamini–Hochberg correction; the earlier/later cohort baseline classified 13 of 14 runs.")
    rows = []
    for r in kin.sort_values("kultur").itertuples():
        rows.append([f"K{r.kultur}", "R" if r.regime == "recovering" else "N", f"{r.cod0:,.0f}", f"{r.cod_akhir:,.0f}",
                     f"{r.efisiensi_akhir:.0f}", f"{r.k:.2f} ({r.k_lo:.2f}–{r.k_hi:.2f})", f"{r.f:.2f}", f"{r.r2:.2f}",
                     "—" if np.isnan(r.hari_pertama_350) else f"{r.hari_pertama_350:.0f}",
                     f"{r.margin_akhir:+.0f}"])
    T["T3"] = ("Table 3. Per-run first-order COD kinetics (Eq. 6), removal and compliance margin.",
               ["Run", "Regime", "COD₀ (mg/L)", "COD last (mg/L)", "Removal (%)", "k, d⁻¹ (95% CI)", "f", "R²",
                "First day ≤ 350", "Margin last day (mg/L)"], rows,
               "R: recovering; N: non-recovering. CI from 1000 residual-bootstrap refits. Margin = 350 − COD on the last "
               "day (daily mean); negative values exceed the limit. COD values are the dataset series, which tracks the "
               "daily laboratory COD.")
    T["T4"] = ("Table 4. Effluent quality of the 14 runs against the Indonesian palm oil mill discharge standard (daily "
               "mean concentrations).", ["Parameter", "Limit", "Runs met", "Median first day", "Met on last day", "Note"],
               BM, "Concentration limits of Permen LH 5/2014, Annex III; load limits per tonne of product are not "
               "applicable to the laboratory reactor. Applies to the diluted POME medium (Section 2.1).")
    nama = {"campur_copula": "Copula + First-Order TimeVAE (50/50)",
            "monodk": "First-Order TimeVAE",
            "copula": "Gaussian copula",
            "v5k5": "Ablation: cond. TimeVAE, no trend",
            "var": "VAR",
            "timevae_polos": "Plain TimeVAE",
            "timegan": "TimeGAN",
            "difusi": "Diffusion"}
    real_all = pd.concat([rc_ens.to_frame().T, g8], sort=False)
    rows = []
    for k in nama:
        r = real_all.loc[k]
        d10 = f"{100 * k10.loc[k, 'mean']:.0f}" if k in k10.index else "–"
        kb, rb = _tp_counts(f"{k} vs nyata")
        rows.append([nama[k], f"{100 * r.keragaman_12_sensor:.0f} / {d10}",
                     f"{r.auc_pembeda:.2f} ({r.auc_pembeda_min:.2f}–{r.auc_pembeda_maks:.2f})", f"{r.dcr_rasio:.1f}",
                     f"{r.jarak_acf:.2f} ({r.jarak_acf_min:.2f}–{r.jarak_acf_maks:.2f})",
                     f"{r.temporal_beda_bermakna:.1f}",
                     f"{kb[0]}/{kb[1]}/{kb[2]}",
                     f"{rb[0]}/{rb[1]}/{rb[2]}"])
    T["T5"] = ("Table 5. Comparison of the Copula + First-Order TimeVAE ensemble and seven individual generators under 14-fold LOCO validation.",
               ["Generator", "Diversity (%) 12 / 10 ch. (→100)", "AUC (↓, →0.5)", "DCR (>1)", "ACF distance (↓)",
                "Temporal deviations /60 (↓)", "Treatment clf. (+/−/= of 60)", "Treatment reg. (+/−/= of 125)"], rows,
               "Realism metrics are means over seeds 0–4; ranges across seeds in parentheses. Diversity: synthetic/real between-run "
               "SD, median over channels (12 channels / 10 independent channels without BOD, TOC). AUC: real-vs-synthetic "
               "classifier. DCR: synthetic-to-real over real-to-real nearest distance. Temporal deviations: Holm-"
               "significant differences in autocorrelation (lags 1, 6, 12, 24 h) and Ljung–Box Q(24), out of 60. "
               "Treatment clf. and reg.: comparisons (seeds 0–4 averaged per fold, 5 ML models) better/worse/unchanged than real-only training "
               "on the same model (paired Wilcoxon, Holm p < 0.05); dose-volume R² stayed negative for all generators.")
    abt = csv(R, "ablation_berpasangan.csv").set_index("metrik")
    lab = {"auc_pembeda": "AUC (↓)", "jarak_acf": "ACF distance (↓)", "temporal_beda_bermakna": "Temporal deviations /60 (↓)",
           "keragaman_12_sensor": "Diversity, 12 ch. (%)", "dcr_rasio": "DCR"}
    rows = []
    for m, l in lab.items():
        r = abt.loc[m]; f = 100 if m == "keragaman_12_sensor" else 1
        dec = 1 if m in ("temporal_beda_bermakna", "dcr_rasio") or f == 100 else 3
        nnv = {"auc_pembeda": A["NN_AUC"], "jarak_acf": A["NN_ACF"], "temporal_beda_bermakna": A["NN_D60"],
               "keragaman_12_sensor": A["NN_DIV"], "dcr_rasio": A["NN_DCR"]}[m]
        rows.append([l, f"{f * r.monod_mean:.{dec}f} ± {f * r.monod_sd:.{dec}f}",
                     f"{f * r.ablation_mean:.{dec}f} ± {f * r.ablation_sd:.{dec}f}",
                     f"{int(r.n_seed_monod_lebih_tinggi)}/5", f"{r.p_wilcoxon_exact:.3f}", nnv])
    T["T6"] = ("Table 6. First-Order TimeVAE against its ablations.",
               ["Metric", "First-Order TimeVAE (mean ± SD, 5 seeds)", "Ablation: no kinetic trend", "Seeds FO-TimeVAE higher",
                "Exact Wilcoxon p", "Ablation: no residual resampling (seed 0)"], rows,
               "With 5 seeds the smallest attainable two-sided p is 0.0625.")
    rows = []
    kurva = csv(EDA, "efek_dosis_kurva_per_kultur.csv")
    lpi = lp[lp.horizon_jam == 6].set_index(["dosis", "sensor"])
    isi = iso[iso.horizon_jam == 6].set_index("pasangan")
    unit = {"cod": "mg/L", "bod": "mg/L", "toc": "mg/L", "ph": "", "tds": "mg/L", "tss": "mg/L"}
    lblj = {"molase": "Molasses", "nahco3": "NaHCO₃", "alga": "Algae"}
    for j, s in [("molase", "cod"), ("molase", "bod"), ("molase", "toc"), ("nahco3", "ph"), ("nahco3", "tds"), ("alga", "tss")]:
        u = uji[(uji.jenis == j) & (uji.sensor == s) & (uji.horizon_jam == 6)].iloc[0]
        ka = kurva[(kurva.jenis == j) & (kurva.sensor == s) & np.isclose(kurva.jam, 6)]
        kc = ka[ka.periode == "K10–K16 (akhir)"]
        dp = 3 if s == "ph" else 1
        fq = lambda x: f"{np.median(x):+.{dp}f} [{np.percentile(x, 25):+.{dp}f}, {np.percentile(x, 75):+.{dp}f}]"  # noqa: E731
        ii = isi.loc[f"{j}->{s}"]; ll = lpi.loc[(j, s)]
        rows.append([f"{lblj[j]} → {s.upper() if s != 'ph' else 'pH'} {unit[s]}".strip(),
                     f"{fq(ka.efek)} (n={len(ka)})", f"{100 * u.kesepakatan_arah:.0f}%", f"{u.p_holm:.2f}",
                     f"{fq(kc.efek)} (n={len(kc)})", f"{wilcoxon(kc.efek).pvalue:.2f}",
                     f"{ii.median_efek:+.{dp}f} ({int(ii.n_sesi)} s, {int(ii.n_run)} r)",
                     f"{ll.koef:+.{dp}f} [{ll.ci_lo:+.{dp}f}, {ll.ci_hi:+.{dp}f}]", f"{ll.mde:.{dp}f}"])
    T["T8"] = ("Table 8. Effects of doses on the six physically expected pairs at 6 h (sensor units).",
               ["Pair (expected increase)", "All runs: median [IQR] (n runs)", "Runs in expected direction",
                "Holm p", "K10–K16: median [IQR] (n)", "K10–K16 p", "Isolated sessions: median",
                "Local projection: coef. [95% CI]", "LP MDE"], rows,
               "All pairs are expected to increase after the dose. Run-level effects = median session effect minus median "
               "placebo response. Isolated: no other dose within ±6 h (s = sessions, r = runs). Local projection: "
               "three dose indicators jointly with later doses, lamp and aeration changes, daily harmonics, run day and "
               "run fixed effects; SE clustered by run (13 df). MDE at 80% power, α = 0.05.")
    rows = []
    for lengan, nm in [("nyata", "Real data only"), ("sint_gen", "Real + synthetic from generator retrained on planted data"),
                       ("sint_polos", "Real + synthetic without the effect")]:
        k1 = "NYATA" if lengan == "nyata" else ("GEN" if lengan == "sint_gen" else "POLOS")
        rows.append([nm, f"{A['T_HGB_' + k1]}/{A['T_PAIRS']}", f"{A['T_RF_' + k1]}/{A['T_PAIRS']}"])
    T["T9"] = ("Table 9. Planted-effect test: dose–sensor–period pairs recovered.",
               ["Training data", "Gradient boosting", "Random forest"], rows,
               "Eight scenarios (three magnitudes × three half-lives, minus one). Recovered = planted effect ≥ 0.25 SD, "
               "model effect Holm p < 0.05 and within a factor of two of the planted size.")
    return T


# ------------------------------------------------------------------------------------------------ gambar
def gambar_kinetika(path):
    k = kin.sort_values("k").reset_index(drop=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    warna = ["#2b6cb0" if r == "recovering" else "#c05621" for r in k.regime]
    y = np.arange(len(k))
    a.errorbar(k.k, y, xerr=[k.k - k.k_lo, k.k_hi - k.k], fmt="none", ecolor="#999", capsize=2, lw=1)
    a.scatter(k.k, y, c=warna, zorder=3, s=22)
    a.set_yticks(y, [f"K{x}" for x in k.kultur], fontsize=9)
    a.axvline(k.k.median(), color="#555", ls="--", lw=0.8)
    a.set_xlabel("First-order rate constant k (d$^{-1}$), 95% CI", fontsize=9)
    a.set_title("(a) COD rate constant per run", fontsize=10, loc="left")
    a.tick_params(labelsize=9)
    b.scatter(k.efisiensi_akhir, k.hari_pertama_350.fillna(k.n_hari + 1), c=warna, s=26)
    for r in k.itertuples():
        b.annotate(f"K{r.kultur}", (r.efisiensi_akhir, (r.hari_pertama_350 if not np.isnan(r.hari_pertama_350)
                                                       else r.n_hari + 1)), fontsize=7, xytext=(3, 2),
                   textcoords="offset points")
    b.set_xlabel("COD removal, day 0 to last day (%)", fontsize=9)
    b.set_ylabel("First day COD ≤ 350 mg/L", fontsize=9)
    b.set_title("(b) Removal and compliance", fontsize=10, loc="left")
    b.tick_params(labelsize=9)
    from matplotlib.lines import Line2D
    b.legend(handles=[Line2D([], [], marker="o", ls="", color="#2b6cb0", label="recovering"),
                      Line2D([], [], marker="o", ls="", color="#c05621", label="non-recovering")], fontsize=8,
             loc="upper left", frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=320); plt.close(fig)   # lebar >= 2244 px (JWPE)


def gambar_benchmark(path):
    """Fig. 3: (a) 5-seed realism (AUC vs ACF, size=diversity); (b) treatment regression outcomes (125 cells, seeds 0–4)."""
    real_all = pd.concat([rc_ens.to_frame().T, g8], sort=False)
    order = ["campur_copula", "monodk", "v5k5", "copula", "var", "timevae_polos", "timegan", "difusi"]
    lbl = {"campur_copula": "Copula + FO-TimeVAE\n(50/50 ensemble)", "monodk": "First-Order TimeVAE",
           "v5k5": "Ablation (no trend)", "copula": "Gaussian copula", "var": "VAR",
           "timevae_polos": "Plain TimeVAE", "timegan": "TimeGAN", "difusi": "Diffusion"}
    col = {"campur_copula": "#1a365d", "monodk": "#2b6cb0", "v5k5": "#4299e1", "copula": "#d69e2e",
           "var": "#dd6b20", "timevae_polos": "#718096", "timegan": "#a0aec0", "difusi": "#c53030"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 4.2))
    for k in order:
        r = real_all.loc[k]
        mk = "*" if k == "campur_copula" else "o"
        sz = 420 * r.keragaman_12_sensor if k == "campur_copula" else 280 * r.keragaman_12_sensor
        a.scatter(r.jarak_acf, r.auc_pembeda, s=sz, color=col[k], marker=mk, edgecolors="k", lw=0.6, zorder=4 if k == "campur_copula" else 3)
        dy = 0.035 if k == "monodk" else (0.025 if k == "timevae_polos" else (-0.055 if k == "v5k5" else (-0.025 if k == "campur_copula" else 0.015)))
        dx = 0.012 if k in ("monodk", "campur_copula") else 0.008
        a.annotate(lbl[k].replace("\n", " "), (r.jarak_acf, r.auc_pembeda), xytext=(r.jarak_acf + dx, r.auc_pembeda + dy),
                   fontsize=7, ha="left")
    a.axhline(0.5, color="0.5", ls="--", lw=0.8)
    a.set_xlim(0.13, 0.45); a.set_ylim(0.46, 1.07)
    a.set_xlabel("Median ACF distance (↓ better)", fontsize=9)
    a.set_ylabel("Discriminator ROC-AUC (→ 0.5 ideal)", fontsize=9)
    a.set_title("(a) 5-seed realism (size ∝ diversity)", fontsize=10, loc="left")
    a.tick_params(labelsize=8.5)

    y = np.arange(len(order))
    ups, dns, eqs = [], [], []
    for k in order:
        _, rb = _tp_counts(f"{k} vs nyata")
        ups.append(rb[0]); dns.append(rb[1]); eqs.append(rb[2])
    b.barh(y, ups, color="#2b6cb0", label="Better")
    b.barh(y, eqs, left=ups, color="#e2e8f0", label="Unchanged")
    b.barh(y, dns, left=np.array(ups) + np.array(eqs), color="#c53030", label="Worse")
    for i, u in enumerate(ups):
        if u > 0:
            b.text(u + 1.5, i, str(u), va="center", fontsize=8, fontweight="bold")
    b.set_yticks(y); b.set_yticklabels([lbl[k] for k in order], fontsize=8)
    b.invert_yaxis(); b.set_xlim(0, 130)
    b.set_xlabel("Treatment regression comparisons (of 125)", fontsize=9)
    b.set_title("(b) Treatment regression (Holm p < 0.05)", fontsize=9.5, loc="left")
    b.legend(fontsize=7.5, loc="lower right", frameon=False)
    b.tick_params(labelsize=8.5)
    fig.tight_layout(); fig.savefig(path, dpi=320); plt.close(fig)


def figures():
    p2 = os.path.join(FIG, "jwpe_fig2_kinetika.png")
    gambar_kinetika(p2)
    p3 = os.path.join(FIG, "jwpe_fig3_generator_benchmark.png")
    gambar_benchmark(p3)
    return {
        "F0": (os.path.join(FIG, "jwpe_fig_generator_flow.png"),
               "Fig. 0. Overall workflow of the Copula + First-Order TimeVAE ensemble: 14-fold LOCO split of the "
               "14 POME photobioreactor runs, independent per-fold training and 50/50 pooling of First-Order TimeVAE "
               "and Gaussian copula with physics filtering, and 1:1 augmented evaluation on 5-model treatment prediction "
               "and 5-seed realism."),
        "F1": (os.path.join(FIG, "fig2_cod_per_cultivation_doses.png"),
               "Fig. 1. Daily mean COD of the 14 runs with dosing-session strips above each panel (N: NaHCO₃, A: algae, "
               "M: molasses; numbers are session counts). Heavily dosed runs (e.g. K11, K14) and the almost undosed K2 "
               "show the same overall decline."),
        "F2": (p2, "Fig. 2. (a) First-order COD rate constant k of each run (Eq. 6) with 95% bootstrap CI; dashed line = "
                   "median. (b) COD removal against the first day on which daily COD was ≤ 350 mg/L (K5, which never "
                   "reached the limit, is plotted above its last day)."),
        "F3": (p3,
               "Fig. 3. LOCO comparison of the Copula + First-Order TimeVAE ensemble and seven individual generators: "
               "(a) 5-seed discriminator ROC-AUC against temporal ACF distance (marker area proportional to 12-channel "
               "diversity); (b) treatment-regression comparisons (125 target–model–metric cells, seeds 0–4) better, "
               "unchanged or worse than real-only training on the same model (Holm p < 0.05)."),
        "F4": (os.path.join(FIG, "fig3_event_study_heatmap.png"),
               "Fig. 4. Placebo-matched standardized dose effects for 12 sensors at four horizons. Bold boxes mark the "
               "six physically expected pairs; * Holm p < 0.05 (algae → TDS at 1 h only). Water temperature and TDS rise "
               "6–12 h after all dose types; NaHCO₃ and molasses rows are similar because the two are mostly dosed "
               "together."),
        "F5": (os.path.join(FIG, "fig4_direction_alignment_6h.png"),
               "Fig. 5. Run-level standardized effects 6 h after a dose for the six expected pairs, by period (earlier "
               "runs K1–K9, later runs K10–K16). Vertical bars mark group medians; triangles mark effects beyond ±6 "
               "clipped to the axis."),
    }


# ------------------------------------------------------------------------------------------------ dokumen
# JWPE menerima maksimal 10 gambar + tabel: empat dipindah ke Suplemen, sisanya dinomori ulang.
NOMOR_BARU = {"Table 4": "Table S5", "Table 5": "Table 4", "Table 6": "Table S6",
              "Table 8": "Table 5", "Table 9": "Table S7",
              "Fig. 0": "Fig. 1", "Fig. 1": "Fig. 2", "Fig. 2": "Fig. 3", "Fig. 3": "Fig. 4",
              "Fig. 4": "Fig. 5", "Fig. 5": "Fig. S1"}
KE_SUPLEMEN = ["T4", "T6", "T9"]


def nomor_ulang(t: str) -> str:
    return re.sub(r"\b(?:Table|Fig\.) \d+\b", lambda m: NOMOR_BARU.get(m.group(0), m.group(0)), t)


def isi(t: str) -> str:
    return nomor_ulang(re.sub(r"\{([A-Z_0-9]+)\}", lambda m: A[m.group(1)], t))


def nomor_baris(sec):
    ln = OxmlElement("w:lnNumType")
    ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous")
    sec._sectPr.append(ln)


def nomor_halaman(doc):
    p = doc.sections[0].footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); r._r.append(e)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)


def main():
    nomor: dict[str, int] = {}
    teks = [(j, isi(t) if j not in ("TAB", "FIG") else t) for j, t in BAGIAN]
    for j, t in teks:
        if j in ("TAB", "FIG"):
            continue
        for grp in re.findall(r"\[([a-z0-9, ]+)\]", t):
            for k in [x.strip() for x in grp.split(",")]:
                if k in REF:
                    nomor.setdefault(k, len(nomor) + 1)
    hilang = {k for j, t in teks if j not in ("TAB", "FIG") for g in re.findall(r"\[([a-z0-9, ]+)\]", t)
              for k in [x.strip() for x in g.split(",")] if k not in REF}
    assert not hilang, hilang

    def sitasi(t):
        def ganti(m):
            ks = [x.strip() for x in m.group(1).split(",")]
            if not all(k in REF for k in ks):
                return m.group(0)
            ns = sorted(nomor[k] for k in ks)
            return "[" + ", ".join(map(str, ns)) + "]"
        return re.sub(r"\[([a-z0-9, ]+)\]", ganti, t)

    for h_ in HIGHLIGHTS:
        assert len(isi(h_)) <= 85, (len(isi(h_)), isi(h_))
    nkata = len(isi(ABSTRAK).split())
    assert nkata <= 250, nkata

    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.line_spacing = 2.0; st.paragraph_format.space_after = Pt(0)
    sec = doc.sections[0]
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Inches(1))
    nomor_baris(sec); nomor_halaman(doc)

    def par(t, bold=False, italic=False, size=None, align=None, indent=True):
        p = doc.add_paragraph()
        if align is not None:
            p.alignment = align
        if indent and not bold:
            p.paragraph_format.first_line_indent = Inches(0.3)
        r = p.add_run(t); r.bold = bold; r.italic = italic
        if size:
            r.font.size = Pt(size)
        return p

    par(JUDUL, bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER)
    par("Raymond Julius Pardosi ᵃ,* [co-authors to be agreed]", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False)
    par("ᵃ Department of Informatics, Institut Teknologi Sepuluh Nopember, Surabaya 60111, Indonesia",
        italic=True, size=11, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False)
    par("* Corresponding author: [corresponding author and e-mail to be agreed]", size=11,
        align=WD_ALIGN_PARAGRAPH.CENTER, indent=False)
    doc.add_paragraph()
    par("Highlights", bold=True)
    for h_ in HIGHLIGHTS:
        doc.add_paragraph(isi(h_), style="List Bullet")
    doc.add_page_break()
    par("Abstract", bold=True)
    par(isi(ABSTRAK), indent=False)
    p = doc.add_paragraph(); r = p.add_run("Keywords: "); r.bold = True; p.add_run("; ".join(KATA_KUNCI))
    doc.add_page_break()

    T = tabel(); F = figures(); n_kata = 0
    for j, t in teks:
        if j == "H1":
            par(t, bold=True, size=12)
        elif j == "H2":
            p = par(t, bold=False, italic=True, indent=False)
        elif j == "P":
            n_kata += len(t.split()); par(sitasi(t))
        elif j == "B":
            n_kata += len(t.split()); p = doc.add_paragraph(sitasi(t)); p.paragraph_format.left_indent = Inches(0.4)
        elif j == "EQ":
            p = doc.add_paragraph(t); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.runs[0].font.name = "Cambria Math"
        elif j == "TAB":
            cap, head, rows, note = T[t]
            cap, note = nomor_ulang(cap), nomor_ulang(note)
            p = doc.add_paragraph(); p.add_run(cap).bold = True
            p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_before = Pt(6)
            tb_ = doc.add_table(rows=1 + len(rows), cols=len(head)); tb_.style = "Table Grid"
            for c, hd in enumerate(head):
                cell = tb_.rows[0].cells[c]; cell.text = ""; rr = cell.paragraphs[0].add_run(hd); rr.bold = True
            for i, row in enumerate(rows, 1):
                for c, v in enumerate(row):
                    tb_.rows[i].cells[c].text = str(v)
            for row in tb_.rows:
                for cell in row.cells:
                    for pp in cell.paragraphs:
                        pp.paragraph_format.line_spacing = 1.0; pp.paragraph_format.first_line_indent = None
                        for rr in pp.runs:
                            rr.font.size = Pt(9)
            p = doc.add_paragraph(note); p.paragraph_format.line_spacing = 1.0
            p.runs[0].font.size = Pt(9); p.paragraph_format.space_after = Pt(10)
        elif j == "FIG":
            path, cap = F[t]
            cap = nomor_ulang(cap)
            doc.add_picture(path, width=Inches(6.3)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            p = doc.add_paragraph(cap); p.paragraph_format.line_spacing = 1.0; p.runs[0].font.size = Pt(10)
            p.paragraph_format.space_after = Pt(10)

    for jud, tx in DEKLARASI:
        par(jud, bold=True); par(tx, indent=False)
    par("References", bold=True)
    for k, n_ in sorted(nomor.items(), key=lambda x: x[1]):
        p = doc.add_paragraph(f"[{n_}] {REF[k]}"); p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.left_indent = Inches(0.35); p.paragraph_format.first_line_indent = Inches(-0.35)
    tidak = set(REF) - set(nomor)
    cp = doc.core_properties
    cp.title, cp.author, cp.keywords = JUDUL, "Raymond Julius Pardosi", "; ".join(KATA_KUNCI)
    doc.save(OUT)
    hl = Document(); hl.styles["Normal"].font.name = "Times New Roman"
    hl.add_paragraph().add_run("Highlights").bold = True
    for h_ in HIGHLIGHTS:
        hl.add_paragraph(isi(h_), style="List Bullet")
    hl.save(OUT.replace("Manuscript", "Highlights"))
    import shutil
    dfig = OUT.replace("_Manuscript_", "_Figures_").replace(".docx", "")
    os.makedirs(dfig, exist_ok=True)
    for idx, kunci in enumerate([j_t[1] for j_t in teks if j_t[0] == "FIG"], 1):
        shutil.copyfile(F[kunci][0], os.path.join(dfig, f"Figure_{idx}.png"))
    print(f"-> {OUT}\n   abstrak {nkata} kata, isi ~{n_kata} kata, {len(nomor)} rujukan; tidak dikutip: {sorted(tidak)}")
    print("   ablation tanpa resampling:", "terisi" if nn_ok else "BELUM (placeholder (PENDING))")
    return 0


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------------------------------------ supplementary
def supplementary():
    import importlib.util
    import sys as _s
    root = os.path.join(HERE, "..", "..", "generative_baseline")
    _s.path.insert(0, root)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    from src.hybrid_ode import PARAMS  # noqa: E402
    sumber = {"mu_max": "data (95th pct OD₆₈₀ rate + k_d)", "k_d": "data (median negative OD₆₈₀ rate)",
              "k_S": "data (first-order COD rate × K_S)", "K_S": "data (> 95th pct COD)", "kLa_a": "data (DO response to "
              "aerator)", "kLa0": "screening run", "T_min": "fixed (CTMI)", "T_opt": "fixed (CTMI)", "T_max": "fixed (CTMI)",
              "X_max": "above max. training OD₆₈₀"}
    unit = {"mu_max": "h⁻¹", "I_opt": "lux", "k_par": "–", "T_min": "°C", "T_opt": "°C", "T_max": "°C", "K_N": "mg N/L",
            "K_iA": "mg NH₃-N/L", "k_d": "h⁻¹", "Y_N": "mg N/L per AU", "Y_O": "mg O₂/L per AU", "k_r": "mg O₂/L/h per AU",
            "k_S": "mg/L/h", "K_S": "mg/L", "K_O": "mg/L", "Y_OS": "g O₂/g COD", "k_amm": "g N/g COD", "kLa0": "h⁻¹",
            "kLa_a": "h⁻¹", "k_strip": "h⁻¹", "X_max": "AU"}
    rows1 = [[k, unit.get(k, ""), f"{v[0]:g}", f"{v[1]:g}–{v[2]:g}" if v[1] != v[2] else "fixed",
              sumber.get(k, "assumed (literature-order guess)")] for k, v in PARAMS.items() if k != "X_max"]
    rows2 = [["Copula + First-Order TimeVAE ensemble (50/50)",
              "Gaussian copula and First-Order TimeVAE trained and sampled independently per LOCO fold; synthetic samples pooled 50/50 (total size = 1 generator)",
              "Inherited from each component"],
             ["First-Order TimeVAE", "First-order COD trend (Eq. 6) + conditional TimeVAE residual; W = 96, hidden 64, latent 8, "
              "200 epochs, training stride 8, latent scale 0.3, Hann blending (stride 48), 1-day residual block resampling",
              "Row filter (negative, pH ∉ [6, 10.5]); run filter (COD rising)"],
             ["Ablation (no trend)", "As above with median regime trend for COD", "Same"],
             ["Ablation (no resampling)", "First-Order TimeVAE without residual block resampling (seed 0)", "Same"],
             ["VAR", "VAR(2), ridge, exogenous actions and run day; detrended robust-scaled data", "Clip to training range"],
             ["Gaussian copula", "Empirical marginals, Gaussian copula, AR(1) on normal scores", "Clip to training range"],
             ["Plain TimeVAE", "W = 96, stride 24, latent scale 0.1, conditioned on window-mean actions", "Clip to training range"],
             ["TimeGAN", "W = 96, stride 24", "Clip to training range"],
             ["Diffusion", "Conditional DDPM, 100 steps, 80 epochs, W = 96, stride 24", "Clip to training range"]]
    rows3 = [[f"K{int(r.kultur)}", f"{r.durasi_hari:.1f}", f"{r.jam_lampu_ekuiv_penuh:.0f}", f"{r.jam_aerasi:.0f}",
              f"{r.g_cod_tersisih:.2f}", f"{r.jam_lampu_per_g_cod:.0f}", f"{r.jam_aerasi_per_g_cod:.0f}"]
             for r in ops.sort_values("kultur").itertuples()]
    pp = csv(O, "kepatuhan_pola_dosis_2026-11-29_v2_pembanding_5rep_Per_pola.csv")
    pn = csv(O, "kepatuhan_pola_dosis_2026-11-29_v2_Per_pola.csv"); pn = pn[pn.versi == "nyata_bootstrap"]
    rows4 = []
    for _, q in pn.sort_values(["pola_nyata", "fitur"]).iterrows():
        sel = pp[(pp.fitur == q.fitur) & (pp.kejadian == q.kejadian)].set_index("versi").akurasi_pct
        rows4.append([f"{q.fitur.upper()} after {q.kejadian} ({'effect' if q.pola_nyata == 'ada efek' else 'none'})",
                      f"{q.akurasi_pct:.0f}"] + [f"{sel.get(k, np.nan):.0f}" for k in
                                                 ["monodk", "v5k5", "var", "copula", "timevae_polos", "timegan", "difusi"]])
    nm_m = {"linear": "Linear / logistic", "ridge": "Ridge", "bayes": "Bayesian ridge / Gaussian NB",
            "xgboost": "XGBoost", "lightgbm": "LightGBM", "tebakan_patokan": "Zero or median guess"}
    nm_t = {"nahco3": "NaHCO₃ dose", "alga": "Algae dose", "molase": "Molasses dose", "sesi": "Any dose (session)",
            "aerasi_mati": "Aeration off", "lampu_mati": "Lamp off", "aerasi": "Aeration (L/s)", "lampu": "Lamp PWM (%)"}
    urut_m = ["linear", "ridge", "bayes", "xgboost", "lightgbm"]
    nm_r = {"linear": "Linear", "ridge": "Ridge", "bayes": "Bayesian ridge", "xgboost": "XGBoost",
            "lightgbm": "LightGBM", "tebakan_patokan": "Zero or median guess"}
    kl = TP[TP.tugas == "klasifikasi"].set_index(["target", "model", "generator"])
    rows8 = []
    for t in ["nahco3", "alga", "molase", "sesi", "aerasi_mati", "lampu_mati"]:
        rows8.append([nm_t[t], f"{kl.loc[(t, urut_m[0], 'nyata')].median_prevalensi_uji * 100:.1f}"] +
                     [f"{kl.loc[(t, m, 'nyata')].median_auc:.2f} / {kl.loc[(t, m, 'campur_copula')].median_auc:.2f} / {kl.loc[(t, m, 'monodk')].median_auc:.2f}"
                      for m in urut_m])
    rg = TP[TP.tugas == "regresi"].set_index(["target", "model", "generator"])
    rows9 = []
    for t in ["nahco3", "alga", "molase", "aerasi", "lampu"]:
        for m in urut_m + ["tebakan_patokan"]:
            a, b, c = rg.loc[(t, m, "nyata")], rg.loc[(t, m, "campur_copula")], rg.loc[(t, m, "monodk")]
            rows9.append([nm_t.get(t, t).replace(" dose", " volume (mL)"), nm_r[m],
                          f"{a.median_rmse:.3g} / {b.median_rmse:.3g} / {c.median_rmse:.3g}",
                          f"{a.median_mae:.3g} / {b.median_mae:.3g} / {c.median_mae:.3g}",
                          f"{a.median_r2:.2f} / {b.median_r2:.2f} / {c.median_r2:.2f}",
                          f"{a.median_mape:.0f} / {b.median_mape:.0f} / {c.median_mape:.0f}"])
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
    doc.add_paragraph().add_run("Supplementary material — " + JUDUL).bold = True
    for cap, head, rows, note in [
        ("Table S1. Hybrid ODE parameters (Eqs. 1–4): initial value, bounds and source.",
         ["Parameter", "Unit", "Initial", "Bounds", "Source"], rows1,
         "Parameters are trained in log space through a sigmoid between the bounds. 'Assumed' values have no "
         "identifiable signal in the data and are reported for reproducibility only."),
        ("Table S2. Generator settings.", ["Generator", "Configuration", "Post-processing"], rows2,
         "All generators retrained per LOCO fold (13 training runs) for seeds 0–4; 3 synthetic runs per training run."),
        ("Table S3. Operating intensity per run.", ["Run", "Duration (d)", "Lamp full-power h", "Aeration h",
                                                     "COD removed (g)", "Lamp h/g COD", "Aeration h/g COD"], rows3,
         "COD removed = 2.5 L × (COD₀ − COD_min). Energy = hours × rated power (ratings not recorded)."),
        ("Table S4. Agreement (%) with 10 post-dose patterns of the real data (5 LOCO replicates).",
         ["Pattern", "Real (bootstrap)", "First-Order TimeVAE", "Ablation", "VAR", "Copula", "Plain TimeVAE", "TimeGAN",
          "Diffusion"], rows4,
         "Reported for completeness only. The reference patterns come from a descriptive analysis without placebo "
         "matching that the event study does not confirm, and the 100% agreement of First-Order TimeVAE on 'COD after any dose "
         "(none)' holds by construction, because its COD trend has no dose term.")] + \
            [tuple(nomor_ulang(x) if isinstance(x, str) else x for x in tabel()[k]) for k in KE_SUPLEMEN] + [
        ("Table S8. Treatment prediction from the sensors: median ROC-AUC over LOCO folds (seeds 0–4), real data alone / "
         "Copula + First-Order TimeVAE ensemble / First-Order TimeVAE.", ["Target", "Positive bins (%)"] + [nm_m[m] for m in urut_m], rows8,
         "Input: 12 states 1 h before to 6 h after the 15-min bin, without action columns. Five standard models with "
         "default settings; the first name is the regressor, the second the classifier counterpart. All augmented runs "
         "use seeds 0–4, averaged per fold (1:1 ratio). 0.5 = chance. Summary across all eight generators is in Table 4 (main text). PR-AUC is in the result files."),
        ("Table S9. Treatment prediction, continuous targets: median over LOCO folds (seeds 0–4), real data alone / "
         "Copula + First-Order TimeVAE ensemble / First-Order TimeVAE.", ["Target", "Model", "RMSE", "MAE", "R²", "MAPE (%)"], rows9,
         "MSE = RMSE² and is in the result files. MAPE only on bins with a non-zero true value. The zero or median "
         "guess predicts no dose for volumes and the training median for aeration and lamp. Dose volumes come from the "
         "pump log, which does not match the laboratory sheets (Section 2.2). Summary across all eight generators is in Table 4 (main text).")]:
        doc.add_paragraph().add_run(cap).bold = True
        t = doc.add_table(rows=1 + len(rows), cols=len(head)); t.style = "Table Grid"
        for c, hd in enumerate(head):
            t.rows[0].cells[c].text = hd
        for i, row in enumerate(rows, 1):
            for c, v in enumerate(row):
                t.rows[i].cells[c].text = str(v)
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for rr in p.runs:
                        rr.font.size = Pt(9)
        doc.add_paragraph(note).runs[0].font.size = Pt(9)
    path5, cap5 = figures()["F5"]
    doc.add_picture(path5, width=Inches(6.3))
    doc.add_paragraph(nomor_ulang(cap5)).runs[0].font.size = Pt(9)
    f = OUT.replace("Manuscript", "Supplementary")
    doc.save(f); print("->", f)


if __name__ == "__main__":
    supplementary()

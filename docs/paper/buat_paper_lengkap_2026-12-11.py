"""Paper lengkap Monod-TimeVAE (BAB 1–5 + Abstract + Tabel I–III + Daftar Pustaka) di template IEEE (11 Des 2026).

Template: ../../conference-template-letter (1).docx (US Letter, 2 kolom; tidak diubah).
Melanjutkan draf BAB 1–2 (buat_bab12_paper.py, 6 Des 2026) dengan:
- Judul disepakati: Monod-TimeVAE: Physics-Guided Data Generation for Treatment Prediction Models in Microalgae
  Cultivation Using POME-Based Media
- Abstract lengkap berbasis angka final (5 seed LOCO + PETS + EDA efek dosis)
- Section I (Introduction) & Section II (Related Work) diselaraskan
- Section III (Methodology), Section IV (Results and Discussion + Tabel I–III dibaca langsung dari CSV),
  Section V (Conclusion and Future Work), dan References IEEE.

Jalankan:
    python buat_paper_lengkap_2026-12-11.py
-> Monod-TimeVAE_Paper_Lengkap_2026-12-11_rev1.docx

Revisi 1 (11 Des, audit Claude atas draf Gemini; salinan asli: buat_paper_lengkap_2026-12-11_gemini.py):
- klaim "realism terbaik dari 7 generator" dikoreksi (v5k5/v8 setara/lebih baik di AUC & ACF);
- orde-1 dipilih krn identifiable, bukan lebih akurat (LOCO 0,547 vs Monod 0,556 vs median 0,582);
- bukan "exact low-substrate limit"; BOD/TOC proporsional COD, TSS turunan turbidity;
- sesi per jenis dosis vs kejadian dosis berbeda + dosis bersamaan (dihitung dari sesi_dosis.csv);
- derau = block bootstrap residual nyata latih (bukan white noise);
- K1-K9 / K10-K16 = kultur awal / akhir (tanpa klaim jenis sensor; keputusan pengguna 11 Des).
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import sys
import zipfile
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "..", "augmentasi_rlhf", "outputs")
DATA_CSV = os.path.join(OUT_DIR, "prediksi_treatment_b_2026-12-06_bagian1_data.csv")
RINGKAS_8GEN = os.path.join(OUT_DIR, "ringkasan_8_generator_5seed_2026-12-09.csv")
PETS_CSV = os.path.join(OUT_DIR, "pets_loco_campur_2026-12-08_ringkasan.csv")
EDA_RINGKAS = os.path.join(OUT_DIR, "eda_pola_dosis_2026-12-09", "efek_dosis_ringkasan.csv")
EDA_KURVA = os.path.join(OUT_DIR, "eda_pola_dosis_2026-12-09", "efek_dosis_kurva_per_kultur.csv")
HARIAN_CSV = os.path.join(OUT_DIR, "eda_pola_dosis_2026-12-09", "pola_harian.csv")
PENULIS = ["Raymond Julius Pardosi", "Department of Informatics", "Institut Teknologi Sepuluh Nopember",
           "5025241268@student.its.ac.id"]


def baku_mutu() -> tuple[list[list[str]], dict[str, str]]:
    """Rata-rata harian 14 kultur vs baku mutu limbah sawit (Permen LH 5/2014 Lampiran III); sama dgn
    augmentasi_rlhf/notebooks/baku_mutu_2026-12-11.ipynb. N-total & minyak-lemak tidak diukur."""
    h = pd.read_csv(HARIAN_CSV)
    per = {k: g.sort_values("hari") for k, g in h.groupby("kultur")}
    assert len(per) == 14
    def hitung(f, ok):
        pertama = [g.hari[ok(g[f])].min() for g in per.values() if ok(g[f]).any()]
        akhir = sum(bool(ok(g[f].iloc[-1:]).iloc[0]) for g in per.values())
        return len(pertama), float(np.median(pertama)), akhir
    rows, a = [], {}
    for f, nama, lim, ket in [("cod", "COD", 350, "measured"), ("bod", "BOD5", 100, "fixed fraction of COD"),
                              ("tss", "TSS", 250, "from turbidity; includes algae")]:
        n, med, akhir = hitung(f, lambda v, lim=lim: v <= lim)
        rows.append([nama, f"≤ {lim} mg/L", f"{n}/14", f"{med:.0f}", f"{akhir}/14", ket])
        a[f"{nama.upper()}_LOLOS"], a[f"{nama.upper()}_HARI"], a[f"{nama.upper()}_AKHIR"] = str(n), f"{med:.0f}", str(akhir)
    n, med, akhir = hitung("ph", lambda v: v.between(6, 9))
    rows.append(["pH", "6–9", f"{n}/14", f"{med:.0f}", f"{akhir}/14", f"in range on {100 * h.ph.between(6, 9).mean():.0f}% of days"])
    a["PH_PCT"] = f"{100 * h.ph.between(6, 9).mean():.0f}"
    a["PH_MED"] = f"{h.ph.median():.1f}"
    rows += [["Total nitrogen", "listed", "—", "—", "—", "not measured (only NH3)"],
             ["Oil and grease", "25 mg/L", "—", "—", "—", "not measured"]]
    turun = [100 * (1 - g.cod.iloc[-1] / g.cod.iloc[0]) for g in per.values()]
    a["COD_TURUN"] = f"{np.median(turun):.0f}"
    a["COD_TIDAK"] = ", ".join(f"K{k}" for k, g in per.items() if not (g.cod <= 350).any())
    return rows, a
TEMPLATE = os.path.join(HERE, "..", "..", "conference-template-letter (1).docx")
FIG_DIR = os.path.join(HERE, "gambar")
SESI_CSV = os.path.join(OUT_DIR, "eda_pola_dosis_2026-12-09", "sesi_dosis.csv")
POLA_5REP = os.path.join(OUT_DIR, "kepatuhan_pola_dosis_2026-11-29_v2_pembanding_5rep_Per_pola.csv")
POLA_5REP_RINGKAS = os.path.join(OUT_DIR, "kepatuhan_pola_dosis_2026-11-29_v2_pembanding_5rep_Ringkasan.csv")
POLA_NYATA = os.path.join(OUT_DIR, "kepatuhan_pola_dosis_2026-11-29_v2_Per_pola.csv")
POLA_NYATA_RINGKAS = os.path.join(OUT_DIR, "kepatuhan_pola_dosis_2026-11-29_v2_Ringkasan.csv")
TANAM = os.path.join(OUT_DIR, "uji_tanam_realistis_2026-11-18_{}_ringkasan.csv")
OUT = os.path.join(HERE, "Monod-TimeVAE_Paper_Lengkap_2026-12-11_rev1.docx")  # versi Gemini (tanpa _rev1) tidak ditimpa

FIGURES = {
    "F1": (
        os.path.join(FIG_DIR, "fig1_generator_benchmark.png"),
        "Fig. 1. Five-seed LOCO comparison across seven generators: (a) discriminator ROC-AUC vs. temporal ACF "
        "distance (marker area proportional to 12-sensor diversity), and (b) tabular world-model augmentation "
        "outcomes across 36 model–sensor cells (Holm p < 0.05).",
    ),
    "F2": (
        os.path.join(FIG_DIR, "fig2_cod_per_cultivation_doses.png"),
        "Fig. 2. Daily average COD trajectories for all 14 cultivations with dosing-session strips at the top of "
        "each panel (N: NaHCO3, A: algae, M: molasses; session counts per dose type). Heavily dosed runs (e.g., K11, "
        "K14) and the almost undosed run K2 show the same overall COD decline.",
    ),
    "F3": (
        os.path.join(FIG_DIR, "fig3_event_study_heatmap.png"),
        "Fig. 3. Placebo-matched standardized dose–response effects across 12 sensors and four post-dose horizons. "
        "Bold boxes mark the six physically expected pairs; '*' denotes Holm significance (p < 0.05, algae → TDS "
        "at 1 h only). Water temperature and TDS rise at 6–12 h after all three dose types; NaHCO3 and molasses "
        "rows are similar because the two are mostly dosed together.",
    ),
    "F4": (
        os.path.join(FIG_DIR, "fig4_direction_alignment_6h.png"),
        "Fig. 4. Cultivation-level standardized effects at 6 h post-dose for the six physically expected pairs, "
        "stratified by cultivation period: earlier runs K1–K9 vs. later runs K10–K16. Vertical bars indicate group "
        "medians; triangles mark effects beyond ±6 clipped to the axis edge.",
    ),
}

JUDUL = ("Monod-TimeVAE: Physics-Guided Data Generation for Treatment Prediction Models in Microalgae "
         "Cultivation Using POME-Based Media")

ABSTRAK = (
    "Treatment prediction for microalgae cultivation on palm oil mill effluent (POME) has little data to learn from: "
    "our laboratory has 14 usable cultivation runs, and the dosing events in them are rare and often overlap. Before "
    "generating synthetic runs with physics guidance, we checked which physics actually shows up in the logs. Of ten "
    "candidate laws, the dosing mass balance, oxygen stoichiometry and the aeration balance disagreed with the "
    "measurements, and growth-limitation laws did no better than a cohort baseline at predicting recovery. "
    "Monod-type removal of chemical oxygen demand (COD) held, although only its first-order form could be identified. "
    "We placed this COD trend under a conditional TimeVAE and call the result Monod-TimeVAE. In 14-fold "
    "leave-one-cultivation-out tests with five seeds, a classifier separated its output from real data with an AUC of "
    "0.60, against 0.88–1.00 for five standard generators, and it kept temporal structure and between-run diversity "
    "better without copying training runs. The synthetic data still did not help a PETS world model after dosing "
    "(0 of 12 sensors improved). A placebo-matched event study over {N_EVENT} dosing events shows why: only 1 of 144 "
    "dose–sensor–horizon tests was significant, and 79% of dosing sessions were followed by another dose within 6 h. "
    "In the real runs, COD fell below the Indonesian discharge limit of 350 mg/L in {COD_LOLOS} of 14 cultivations, at a "
    "median of day {COD_HARI}, although TSS and pH did not meet the standard. Better treatment prediction will need "
    "dosing experiments designed for it."
)

KATA_KUNCI = ("microalgae, palm oil mill effluent, synthetic data, time-series generation, variational autoencoder, "
              "Monod kinetics, treatment prediction, world model, event study")

REF = {  # kunci -> rujukan IEEE. LUAR = tidak ada di Referensi/MD, cek ulang sebelum dikirim.
    "permenlh": 'Ministry of Environment of the Republic of Indonesia, "Peraturan Menteri Lingkungan Hidup Nomor 5 Tahun '
                '2014 tentang Baku Mutu Air Limbah [Regulation on wastewater quality standards]," Jakarta, Indonesia, 2014.',
    "mirda": 'I. Mirda et al., "Machine learning prediction of light intensity and aeration treatment for microalgae-based '
             'POME remediation with edge inference evaluation," in Proc. 2026 IEEE Int. Conf. Industry 4.0, Artif. '
             'Intell., Commun. Technol. (IAICT), 2026, doi: 10.1109/IAICT71158.2026.11620915.',
    "casagli": 'F. Casagli, G. Zuccaro, O. Bernard, J.-P. Steyer, and E. Ficara, "ALBA: A comprehensive growth model to '
               'optimize algae-bacteria wastewater treatment in raceway ponds," Water Res., vol. 190, Art. no. 116734, '
               '2021, doi: 10.1016/j.watres.2020.116734.',
    "manhaeghe": 'D. Manhaeghe, T. Blomme, S. W. H. Van Hulle, and D. P. L. Rousseau, "Experimental assessment and '
                 'mathematical modelling of the growth of Chlorella vulgaris under photoautotrophic, heterotrophic and '
                 'mixotrophic conditions," Water Res., vol. 184, Art. no. 116152, 2020, doi: 10.1016/j.watres.2020.116152.',
    "atia": 'A. M. Atia, Y. M. Heikal, A. R. El-Rokh, and E. Eltanahy, "Valorization of sugar industry byproducts for '
            'cost-effective Chlorella vulgaris MU-22 production: assessment of bioactive extracts and biofertilizer '
            'potential on bell pepper (Capsicum annuum)," BMC Plant Biol., vol. 26, Art. no. 1749, 2026, '
            'doi: 10.1186/s12870-026-09964-y.',
    "syed": 'T. Syed et al., "A review on machine learning approaches for microalgae cultivation systems," Comput. Biol. '
            'Med., vol. 172, Art. no. 108248, 2024, doi: 10.1016/j.compbiomed.2024.108248.',
    "freitas": 'G. R. Freitas, S. Badenes, R. Oliveira, and F. G. Martins, "A review of intelligent modeling for microalgae '
               'systems: Integrating data mining, machine learning, and hybrid approaches," Processes, vol. 13, no. 9, '
               'Art. no. 2956, 2025, doi: 10.3390/pr13092956.',
    "porras": 'L. Porras Reyes, I. Havlik, and S. Beutel, "Software sensors in the monitoring of microalgae cultivations," '
              'Rev. Environ. Sci. Biotechnol., vol. 23, pp. 67-92, 2024, doi: 10.1007/s11157-023-09679-8.',
    "yeh": 'Y.-C. Yeh et al., "Improving microalgae growth modeling of outdoor cultivation with light history data using '
           'machine learning models: A comparative study," Bioresour. Technol., vol. 390, Art. no. 129882, 2023, '
           'doi: 10.1016/j.biortech.2023.129882.',
    "monod": 'J. Monod, "The growth of bacterial cultures," Annu. Rev. Microbiol., vol. 3, pp. 371-394, 1949.',
    "henze": 'M. Henze, W. Gujer, T. Mino, and M. C. M. van Loosdrecht, Eds., Activated Sludge Models ASM1, ASM2, ASM2d and ASM3, '
             'IWA Scientific and Technical Report No. 9. London, U.K.: IWA Publishing, 2000.', 
    "taborda": 'T. Taborda, J. C. M. Pires, S. M. Badenes, and F. Lemos, "Comparing growth models dependent on irradiation '
               'and nutrient consumption on closed outdoor cultivations of Nannochloropsis sp.," Bioengineering, vol. 12, '
               'no. 3, Art. no. 272, 2025, doi: 10.3390/bioengineering12030272.',
    "kuhfuss": 'F. Kuhfuß, V. Gassenmeier, S. Deppe, G. Ifrim, T. Hernández Rodríguez, and B. Frahm, "View on a '
               'mechanistic model of Chlorella vulgaris in incubated shake flasks," Bioprocess Biosyst. Eng., vol. 45, '
               'pp. 15-30, 2022, doi: 10.1007/s00449-021-02627-2.',
    "pietri": 'M. Pietri, T. Rodet, B. Le Pioufle, T. Nowak, M. Függer, and S. Bensalem, "Embedding response surfaces in '
              'kinetic models predicts microalgae growth across light and nutrient gradients," Bioresour. Technol., '
              'vol. 461, Art. no. 135364, 2026, doi: 10.1016/j.biortech.2026.135364.',
    "bechet": 'Q. Béchet, A. Shilton, and B. Guieysse, "Modeling the effects of light and temperature on algae growth: '
              'State of the art and critical assessment for productivity prediction during outdoor cultivation," '
              'Biotechnol. Adv., vol. 31, pp. 1648-1663, 2013, doi: 10.1016/j.biotechadv.2013.08.014.',
    "bernard": 'O. Bernard and B. Rémond, "Validation of a simple model accounting for light and temperature effect on '
               'microalgal growth," Bioresour. Technol., vol. 123, pp. 520-527, 2012, doi: 10.1016/j.biortech.2012.07.022.',
    "emerson": 'K. Emerson, R. C. Russo, R. E. Lund, and R. V. Thurston, "Aqueous ammonia equilibrium calculations: Effect '
               'of pH and temperature," J. Fish. Res. Board Can., vol. 32, no. 12, pp. 2379-2383, 1975.',
    "azov": 'Y. Azov and J. C. Goldman, "Free ammonia inhibition of algal photosynthesis in intensive cultures," Appl. '
            'Environ. Microbiol., vol. 43, no. 4, pp. 735-739, 1982.',
    "rackauckas": 'C. Rackauckas et al., "Universal differential equations for scientific machine learning," '
                  'arXiv:2001.04385, 2021.',
    "kingma": 'D. P. Kingma and M. Welling, "Auto-encoding variational Bayes," in Proc. Int. Conf. Learn. Represent. '
              '(ICLR), 2014, arXiv:1312.6114.', 
    "desai": 'A. Desai, C. Freeman, Z. Wang, and I. Beaver, "TimeVAE: A variational auto-encoder for multivariate time '
             'series generation," arXiv:2111.08095, 2021.', 
    "yoon": 'J. Yoon, D. Jarrett, and M. van der Schaar, "Time-series generative adversarial networks," in Adv. Neural '
            'Inf. Process. Syst. (NeurIPS), vol. 32, 2019.', 
    "ho": 'J. Ho, A. Jain, and P. Abbeel, "Denoising diffusion probabilistic models," in Adv. Neural Inf. Process. Syst. '
          '(NeurIPS), vol. 33, 2020, pp. 6840-6851.', 
    "patki": 'N. Patki, R. Wedge, and K. Veeramachaneni, "The synthetic data vault," in Proc. IEEE Int. Conf. Data Sci. '
             'Adv. Anal. (DSAA), 2016, pp. 399-410, doi: 10.1109/DSAA.2016.49.', 
    "lutkepohl": 'H. Lütkepohl, New Introduction to Multiple Time Series Analysis. Berlin, Germany: Springer, 2005.',
    "esteban": 'C. Esteban, S. L. Hyland, and G. Rätsch, "Real-valued (medical) time series generation with recurrent '
               'conditional GANs," arXiv:1706.02633, 2017.', 
    "garcia": 'A. García-Domínguez, H. C. Correa-Aguado, C. E. Galván-Tejada, G. V. Cerrillo-Rojas, J. S. '
              'Ortiz-Letechipía, and J. I. Galván-Tejada, "Synthetic data generation for microalgal cultivation using '
              'variational autoencoders, GANs, and copula-based models: A case study on Nannochloropsis oculata," IEEE '
              'Access, vol. 13, pp. 216069-216084, 2025, doi: 10.1109/ACCESS.2025.3642197.',
    "paepae": 'T. Paepae, P. N. Bokoro, and K. Kyamakya, "Data augmentation for a virtual-sensor-based nitrogen and '
              'phosphorus monitoring," Sensors, vol. 23, no. 3, Art. no. 1061, 2023, doi: 10.3390/s23031061.',
    "reggan": 'Y. Wang and P. Yan, "RegGAN: A virtual sample generative network for developing soft sensors with small '
              'data," ACS Omega, vol. 9, pp. 5954-5965, 2024, doi: 10.1021/acsomega.3c09762.',
    "adlc": 'D. Sunaryono et al., "Augmented Data Low Confidence (ADLC): A confidence-driven data augmentation framework '
            'with ensemble optimization for enhanced machine learning performance," IEEE Access, vol. 13, pp. '
            '201439-201459, 2025, doi: 10.1109/ACCESS.2025.3636729.',
    "miletic": 'M. Miletic and M. Sariyar, "Challenges of using synthetic data generation methods for tabular microdata," '
               'Appl. Sci., vol. 14, no. 14, Art. no. 5975, 2024, doi: 10.3390/app14145975.',
    "pereira": 'M. Pereira, M. Kshirsagar, S. Mukherjee, R. Dodhia, J. Lavista Ferres, and R. de Sousa, "Assessment of '
               'differentially private synthetic data for utility and fairness in end-to-end machine learning pipelines '
               'for tabular data," PLoS ONE, vol. 19, no. 2, Art. no. e0297271, 2024, doi: 10.1371/journal.pone.0297271.',
    "jia": 'M. Jia et al., "A physics-informed train on synthetic and test on real method for evaluating large language '
           'model-generated safety-critical traffic scenarios," Comput.-Aided Civ. Infrastruct. Eng., vol. 40, pp. '
           '5153-5169, 2025, doi: 10.1111/mice.70071.',
    "prism": 'K. R. Sungkono et al., "Physics-informed cross-domain image synthesis for microalgae growth phase '
             'classification in turbid media," Ecol. Inform., Art. no. 104069, 2026, doi: 10.1016/j.ecoinf.2026.104069.',
    "chen": 'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD Int. Conf. '
            'Knowl. Discov. Data Min., 2016, pp. 785-794, doi: 10.1145/2939672.2939785.', 
    "ke": 'G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in Adv. Neural Inf. Process. '
          'Syst. (NeurIPS), vol. 30, 2017, pp. 3146-3154.',
    "chua": 'K. Chua, R. Calandra, R. McAllister, and S. Levine, "Deep reinforcement learning in a handful of trials '
            'using probabilistic dynamics models," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 31, 2018.',
    "christiano": 'P. F. Christiano, J. Leike, T. B. Brown, M. Martic, S. Legg, and D. Amodei, "Deep reinforcement '
                  'learning from human preferences," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, 2017, pp. 4299-4307.',
}

# 12 rujukan di luar Referensi/ sudah dicek daring 11 Des 2026 (judul, penulis, venue, tahun, halaman/DOI).
LUAR_KEYS: set[str] = set()


def build_tables() -> dict[str, tuple[str, list[str], list[list[str]]]]:
    """Baca angka final langsung dari CSV agar tidak ada salah salin."""
    # Table I: 8 generators, 5-seed summary
    g8 = pd.read_csv(RINGKAS_8GEN).set_index("generator")
    nama_g = {
        "monodk": "Monod-TimeVAE",
        "v5k5": "Cond. TimeVAE (no trend)",
        "var": "VAR",
        "copula": "Gaussian Copula",
        "timevae_polos": "Plain TimeVAE",
        "timegan": "TimeGAN",
        "difusi": "Diffusion",
    }
    rows_t1 = []
    for k in ["monodk", "v5k5", "var", "copula", "timevae_polos", "timegan", "difusi"]:
        r = g8.loc[k]
        rows_t1.append([
            nama_g[k],
            f"{100 * r.keragaman_12_sensor:.0f}%",
            f"{r.auc_pembeda:.2f}",
            f"{r.dcr_rasio:.1f}x",
            f"{r.jarak_acf:.2f}",
            f"{r.temporal_beda_bermakna:.1f}",
            f"{int(r.wm_5seed_baik)}/{int(r.wm_5seed_buruk)}/{int(r.wm_5seed_sama)}",
            f"{int(r.tstr_5seed_baik)}/{int(r.tstr_5seed_buruk)}/{int(r.tstr_5seed_sama)}",
            f"{r.kepatuhan_dosis_pct:.1f}%",
        ])
    t1 = (
        "TABLE II. FIVE-SEED COMPARISON OF SEVEN GENERATORS UNDER 14-FOLD LOCO",
        ["Generator", "Div.", "AUC↓", "DCR", "ACF↓", "Diff/60↓", "WM(+/-/=)", "TSTR(+/-/=)", "Dose%"],
        rows_t1,
    )

    # Table II: PETS RLHF world model (14-fold LOCO x 5 seeds)
    pets = pd.read_csv(PETS_CSV)
    def count_b(df, b, j):
        s = df[(df.banding == b) & (df.jendela == j)]
        baik = int(((s.p_holm < 0.05) & (s.median_selisih_persen < 0)).sum())
        buruk = int(((s.p_holm < 0.05) & (s.median_selisih_persen > 0)).sum())
        sama = int(len(s) - baik - buruk)
        return f"{baik}/{buruk}/{sama}"

    rows_t2 = [
        ["Real + VAR", count_b(pets, "var vs nyata", "semua"), count_b(pets, "var vs nyata", "dosis_0_6j"),
         count_b(pets, "var vs nol", "semua"), count_b(pets, "var vs nol", "dosis_0_6j")],
        ["Real + Monod-TimeVAE", count_b(pets, "monodk vs nyata", "semua"), count_b(pets, "monodk vs nyata", "dosis_0_6j"),
         count_b(pets, "monodk vs nol", "semua"), count_b(pets, "monodk vs nol", "dosis_0_6j")],
        ["Real + 50/50 Mix", count_b(pets, "campur vs nyata", "semua"), count_b(pets, "campur vs nyata", "dosis_0_6j"),
         count_b(pets, "campur vs nol", "semua"), count_b(pets, "campur vs nol", "dosis_0_6j")],
        ["Real Only (baseline)", "—", "—",
         count_b(pets, "nyata vs nol", "semua"), count_b(pets, "nyata vs nol", "dosis_0_6j")],
    ]
    t2 = (
        "TABLE IV. PETS RLHF WORLD-MODEL EVALUATION (12 SENSORS, BETTER/WORSE/NS, HOLM p < 0.05)",
        ["Training Arm", "vs Real (All)", "vs Real (0-6h)", "vs Zero (All)", "vs Zero (0-6h)"],
        rows_t2,
    )

    # Table III: Placebo-matched event study at 6 h (semua kultur vs kultur akhir K10-K16)
    uji = pd.read_csv(EDA_RINGKAS)
    kurva = pd.read_csv(EDA_KURVA)
    pairs = [
        ("molase", "cod", "Molasses → COD", "mg/L"),
        ("molase", "bod", "Molasses → BOD", "mg/L"),
        ("molase", "toc", "Molasses → TOC", "mg/L"),
        ("nahco3", "ph", "NaHCO3 → pH", "pH"),
        ("nahco3", "tds", "NaHCO3 → TDS", "mg/L"),
        ("alga", "tss", "Algae → TSS", "mg/L"),
    ]
    rows_t3 = []
    for j, s, lbl, unit in pairs:
        u = uji[(uji.jenis == j) & (uji.sensor == s) & (uji.horizon_jam == 6)].iloc[0]
        kc = kurva[(kurva.periode == "K10–K16 (akhir)") & (kurva.jenis == j) & (kurva.sensor == s) & np.isclose(kurva.jam, 6)]
        p_c = wilcoxon(kc.efek).pvalue
        rows_t3.append([
            lbl,
            f"{u.efek_baku:+.2f}",
            f"{100 * u.kesepakatan_arah:.0f}%",
            f"{u.p_holm:.2f}",
            f"{kc.efek.median():+.2f} {unit}",
            f"{100 * (kc.efek > 0).mean():.0f}%",
            f"{p_c:.2f}",
        ])
    t3 = (
        "TABLE V. PLACEBO-MATCHED EVENT STUDY FOR EXPECTED DOSE-RESPONSE PAIRS AT 6 H (ALL RUNS VS. K10–K16; MEDIAN IN SENSOR UNITS)",
        ["Pair (+ expected)", "Std. Eff.", "All Align", "Adj. p", "K10–16 Med.", "K10–16 Align", "K10–16 p"],
        rows_t3,
    )
    # Table I: penyaringan hukum. Angka dicocokkan (11 Des) dgn generative_baseline/outputs/analisis_hukum/
    # ringkasan_status.csv (+ karbonat_dpH, do_aerator_transisi, nh3_uji) dan analisis_pola/uji_pembeda.csv
    # (44 uji, 0 lolos Holm/BH) & tabel_ringkasan_langkah3.csv (baseline 13/14). Ditulis tangan (teks bukti CSV berbahasa Indonesia).
    t0 = (
        "TABLE I. CANDIDATE PHYSICAL AND BIOLOGICAL LAWS CHECKED AGAINST THE REAL LOGS",
        ["Law", "Check", "Verdict"],
        [
            ["COD removal, Monod form", "COD trajectory", "Consistent (COD falls in 14/14 runs; Spearman 0.79)"],
            ["Carbonate buffering (NaHCO3)", "pH after dosing", "Consistent but negligible (median pH +0.005)"],
            ["Temperature limitation (CTMI)", "Growth rate", "Not limiting (fT 0.86–1.00)"],
            ["Light-limited autotrophic growth", "OD680 trend", "Partly: column light 0.16 µmol/m²/s, below compensation (25–30), yet 5 runs grew"],
            ["Mixotrophic growth", "OD680, O2 balance", "Partly: yield 0.07–0.21 g/g plausible, literature model OD680 Spearman 0.02"],
            ["Dosing mass balance", "COD step after dose", "Contradicted (+343 mg/L expected, +2 observed)"],
            ["O2 stoichiometry of COD oxidation", "DO consumption", "Contradicted (fitted O2 per COD 0.02 vs. 0.33)"],
            ["DO balance with aeration (kLa)", "DO level, aerator switching", "Contradicted (33–129% saturation; aerator switch changes DO by 0.05 mg/L)"],
            ["Nitrogen (free NH3, stripping, uptake)", "NH3 trajectory", "Contradicted (Spearman -0.35; MAE 25.0 vs. 23.8 mg/L for a constant)"],
            ["Lamp light proportional to PWM", "Light vs. PWM", "Not valid (r = -0.10)"],
        ],
    )
    # Table III: kepatuhan 10 pola dosis (5 replikat LOCO) + patokan bootstrap data nyata
    pp = pd.read_csv(POLA_5REP)
    pn = pd.read_csv(POLA_NYATA)
    pn = pn[pn.versi == "nyata_bootstrap"]
    rk = pd.read_csv(POLA_5REP_RINGKAS).set_index("versi")
    rn = pd.read_csv(POLA_NYATA_RINGKAS).set_index("versi").loc["nyata_bootstrap"]
    nama_f = {"cod": "COD", "do": "DO", "nh3": "NH3", "ph": "pH", "tds": "TDS", "tss": "TSS"}
    nama_k = {"molase": "molasses", "sesi dosis": "any dose", "NaHCO3": "NaHCO3"}
    kol = ["monodk", "v5k5", "var", "timegan"]
    rows_t4 = []
    for _, q in pn.sort_values(["pola_nyata", "fitur"]).iterrows():
        sel = pp[(pp.fitur == q.fitur) & (pp.kejadian == q.kejadian)].set_index("versi").akurasi_pct
        lbl = f"{nama_f[q.fitur]} after {nama_k[q.kejadian]} ({'effect' if q.pola_nyata == 'ada efek' else 'none'})"
        rows_t4.append([lbl, f"{q.akurasi_pct:.0f}"] + [f"{sel[k]:.0f}" for k in kol])
    rows_t4.append(["All patterns", f"{rn.akurasi_total_pct:.0f}"] + [f"{rk.loc[k, 'akurasi_total_pct']:.0f}" for k in kol])
    t4 = (
        "TABLE III. AGREEMENT (%) WITH 10 POST-DOSE PATTERNS OF THE REAL DATA (5 LOCO REPLICATES; *REAL = BOOTSTRAP OF REAL RUNS)",
        ["Pattern", "Real*", "Monod-TimeVAE", "Cond. TimeVAE", "VAR", "TimeGAN"],
        rows_t4,
    )
    t5 = (
        "TABLE VI. EFFLUENT QUALITY OF THE 14 CULTIVATIONS AGAINST THE INDONESIAN PALM OIL MILL DISCHARGE STANDARD (DAILY MEANS)",
        ["Parameter", "Limit", "Runs met", "Median first day", "Met on last day", "Note"],
        baku_mutu()[0],
    )
    return {"T0": t0, "T1": t1, "T4": t4, "T2": t2, "T3": t3, "T5": t5}


# (gaya, teks). Gaya khusus "TABLE" merujuk kunci tabel di build_tables().
BAGIAN = [
    # ===================== SECTION I =====================
    ("Heading1", "Introduction"),
    ("Heading2", "Background"),
    ("BodyText", "Microalgae grown on palm oil mill effluent (POME) remove part of its organic load and produce biomass "
     "at the same time {mirda}. Operators change aeration and lamp output, and they add sodium bicarbonate (NaHCO3), molasses or fresh inoculum when a culture looks weak. Algae and "
     "bacteria share the removal of organic matter: the algae supply oxygen, while bacteria, or the algae themselves "
     "in mixotrophic mode, consume the carbon {casagli}, {manhaeghe}. Molasses can raise _Chlorella_ biomass for the "
     "same reason {atia}. When to dose, and how much, is still decided by experience."),
    ("BodyText", "The reactors carry low-cost online sensors for chemical oxygen demand (COD), total suspended solids "
     "(TSS), pH, dissolved oxygen (DO), total dissolved solids (TDS), ammonia (NH3) and water temperature, plus the "
     "room conditions every few seconds, the kind of data behind soft sensors and data-driven control {syed}, "
     "{freitas}, {porras}. At the same facility, an earlier study predicted lamp intensity "
     "and aeration from hourly sensor data with R² of 0.99 and 0.96 {mirda}. Our longer-term aim is a dosing "
     "recommender trained with reinforcement learning from human feedback (RLHF) {christiano}. Such a recommender "
     "needs a world model of the reactor, for instance a probabilistic ensemble with trajectory sampling (PETS) "
     "{chua}, that works on a cultivation it has never seen."),
    ("BodyText", "Here the data become the bottleneck. After dropping K3 (a molasses overdose) and K15 (stopped "
     "early), 14 of the 16 runs remain, each {HARI_MIN}–{HARI_MAX} days long. Doses are sparse. In the median run only "
     "{SESI_MED}% of the 15-min intervals contain one, and the share ranges from {SESI_MIN}% to {SESI_MAX}%. Synthetic "
     "data have helped in similar small-data settings {paepae}, {reggan}, {garcia}, {adlc}. Here they are useful only "
     "if the generated runs behave like the reactor, including the way it reacts to a dose."),
    ("BodyText", "Mechanistic knowledge is the obvious way to keep generated runs plausible. A textbook cultivation "
     "model would combine substrate removal {monod}, growth limited by light and temperature {bechet}, {bernard}, and "
     "balances for oxygen and nitrogen {henze}, {emerson}. Whether each of these laws can be seen in 14 noisy runs is "
     "another matter, so we checked them against the logs before building anything. Only the Monod-type decline of "
     "COD survived, and only in a simplified first-order form. We placed that trend under a conditional time-series "
     "variational autoencoder (TimeVAE) {desai}, which learns what the trend leaves unexplained, and named the "
     "generator Monod-TimeVAE."),

    ("Heading2", "Problem Statement"),
    ("BodyText", "The study asks three questions:"),
    ("bulletlist", "Which physical and biological laws can be seen in the POME logs, and in what form can they be "
     "fitted reliably enough to guide data generation?"),
    ("bulletlist", "Is the resulting generator more realistic than six alternatives in temporal structure, diversity "
     "and memorization?"),
    ("bulletlist", "Does its output help predict treatment effects on unseen cultivations, and do the real logs hold a "
     "dose signal to learn from?"),

    ("Heading2", "Objectives"),
    ("BodyText", "To answer them we screened candidate laws on the real logs, compared Monod-TimeVAE with six "
     "generators under 14-fold leave-one-cultivation-out (LOCO) validation, including checks on post-dose patterns, "
     "and measured both its value for world models and the size of the real dose effects."),

    ("Heading2", "Scope and Limitations"),
    ("BodyText", "All data come from one laboratory: 14 cultivations with 12 state and 5 action channels at 15-min "
     "resolution, and every test is run on held-out cultivations. Three channels are not independent measurements. "
     "BOD and TOC are fixed fractions of COD in the dataset, and TSS is computed from turbidity. In several runs the "
     "pump log and the laboratory sheets disagree on dose volume, so we treat a dose only as present or absent. The "
     "kinetic trend covers COD alone, and no RLHF controller is trained here."),

    ("Heading2", "Contributions"),
    ("BodyText", "The paper contributes a check of ten laws against real POME logs, which leaves first-order COD "
     "removal as the only usable one; the Monod-TimeVAE generator, with a leak-checked comparison against six "
     "others; and evidence from an event study and a planted-effect test that the real dose signal is too weak for "
     "synthetic data to improve the world model."),

    # ===================== SECTION II =====================
    ("Heading1", "Related Work"),
    ("Heading2", "Machine Learning for Microalgae Cultivation and World Models"),
    ("BodyText", "Reviews of machine learning in microalgae cultivation describe a shift from purely mechanistic "
     "models toward data-driven and hybrid ones {syed}, {freitas}. Soft sensors estimate expensive variables from "
     "cheap online signals {porras}, and outdoors a model that remembers recent light did better than Monod or Haldane "
     "kinetics {yeh}. For POME reactors, Mirda et al. {mirda} tried linear, ridge, Bayesian ridge, XGBoost {chen} and "
     "LightGBM {ke} regressors to predict light and aeration. Model-based reinforcement learning such as PETS {chua} "
     "needs something else: a model of the next state given a candidate action."),

    ("Heading2", "Kinetic Models of Microalgae Growth and Substrate Removal"),
    ("BodyText", "Monod kinetics tie growth rate to substrate through a maximum rate and a half-saturation constant "
     "{monod}. The activated sludge models use the same form for organic removal {henze}, and ALBA extends it to "
     "algae–bacteria consortia with limits for light, temperature, carbon, nitrogen and oxygen {casagli}. In practice "
     "the extra terms are hard to pin down. Outdoors, Monod, Haldane and exponential models fitted within a few "
     "percent of one another {taborda}, and _Chlorella vulgaris_ models have needed stepwise fitting {kuhfuss} or "
     "response surfaces {pietri} to keep their parameters identifiable. Light and temperature are usually multiplied "
     "onto the growth rate {bechet}, {bernard}, and free ammonia {emerson} inhibits photosynthesis at high pH {azov}. "
     "Universal differential equations place a neural network inside such a model {rackauckas}, which improves the "
     "fit but not identifiability."),

    ("Heading2", "Synthetic Time-Series Generation"),
    ("BodyText", "Statistical generators range from vector autoregression (VAR) {lutkepohl} to Gaussian copulas "
     "{patki}. Deep generators include the VAE {kingma}, TimeVAE {desai}, TimeGAN {yoon} and diffusion models {ho}. On "
     "small water and process datasets, VAE and GAN augmentation lowered soft-sensor RMSE by 21–63% {paepae}, {reggan}, "
     "and on 17 runs of _Nannochloropsis oculata_ a VAE did better than GAN and copula models {garcia}. Fidelity, "
     "utility and privacy trade off {miletic}, {pereira}. Most studies score synthetic series by "
     "training on synthetic and testing on real data (TSTR) {esteban}, and a few add physics to the generator {prism} "
     "or to the evaluation {jia}. We did not find one that first asks which laws the data actually support."),

    # ===================== SECTION III =====================
    ("Heading1", "Methodology"),
    ("Heading2", "Dataset"),
    ("BodyText", "The 16 cultivations of _Chlorella vulgaris_ on POME are labeled K1–K16. We excluded K3, which ended "
     "after 3.7 days following a molasses overdose, and K15, which lasted 1.9 days. The other 14 runs give 22,205 "
     "15-min bins with no missing values. Each bin holds 12 state variables (COD, BOD, TOC, TSS, pH, DO, TDS, NH3, "
     "water and air temperature, humidity and in-water light) and 5 actions (aeration, lamp PWM, and the NaHCO3, "
     "algae and molasses doses), with sensor values averaged and dose volumes summed. Seven runs are labeled "
     "recovering and seven non-recovering, and some analyses compare earlier (K1–K9) with later (K10–K16) runs."),

    ("Heading2", "Screening of Candidate Physical Laws"),
    ("BodyText", "Table I lists the ten laws we tested, those a cultivation model would normally contain, including "
     "mixotrophic growth {manhaeghe}. Some were checked directly on the hourly data around "
     "dosing events. The others were fitted with a hybrid ODE whose four states are OD680, COD, total ammonia and DO. "
     "It is integrated by fourth-order Runge–Kutta with a 1-h step, and a bounded neural term corrects the growth "
     "rate, as in universal differential equations {rackauckas}. We accepted a law only when it reproduced both the "
     "direction and the size of the observed change with parameters inside literature ranges. Separately, we asked "
     "whether the growth-limiting factors (light, temperature, pH and free ammonia {emerson}, {azov}) predict which "
     "runs recover better than a cohort baseline that simply separates earlier from later runs. The 44 candidate "
     "predictors were corrected with both Holm and Benjamini–Hochberg."),
    ("TABLE", "T0"),

    ("Heading2", "COD Trend and Monod-TimeVAE"),
    ("BodyText", "Three forms were fitted to daily COD per regime, leaving one run out at a time: (i) full Monod with "
     "five parameters (_μmax_, _Ks_, yield _Y_, decay _kd_ and inert fraction _f_); (ii) the same with _Ks_ fixed at "
     "20 mg/L, the activated-sludge value {henze}; and (iii) first-order decay toward an inert floor, "
     "_S(t) = S0 [f + (1 − f) exp(−kt)]_. Form (iii) is the limit of Monod kinetics when _Ks_ is large relative to "
     "COD and biomass changes slowly. Identifiability was judged by how often a parameter landed on its bound. "
     "Accuracy is the NRMSE on the left-out run, compared with the median trend of its "
     "regime."),
    ("BodyText", "Monod-TimeVAE treats each run as a trend plus a residual. COD follows the first-order curve, with _k_ "
     "and _f_ drawn from the training runs of the fold and _k_ clipped to their range. BOD and TOC are computed from "
     "COD with the median training ratios, as in the dataset, and the remaining channels take the median trend of "
     "their regime. The residual is modeled by a conditional TimeVAE with 24-h windows (96 steps), 64 hidden units and "
     "an 8-dimensional latent space. At every step it sees hour-of-day encodings and the scaled actions. Windows "
     "overlap by half (stride 48) and are blended with Hann weights. The VAE output is smoother than the logs, so "
     "sub-daily variation is added back by resampling 1-day blocks of real training residuals taken near the same run "
     "time and hour, rescaled to the variance of real 15-min changes. Runs with negative values, pH outside 6.0–10.5 "
     "or an overall rise in COD are discarded."),

    ("Heading2", "Comparison Generators and Validation"),
    ("BodyText", "Six generators serve as comparisons. The most informative is an ablation: the same conditional "
     "TimeVAE with the median regime trend in place of the kinetic one. The others are VAR {lutkepohl}, a Gaussian "
     "copula {patki}, plain TimeVAE {desai}, TimeGAN {yoon} and a 1D diffusion model {ho}. Every generator was "
     "retrained in each of the 14 LOCO folds for seeds 0–4 using only the 13 training runs. An automatic audit "
     "confirmed that nothing from the held-out run reached the synthetic data."),

    ("Heading2", "Evaluation"),
    ("BodyText", "Realism was scored in five ways. Diversity is the ratio of synthetic to real between-run standard "
     "deviation over the 12 channels. A classifier trained to separate real from synthetic windows gives a ROC-AUC, "
     "where 0.5 means it cannot tell them apart. The distance to the closest training record, divided by the typical "
     "real-to-real distance (DCR), checks for copying; values well above 1 are safe. Temporal structure is compared "
     "through autocorrelation at lags of 1, 6, 12 and 24 h and the Ljung–Box Q(24), which gives 60 Wilcoxon tests "
     "with Holm correction. Finally, the synthetic runs were checked against 10 post-dose patterns taken from a "
     "descriptive analysis of the real runs, five responses that appear after a dose and five that do not, scored "
     "on presence, direction, size and duration over 5 replicates per generator. Bootstrapped real runs show the "
     "reachable score."),
    ("BodyText", "Usefulness was tested on predicting the next 15-min change of the 12 states on held-out runs, with "
     "real and synthetic data mixed 1:1. We used linear, random forest and histogram gradient boosting models (36 "
     "model–sensor cells, with augmentation and TSTR). We also trained a PETS world model {chua} of 5 networks on real "
     "data alone or with VAR, Monod-TimeVAE or a 50/50 mix of the two, and a classifier that recognizes the five "
     "treatments. PETS was scored on all transitions and on the 6 h after a dose, relative to a prediction of no "
     "change. Folds were compared with paired Wilcoxon tests and Holm correction at p < 0.05."),

    ("Heading2", "Event Study of Real Dose Effects"),
    ("BodyText", "To measure what a dose really does, dose bins less than 30 min apart were merged into sessions. The "
     "response of a session at horizon _h_ is the value _h_ hours after it starts minus the mean over the hour before. "
     "For comparison we took placebo windows from the same run with no dose from 1 h before to 12 h after, matched on "
     "run day (±2 days) and hour (±1 h). The effect is the response minus the median placebo response. We summarized "
     "it per run, tested it with a Wilcoxon signed-rank test (Holm over the 12 sensors) and standardized it by the "
     "placebo IQR/1.349. Air temperature and humidity are negative controls, since no dose can change them."),

    # ===================== SECTION IV =====================
    ("Heading1", "Results and Discussion"),

    ("Heading2", "Which Laws Hold"),
    ("BodyText", "In Table I, laws that involve a single, well-measured quantity agree with the data, while laws that link several quantities do not. COD fell in all 14 runs, and the Monod removal term "
     "followed its shape (Spearman 0.79). NaHCO3 moved pH in the direction carbonate buffering predicts, but by a "
     "median of +0.005, which is too little to matter. On the other hand, a 280 mL molasses dose should have raised COD "
     "by about 343 mg/L, yet COD rose by 2 mg/L. The ODE needed only 0.02 units of oxygen per unit of COD removed, "
     "where stoichiometry says 0.33. DO ranged from 33% to 129% of saturation, and switching the aerator shifted it by "
     "a median of 0.05 mg/L. A constant predicted NH3 as well as the nitrogen model did. Five runs grew even though the mean light inside the culture was only "
     "0.16 µmol m⁻² s⁻¹, far below the compensation point. For recovery, the cohort baseline already classified 13 of "
     "14 runs correctly, and none of the 44 growth-limitation predictors survived multiple-testing correction. "
     "Physics therefore enters the generator only through the COD trend."),

    ("Heading2", "Identifiable Form of the COD Trend"),
    ("BodyText", "Full Monod could not be identified. In 85.7% of the leave-one-out fits _Ks_ ended on a bound in "
     "both regimes, at 1 mg/L for recovering runs and at 20,000 mg/L for the others, and _kd_ sat on its lower bound in "
     "every recovering fit. Fixing _Ks_ at 20 mg/L did not rescue it and pushed the held-out NRMSE up to 0.636. The "
     "first-order form never touched a bound (_k_ = 0.282 per day and _f_ = 0.140 in recovering runs, 0.315 and 0.165 "
     "in the others). It was barely more accurate, with a held-out NRMSE of 0.547 against 0.556 for full Monod and "
     "0.582 for the median trend, beating the median in only 6 of 14 runs. We kept it for its stable parameters. TSS got no kinetic trend, since neither Monod (NRMSE 1.174) nor first-order "
     "decay (0.996) did better than the median (0.911)."),

    ("Heading2", "Realism of the Synthetic Data"),
    ("BodyText", "Table II and Fig. 1 show the two conditional TimeVAEs well apart from the five standard generators. "
     "The classifier separated Monod-TimeVAE from real data with an AUC of 0.60 (0.54–0.64 across seeds). For the "
     "copula it reached 0.88, for VAR 0.94, for TimeGAN 0.99, and for plain TimeVAE and diffusion 1.00. Monod-TimeVAE "
     "failed 10.2 of the 60 autocorrelation tests, the standard generators 27.4–39.4. It kept 90% of the between-run "
     "diversity where diffusion, TimeGAN, the copula and plain TimeVAE kept 18–68%, and its DCR of 10.1× shows no "
     "copying. Against the ablation the gain is modest. AUC (0.58), ACF distance (0.16) and diversity (90%) were about "
     "the same, and the kinetic trend mainly cut the number of temporal deviations from 14.6 to 10.2. Some of the "
     "realism of both comes from the resampled real residuals."),
    ("TABLE", "T1"),
    ("FIGURE", "F1"),

    ("Heading2", "Dose-Pattern Validation"),
    ("BodyText", "Table III reports the post-dose checks. Monod-TimeVAE passed 53% of them (43–63% across "
     "replicates), the ablation 42%, the standard generators 33–48% and bootstrapped real runs 68%. Where the real data "
     "show no response, Monod-TimeVAE mostly showed none either. It matched the absence of a COD step after doses in "
     "every check, against 30% for the ablation. Where the real data do show a response, it seldom reproduced it (DO "
     "25%, TSS 10%). It avoids inventing dose effects but does not learn the real ones. The replicate ranges overlap, "
     "and the response patterns come from an analysis without placebo matching that the event study below does not "
     "confirm."),
    ("TABLE", "T4"),

    ("Heading2", "Effect on World Models and Treatment Recognition"),
    ("BodyText", "Monod-TimeVAE left the tabular world models almost unchanged. One of 36 cells improved and none got "
     "worse. Trained on its synthetic data alone (TSTR), models matched real-data training in 34 of 36 cells and were "
     "worse in 2, whereas plain TimeVAE, TimeGAN and diffusion were worse in 19–29 cells. VAR, the easiest generator to detect (AUC 0.94), improved 16 "
     "cells and 15 TSTR cells. Its gains include air temperature and humidity, which no dose can influence, so we read "
     "them as regularization rather than learned process behavior. Plain TimeVAE, TimeGAN and diffusion made 10–14 "
     "cells worse."),
    ("BodyText", "PETS (Table IV) did not show the VAR advantage. One of 12 sensors improved over all transitions (TDS, "
     "−0.4%) and none in the hours after a dose. Monod-TimeVAE improved nothing and made 2–3 channels slightly worse "
     "(0.8–3.1%), and the 50/50 mix made no difference. Even when trained on real data alone, PETS did worse than a "
     "no-change prediction on 4 of 12 sensors, so most 15-min changes are noise. Treatment recognition told the same "
     "story. Dosing sessions were detected with a ROC-AUC of 0.43–0.58 from real data and 0.50–0.62 with Monod-TimeVAE "
     "added, and every regression on dose volume had a negative R²."),
    ("TABLE", "T2"),

    ("Heading2", "Why the Real Data Limit Dose-Effect Learning"),
    ("BodyText", "The structure of the data explains much of this. In a typical run COD drops from about 3,360 mg/L on "
     "day 0 to under 500 mg/L by day 8. NH3, TDS and pH, by contrast, vary far more between runs than within them "
     "(between-to-within SD ratios of 5.66, 4.01 and 1.76, against 0.51 for COD). The logs contain 1,382 dose "
     "sessions (615 NaHCO3, 532 molasses and 235 algae), but doses are often given together, so these collapse into "
     "{N_EVENT} separate events. For instance, {CODOSE_PCT}% of molasses sessions start in the same bin as a NaHCO3 "
     "dose. Four runs (K10, K11, K12, K14) hold 74% of all sessions. Only 538 sessions could be matched to a "
     "placebo window, and 79% of those were followed by another dose within 6 h."),
    ("BodyText", "One of the 144 dose–sensor–horizon tests was significant after Holm correction: algae followed by TDS "
     "at 1 h (+23.7 mg/L, standardized effect 0.59, adjusted p = 0.015; Fig. 3). None of the six expected pairs in "
     "Table V reached significance (adjusted p = 1.00 at 6 h, 13 runs), and only 46–62% of runs moved in the expected "
     "direction. The three molasses pairs amount to a single test, because BOD and TOC are proportional to COD. Water "
     "temperature and TDS rose 6–12 h after every type of dose (standardized effects 0.51–0.67 and 0.89), which points "
     "to the time of day or the dosing routine rather than to any chemical. Fig. 2 shows the same thing at run level: "
     "the heavily dosed K11 and K14 and the nearly undosed K2 have the same overall COD decline."),
    ("FIGURE", "F2"),
    ("FIGURE", "F3"),
    ("BodyText", "The later runs (K10–K16, n = 6) look somewhat different. All six pairs had the expected sign at 6 h in "
     "67–83% of them, unlike the earlier runs (Table V, Fig. 4). The effects were still small (for example +7.48 mg/L "
     "COD and +0.06 pH) and not significant (p > 0.2), and the two periods also differ in dosing frequency and in how "
     "the cultures grew."),
    ("TABLE", "T3"),
    ("FIGURE", "F4"),

    ("Heading2", "Effluent Quality against the Discharge Standard"),
    ("BodyText", "Table VI compares the daily means of the 14 runs with the Indonesian discharge standard for palm oil "
     "mill effluent {permenlh}. COD fell by a median of {COD_TURUN}% and dropped below 350 mg/L in {COD_LOLOS} runs, at a "
     "median of day {COD_HARI}; {COD_AKHIR} runs were still below the limit on their last day, and only {COD_TIDAK} never "
     "reached it. This is the decline that the first-order trend describes and that Monod-TimeVAE reproduces. BOD5 "
     "met its limit in {BOD5_LOLOS} runs, but in this dataset it is a fixed fraction of COD and adds no separate "
     "evidence. TSS met the limit in only {TSS_LOLOS} runs because it is estimated from turbidity and includes the "
     "algal biomass, which would be harvested before discharge. pH was within 6–9 on only {PH_PCT}% of days (median "
     "{PH_MED}), raised by photosynthesis and bicarbonate dosing. Total nitrogen and oil and grease were not measured. "
     "The cultivation therefore brings COD within the standard in about a week, but the effluent as a whole would "
     "still need biomass removal and pH correction."),
    ("TABLE", "T5"),

    ("Heading2", "Discussion"),
    ("BodyText", "We draw two lessons. The first is that physics guidance has to be selective. Had we imposed the "
     "dosing mass balance or the DO–aeration balance on the synthetic runs, they would have looked less like this "
     "reactor, not more. The second is that a generator cannot supply information its training data lack. We tested "
     "this by planting known dose effects in the real runs ({T_PAIRS} dose–sensor pairs over 8 scenarios) and "
     "counting how many a gradient boosting model could recover. With real data alone it found {T_HGB_NYATA}. Adding "
     "synthetic runs from a TimeVAE retrained on the planted data gave {T_HGB_GEN}, and adding synthetic runs without "
     "the effect gave {T_HGB_POLOS} (random forest: {T_RF_NYATA}, {T_RF_GEN} and {T_RF_POLOS}). Synthetic data without "
     "the effect dilutes it, and retraining the generator restores it only in part. This test used the ablation model, "
     "which handles doses in the same way as Monod-TimeVAE. The VAR results add a warning: tabular scores can improve "
     "for reasons unrelated to dosing, so synthetic data for control should be judged on the world model itself."),

    # ===================== SECTION V =====================
    ("Heading1", "Conclusion and Future Work"),
    ("BodyText", "Of ten physical and biological laws tested on 14 POME cultivations, only Monod-type COD removal held, "
     "in an identifiable first-order form. Built on that trend, Monod-TimeVAE produced runs that were harder to tell "
     "from real ones than those of five standard generators, and about as realistic as the same TimeVAE without the "
     "trend, with fewer temporal deviations. It did not invent dose effects, but it did not learn the real ones "
     "either, and it did not improve the PETS world model. The limit lies in the data: the dose effects in these logs "
     "are small and overlap in time. In the real runs, the cultivation brought COD below the discharge standard of "
     "350 mg/L in {COD_LOLOS} of 14 runs within a median of {COD_HARI} days, but TSS and pH would still need treatment "
     "before discharge."),
    ("BodyText", "Better treatment prediction needs data collected for that purpose. Dosing trials with one dose type "
     "at a time and 6–12 h between doses, with pump logs checked against the laboratory sheets, would allow dose terms "
     "to be added to the generator and tested."),
]


def runs(texte: str, nomor: dict) -> str:
    texte = re.sub(r"\{(\w+)\}", lambda m: f"[{nomor[m.group(1)]}]", texte)
    out = []
    for i, bagian in enumerate(texte.split("_")):
        if not bagian:
            continue
        rpr = "<w:rPr><w:i/></w:rPr>" if i % 2 else ""
        out.append(f'<w:r>{rpr}<w:t xml:space="preserve">{escape(bagian)}</w:t></w:r>')
    return "".join(out)


def para(gaya: str, isi: str) -> str:
    return f'<w:p><w:pPr><w:pStyle w:val="{gaya}"/></w:pPr>{isi}</w:p>'


def make_ieee_table(caption: str, headers: list[str], rows: list[list[str]]) -> str:
    """Bangun tabel WordprocessingML ringkas bergaya IEEE (Times New Roman 7.5pt, garis atas/bawah)."""
    cap_p = (
        '<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="60"/><w:jc w:val="center"/></w:pPr>'
        '<w:r><w:rPr><w:b/><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr>'
        f'<w:t xml:space="preserve">{escape(caption)}</w:t></w:r></w:p>'
    )
    tbl_pr = (
        '<w:tblPr>'
        '<w:tblW w:w="5000" w:type="pct"/>'
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
        '<w:tblCellMar>'
        '<w:top w:w="30" w:type="dxa"/><w:bottom w:w="30" w:type="dxa"/>'
        '<w:left w:w="40" w:type="dxa"/><w:right w:w="40" w:type="dxa"/>'
        '</w:tblCellMar>'
        '</w:tblPr>'
    )

    def cell(text: str, bold: bool = False, align: str = "center", bottom_border: bool = False) -> str:
        tc_pr = "<w:tcPr>"
        if bottom_border:
            tc_pr += '<w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>'
        tc_pr += "</w:tcPr>"
        b_xml = "<w:b/>" if bold else ""
        return (
            f'<w:tc>{tc_pr}'
            f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="0" w:after="0" w:line="200" w:lineRule="auto"/><w:jc w:val="{align}"/></w:pPr>'
            f'<w:r><w:rPr>{b_xml}<w:sz w:val="15"/><w:szCs w:val="15"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p></w:tc>'
        )

    tr_list = []
    # Header row
    tr_list.append(
        "<w:tr><w:trPr><w:tblHeader/></w:trPr>"
        + "".join(cell(h, bold=True, align="left" if i == 0 else "center", bottom_border=True) for i, h in enumerate(headers))
        + "</w:tr>"
    )
    # Data rows
    for row in rows:
        tr_list.append(
            "<w:tr>"
            + "".join(cell(v, bold=False, align="left" if i == 0 else "center") for i, v in enumerate(row))
            + "</w:tr>"
        )
    spacer = '<w:p><w:pPr><w:spacing w:before="0" w:after="80"/></w:pPr></w:p>'
    return cap_p + "<w:tbl>" + tbl_pr + "".join(tr_list) + "</w:tbl>" + spacer


def make_ieee_figure(rid: str, doc_id: int, png_path: str, caption: str, width_in: float = 3.42) -> str:
    """Bangun paragraf gambar Strict OOXML (pas 1 kolom IEEE) + caption IEEE."""
    with open(png_path, "rb") as f:
        hdr = f.read(24)
    w_px, h_px = struct.unpack(">II", hdr[16:24])
    cx = int(width_in * 914400)
    cy = int(cx * h_px / w_px)
    name = os.path.basename(png_path)
    img_p = (
        '<w:p><w:pPr><w:keepNext/><w:spacing w:before="100" w:after="40"/><w:jc w:val="center"/></w:pPr>'
        '<w:r><w:drawing>'
        '<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/>'
        '<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{doc_id}" name="{escape(name)}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://purl.oclc.org/ooxml/drawingml/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic xmlns:a="http://purl.oclc.org/ooxml/drawingml/main">'
        '<a:graphicData uri="http://purl.oclc.org/ooxml/drawingml/picture">'
        '<pic:pic xmlns:pic="http://purl.oclc.org/ooxml/drawingml/picture">'
        '<pic:nvPicPr>'
        f'<pic:cNvPr id="{doc_id}" name="{escape(name)}"/>'
        '<pic:cNvPicPr/>'
        '</pic:nvPicPr>'
        '<pic:blipFill>'
        f'<a:blip r:embed="{rid}"/>'
        '<a:stretch><a:fillRect/></a:stretch>'
        '</pic:blipFill>'
        '<pic:spPr>'
        f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        '</pic:spPr>'
        '</pic:pic>'
        '</a:graphicData>'
        '</a:graphic>'
        '</wp:inline>'
        '</w:drawing></w:r></w:p>'
    )
    cap_p = (
        '<w:p><w:pPr><w:jc w:val="both"/><w:spacing w:before="20" w:after="100" w:line="210" w:lineRule="auto"/></w:pPr>'
        '<w:r><w:rPr><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr>'
        f'<w:t xml:space="preserve">{escape(caption)}</w:t></w:r></w:p>'
    )
    return img_p + cap_p


def ganti_teks(p: str, baru: str) -> str:
    """Ganti seluruh run paragraf dgn satu run (format run pertama dipertahankan)."""
    rpr = re.search(r"<w:r>\s*(<w:rPr>.*?</w:rPr>)", p, flags=re.S)
    head = p[:p.index("<w:r>")] if "<w:r>" in p else p[:p.rindex("</w:p>")]
    return head + f'<w:r>{rpr.group(1) if rpr else ""}<w:t xml:space="preserve">{escape(baru)}</w:t></w:r></w:p>'


def main() -> int:
    d = pd.read_csv(DATA_CSV)
    pct = 100 * d.n_sesi / d.n_sampel
    hari = (d.n_sampel + 28) / 96
    assert len(d) == 14 and (pct < 2).sum() == 7, (len(d), (pct < 2).sum())
    angka = {
        "SESI_MED": f"{pct.median():.1f}",
        "SESI_MIN": f"{pct.min():.0f}",
        "SESI_MAX": f"{pct.max():.0f}",
        "HARI_MIN": f"{hari.min():.0f}",
        "HARI_MAX": f"{hari.max():.0f}",
    }
    sesi = pd.read_csv(SESI_CSV)
    awal = sesi.groupby(["kultur", "i_mulai"]).jenis.apply(set)
    mol = sesi[sesi.jenis == "molase"].merge(sesi[sesi.jenis == "nahco3"], on=["kultur", "i_mulai"])
    assert len(sesi) == 1382, len(sesi)
    angka["N_EVENT"] = f"{len(awal):,}"
    angka["CODOSE_PCT"] = f"{100 * len(mol) / (sesi.jenis == 'molase').sum():.0f}"
    # uji efek tanam realistis (18 Nov): pasangan (skenario, aksi, sensor, kelompok) ditemukan di horizon mana pun;
    # 8 skenario (tinggi_menetap dibuang: generator NaN saat DO dipatok 0)
    for lengan, kunci in [("nyata", "NYATA"), ("sint_gen", "GEN"), ("sint_polos", "POLOS")]:
        t = pd.read_csv(TANAM.format(lengan))
        t = t[t.ditanam & (t.skenario != "tinggi_menetap")]
        g = t.groupby(["model", "skenario", "aksi", "fitur", "generasi"]).ditemukan.any().groupby("model").agg(["sum", "count"])
        angka[f"T_HGB_{kunci}"], angka[f"T_RF_{kunci}"] = str(int(g.loc["HGB", "sum"])), str(int(g.loc["RF", "sum"]))
        angka["T_PAIRS"] = str(int(g.loc["HGB", "count"]))
    angka.update(baku_mutu()[1])
    isi_angka = lambda t: re.sub(r"\{([A-Z_0-9]+)\}", lambda m: angka[m.group(1)], t)

    tables = build_tables()
    bagian = [
        (g, t if g in ("TABLE", "FIGURE") else isi_angka(t))
        for g, t in BAGIAN
    ]

    nomor: dict[str, int] = {}
    for g, t in bagian:
        if g in ("TABLE", "FIGURE"):
            continue
        for k in re.findall(r"\{(\w+)\}", t):
            nomor.setdefault(k, len(nomor) + 1)
    hilang = set(nomor) - set(REF)
    assert not hilang, f"Referensi belum terdaftar: {hilang}"

    z = zipfile.ZipFile(TEMPLATE)
    x = z.read("word/document.xml").decode("utf8")
    a, b = x.index("<w:body>") + len("<w:body>"), x.index("</w:body>")
    body = x[a:b]
    blok = re.findall(r"<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>|<w:sectPr.*?</w:sectPr>", body, flags=re.S)
    gaya = [
        re.search(r'<w:pStyle w:val="([^"]+)"', p).group(1) if re.search(r'<w:pStyle w:val="([^"]+)"', p) else "-"
        for p in blok
    ]
    i_intro = gaya.index("Heading1")
    i_akhir = max(i for i, p in enumerate(blok) if gaya[i] == "references" and "<w:sectPr" in p)
    kepala = blok[:i_intro]
    kepala[0] = ganti_teks(kepala[0], JUDUL)
    kepala[1] = ""
    # blok penulis: template berisi 6 penulis isian (blok 3 = penulis 1-4 di seksi 4 kolom, blok 8-9 = penulis 5-6).
    i_pen = next(i for i, q in enumerate(kepala) if "Given Name Surname" in q and "<w:sectPr" in q)
    ppr = re.search(r"<w:pPr>.*?</w:pPr>", kepala[i_pen], flags=re.S).group(0)
    ppr = re.sub(r'<w:cols w:num="4"[^>]*/>', '<w:cols w:space="36pt"/>', ppr)
    rp = lambda miring: f'<w:rPr>{"<w:i/>" if miring else ""}<w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
    runs_pen = "".join(
        f'<w:r>{rp(j in (1, 2))}{"<w:br/>" if j else ""}<w:t xml:space="preserve">{escape(t)}</w:t></w:r>'
        for j, t in enumerate(PENULIS))
    kepala[i_pen] = f"<w:p>{ppr}{runs_pen}</w:p>"
    for i, q in enumerate(kepala):
        if i != i_pen and "Given Name Surname" in q:
            assert "<w:sectPr" not in q
            kepala[i] = ""
    assert "<w:sectPr" not in blok[1]
    i_abs = gaya.index("Abstract")
    kepala[i_abs] = para(
        "Abstract",
        '<w:r><w:rPr><w:i/></w:rPr><w:t xml:space="preserve">Abstract</w:t></w:r>'
        '<w:r><w:t xml:space="preserve">—' + escape(isi_angka(ABSTRAK)) + "</w:t></w:r>",
    )
    i_kw = gaya.index("Keywords")
    kepala[i_kw] = para(
        "Keywords",
        '<w:r><w:rPr><w:i/></w:rPr><w:t xml:space="preserve">Keywords</w:t></w:r>'
        '<w:r><w:t xml:space="preserve">—' + escape(KATA_KUNCI) + "</w:t></w:r>",
    )

    isi = []
    media_files: list[tuple[str, str, str]] = []  # (rid, target_in_word, src_path)
    fig_idx = 0
    for g, t in bagian:
        if g == "TABLE":
            cap, hdr, rws = tables[t]
            isi.append(make_ieee_table(cap, hdr, rws))
        elif g == "FIGURE":
            fig_idx += 1
            rid = f"rId{100 + fig_idx}"
            src_path, caption = FIGURES[t]
            assert os.path.exists(src_path), f"Gambar tidak ditemukan: {src_path}"
            media_files.append((rid, f"media/paper_fig{fig_idx}.png", src_path))
            isi.append(make_ieee_figure(rid, 100 + fig_idx, src_path, isi_angka(caption)))
        else:
            isi.append(para(g, runs(t, nomor)))

    isi.append(para("Heading5", runs("References", nomor)))
    urut = sorted(nomor, key=nomor.get)
    kutip = lambda s: re.sub(r'"([^"]*)"', r"“\1”", s)
    isi += [para("references", runs(kutip(REF[k]), nomor)) for k in urut]

    akhir = blok[i_akhir]
    ppr = re.search(r"<w:pPr>.*?</w:pPr>", akhir, flags=re.S).group(0)
    isi.append(f"<w:p>{ppr}</w:p>")
    baru = x[:a] + "".join(kepala + isi + blok[i_akhir + 1:]) + x[b:]

    # Update [Content_Types].xml & word/_rels/document.xml.rels untuk PNG
    rels_xml = z.read("word/_rels/document.xml.rels").decode("utf8")
    rel_entries = "".join(
        f'<Relationship Id="{rid}" Type="http://purl.oclc.org/ooxml/officeDocument/relationships/image" Target="{tgt}"/>'
        for rid, tgt, _ in media_files
    )
    rels_xml = rels_xml.replace("</Relationships>", rel_entries + "</Relationships>")

    ctypes_xml = z.read("[Content_Types].xml").decode("utf8")
    if 'Extension="png"' not in ctypes_xml:
        ctypes_xml = ctypes_xml.replace(
            '<Default Extension="xml" ContentType="application/xml"/>',
            '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>',
        )

    shutil.copy(TEMPLATE, OUT + ".tmp")
    with zipfile.ZipFile(OUT + ".tmp") as zin, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename == "word/document.xml":
                data = baru.encode("utf8")
            elif it.filename == "word/_rels/document.xml.rels":
                data = rels_xml.encode("utf8")
            elif it.filename == "[Content_Types].xml":
                data = ctypes_xml.encode("utf8")
            zout.writestr(it, data)
        for _, tgt, src_path in media_files:
            with open(src_path, "rb") as mf:
                zout.writestr("word/" + tgt, mf.read())
    os.remove(OUT + ".tmp")

    luar = [k for k in urut if k in LUAR_KEYS]
    print(f"-> {OUT}")
    print(f"   {len(bagian)} blok isi (3 tabel + {len(media_files)} gambar IEEE), {len(urut)} rujukan.")
    print("   Rujukan di luar Referensi/: " + ", ".join(f"[{nomor[k]}] {k}" for k in luar))
    return 0


if __name__ == "__main__":
    sys.exit(main())

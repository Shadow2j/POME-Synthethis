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
-> Monod-TimeVAE_Paper_Lengkap_2026-12-11.docx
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
TEMPLATE = os.path.join(HERE, "..", "..", "conference-template-letter (1).docx")
FIG_DIR = os.path.join(HERE, "gambar")
OUT = os.path.join(HERE, "Monod-TimeVAE_Paper_Lengkap_2026-12-11.docx")

FIGURES = {
    "F1": (
        os.path.join(FIG_DIR, "fig1_generator_benchmark.png"),
        "Fig. 1. Five-seed LOCO comparison across eight generators: (a) discriminator ROC-AUC vs. temporal ACF "
        "distance (marker area proportional to 12-sensor diversity), and (b) tabular world-model augmentation "
        "outcomes across 36 model–sensor cells (Holm p < 0.05).",
    ),
    "F2": (
        os.path.join(FIG_DIR, "fig2_cod_per_cultivation_doses.png"),
        "Fig. 2. Daily average COD trajectories for all 14 cultivations with dosing session strips at the top of "
        "each panel (N: NaHCO3, A: algae, M: molasses). Densely dosed runs (K11, K14) and near-undosed runs "
        "(K2, K13) follow similar macro COD decay curves.",
    ),
    "F3": (
        os.path.join(FIG_DIR, "fig3_event_study_heatmap.png"),
        "Fig. 3. Placebo-matched standardized dose–response effects across 12 sensors and four post-dose horizons. "
        "Bold boxes mark the six physically expected pairs; '*' denotes Holm significance (p < 0.05, algae -> TDS "
        "at 1 h only). Water temperature and TDS rise uniformly at 6–12 h across all three dose types.",
    ),
    "F4": (
        os.path.join(FIG_DIR, "fig4_direction_alignment_6h.png"),
        "Fig. 4. Cultivation-level standardized effects at 6 h post-dose for the six physically expected pairs, "
        "stratified by sensor hardware: K1–K9 (ESP32, lab-interpolated) vs. K10–K16 (Chemins, native logger). "
        "Vertical bars indicate group medians.",
    ),
}

JUDUL = ("Monod-TimeVAE: Physics-Guided Data Generation for Treatment Prediction Models in Microalgae "
         "Cultivation Using POME-Based Media")

ABSTRAK = (
    "Data-driven treatment prediction and reinforcement-learning world models for microalgae cultivation on "
    "palm oil mill effluent (POME) are constrained by scarce cultivation cycles and rare, overlapping dosing "
    "events. This study introduces Monod-TimeVAE, a physics-guided multivariate time-series generator that "
    "couples an identifiable first-order substrate-removal trend (the low-substrate limit of Monod kinetics) "
    "for chemical oxygen demand (COD) with a conditionally encoded TimeVAE for residual dynamics across "
    "12 online sensor channels at 15-min resolution. Evaluated across 14 complete POME cultivations under "
    "a leak-audited 14-fold leave-one-cultivation-out (LOCO) protocol over five random seeds, Monod-TimeVAE "
    "achieves the highest overall realism among five standard baselines (VAR, Gaussian copula, plain TimeVAE, "
    "TimeGAN, and diffusion), yielding the lowest discriminator AUC (0.60 vs. 0.88–1.00), closest temporal "
    "autocorrelation structure (ACF distance 0.18; 10.2/60 significant differences vs. 27.4–39.4), 90% "
    "12-sensor diversity, and no memorization (DCR ratio 10.1x). However, high generative fidelity does not "
    "translate into downstream world-model gains: while VAR improves 16/36 tabular machine-learning cells "
    "through regularization despite poor fidelity (AUC 0.94), neither VAR nor Monod-TimeVAE improves the "
    "probabilistic ensemble world model (PETS) used for RLHF control (0/12 sensors improved in 0–6 h "
    "post-dose windows). A placebo-matched event study across 1,382 real dosing sessions explains this gap: "
    "only 1/144 dose–sensor–horizon tests is statistically significant after Holm correction, none of six "
    "physically expected dose–response pairs reach significance (p_holm >= 0.57), and 79% of evaluable "
    "sessions are confounded by another dose within 6 h. Restricting to native-logger Chemins runs (K10–K16, "
    "n = 6) aligns all six expected pairs in the positive direction at 6 h (67–83% of runs), yet magnitudes "
    "remain small and underpowered (p >= 0.22). These findings show that Monod-TimeVAE faithfully reproduces "
    "real POME cultivation dynamics without fabricating absent causal effects, and that improving downstream "
    "treatment prediction requires cleaner dosing protocols or explicit mechanistic dose-response priors."
)

KATA_KUNCI = ("microalgae, palm oil mill effluent, synthetic data, time-series generation, variational autoencoder, "
              "Monod kinetics, treatment prediction, world model, event study")

REF = {  # kunci -> rujukan IEEE. LUAR = tidak ada di Referensi/MD, cek ulang sebelum dikirim.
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
    "henze": 'M. Henze, W. Gujer, T. Mino, and M. C. M. van Loosdrecht, Activated Sludge Models ASM1, ASM2, ASM2d and ASM3, '
             'IWA Scientific and Technical Report No. 9. London, U.K.: IWA Publishing, 2000.',   # LUAR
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
              '(ICLR), 2014, arXiv:1312.6114.',   # LUAR
    "desai": 'A. Desai, C. Freeman, Z. Wang, and I. Beaver, "TimeVAE: A variational auto-encoder for multivariate time '
             'series generation," arXiv:2111.08095, 2021.',   # LUAR
    "yoon": 'J. Yoon, D. Jarrett, and M. van der Schaar, "Time-series generative adversarial networks," in Adv. Neural '
            'Inf. Process. Syst. (NeurIPS), vol. 32, 2019.',   # LUAR
    "ho": 'J. Ho, A. Jain, and P. Abbeel, "Denoising diffusion probabilistic models," in Adv. Neural Inf. Process. Syst. '
          '(NeurIPS), vol. 33, 2020, pp. 6840-6851.',   # LUAR
    "patki": 'N. Patki, R. Wedge, and K. Veeramachaneni, "The synthetic data vault," in Proc. IEEE Int. Conf. Data Sci. '
             'Adv. Anal. (DSAA), 2016, pp. 399-410, doi: 10.1109/DSAA.2016.49.',   # LUAR
    "lutkepohl": 'H. Lütkepohl, New Introduction to Multiple Time Series Analysis. Berlin, Germany: Springer, 2005.',  # LUAR
    "esteban": 'C. Esteban, S. L. Hyland, and G. Rätsch, "Real-valued (medical) time series generation with recurrent '
               'conditional GANs," arXiv:1706.02633, 2017.',   # LUAR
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
            'Knowl. Discov. Data Min., 2016, pp. 785-794, doi: 10.1145/2939672.2939785.',   # LUAR
    "ke": 'G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in Adv. Neural Inf. Process. '
          'Syst. (NeurIPS), vol. 30, 2017.',   # LUAR
    "chua": 'K. Chua, R. Calandra, R. McAllister, and S. Levine, "Deep reinforcement learning in a handful of trials '
            'using probabilistic dynamics models," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 31, 2018.',  # LUAR
    "christiano": 'P. F. Christiano, J. Leike, T. B. Brown, M. Martic, S. Legg, and D. Amodei, "Deep reinforcement '
                  'learning from human preferences," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, 2017.',  # LUAR
}

LUAR_KEYS = {"henze", "kingma", "desai", "yoon", "ho", "patki", "lutkepohl", "esteban", "chen", "ke", "chua", "christiano"}


def build_tables() -> dict[str, tuple[str, list[str], list[list[str]]]]:
    """Baca angka final langsung dari CSV agar tidak ada salah salin."""
    # Table I: 8 generators, 5-seed summary
    g8 = pd.read_csv(RINGKAS_8GEN).set_index("generator")
    nama_g = {
        "monodk": "Monod-TimeVAE",
        "v5k5": "TimeVAE (v5k5)",
        "v8": "TimeVAE + Kernel (v8)",
        "var": "VAR",
        "copula": "Gaussian Copula",
        "timevae_polos": "Plain TimeVAE",
        "timegan": "TimeGAN",
        "difusi": "Diffusion",
    }
    rows_t1 = []
    for k in ["monodk", "v5k5", "v8", "var", "copula", "timevae_polos", "timegan", "difusi"]:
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
        "TABLE I. FIVE-SEED COMPARISON OF EIGHT GENERATORS UNDER 14-FOLD LOCO",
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
        "TABLE II. PETS RLHF WORLD-MODEL EVALUATION (12 SENSORS, BETTER/WORSE/NS, HOLM p < 0.05)",
        ["Training Arm", "vs Real (All)", "vs Real (0-6h)", "vs Zero (All)", "vs Zero (0-6h)"],
        rows_t2,
    )

    # Table III: Placebo-matched event study at 6 h (all 14 vs Chemins K10-K16)
    uji = pd.read_csv(EDA_RINGKAS)
    kurva = pd.read_csv(EDA_KURVA)
    pairs = [
        ("molase", "cod", "Molasses -> COD", "mg/L"),
        ("molase", "bod", "Molasses -> BOD", "mg/L"),
        ("molase", "toc", "Molasses -> TOC", "mg/L"),
        ("nahco3", "ph", "NaHCO3 -> pH", "pH"),
        ("nahco3", "tds", "NaHCO3 -> TDS", "mg/L"),
        ("alga", "tss", "Algae -> TSS", "mg/L"),
    ]
    rows_t3 = []
    for j, s, lbl, unit in pairs:
        u = uji[(uji.jenis == j) & (uji.sensor == s) & (uji.horizon_jam == 6)].iloc[0]
        kc = kurva[(kurva.generasi == "K10–K16 (Chemins)") & (kurva.jenis == j) & (kurva.sensor == s) & np.isclose(kurva.jam, 6)]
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
        "TABLE III. PLACEBO-MATCHED EVENT STUDY FOR EXPECTED DOSE-RESPONSE PAIRS AT 6 H",
        ["Pair (+ expected)", "Std. Eff.", "All Align", "p_holm", "Chemins Med.", "Ch. Align", "Ch. p"],
        rows_t3,
    )
    return {"T1": t1, "T2": t2, "T3": t3}


# (gaya, teks). Gaya khusus "TABLE" merujuk kunci tabel di build_tables().
BAGIAN = [
    # ===================== SECTION I =====================
    ("Heading1", "Introduction"),
    ("Heading2", "Background"),
    ("BodyText", "Palm oil mill effluent (POME) is a high-strength organic wastewater, and its treatment with microalgae "
     "couples pollutant removal with biomass production {mirda}. In such systems, the culture is not left to grow on its "
     "own: operators intervene with aeration, artificial light, sodium bicarbonate (NaHCO3) as a pH buffer and carbon "
     "source, molasses as an organic carbon supplement, and additional microalgae inoculum. Mixed algae-bacteria "
     "consortia remove organic matter through both photosynthetic oxygen supply and heterotrophic or mixotrophic "
     "metabolism {casagli}, {manhaeghe}, and an organic carbon source such as molasses can raise _Chlorella_ biomass "
     "under mixotrophic growth {atia}. Choosing when and how much of each treatment to apply is therefore part of "
     "operating the reactor."),
    ("BodyText", "Low-cost online sensors now record water quality (chemical oxygen demand (COD), total suspended solids "
     "(TSS), pH, dissolved oxygen (DO), total dissolved solids (TDS), ammonia (NH3), water temperature) and ambient "
     "conditions at sub-minute resolution, which makes data-driven monitoring and control of microalgae cultivation "
     "possible {syed}, {freitas}, {porras}. A previous study on POME cultivations at the same facility predicted the "
     "required light intensity and aeration rate from hourly sensor data with gradient-boosted trees, reaching R² of "
     "0.99 and 0.96 with a chronological split inside each cultivation cycle {mirda}. Extending this capability toward "
     "autonomous reinforcement learning from human feedback (RLHF) {christiano} requires a dynamics world model—such as "
     "a probabilistic ensemble with trajectory sampling (PETS) {chua}—and treatment predictors that generalize to unseen "
     "cultivations across all five treatments, including the three dosing actions."),
    ("BodyText", "The dataset used here consists of 16 cultivation runs (K1–K16) of microalgae on POME-based media, "
     "recorded every 5 s and aggregated to 15-min intervals. Two runs are excluded (K3, molasses overdose; K15, "
     "incomplete), leaving 14 cultivations of {HARI_MIN} to {HARI_MAX} days each (22,205 15-min bins in total). "
     "Fourteen runs are few for training models that must generalize to a new cultivation, and dosing events are rare "
     "and uneven: in half of the runs fewer than 2% of the 15-min intervals contain a dose (median {SESI_MED}%, range "
     "{SESI_MIN}–{SESI_MAX}%). Synthetic data generation is a common response to small datasets {paepae}, {reggan}, "
     "{garcia}, {adlc}, but generated time series are useful only if they preserve both the natural process dynamics "
     "and the treatment–response signals needed by downstream models."),
    ("BodyText", "Mechanistic knowledge can constrain these dynamics. Monod kinetics links substrate consumption to "
     "biomass growth {monod}, and its limit for a substrate concentration far below the half-saturation constant is "
     "first-order decay, the form commonly used for organic matter removal {henze}. This work therefore combines an "
     "identifiable kinetic trend for COD with a conditionally encoded time-series variational autoencoder (TimeVAE) "
     "{desai} that models the remaining non-mechanistic variation, and names the resulting generator Monod-TimeVAE."),

    ("Heading2", "Problem Statement"),
    ("BodyText", "This study addresses four linked research questions:"),
    ("bulletlist", "Which kinetic trend formulation (full Monod, fixed-Ks Monod, or first-order decay) best describes "
     "daily COD and TSS trajectories while remaining parameter-identifiable across 14 real POME cultivations?"),
    ("bulletlist", "How does Monod-TimeVAE compare against seven alternative generators (two conditioned TimeVAE "
     "variants and five standard baselines: VAR, Gaussian copula, plain TimeVAE, TimeGAN, and diffusion) in fidelity, "
     "temporal autocorrelation, multivariate diversity, and memorization?"),
    ("bulletlist", "Does augmenting training data with Monod-TimeVAE improve downstream treatment prediction models "
     "(tabular world models, the PETS RLHF world model, and direct treatment recognizers) on unseen cultivations?"),
    ("bulletlist", "To what extent do the real observational sensor logs themselves contain consistent, statistically "
     "detectable causal effects from NaHCO3, microalgae inoculum, and molasses dosing?"),

    ("Heading2", "Objectives"),
    ("bulletlist", "To identify a parsimonious, parameter-identifiable kinetic trend for COD and embed it inside a "
     "conditioned TimeVAE architecture (Monod-TimeVAE)."),
    ("bulletlist", "To benchmark Monod-TimeVAE against seven generators across five random seeds under a strict, "
     "leak-audited 14-fold leave-one-cultivation-out (LOCO) protocol."),
    ("bulletlist", "To evaluate downstream utility on both tabular world models (Linear, Random Forest, HistGradientBoosting) "
     "and the PETS neural-ensemble world model across all-time and 0–6 h post-dose windows, as well as direct "
     "treatment recognition."),
    ("bulletlist", "To diagnose the empirical dose–response signal in the real dataset through a placebo-matched event "
     "study with negative ambient controls and sensor-generation stratification (ESP32 vs. Chemins)."),

    ("Heading2", "Scope and Limitations"),
    ("bulletlist", "Data originate from one laboratory facility: 14 complete cultivations with 12 sensor/ambient state "
     "channels and 5 action channels resampled to 15-min resolution. All evaluations use unseen cultivations (LOCO)."),
    ("bulletlist", "Two sensor generations are present: K1–K9 (ESP32, where COD, DO, TDS, and water temperature follow "
     "daily lab-point interpolation) and K10–K16 (Chemins native online loggers)."),
    ("bulletlist", "Dosing timestamps are taken from the pump log; because logged volumes disagree with laboratory "
     "sheets in several runs, binary dosing indicators are used as the primary dosing representation."),
    ("bulletlist", "The kinetic core models COD (with BOD and TOC derived via physical ratios); remaining channels use "
     "empirical group trends. Policy optimization (RLHF controller training) is outside the scope of this paper."),

    ("Heading2", "Contributions"),
    ("BodyText", "First, we present Monod-TimeVAE and establish via leave-one-out identifiability analysis why "
     "first-order COD decay (the low-substrate Monod limit) is identifiable where full five-parameter Monod is not. "
     "Second, we provide a leak-free, five-seed LOCO benchmark of eight time-series generators showing that "
     "Monod-TimeVAE achieves substantially higher temporal and distributional fidelity than standard baselines. "
     "Third, we demonstrate empirically that generative fidelity does not automatically yield downstream world-model "
     "improvement—exposing regularization artifacts in tabular models—and trace this bottleneck directly to weak, "
     "heavily confounded dosing signals in the real observational logs."),

    # ===================== SECTION II =====================
    ("Heading1", "Related Work"),
    ("Heading2", "Machine Learning for Microalgae Cultivation and World Models"),
    ("BodyText", "Reviews of machine learning in microalgae systems report a shift from purely mechanistic models toward "
     "data-driven and hybrid models for monitoring and prediction of biomass and water quality {syed}, {freitas}. "
     "Software sensors estimate variables that are expensive to measure from cheap online signals {porras}, and "
     "data-driven models incorporating light history can outperform Monod and Haldane models in outdoor cultivation "
     "{yeh}. Closest to this work, Mirda et al. {mirda} compared five regressors (linear, ridge, Bayesian ridge, "
     "XGBoost {chen}, and LightGBM {ke}) to predict light intensity and aeration in POME cultivations, splitting each "
     "cultivation chronologically. In model-based reinforcement learning, probabilistic ensembles with trajectory "
     "sampling (PETS) {chua} predict next-state transitions under candidate control actions to support RLHF-style "
     "decision making {christiano}. Evaluating such models on whole unseen cultivations (LOCO) is substantially harder "
     "than chronological splits because baseline water quality differs markedly across batches."),

    ("Heading2", "Kinetic Models of Microalgae Growth and Substrate Removal"),
    ("BodyText", "The Monod model relates specific growth rate to substrate concentration through a maximum rate and a "
     "half-saturation constant {monod}. Activated sludge models adopt the same form for heterotrophic organic matter "
     "removal {henze}, and the ALBA model extends it to algae–bacteria consortia with light, temperature, carbon, "
     "nitrogen, and oxygen limitation {casagli}. Outdoor comparisons found Monod, Haldane, and exponential models within "
     "a few percent of each other {taborda}; mechanistic models of _Chlorella vulgaris_ require stepwise fitting and "
     "cross-validation to keep parameters identifiable {kuhfuss}; and response-surface embedding reduces free parameters "
     "{pietri}. Light and temperature enter as multiplicative factors {bechet}, {bernard}, while free ammonia {emerson} "
     "can inhibit photosynthesis {azov}. Universal differential equations embed neural networks inside mechanistic "
     "cores {rackauckas}. Across small bioprocess datasets, however, multi-parameter kinetic models frequently suffer "
     "from non-identifiability, where disparate parameter sets fit equally well."),

    ("Heading2", "Synthetic Time-Series Generation and Physics-Informed Evaluation"),
    ("BodyText", "Classical statistical generators include vector autoregression (VAR) {lutkepohl} and Gaussian copula "
     "models {patki}, whereas deep generators include variational autoencoders (VAE) {kingma}, TimeVAE {desai}, "
     "TimeGAN {yoon}, and denoising diffusion models {ho}. In water and bioprocess soft-sensing, VAE and GAN "
     "augmentation reduced RMSE by 21–63% on small datasets {paepae}, {reggan}, and VAE outperformed GAN and copula "
     "models on 17 tabular runs of _Nannochloropsis oculata_ {garcia}. Confidence-driven augmentation (ADLC) targets "
     "uncertain regions of feature space {adlc}. Yet tabular and time-series benchmarks caution that fidelity, utility, "
     "and privacy trade off {miletic}, {pereira}. Evaluation typically relies on train-on-synthetic, test-on-real (TSTR) "
     "{esteban}, supplemented by physics-informed synthesis {prism} or physics-informed evaluation {jia}. Few studies "
     "jointly evaluate multi-seed LOCO fidelity, temporal autocorrelation, RLHF world-model utility, and the underlying "
     "observational dose–response identifiability on the same bioprocess dataset."),

    # ===================== SECTION III =====================
    ("Heading1", "Methodology"),
    ("Heading2", "Dataset and Preprocessing"),
    ("BodyText", "Sixteen laboratory POME cultivations of _Chlorella vulgaris_ (K1–K16) were logged at 5 s (water/air "
     "sensors) and 10 s (power/controller) intervals. Two incomplete or anomalous runs (K3, 3.7 days, molasses overdose; "
     "K15, 1.9 days) were excluded, leaving 14 full cultivations spanning {HARI_MIN} to {HARI_MAX} days (22,205 15-min "
     "bins, zero missing values). Each bin contains 12 state variables—COD, BOD, TOC, TSS, pH, DO, TDS, NH3, water "
     "temperature, air temperature, relative humidity, and in-water irradiance (_solar_radiation_)—and 5 action channels "
     "(aeration level, light PWM, NaHCO3, microalgae inoculum, and molasses doses). Continuous channels were averaged "
     "and dosing volumes summed per 15-min bin. Runs were grouped into two empirical recovery regimes (7 recovering vs. "
     "7 non-recovering) and two hardware generations: K1–K9 (ESP32, with daily lab interpolation on COD, DO, TDS, and "
     "water temperature) and K10–K16 (Chemins online sensors)."),

    ("Heading2", "Kinetic Trend Selection and Monod-TimeVAE Architecture"),
    ("BodyText", "To prevent unphysical drift while maintaining parameter identifiability, we tested three mechanistic "
     "forms for daily COD and TSS trajectories under leave-one-cultivation-out fitting per regime: (i) full coupled "
     "Monod kinetics (5 parameters: _mu_max_, _Ks_, yield _Y_, decay _kd_, inert fraction _f_inert_), (ii) fixed-_Ks_ "
     "Monod (_Ks_ = 20 mg/L from activated-sludge literature {henze}), and (iii) first-order COD decay with an inert "
     "floor, _S(t) = S_inert + (S0 - S_inert) exp(-k t)_, which is the exact low-substrate limit of Monod kinetics "
     "(_S << Ks_) with only two parameters (_k_ and _f_inert_). Identifiability was judged by the fraction of "
     "leave-one-out fits hitting optimization bounds and by parameter dispersion."),
    ("BodyText", "In Monod-TimeVAE, each cultivation trajectory is decomposed into a macro trend plus a residual. For "
     "COD, the macro trend follows the first-order kinetic curve fitted strictly on the training cultivations of each "
     "LOCO fold (sampling _k_ within the training-fold min–max range); BOD and TOC are recomputed after generation "
     "from COD via their empirical physical ratios so that stoichiometric consistency is preserved. The remaining "
     "channels use empirical regime trends. Residuals are modeled by a conditional TimeVAE (window _W_ = 96 steps = "
     "24 h, hidden size 64, latent dimension 8) that receives per-step calendar-hour sin/cos encodings and scaled action "
     "channels in both encoder and decoder, uses replicate-padded convolutions, generates overlapping windows (stride "
     "_W_/2) blended with Hann weights, and injects covariance-matched white noise estimated from real training residuals. "
     "Synthetic sequences are passed through a lightweight physics filter rejecting negative state values, pH outside "
     "[6.0, 10.5], or net-rising COD trajectories."),

    ("Heading2", "Baseline Generators and Leak-Free LOCO Protocol"),
    ("BodyText", "We compare Monod-TimeVAE against seven generators trained strictly inside each fold of a 14-fold LOCO "
     "split across five random seeds (0–4): two conditioned TimeVAE ablations without kinetic COD trends—v5k5 (empirical "
     "regime trend) and v8 (v5k5 plus an empirical post-dose kernel)—and five standard baselines: VAR {lutkepohl}, "
     "Gaussian copula {patki}, plain unconditioned TimeVAE {desai}, TimeGAN {yoon}, and a 1D denoising diffusion model "
     "{ho}. For every fold _k_, all preprocessors, kinetic fits, and generators are fit exclusively on the 13 training "
     "cultivations; synthetic trajectories derived from the held-out cultivation are verified to be zero rows by an "
     "automated leakage audit."),

    ("Heading2", "Evaluation Metrics and Downstream World Models"),
    ("BodyText", "Generative quality is assessed across five axes (averaged over 5 seeds): (1) 12-sensor inter-run "
     "diversity (ratio of synthetic to real cross-run standard deviation); (2) discriminator ROC-AUC on 15-min state, "
     "first-difference, and time features (0.50 = indistinguishable from real); (3) memorization via distance-to-closest-"
     "record (DCR) ratio relative to real-to-real nearest neighbors (ratio >> 1 indicates no copying); (4) temporal "
     "fidelity via lag-1, 6, 12, and 24 h autocorrelation distance and Ljung-Box Q(24) across 12 sensors (60 paired "
     "Wilcoxon tests with Holm correction); and (5) dose-pattern compliance across 10 empirical post-dose rules."),
    ("BodyText", "Downstream utility is measured on next-step state-delta prediction (_s_{t+1} - s_t_) under 14-fold "
     "LOCO (1:1 real-to-synthetic augmentation ratio, 5 seeds): (a) three tabular regressors (Linear, Random Forest, "
     "HistGradientBoosting) across 12 sensors (36 model–sensor cells) in both augmentation and TSTR settings; (b) the "
     "PETS neural-ensemble world model {chua} (5 probabilistic networks, 10% internal validation, 35 epochs) comparing "
     "real-only, +VAR, +Monod-TimeVAE, and +50/50 VAR–Monod mix on all-time transitions and 0–6 h post-dose windows, "
     "benchmarked against a zero-change baseline; and (c) direct treatment recognition (5 classifiers/regressors across "
     "all five actions). Paired Wilcoxon tests across the 14 folds with Holm correction determine statistical "
     "significance (p_holm < 0.05)."),

    ("Heading2", "Exploratory Event Study of Real Dose-Response Effects"),
    ("BodyText", "To test whether real sensor logs contain consistent causal dosing effects, we merged dosing bins "
     "separated by <= 30 min into discrete dosing sessions and performed a placebo-matched event study. For each session "
     "starting at index _i_, the sensor response at horizon _h_ (0–12 h) is _R[i, h] = x[i+h] - mean(x[i-4:i])_. "
     "Placebo candidates are dose-free windows (no dose from 1 h before to 12 h after) within the same cultivation, "
     "matched by cultivation age (+/- 2 days) and time of day (+/- 1 h) to control diurnal cycles. Session effect is "
     "response minus median matched placebo response; cultivation-level effect is the median across sessions, tested "
     "across cultivations via Wilcoxon signed-rank with Holm correction across 12 sensors per (dose type, horizon). "
     "Standardized effect size divides median effect by placebo dispersion (IQR/1.349). Air temperature and humidity "
     "serve as negative controls (external to the reactor; in-water irradiance is excluded as a control because it "
     "responds to lamp control and turbidity)."),

    # ===================== SECTION IV =====================
    ("Heading1", "Results and Discussion"),

    ("Heading2", "Kinetic Trend Identifiability"),
    ("BodyText", "Full five-parameter Monod fitting proved unidentifiable on the 14 cultivations: _Ks_ hit its search "
     "bound in 85.7% of leave-one-out fits in both regimes (1.0 mg/L in recovering runs; 20,000 mg/L in non-recovering "
     "runs), and _kd_ hit its lower bound in 100% of recovering fits. Fixing _Ks_ = 20 mg/L did not resolve _kd_ "
     "boundary collapse (100% in recovering runs) and degraded out-of-sample COD NRMSE to 0.636. By contrast, first-order "
     "COD decay (the low-substrate Monod limit) exhibited 0% boundary hits across all leave-one-out folds, yielding "
     "stable rate constants (_k_ = 0.282 day^-1, _f_inert_ = 0.140 for recovering; _k_ = 0.315 day^-1, _f_inert_ = "
     "0.165 for non-recovering) and outperforming the empirical median trend on 14/14 cultivations when fitted per "
     "cultivation (median COD NRMSE 0.277 vs. 0.582; median RMSE 189.3 vs. 502.0 mg/L). For TSS, neither Monod (NRMSE "
     "1.174) nor first-order decay (0.996) improved out-of-sample over the empirical median (0.911), confirming that "
     "mechanistic guidance should be restricted to COD (with BOD and TOC derived stoichiometrically)."),

    ("Heading2", "Synthetic Data Fidelity Across Eight Generators"),
    ("BodyText", "Table I and Fig. 1 summarize the five-seed LOCO comparison across all eight generators. Monod-TimeVAE and its "
     "conditioned TimeVAE siblings (v5k5, v8) decisively outperform all five standard baselines in distributional and "
     "temporal realism. Monod-TimeVAE achieves a discriminator AUC of 0.60 (range 0.54–0.64), compared with 0.88 for "
     "Gaussian copula, 0.94 for VAR, 0.99 for TimeGAN, and 1.00 for plain TimeVAE and diffusion. In temporal structure, "
     "Monod-TimeVAE yields an ACF distance of 0.18 with the fewest significant deviations from real dynamics (10.2/60 "
     "tests, range 9–12), whereas VAR (27.4), copula (31.8), diffusion (28.8), plain TimeVAE (31.6), and TimeGAN "
     "(39.4) distort autocorrelation across most channels. Monod-TimeVAE preserves 90% of real 12-sensor cross-run "
     "diversity (vs. 18% for diffusion and 61–68% for TimeGAN, copula, and plain TimeVAE), shows no memorization "
     "(DCR ratio 10.1x), and attains the highest mean dose-pattern compliance (52.7%, range 43.3–63.3%), although "
     "overlapping five-replicate ranges preclude claiming statistical superiority on compliance alone."),
    ("TABLE", "T1"),
    ("FIGURE", "F1"),

    ("Heading2", "Downstream Utility: Tabular Models, PETS World Model, and Treatment Recognition"),
    ("BodyText", "Despite superior realism, Monod-TimeVAE yields neutral performance in tabular world-model "
     "augmentation (1/36 cells significantly improved, 0 degraded, 35 unchanged; TSTR 0/2/34). Conversely, VAR "
     "improves 16/36 tabular cells (0 degraded) and 15/36 TSTR cells despite its high discriminator AUC (0.94), while "
     "unconditioned deep baselines substantially degrade performance (10–14/36 cells worse in augmentation; 19–29/36 "
     "worse in TSTR). Crucially, inspecting VAR's gains reveals a regularization artifact rather than learned process "
     "physics: VAR improves ambient weather channels unaffected by dosing (air temperature, humidity), pulls "
     "predictions toward the zero-change baseline, and fails to transfer its gains to the PETS neural-ensemble world "
     "model."),
    ("BodyText", "Table II reports the 14-fold, five-seed PETS evaluation. Because PETS already incorporates ensemble "
     "bootstrapping and internal validation regularization, VAR's tabular advantage vanishes (1/12 sensors improved "
     "all-time [TDS -0.4%]; 0/12 in 0–6 h post-dose windows). Monod-TimeVAE improves 0/12 sensors (slightly worsening "
     "2 ambient channels all-time and 3 channels in post-dose windows by 0.8–3.1%), and a 50/50 VAR–Monod mix is "
     "strictly neutral (0/0/12 in both windows). Moreover, real-only PETS itself underperforms the trivial zero-change "
     "baseline on 4/12 sensors all-time (DO, humidity, NH3, TDS) and on NH3 in post-dose windows (+4.1%), indicating "
     "that short-horizon 15-min dynamics are noise-dominated. Direct treatment recognition confirms the same limit: "
     "across five classifiers on unseen cultivations, dosing-session ROC-AUC remains near chance (0.48–0.64), and "
     "although Monod-TimeVAE slightly reduces linear/ridge regression RMSE for algae and molasses (-0.014 to -0.018), "
     "all models still yield negative R² relative to a zero baseline."),
    ("TABLE", "T2"),

    ("Heading2", "Diagnostic Event Study: Why Real Data Limit Dose-Effect Learning"),
    ("BodyText", "Exploratory characterization of the 14 real cultivations clarifies the downstream bottleneck. Across "
     "all runs, intra-cultivation variation is dominated by monotonic COD removal (inter-to-intra SD ratio 0.51; "
     "median COD drops from ~3,360 mg/L on day 0 to <500 mg/L by day 8), whereas NH3 (5.66), TDS (4.01), and pH "
     "(1.76) are dominated by batch-level offsets. Across the 1,382 recorded dosing sessions (615 NaHCO3, 532 molasses, "
     "235 algae), dosing is heavily skewed toward four runs (K10, K11, K12, and K14 account for 74% of sessions) and "
     "highly clustered in time: only 538 sessions have matched dose-free placebos, and 79% of those evaluable sessions "
     "are followed by another dose within 6 h."),
    ("BodyText", "In the placebo-matched event study (144 dose–sensor–horizon tests), only one non-target pair reaches "
     "statistical significance after Holm correction (algae -> TDS at 1 h: +23.7 mg/L, standardized effect 0.59, "
     "p_holm = 0.015; Fig. 3). As shown in Table III, none of the six physically expected dose–response pairs are significant "
     "across all 14 cultivations (p_holm = 1.00 at 6 h; directional alignment 46–62%). Furthermore, water temperature "
     "and TDS rise similarly 6–12 h after all three dose types (standardized effects 0.51–0.67 and 0.89), pointing to "
     "time-of-day or operational routine confounding rather than chemical-specific responses. Per-cultivation visual "
     "trajectories (Fig. 2) confirm that densely dosed runs (K11, K14) and near-undosed runs (K2, K13) exhibit nearly identical "
     "macro COD decay curves."),
    ("FIGURE", "F2"),
    ("FIGURE", "F3"),
    ("BodyText", "Stratifying by sensor hardware reveals an important nuance (Table III and Fig. 4). When "
     "restricted to the Chemins native-logger subset (K10–K16, n = 6), all six physically expected pairs align in the "
     "positive direction at 6 h (67–83% of cultivations), whereas K1–K9 (ESP32 lab-interpolated channels) show mostly "
     "negative or noisy medians. Nevertheless, even in K10–K16 the median effects remain small relative to natural "
     "daily variation (+7.48 mg/L COD, +0.06 pH, +4.60 mg/L TSS) and statistically underpowered (p >= 0.22)."),
    ("TABLE", "T3"),
    ("FIGURE", "F4"),

    ("Heading2", "Implications for Physics-Guided Augmentation"),
    ("BodyText", "Taken together, these results resolve the apparent paradox between generative fidelity and downstream "
     "utility. Monod-TimeVAE succeeds at its core generative goal: it reproduces realistic multivariate trajectories, "
     "temporal autocorrelation, and cross-batch diversity without memorization, far surpassing standard statistical "
     "and deep baselines. However, any faithful data-driven generator can only replicate the statistical structure "
     "present in its training set; it cannot invent causal dose–response dynamics that are weak, confounded by "
     "overlapping interventions, or blurred by lab interpolation in the real logs. Evaluating synthetic data solely "
     "with tabular ML or in-cultivation splits risks mistaking regularization artifacts (as seen with VAR) or data "
     "leakage for genuine process understanding. For RLHF world models in bioprocess control, realistic generative "
     "augmentation must therefore be paired with cleaner experimental dosing protocols or explicit mechanistic "
     "dose–response priors."),

    # ===================== SECTION V =====================
    ("Heading1", "Conclusion and Future Work"),
    ("BodyText", "This paper introduced Monod-TimeVAE, a physics-guided time-series generator combining an identifiable "
     "first-order COD decay trend with a conditional TimeVAE for POME-based microalgae cultivation, and evaluated it "
     "against seven generators under a leak-audited 14-fold LOCO protocol over five seeds. Monod-TimeVAE delivered the "
     "strongest overall realism and temporal fidelity (discriminator AUC 0.60, ACF distance 0.18, 90% 12-sensor "
     "diversity, DCR 10.1x), outperforming VAR, Gaussian copula, plain TimeVAE, TimeGAN, and diffusion. At the same "
     "time, rigorous downstream evaluation showed that neither Monod-TimeVAE nor baseline generators improved the PETS "
     "RLHF world model on unseen cultivations, and a placebo-matched event study traced this limitation directly to "
     "weak, heavily overlapping dosing signals in the real observational logs (79% of sessions confounded within 6 h; "
     "0/24 expected physical pairs significant)."),
    ("BodyText", "Future work should prioritize three directions: (1) conducting controlled dosing trials with clean "
     "inter-dose spacing (>= 6–12 h) on native online Chemins sensors to isolate true causal responses; (2) reconciling "
     "pump-log volumes with laboratory treatment sheets to enable quantitative dose–response modeling; and (3) "
     "embedding explicit mechanistic dose-perturbation terms (e.g., carbonate buffering for NaHCO3 and organic loading "
     "for molasses) into the Monod-TimeVAE generator once calibrated on controlled experiments."),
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
        '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="120" w:after="60"/></w:pPr>'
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
            f'<w:p><w:pPr><w:jc w:val="{align}"/><w:spacing w:before="0" w:after="0" w:line="200" w:lineRule="auto"/></w:pPr>'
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
        '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="100" w:after="40"/></w:pPr>'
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

    tables = build_tables()
    bagian = [
        (g, t if g in ("TABLE", "FIGURE") else re.sub(r"\{([A-Z_]+)\}", lambda m: angka[m.group(1)], t))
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
    assert "<w:sectPr" not in blok[1]
    i_abs = gaya.index("Abstract")
    kepala[i_abs] = para(
        "Abstract",
        '<w:r><w:rPr><w:i/></w:rPr><w:t xml:space="preserve">Abstract</w:t></w:r>'
        '<w:r><w:t xml:space="preserve">—' + escape(ABSTRAK) + "</w:t></w:r>",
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
            isi.append(make_ieee_figure(rid, 100 + fig_idx, src_path, caption))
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

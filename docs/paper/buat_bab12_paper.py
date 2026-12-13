"""Draf BAB 1 (Introduction) & BAB 2 (Related Work) paper Monod-TimeVAE di template konferensi IEEE (6 Des 2026).

Template: ../../conference-template-letter (1).docx (US Letter, 2 kolom; tidak diubah). Keputusan pengguna 6 Des: bahasa
Inggris, struktur skripsi di dalam template (latar belakang, rumusan masalah, tujuan, batasan, manfaat; tinjauan pustaka),
sitasi IEEE. Pustaka dari ../PUSTAKA_REFERENSI_2026-12-06.md (Referensi/MD); rujukan bertanda LUAR di REF tidak ada di
Referensi/ dan perlu dicek pengguna. Angka hasil eksperimen sengaja TIDAK ditulis di BAB 1-2 (abstrak menyusul).

Cara kerja: salin template -> pertahankan judul, penulis, abstrak, kata kunci (paragraf + section break aslinya), ganti
isi contoh template (Introduction s.d. daftar pustaka contoh) dgn teks di BAGIAN; paragraf terakhir pembawa section break
2 kolom dipakai ulang tanpa isi. Sitasi ditulis {kunci} -> [n] menurut urutan pertama muncul.
    python buat_bab12_paper.py            # -> Monod-TimeVAE_BAB1-2_2026-12-06.docx (menolak menimpa)
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import zipfile
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(HERE, "..", "..", "augmentasi_rlhf", "outputs", "prediksi_treatment_b_2026-12-06_bagian1_data.csv")
TEMPLATE = os.path.join(HERE, "..", "..", "conference-template-letter (1).docx")
OUT = os.path.join(HERE, "Monod-TimeVAE_BAB1-2_2026-12-06.docx")

JUDUL = ("Monod-TimeVAE: Data Generation for Improving Treatment Prediction Models in Microalgae Cultivation "
         "Using POME-Based Media")
ABSTRAK = ("[To be written after all experiments are complete.] This draft contains Section I (Introduction) and "
           "Section II (Related Work) only.")
KATA_KUNCI = ("microalgae, palm oil mill effluent, synthetic data, time-series generation, variational autoencoder, "
              "Monod kinetics, treatment prediction")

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
}

# (gaya, teks). Teks boleh memuat {kunci} sitasi dan _miring_.
BAGIAN = [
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
     "(TSS), pH, dissolved oxygen (DO), total dissolved solids, ammonia, temperature) and ambient conditions at "
     "sub-minute resolution, which makes data-driven monitoring and control of microalgae cultivation possible "
     "{syed}, {freitas}, {porras}. A previous study on POME cultivations at the same facility predicted the required "
     "light intensity and aeration rate from hourly sensor data with gradient-boosted trees, reaching R² of 0.99 and "
     "0.96 with a chronological split inside each cultivation cycle {mirda}. The present work extends that line from two "
     "continuous treatments to all five treatments, including the three dosing actions."),
    ("BodyText", "The dataset used here consists of 16 cultivation runs (K1-K16) of microalgae on POME-based media, "
     "recorded every 5 s and aggregated to 15-min intervals. Two runs are excluded (K3, molasses overdose; K15, "
     "incomplete), leaving 14 cultivations of {HARI_MIN} to {HARI_MAX} days each. Fourteen runs are few for training "
     "models that must generalize to a new cultivation, and dosing events are rare: in half of the runs fewer than 2% of "
     "the 15-min intervals contain a dose (median {SESI_MED}%, range {SESI_MIN}-{SESI_MAX}%). Synthetic data generation is a common response to small datasets {paepae}, {reggan}, "
     "{garcia}, {adlc}, but generated time series are useful only if they preserve the dynamics that the downstream "
     "model needs."),
    ("BodyText", "Mechanistic knowledge can constrain these dynamics. Monod kinetics links substrate consumption to "
     "biomass growth {monod}, and its limit for a substrate concentration far below the half-saturation constant is "
     "first-order decay, the form commonly used for organic matter removal {henze}. This work therefore combines a "
     "kinetic trend for COD with a time-series variational autoencoder (TimeVAE) {desai} that models the remaining, "
     "non-mechanistic variation, and names the resulting generator Monod-TimeVAE."),
    ("Heading2", "Problem Statement"),
    ("BodyText", "This study addresses the following questions:"),
    ("bulletlist", "Can the five treatments (aeration, NaHCO3, microalgae inoculum, molasses, and light) be recognized "
     "from the online sensor record of a cultivation that the model has never seen?"),
    ("bulletlist", "Which form of kinetic trend (full Monod, first-order, or a Monod model with a literature "
     "half-saturation constant) describes the daily COD and TSS trajectories of the real cultivations, with parameters "
     "that can be identified from the data?"),
    ("bulletlist", "Does adding data from Monod-TimeVAE improve treatment prediction compared with training on real "
     "data only, and compared with five other generators?"),
    ("Heading2", "Objectives"),
    ("bulletlist", "To build a treatment prediction task from sensor windows, evaluated with leave-one-cultivation-out "
     "(LOCO) cross-validation, using five standard machine learning models and the metrics RMSE, MSE, MAE, R², MAPE, "
     "ROC curves and the area under the ROC curve (AUC)."),
    ("bulletlist", "To select an identifiable kinetic trend for COD and TSS and to embed it in a TimeVAE generator "
     "(Monod-TimeVAE)."),
    ("bulletlist", "To compare model performance before and after adding synthetic data from Monod-TimeVAE and from five "
     "baseline generators (vector autoregression, Gaussian copula, plain TimeVAE, TimeGAN, and a diffusion model), and "
     "to explain the observed differences."),
    ("Heading2", "Scope and Limitations"),
    ("bulletlist", "Data come from one facility: 14 usable cultivations with 12 sensor and ambient variables at 15-min "
     "resolution. Results are reported for unseen cultivations (LOCO), not for later periods of the same cultivation."),
    ("bulletlist", "Dose times are taken from the pump log. Logged volumes disagree with laboratory sheets for several "
     "runs, so volume regression is reported with that caveat and detection of a dose is treated as the primary target."),
    ("bulletlist", "The prediction task recognizes which treatment was just applied from the sensor response around the "
     "dosing time. Learning a dosing policy (which dose an operator should give next) is outside the scope and is left "
     "to the reinforcement-learning recommender that uses this data."),
    ("bulletlist", "The kinetic part models COD (and TSS where identifiable) only; the other variables keep empirical "
     "trends. Machine learning models use default hyperparameters without metaheuristic tuning."),
    ("Heading2", "Benefits"),
    ("BodyText", "For practice, a treatment recognizer that works on unseen cultivations can audit dosing records and "
     "flag doses that left no trace in the sensors, and the generator supplies training data for the world model of a "
     "treatment recommender. For research, the study gives an evaluation on unseen cultivations of synthetic process "
     "data with a kinetic trend, including tests for parameter identifiability and for leakage, and a comparison with "
     "five standard generators on the same task."),

    ("Heading1", "Related Work"),
    ("Heading2", "Machine Learning for Microalgae Cultivation and Treatment Prediction"),
    ("BodyText", "Reviews of machine learning in microalgae systems report a shift from purely mechanistic models toward "
     "data-driven and hybrid models for monitoring and prediction of biomass and water quality {syed}, {freitas}. "
     "Software sensors estimate variables that are expensive to measure from cheap online signals, using either "
     "model-driven or data-driven estimators {porras}. Data-driven models that include the light history can outperform "
     "Monod and Haldane growth models in outdoor cultivation {yeh}. Closest to this work, Mirda et al. {mirda} compared "
     "five regressors (linear, ridge, Bayesian ridge, XGBoost {chen}, and LightGBM {ke}) with four hyperparameter "
     "optimization strategies to predict light intensity and aeration in POME cultivations; XGBoost tuned with grey "
     "wolf optimization performed best. That study split each cultivation chronologically, so the test period shared "
     "the conditions of its training period. The present work keeps the same five model families but tests on whole "
     "cultivations left out of training and adds the three dosing treatments, which are rare events."),
    ("Heading2", "Kinetic Models of Microalgae Growth and Substrate Removal"),
    ("BodyText", "The Monod model relates the specific growth rate to substrate concentration through a maximum rate and "
     "a half-saturation constant {monod}. Activated sludge models use the same form for heterotrophic removal of "
     "organic matter {henze}, and the ALBA model extends it to algae-bacteria consortia with light, temperature, "
     "carbon, nitrogen and oxygen limitation {casagli}. For microalgae, comparisons on outdoor cultivations found Monod, "
     "Haldane and exponential models within a few percent of each other {taborda}; mechanistic models of _Chlorella "
     "vulgaris_ need stepwise fitting and cross-validation to keep parameters identifiable {kuhfuss}; and embedding "
     "response surfaces in a logistic model reduces the number of free parameters while predicting new light and "
     "nutrient conditions {pietri}. Light and temperature effects are usually added as multiplicative factors {bechet}, "
     "{bernard}, and free ammonia, computed from total ammonia, pH and temperature {emerson}, can inhibit algal "
     "photosynthesis {azov}. Universal differential equations embed neural networks inside such mechanistic models "
     "{rackauckas}. A common difficulty across these studies is parameter identifiability when data are few: several "
     "parameter sets fit equally well, which limits the use of fitted kinetics for generating new data."),
    ("Heading2", "Synthetic Data Generation for Small Process Datasets"),
    ("BodyText", "Statistical generators include vector autoregression (VAR) {lutkepohl} and copula models {patki}. "
     "Deep generators include the variational autoencoder (VAE) {kingma} and its time-series form TimeVAE {desai}, "
     "which decomposes a series into trend, seasonality and residual; the time-series GAN (TimeGAN) {yoon}; and "
     "denoising diffusion models {ho}. In water and process applications, VAE-generated data improved nitrogen and "
     "phosphorus soft sensors by 23-63% in RMSE {paepae}, and a regression GAN with similarity filtering reduced the "
     "RMSE of an anaerobic digestion soft sensor by 21% {reggan}. For microalgae, VAE, GAN and copula models expanded 17 "
     "cultivation runs of _Nannochloropsis oculata_ a hundredfold, with the VAE giving the closest distributions "
     "{garcia}. ADLC, developed on data from the same research group, augments low-confidence regions of the feature "
     "space and tunes the ensemble with metaheuristics {adlc}. Studies on tabular data warn that no generator wins "
     "everywhere and that utility, fidelity and privacy trade off {miletic}, {pereira}."),
    ("Heading2", "Physics-Informed Generation and Evaluation"),
    ("BodyText", "Synthetic data are usually judged by training on synthetic and testing on real data (TSTR) {esteban}. "
     "Physics can enter the generator, as in the Beer-Lambert image synthesis of microalgae in turbid POME {prism}, or "
     "the evaluation, as in physics-informed TSTR where mechanistic models trained on synthetic trajectories are tested "
     "on real ones {jia}. Hybrid models that join a mechanistic core with a learned residual have been proposed for "
     "microalgae {freitas}, {rackauckas}, but their use as data generators for treatment prediction has not been "
     "evaluated."),
    ("Heading2", "Research Gap"),
    ("BodyText", "Previous treatment prediction for POME microalgae covered only the continuous treatments (light and "
     "aeration) and tested within the same cultivation {mirda}. Previous microalgae data generators were purely "
     "statistical and were evaluated on tabular end-point data, not on sensor time series with rare dosing events "
     "{garcia}. Kinetic models of COD removal and growth are well established {monod}, {henze}, {casagli}, but their "
     "identifiability on a small set of real cultivations, and their value as the trend component of a deep generator, "
     "have not been tested. This work addresses these three gaps on the same set of POME cultivations."),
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


def ganti_teks(p: str, baru: str) -> str:
    """Ganti seluruh run paragraf dgn satu run (format run pertama dipertahankan)."""
    rpr = re.search(r"<w:r>\s*(<w:rPr>.*?</w:rPr>)", p, flags=re.S)
    head = p[:p.index("<w:r>")] if "<w:r>" in p else p[:p.rindex("</w:p>")]
    return head + f'<w:r>{rpr.group(1) if rpr else ""}<w:t xml:space="preserve">{escape(baru)}</w:t></w:r></w:p>'


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"Menolak menimpa {OUT}")
    import pandas as pd
    d = pd.read_csv(DATA_CSV)   # per kultur: n_sampel (bin dgn jendela lengkap), n_sesi (bin berisi dosis)
    pct = 100 * d.n_sesi / d.n_sampel
    hari = (d.n_sampel + 28) / 96   # + 28 bin tepi jendela (t-1 j .. t+6 j)
    assert len(d) == 14 and (pct < 2).sum() == 7, (len(d), (pct < 2).sum())
    angka = {"SESI_MED": f"{pct.median():.1f}", "SESI_MIN": f"{pct.min():.0f}", "SESI_MAX": f"{pct.max():.0f}",
             "HARI_MIN": f"{hari.min():.0f}", "HARI_MAX": f"{hari.max():.0f}"}
    bagian = [(g, re.sub(r"\{([A-Z_]+)\}", lambda m: angka[m.group(1)], t)) for g, t in BAGIAN]
    nomor = {}
    for _, t in bagian:
        for k in re.findall(r"\{(\w+)\}", t):
            nomor.setdefault(k, len(nomor) + 1)
    hilang = set(nomor) - set(REF)
    assert not hilang, hilang

    z = zipfile.ZipFile(TEMPLATE)
    x = z.read("word/document.xml").decode("utf8")
    a, b = x.index("<w:body>") + len("<w:body>"), x.index("</w:body>")
    body = x[a:b]
    blok = re.findall(r"<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>|<w:sectPr.*?</w:sectPr>", body, flags=re.S)
    gaya = [re.search(r'<w:pStyle w:val="([^"]+)"', p).group(1) if re.search(r'<w:pStyle w:val="([^"]+)"', p)
            else "-" for p in blok]
    i_intro = gaya.index("Heading1")
    i_akhir = max(i for i, p in enumerate(blok) if gaya[i] == "references" and "<w:sectPr" in p)
    kepala = blok[:i_intro]
    # judul, catatan sub-judul, abstrak, kata kunci
    kepala[0] = ganti_teks(kepala[0], JUDUL)
    kepala[1] = ""   # catatan template "Note: Sub-titles are not captured..." (paragraf biasa, tanpa section break)
    assert "<w:sectPr" not in blok[1]
    i_abs = gaya.index("Abstract")
    kepala[i_abs] = para("Abstract", '<w:r><w:rPr><w:i/></w:rPr><w:t xml:space="preserve">Abstract</w:t></w:r>'
                         '<w:r><w:t xml:space="preserve">—' + escape(ABSTRAK) + "</w:t></w:r>")
    i_kw = gaya.index("Keywords")
    kepala[i_kw] = para("Keywords", '<w:r><w:rPr><w:i/></w:rPr><w:t xml:space="preserve">Keywords</w:t></w:r>'
                        '<w:r><w:t xml:space="preserve">—' + escape(KATA_KUNCI) + "</w:t></w:r>")
    isi = [para(g, runs(t, nomor)) for g, t in bagian]
    isi.append(para("Heading5", runs("References", nomor)))
    urut = sorted(nomor, key=nomor.get)
    kutip = lambda t: re.sub(r'"([^"]*)"', r"“\1”", t)   # kutip lurus -> melengkung (gaya IEEE)
    isi += [para("references", runs(kutip(REF[k]), nomor)) for k in urut]
    # paragraf pembawa section break 2 kolom: buang isinya, simpan pPr (sectPr)
    akhir = blok[i_akhir]
    ppr = re.search(r"<w:pPr>.*?</w:pPr>", akhir, flags=re.S).group(0)
    isi.append(f"<w:p>{ppr}</w:p>")
    baru = x[:a] + "".join(kepala + isi + blok[i_akhir + 1:]) + x[b:]

    shutil.copy(TEMPLATE, OUT + ".tmp")
    with zipfile.ZipFile(OUT + ".tmp") as zin, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename == "word/document.xml":
                data = baru.encode("utf8")
            zout.writestr(it, data)
    os.remove(OUT + ".tmp")
    luar = [k for k in urut if k in ("henze", "kingma", "desai", "yoon", "ho", "patki", "lutkepohl", "esteban", "chen", "ke")]
    print(f"-> {OUT}: {len(BAGIAN)} paragraf isi, {len(urut)} rujukan; di luar Referensi/: "
          + ", ".join(f"[{nomor[k]}] {k}" for k in luar))
    return 0


if __name__ == "__main__":
    sys.exit(main())

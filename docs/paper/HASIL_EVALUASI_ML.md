# Hasil evaluasi ML: Ensemble Copula + TimeVAE Orde-1 dan generator pembanding

Dibuat otomatis oleh `docs/paper/buat_hasil_evaluasi_ml.py` dari CSV di `augmentasi_rlhf/outputs/`. Jangan diedit manual.

Cara membaca:

- **Peningkatan** = model ML yang sama, dilatih data nyata + sintetis, dibanding dilatih data nyata saja. Uji Wilcoxon per fold LOCO (14 run), koreksi Holm, p < 0,05.
- Arah metrik: RMSE, MSE, MAE, MAPE **lebih kecil = lebih baik**; R², AUC, PR-AUC **lebih besar = lebih baik**.
- ✓ membaik signifikan, ✗ memburuk signifikan, – tidak signifikan.
- **Ensemble Copula + TimeVAE Orde-1**: kedua generator dijalankan terpisah, lalu sampel sintetisnya digabung 50/50 (total sama dengan satu generator). Nama teknis di kode/CSV: `campur_copula` (komponen `copula` dan `monodk`).
- Evaluasi memakai model ML saja (realisme + prediksi treatment); PETS/RLHF tidak dievaluasi.

## 1. Realisme generator (5 seed, rata-rata)

AUC pembeda: 0,5 = tidak bisa dibedakan dari data nyata, 1,0 = mudah dibedakan. Rasio DCR > 1 = tidak sekadar menyalin data nyata (bebas hafalan). Jarak ACF dan jumlah beda temporal (dari 60 uji): lebih kecil = pola waktu lebih mirip. Keragaman: lebih dekat ke 100% = variasi antar run lebih mirip data nyata.

| Generator | AUC pembeda | Rasio DCR | Jarak ACF | Beda temporal bermakna | Keragaman 12 sensor |
|---|---|---|---|---|---|
| Ensemble Copula + TimeVAE Orde-1 (50/50) | 0.62 | 14.0 | 0.19 | 15.8 | 77% |
| TimeVAE Orde-1 | 0.60 | 10.1 | 0.18 | 10.2 | 90% |
| Copula | 0.88 | 17.7 | 0.22 | 31.8 | 62% |
| VAR | 0.94 | 18.4 | 0.20 | 27.4 | 81% |
| Ablasi (TimeVAE bersyarat, tanpa tren) | 0.58 | 8.5 | 0.16 | 14.6 | 90% |
| TimeVAE polos | 1.00 | 8.2 | 0.33 | 31.6 | 68% |
| TimeGAN | 0.99 | 13.1 | 0.38 | 39.4 | 61% |
| Difusi | 1.00 | 12.8 | 0.28 | 28.8 | 18% |

Sumber: `realisme_campur_copula_5seed_2026-12-19.csv`, `ringkasan_8_generator_5seed_2026-12-09.csv`.

## 2. Prediksi treatment dari sensor (5 model ML, seed 0)

Klasifikasi (ada dosis/aksi dalam jendela t−1 jam … t+6 jam): AUC dan PR-AUC (60 perbandingan). Regresi (volume dosis, laju aerasi, PWM lampu): RMSE, MSE, MAE, R², MAPE (125 perbandingan). Model klasifikasi: Gaussian NB, regresi logistik tanpa penalti, RidgeClassifier, XGBoost, LightGBM; model regresi: Bayesian ridge, linear, ridge, XGBoost, LightGBM. Semua generator di tabel ini seed 0.

| Generator | Klasifikasi (baik / buruk / sama) | Regresi (baik / buruk / sama) |
|---|---|---|
| Ensemble Copula + TimeVAE Orde-1 (50/50) | 1 / 0 / 59 | 66 / 0 / 59 |
| TimeVAE Orde-1 | 0 / 1 / 59 | 10 / 0 / 115 |
| Copula | 2 / 0 / 58 | 69 / 0 / 56 |
| Ensemble VAR + TimeVAE Orde-1 (50/50) | 1 / 0 / 59 | 38 / 0 / 87 |
| VAR | 0 / 0 / 60 | 38 / 0 / 87 |
| Ablasi (TimeVAE bersyarat, tanpa tren) | 0 / 1 / 59 | 7 / 0 / 118 |
| TimeVAE polos | 0 / 0 / 60 | 0 / 1 / 124 |
| TimeGAN | 0 / 0 / 60 | 0 / 0 / 125 |
| Difusi | 0 / 0 / 60 | 39 / 0 / 86 |

R² regresi volume dosis tetap negatif untuk semua generator, jadi peningkatan di regresi berarti tebakan ekstrem model diredam (efek regularisasi), belum berarti model bisa memprediksi volume dosis secara persis. Copula saja unggul tipis di jumlah sel regresi (69 vs 66) karena peredaman lebih keras dari data yang kurang realistis (AUC pembeda 0,88; beda temporal 31,8; keragaman 62%), sedangkan Ensemble Copula + TimeVAE Orde-1 mempertahankan hampir seluruh peningkatan regresi tersebut sambil memulihkan realisme mendekati TimeVAE Orde-1 (AUC pembeda 0,62; beda temporal 15,8; keragaman 77%).

### 2a. Rinci: Ensemble Copula + TimeVAE Orde-1 vs data nyata saja — deteksi (median AUC, nyata → ensemble)

| Target | Bayes | LightGBM | Linear | Ridge | XGBoost |
|---|---|---|---|---|---|
| Aerasi mati | 0.45 → 0.56 – | 0.60 → 0.75 – | 0.74 → 0.76 – | 0.76 → 0.74 – | 0.56 → 0.76 – |
| Alga | 0.46 → 0.56 – | 0.63 → 0.62 – | 0.57 → 0.62 – | 0.67 → 0.63 – | 0.63 → 0.57 – |
| Lampu mati | 0.57 → 0.53 – | 0.66 → 0.87 – | 0.50 → 0.55 – | 0.61 → 0.62 – | 0.77 → 0.84 – |
| Molase | 0.50 → 0.56 ✓ | 0.50 → 0.59 – | 0.66 → 0.65 – | 0.59 → 0.64 – | 0.53 → 0.54 – |
| NaHCO₃ | 0.42 → 0.48 – | 0.50 → 0.53 – | 0.52 → 0.51 – | 0.51 → 0.53 – | 0.51 → 0.52 – |
| Sesi dosis (apa pun) | 0.43 → 0.49 – | 0.52 → 0.47 – | 0.58 → 0.57 – | 0.52 → 0.50 – | 0.51 → 0.52 – |

Kolom Bayes, Linear, Ridge di klasifikasi = Gaussian NB, regresi logistik, RidgeClassifier. Target dengan sedikit fold berisi kejadian (mis. aerasi mati, 5 fold) tidak bisa mencapai signifikansi walau selisih mediannya besar.

### 2b. Rinci: Ensemble Copula + TimeVAE Orde-1 vs data nyata saja — volume dosis (nyata → ensemble)

| Dosis | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| Alga | Bayes | 1.374 → 1.281 ✓ | 0.488 → 0.324 ✓ | −0.44 → −0.08 ✓ |
| Alga | LightGBM | 1.985 → 1.622 ✓ | 0.579 → 0.326 ✓ | −0.74 → −0.29 – |
| Alga | Linear | 1.429 → 1.311 ✓ | 0.580 → 0.375 ✓ | −0.60 → −0.12 ✓ |
| Alga | Ridge | 1.424 → 1.310 ✓ | 0.573 → 0.374 ✓ | −0.60 → −0.12 ✓ |
| Alga | XGBoost | 3.280 → 2.389 – | 0.786 → 0.420 – | −1.34 → −1.06 – |
| Molase | Bayes | 1.253 → 1.165 ✓ | 0.442 → 0.337 ✓ | −0.28 → −0.04 ✓ |
| Molase | LightGBM | 1.819 → 1.742 – | 0.545 → 0.364 ✓ | −0.24 → −0.51 – |
| Molase | Linear | 1.298 → 1.185 ✓ | 0.501 → 0.386 ✓ | −0.33 → −0.06 ✓ |
| Molase | Ridge | 1.298 → 1.184 ✓ | 0.499 → 0.385 ✓ | −0.33 → −0.06 ✓ |
| Molase | XGBoost | 3.341 → 2.121 ✓ | 0.706 → 0.471 ✓ | −4.12 → −0.92 ✓ |
| NaHCO₃ | Bayes | 1.240 → 1.197 ✓ | 0.456 → 0.381 ✓ | −0.06 → −0.02 ✓ |
| NaHCO₃ | LightGBM | 1.928 → 1.494 ✓ | 0.799 → 0.411 ✓ | −1.71 → −0.63 ✓ |
| NaHCO₃ | Linear | 1.296 → 1.218 ✓ | 0.535 → 0.463 ✓ | −0.10 → −0.04 ✓ |
| NaHCO₃ | Ridge | 1.295 → 1.218 ✓ | 0.535 → 0.462 ✓ | −0.10 → −0.04 ✓ |
| NaHCO₃ | XGBoost | 3.093 → 2.307 – | 0.771 → 0.592 ✓ | −5.71 → −2.66 – |

Regresi laju aerasi dan PWM lampu: 18 dari 50 perbandingan signifikan.

Banding langsung (baik / buruk / sama, semua 185 metrik): Ensemble Copula + TimeVAE Orde-1 vs TimeVAE Orde-1 saja = 73 / 0 / 112; vs Ensemble VAR + TimeVAE Orde-1 = 14 / 0 / 171; vs Copula saja = 1 / 40 / 144.

Sumber: `prediksi_treatment_b_2026-12-06_dengan_campur_copula_banding.csv` (di banding `a vs b`, median_a = generator pertama).

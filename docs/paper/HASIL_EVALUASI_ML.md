# Hasil evaluasi ML: ensemble VAR + Monod-TimeVAE dan generator pembanding

Dibuat otomatis oleh `docs/paper/buat_hasil_evaluasi_ml.py` dari CSV di `augmentasi_rlhf/outputs/`. Jangan diedit manual.

Cara membaca:

- **Peningkatan** = model ML yang sama, dilatih data nyata + sintetis, dibanding dilatih data nyata saja. Uji Wilcoxon per fold LOCO (14 run), koreksi Holm, p < 0,05.
- Arah metrik: RMSE, MSE, MAE, MAPE **lebih kecil = lebih baik**; R², AUC, PR-AUC **lebih besar = lebih baik**.
- ✓ membaik signifikan, ✗ memburuk signifikan, – tidak signifikan.
- Ensemble VAR + Monod-TimeVAE: kedua generator dijalankan terpisah, lalu sampel sintetisnya digabung 50/50 (total sama dengan satu generator).
- Evaluasi memakai model ML saja; PETS/RLHF tidak dievaluasi (arahan pembimbing 14 Des 2026).

## 1. Realisme generator (5 seed, rata-rata)

AUC pembeda: 0,5 = tidak bisa dibedakan dari data nyata, 1,0 = mudah dibedakan. Jarak ACF dan jumlah beda temporal: lebih kecil = pola waktu lebih mirip. Keragaman: lebih besar = variasi antar run lebih mirip data nyata.

| Generator | AUC pembeda | Rasio DCR | Jarak ACF | Beda temporal bermakna | Keragaman 12 sensor |
|---|---|---|---|---|---|
| Monod-TimeVAE | 0.60 | 10.1 | 0.18 | 10.2 | 90% |
| VAR | 0.94 | 18.4 | 0.20 | 27.4 | 81% |
| Ablasi (TimeVAE bersyarat, tanpa tren) | 0.58 | 8.5 | 0.16 | 14.6 | 90% |
| Copula | 0.88 | 17.7 | 0.22 | 31.8 | 62% |
| TimeVAE polos | 1.00 | 8.2 | 0.33 | 31.6 | 68% |
| TimeGAN | 0.99 | 13.1 | 0.38 | 39.4 | 61% |
| Difusi | 1.00 | 12.8 | 0.28 | 28.8 | 18% |

Sumber: `ringkasan_8_generator_5seed_2026-12-09.csv`.

## 2. Prediksi keadaan 15 menit berikutnya (3 model ML × 12 sensor = 36 sel, 5 seed)

Model: regresi linear, random forest, gradient boosting. Nilai = jumlah sel membaik / memburuk / sama dibanding model yang sama dengan data nyata saja.

| Generator | Nyata + sintetis (semua transisi) | Nyata + sintetis (6 jam setelah dosis) | Sintetis saja (TSTR) |
|---|---|---|---|
| Ensemble VAR + Monod-TimeVAE (50/50) | 16 / 0 / 20 | 7 / 0 / 29 | – |
| Monod-TimeVAE | 1 / 0 / 35 | – | 0 / 2 / 34 |
| VAR | 16 / 0 / 20 | – | 15 / 2 / 19 |
| Ablasi (TimeVAE bersyarat, tanpa tren) | 1 / 0 / 35 | – | 1 / 2 / 33 |
| Copula | 7 / 1 / 28 | – | 3 / 3 / 30 |
| TimeVAE polos | 2 / 10 / 24 | – | 1 / 19 / 16 |
| TimeGAN | 0 / 14 / 22 | – | 0 / 28 / 8 |
| Difusi | 0 / 13 / 23 | – | 0 / 29 / 7 |

Per model ML (nyata + sintetis, semua transisi):

| Generator | Regresi linear | Random forest | Gradient boosting |
|---|---|---|---|
| VAR | 0 / 0 / 12 | 7 / 0 / 5 | 9 / 0 / 3 |
| Monod-TimeVAE | 0 / 0 / 12 | 0 / 0 / 12 | 1 / 0 / 11 |
| Ensemble VAR + Monod-TimeVAE (50/50) | 0 / 0 / 12 | 6 / 0 / 6 | 10 / 0 / 2 |

Ensemble vs VAR saja: 1 dari 72 sel berbeda signifikan. Peningkatan VAR dan ensemble hanya ada di model pohon; ini dibaca sebagai efek regularisasi, bukan model belajar respons proses.

Sumber: `ringkasan_8_generator_5seed_2026-12-09.csv` (kolom wm/tstr), `ml_loco_campur_2026-12-07_ringkasan.csv`.

## 3. Prediksi treatment dari sensor (5 model ML, seed 0)

Klasifikasi (ada dosis/aksi dalam jendela t−1 jam … t+6 jam): AUC dan PR-AUC. Regresi (volume dosis, durasi aerasi/lampu): RMSE, MSE, MAE, R², MAPE. Model klasifikasi: Gaussian NB, regresi logistik tanpa penalti, RidgeClassifier, XGBoost, LightGBM; model regresi: Bayesian ridge, linear, ridge, XGBoost, LightGBM. Semua generator di tabel ini seed 0.

| Generator | Klasifikasi (baik / buruk / sama) | Regresi (baik / buruk / sama) |
|---|---|---|
| Ensemble VAR + Monod-TimeVAE (50/50) | 1 / 0 / 59 | 38 / 0 / 87 |
| Monod-TimeVAE | 0 / 1 / 59 | 10 / 0 / 115 |
| VAR | 0 / 0 / 60 | 38 / 0 / 87 |
| Ablasi (TimeVAE bersyarat, tanpa tren) | 0 / 1 / 59 | 7 / 0 / 118 |
| Copula | 2 / 0 / 58 | 69 / 0 / 56 |
| TimeVAE polos | 0 / 0 / 60 | 0 / 1 / 124 |
| TimeGAN | 0 / 0 / 60 | 0 / 0 / 125 |
| Difusi | 0 / 0 / 60 | 39 / 0 / 86 |

R² regresi volume dosis tetap negatif untuk semua generator, jadi peningkatan di regresi berarti tebakan ekstrem model diredam, belum berarti model bisa memprediksi volume dosis.

### 3a. Rinci: ensemble vs data nyata saja — deteksi (median AUC, nyata → ensemble)

| Target | Bayes | LightGBM | Linear | Ridge | XGBoost |
|---|---|---|---|---|---|
| Aerasi mati | 0.45 → 0.50 – | 0.60 → 0.72 – | 0.74 → 0.71 – | 0.76 → 0.77 – | 0.56 → 0.81 – |
| Alga | 0.46 → 0.54 – | 0.63 → 0.55 – | 0.57 → 0.59 – | 0.67 → 0.65 – | 0.63 → 0.63 – |
| Lampu mati | 0.57 → 0.54 – | 0.66 → 0.85 – | 0.50 → 0.57 – | 0.61 → 0.65 – | 0.77 → 0.94 – |
| Molase | 0.50 → 0.58 ✓ | 0.50 → 0.55 – | 0.66 → 0.62 – | 0.59 → 0.57 – | 0.53 → 0.55 – |
| NaHCO₃ | 0.42 → 0.46 – | 0.50 → 0.51 – | 0.52 → 0.50 – | 0.51 → 0.50 – | 0.51 → 0.52 – |
| Sesi dosis (apa pun) | 0.43 → 0.49 – | 0.52 → 0.54 – | 0.58 → 0.52 – | 0.52 → 0.50 – | 0.51 → 0.49 – |

Kolom Bayes, Linear, Ridge di klasifikasi = Gaussian NB, regresi logistik, RidgeClassifier. Target dengan sedikit fold berisi kejadian (mis. aerasi mati, 5 fold) tidak bisa mencapai signifikansi walau selisih mediannya besar.

### 3b. Rinci: ensemble vs data nyata saja — volume dosis (nyata → ensemble)

| Dosis | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| Alga | Bayes | 1.374 → 1.333 ✓ | 0.488 → 0.437 ✓ | −0.44 → −0.18 ✓ |
| Alga | LightGBM | 1.985 → 2.102 – | 0.579 → 0.425 ✓ | −0.74 → −0.81 – |
| Alga | Linear | 1.429 → 1.357 ✓ | 0.580 → 0.511 ✓ | −0.60 → −0.24 ✓ |
| Alga | Ridge | 1.424 → 1.356 ✓ | 0.573 → 0.508 ✓ | −0.60 → −0.24 ✓ |
| Alga | XGBoost | 3.280 → 2.192 – | 0.786 → 0.465 – | −1.34 → −0.76 – |
| Molase | Bayes | 1.253 → 1.172 ✓ | 0.442 → 0.406 ✓ | −0.28 → −0.08 ✓ |
| Molase | LightGBM | 1.819 → 1.771 – | 0.545 → 0.428 – | −0.24 → −0.81 – |
| Molase | Linear | 1.298 → 1.191 ✓ | 0.501 → 0.465 ✓ | −0.33 → −0.09 ✓ |
| Molase | Ridge | 1.298 → 1.191 ✓ | 0.499 → 0.465 ✓ | −0.33 → −0.09 ✓ |
| Molase | XGBoost | 3.341 → 2.911 – | 0.706 → 0.569 – | −4.12 → −1.20 – |
| NaHCO₃ | Bayes | 1.240 → 1.205 ✓ | 0.456 → 0.425 ✓ | −0.06 → −0.03 ✓ |
| NaHCO₃ | LightGBM | 1.928 → 1.510 – | 0.799 → 0.604 ✓ | −1.71 → −1.12 – |
| NaHCO₃ | Linear | 1.296 → 1.239 ✓ | 0.535 → 0.483 ✓ | −0.10 → −0.05 ✓ |
| NaHCO₃ | Ridge | 1.295 → 1.239 ✓ | 0.535 → 0.483 ✓ | −0.10 → −0.05 ✓ |
| NaHCO₃ | XGBoost | 3.093 → 3.216 – | 0.771 → 0.788 – | −5.71 → −2.10 – |

Regresi durasi aerasi dan lampu: 0 dari 50 perbandingan signifikan.

Ensemble vs VAR saja (baik / buruk / sama, semua metrik): 0 / 4 / 181. Ensemble vs Monod-TimeVAE saja: 9 / 0 / 176.

Sumber: `prediksi_treatment_b_2026-12-06_dengan_campur_banding.csv` (di banding `a vs b`, median_a = generator pertama).

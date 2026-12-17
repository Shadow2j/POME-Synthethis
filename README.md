# Ensemble VAR + Monod-TimeVAE: data sintetis kultivasi mikroalga di POME

Kode untuk naskah JWPE (revisi 13 Des 2026). Sistem augmentasi data yang dipakai adalah **ensemble VAR + Monod-TimeVAE**:
kedua generator dijalankan terpisah, lalu sampel sintetisnya digabung 50/50 sebelum diberikan ke model ML.

- VAR: VAR(2) ber-ridge dengan aksi sebagai eksogen.
- Monod-TimeVAE: tren COD orde-1 (Monod) + residual TimeVAE + blok residual nyata 1 hari.

Isinya:

- generator data sintetis deret waktu untuk kultivasi *Chlorella vulgaris* di POME:
  - fotobioreaktor 3 L;
  - 14 run nyata, K1–K16 tanpa K3 dan K15;
  - resolusi 15 menit, 12 sensor + 5 aksi;
- evaluasi generator tersebut:
  - penyaringan hukum proses dengan model hibrida ODE/UDE (RQ1);
  - tren kinetika COD: Monod penuh, Monod K_s tetap, dan orde-1;
  - ensemble VAR + Monod-TimeVAE dan masing-masing komponennya, dibandingkan dengan generator lain (copula, TimeVAE polos,
    TimeGAN, difusi) dan dengan ablasi Monod-TimeVAE;
  - realisme: AUC pembeda, DCR, keragaman antar run, ACF;
  - kegunaan, dengan model ML saja: prediksi keadaan 15 menit berikutnya (nyata+sintetis dan TSTR) dan
    prediksi treatment dari sensor dengan 5 model ML;
  - uji tanam efek dosis;
  - event study efek dosis dan baku mutu COD 350 mg/L.

Repo ini berisi **kode saja**. Dataset, keluaran (`outputs/`), model terlatih, naskah docx, dan foto tidak ikut.

---

## 1. Struktur

Susunan folder sama dengan folder kerja asal, sehingga path relatif di kode berlaku tanpa diubah.

```
augmentasi_rlhf/        generator, evaluasi, dan analisis (15 menit) -- pusat pekerjaan paper
  timevae_similar.py      Monod-TimeVAE (TimeVAE + tren Monod/orde-1 + resampling residual nyata)
  monod_tren.py, monod_tren_v2.py   pemilihan bentuk tren COD/TSS (Monod, Ks=20, orde-1, median)
  generator_pembanding.py 5 generator pembanding di LOCO (memanggil generative_baseline/src/baselines)
  ml_loco.py, ml_loco_campur.py, kualitas_*.py, uji_temporal_pembanding.py   kegunaan & realisme
  prediksi_treatment_b.py prediksi treatment (5 model ML, ROC-AUC/PR-AUC/RMSE/MSE/MAE/R2/MAPE); --gen campur = ensemble VAR + Monod-TimeVAE (50/50)
  pets_loco*.py           eksperimen PETS lama; tidak dipakai di paper (evaluasi ML saja sejak 14 Des 2026)
  uji_tanam_realistis.py  uji tanam efek dosis
  revisi_jwpe_*.py        analisis revisi JWPE (kinetika per run, event study, ablasi, keragaman 10 kanal)
  ringkasan_8_generator_5seed.py, rakit_replikat_loco.py, kepatuhan_pola_dosis.py, ...
  alat/                   skrip shell untuk menjalankan job panjang paralel (bash, Git Bash di Windows)
  notebooks/              notebook EDA & contoh (keluaran sel dikosongkan; jalankan ulang untuk melihat hasil)
  README.md               log kerja rinci per tanggal
generative_baseline/    tahap awal (data per jam): baseline generatif, model hibrida ODE/UDE, filter hukum proses
  src/                    lihat generative_baseline/README.md
docs/paper/             skrip pembuat naskah, gambar, dan folder master paper
  buat_paper_jwpe_2026-12-13.py   naskah + suplemen JWPE; semua angka dibaca dari CSV di augmentasi_rlhf/outputs
  README_MASTER_2026-12-13.md     penjelasan paper bagian demi bagian (bahasa Indonesia)
  buat_hasil_evaluasi_ml.py       membuat HASIL_EVALUASI_ML.md dari CSV keluaran
  HASIL_EVALUASI_ML.md            hasil evaluasi realisme dan kegunaan (model ML) semua generator
```

Docstring di bagian atas setiap skrip menjelaskan masukan, keluaran, dan cara menjalankannya.

## 2. Data

Letakkan dataset di root repo. Dataset tidak di-commit karena sudah tercantum di `.gitignore`.

```
POME-Synthethis/
└── Data Kultivasi Mikroalga K1-16/
    ├── gabungan/GABUNGAN_sensor_menit.csv, GABUNGAN_sensor_jam.csv, ...
    └── lab analog/*.xlsx
```

K3 (molase berlebih) dan K15 (data tidak lengkap) selalu dikeluarkan. Untuk hasil paper, K5 diikutkan:
set `TIMEVAE_PAKAI_K5=1`.

## 3. Instalasi

Butuh Python 3.10 atau lebih baru. Angka paper dibuat dengan Python 3.13 (Anaconda).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # atau versi CUDA
pip install -r requirements.txt
```

Di Windows dengan Intel MKL, bila muncul galat OpenMP ganda, set `KMP_DUPLICATE_LIB_OK=TRUE`.
Untuk teks berbahasa Indonesia di konsol Windows, set `PYTHONIOENCODING=utf-8`.

## 4. Menjalankan

Skrip di `augmentasi_rlhf/` dijalankan **dari folder itu** (`python nama_skrip.py ...`). Keluarannya masuk ke
`augmentasi_rlhf/outputs/`. Banyak skrip menolak menimpa keluaran yang sudah ada. Urutan garis besar:

```bash
cd augmentasi_rlhf
export TIMEVAE_PAKAI_K5=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8

python monod_tren.py; python monod_tren_v2.py            # bentuk tren COD (Tabel kinetika)
python ml_loco.py --tag <tag>                            # LOCO 14 fold: generator dilatih ulang per fold + world model
python generator_pembanding.py --gen var --seed 0        # pembanding: var, copula, timevae_polos, timegan, difusi
python rakit_replikat_loco.py --gen <g> --seeds 0 1 2 3 4
python ringkasan_8_generator_5seed.py                    # ringkasan realisme & kegunaan 5 seed
python prediksi_treatment_b.py                           # prediksi treatment (Tabel S8-S9)
python prediksi_treatment_b.py --gen campur --seeds 0 --tanpa-nyata --varian lengkap --tanpa-ringkasan   # ensemble VAR + Monod-TimeVAE
python ml_loco_campur.py --folds <fold...> --tag <tag>  # ensemble pada prediksi keadaan berikutnya, lalu --ringkas
python revisi_jwpe_2026-12-13.py                         # kinetika per run, event study, baku mutu, label pemulihan
python revisi_jwpe_ablation_2026-12-13.py
python revisi_jwpe_eval_tanpa_derau_2026-12-13.py

cd ../docs/paper
python buat_paper_jwpe_2026-12-13.py                     # naskah + suplemen (docx)
python buat_hasil_evaluasi_ml.py                         # HASIL_EVALUASI_ML.md
```

Run penuh berat: butuh berjam-jam sampai berhari-hari di CPU. Urutan paralel yang dipakai ada di `alat/*.sh`.
Tag dan argumen persisnya ada di docstring tiap skrip dan di `augmentasi_rlhf/README.md`.

`uji_tanam_realistis.py` skenario `pome` memakai `bioprocess_core.py` dari repo lain. Path-nya diatur lewat variabel
`POME_CORE` di dalam skrip. Skenario lain tidak memerlukannya.

## 5. Hasil evaluasi

Tabel di bawah dibuat otomatis oleh `docs/paper/buat_hasil_evaluasi_ml.py` dari CSV keluaran (jangan diedit manual).
Evaluasi memakai model ML saja; PETS/RLHF tidak dievaluasi di paper.

<!-- HASIL:mulai -->
Peningkatan = model ML yang sama, nyata + sintetis vs data nyata saja (Wilcoxon LOCO 14 run, Holm p < 0,05). Sel = baik / buruk / sama. RMSE/MAE lebih kecil dan R²/AUC lebih besar = lebih baik. Ensemble VAR + Monod-TimeVAE = kedua generator dijalankan terpisah, sampelnya digabung 50/50.

**Realisme generator** (5 seed; AUC pembeda 0,5 = tak terbedakan dari data nyata)

| Generator | AUC pembeda | Rasio DCR | Jarak ACF | Beda temporal bermakna | Keragaman 12 sensor |
|---|---|---|---|---|---|
| Monod-TimeVAE | 0.60 | 10.1 | 0.18 | 10.2 | 90% |
| VAR | 0.94 | 18.4 | 0.20 | 27.4 | 81% |
| Ablasi (TimeVAE bersyarat, tanpa tren) | 0.58 | 8.5 | 0.16 | 14.6 | 90% |
| Copula | 0.88 | 17.7 | 0.22 | 31.8 | 62% |
| TimeVAE polos | 1.00 | 8.2 | 0.33 | 31.6 | 68% |
| TimeGAN | 0.99 | 13.1 | 0.38 | 39.4 | 61% |
| Difusi | 1.00 | 12.8 | 0.28 | 28.8 | 18% |

**Prediksi keadaan 15 menit berikutnya** (3 model ML × 12 sensor = 36 sel, 5 seed)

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

**Prediksi treatment dari sensor** (5 model ML; 60 perbandingan klasifikasi, 125 regresi; seed 0)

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

R² prediksi volume dosis tetap negatif untuk semua generator. Rincian per model dan target: [`docs/paper/HASIL_EVALUASI_ML.md`](docs/paper/HASIL_EVALUASI_ML.md).
<!-- HASIL:selesai -->

## 6. Memperbarui repo ini

Repo disinkronkan dari folder kerja dengan `docs/paper/sinkron_repo_pome_synthethis.py`. Skrip itu dijalankan di
folder kerja asal; opsi `--cek` hanya menampilkan perubahan tanpa menyalin. README.md, requirements.txt, dan
.gitignore di root repo ditulis langsung di repo ini.

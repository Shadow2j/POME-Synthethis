# Ensemble Copula + TimeVAE Orde-1: data sintetis kultivasi mikroalga di POME

Kode untuk naskah JWPE. Sistem augmentasi data yang dipakai adalah **Ensemble Copula + TimeVAE Orde-1**:
kedua generator dijalankan terpisah, lalu sampel sintetisnya digabung 50/50 sebelum diberikan ke model ML.

- Copula: Gaussian copula pada transisi/distribusi multivariat sensor dan aksi.
- TimeVAE Orde-1: tren COD peluruhan orde-1 (batas orde-1 kinetika Monod, dengan fraksi inert) + residual TimeVAE + blok residual nyata 1 hari.

Isinya:

- generator data sintetis deret waktu untuk kultivasi *Chlorella vulgaris* di POME:
  - fotobioreaktor 3 L;
  - 14 run nyata, K1–K16 tanpa K3 dan K15;
  - resolusi 15 menit, 12 sensor + 5 aksi;
- evaluasi generator tersebut:
  - penyaringan hukum proses dengan model hibrida ODE/UDE (RQ1);
  - seleksi tren kinetika COD: Monod penuh, Monod K_s tetap, dan peluruhan orde-1;
  - Ensemble Copula + TimeVAE Orde-1 dan masing-masing komponennya, dibandingkan dengan generator lain (VAR, Ensemble VAR + TimeVAE Orde-1, TimeVAE polos,
    TimeGAN, difusi) dan dengan ablasi TimeVAE tanpa tren;
  - realisme (5 seed): AUC pembeda, DCR, jarak ACF, beda temporal bermakna, dan keragaman 12 sensor;
  - kegunaan, dengan model ML saja: prediksi treatment dari sensor dengan 5 model ML (LOCO 14 run, klasifikasi & regresi);
  - uji tanam efek dosis;
  - event study efek dosis dan baku mutu COD 350 mg/L.

Repo ini berisi kode, data sintetis sistem utama (5 seed), dan CSV sumber angka paper. Dataset kultivasi nyata, keluaran
lain di `outputs/`, model terlatih, naskah docx, dan foto tidak ikut.

---

## 1. Struktur

Susunan folder sama dengan folder kerja asal, sehingga path relatif di kode berlaku tanpa diubah.

```
augmentasi_rlhf/        generator, evaluasi, dan analisis (15 menit) -- pusat pekerjaan paper
  timevae_similar.py      TimeVAE Orde-1 (TimeVAE + tren COD orde-1 + resampling residual nyata)
  monod_tren.py, monod_tren_v2.py   pemilihan bentuk tren COD/TSS (Monod, Ks=20, orde-1, median)
  generator_pembanding.py 5 generator pembanding di LOCO (memanggil generative_baseline/src/baselines)
  realisme_ensemble.py, kualitas_*.py, uji_temporal_pembanding.py   evaluasi realisme 5 seed (ensemble & pembanding)
  prediksi_treatment_b.py prediksi treatment (5 model ML, ROC-AUC/PR-AUC/RMSE/MSE/MAE/R2/MAPE); --gen campur_copula = Ensemble Copula + TimeVAE Orde-1 (50/50)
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

### Data sintetis yang disertakan

Data sintetis ada di `augmentasi_rlhf/outputs/`, satu berkas per seed (`synth_scale2000_m<seed>_filtered.csv`, seed 0–4):

| Folder | Isi |
|---|---|
| `replikat_loco_campur_copula/` | **Ensemble Copula + TimeVAE Orde-1 (sistem utama)**: per seed 14 run sintetis, 7 dari Copula + 7 dari TimeVAE Orde-1 (dibangun `realisme_ensemble.py`) |
| `replikat_loco_copula/` | komponen Gaussian copula, 14 run per seed |
| `replikat_loco_monodk/` | komponen TimeVAE Orde-1, 14 run per seed |

Satu baris = satu bin 15 menit. Kolom: `timestamp`, `run_id`, `kultur_asli` (kultivasi nyata yang menjadi acuan run itu),
12 state (`cod`, `bod`, `toc`, `tss`, `ph`, `do`, `tds`, `nh3`, `water_temp`, `air_temp`, `humidity`, `solar_radiation`)
dan 5 aksi (`aeration_level`, `nahco3_dose`, `algae_dose`, `molasses_dose`, `light_pwm`). Setiap run berasal dari model
fold LOCO yang **tidak** memuat kultur uji; `_log.csv` mencatat fold sumber setiap run. Data ini dipakai untuk uji realisme
5 seed (Tabel 5 paper).

### CSV sumber angka paper

CSV yang dibaca `docs/paper/buat_paper_jwpe_2026-12-13.py` ikut di `augmentasi_rlhf/outputs/` (termasuk subfolder
`revisi_jwpe_2026-12-13/` dan `eda_pola_dosis_2026-12-09/`), sehingga angka paper bisa dicek tanpa menjalankan ulang
pipeline. Prediksi treatment di paper memakai seed 0–4 (rata-rata per fold, 8 generator Tabel 5):
`prediksi_treatment_b_2026-12-06_5seed_8gen_{ringkasan,banding}.csv`. Tabel hasil di bawah dan
`docs/paper/HASIL_EVALUASI_ML.md` masih versi seed 0 (termasuk Ensemble VAR + TimeVAE Orde-1, yang hanya diuji seed 0).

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
python prediksi_treatment_b.py --gen campur_copula --seeds 0 --tanpa-nyata --varian lengkap --tanpa-ringkasan   # Ensemble Copula + TimeVAE Orde-1
python realisme_ensemble.py                              # uji realisme 5 seed Ensemble Copula + TimeVAE Orde-1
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
Peningkatan = model ML yang sama, nyata + sintetis vs data nyata saja (Wilcoxon LOCO 14 run, Holm p < 0,05). Sel = baik / buruk / sama. RMSE/MAE lebih kecil dan R²/AUC lebih besar = lebih baik. Ensemble Copula + TimeVAE Orde-1 = kedua generator dijalankan terpisah, sampelnya digabung 50/50.

**Realisme generator** (5 seed; AUC pembeda 0,5 = tak terbedakan dari data nyata)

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

**Prediksi treatment dari sensor** (5 model ML; 60 perbandingan klasifikasi, 125 regresi; seed 0)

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

R² prediksi volume dosis tetap negatif untuk semua generator (peningkatan regresi mencerminkan efek peredaman/regularisasi). Copula saja unggul tipis di jumlah sel regresi (69 vs 66) dari data yang kurang realistis (AUC 0,88; keragaman 62%), sedangkan Ensemble Copula + TimeVAE Orde-1 mempertahankan hampir seluruh peningkatan regresi sekaligus memulihkan realisme mendekati TimeVAE Orde-1 (AUC 0,62; keragaman 77%). Rincian per model dan target: [`docs/paper/HASIL_EVALUASI_ML.md`](docs/paper/HASIL_EVALUASI_ML.md).
<!-- HASIL:selesai -->

## 6. Memperbarui repo ini

Repo disinkronkan dari folder kerja dengan `docs/paper/sinkron_repo_pome_synthethis.py`. Skrip itu dijalankan di
folder kerja asal; opsi `--cek` hanya menampilkan perubahan tanpa menyalin. README.md, requirements.txt, dan
.gitignore di root repo ditulis langsung di repo ini.

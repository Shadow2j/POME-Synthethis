# Monod-TimeVAE: data sintetis kultivasi mikroalga di POME

Kode untuk paper *Monod-TimeVAE* (naskah JWPE, revisi 13 Des 2026). Isinya:

- generator data sintetis deret waktu untuk kultivasi *Chlorella vulgaris* di POME:
  - fotobioreaktor 3 L;
  - 14 run nyata, K1–K16 tanpa K3 dan K15;
  - resolusi 15 menit, 12 sensor + 5 aksi;
- evaluasi generator tersebut:
  - penyaringan hukum proses dengan model hibrida ODE/UDE (RQ1);
  - tren kinetika COD: Monod penuh, Monod K_s tetap, dan orde-1;
  - generator Monod-TimeVAE (tren orde-1 + residual TimeVAE + blok residual nyata 1 hari), dibandingkan dengan 5 generator lain (VAR, copula, TimeVAE polos, TimeGAN, difusi) dan dengan ablasinya;
  - realisme: AUC pembeda, DCR, keragaman antar run, ACF;
  - kegunaan: world model nyata+sintetis, TSTR, PETS;
  - uji tanam efek dosis dan prediksi treatment dengan 5 model ML;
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
  ml_loco.py, pets_loco*.py, kualitas_*.py, uji_temporal_pembanding.py   kegunaan & realisme
  prediksi_treatment_b.py prediksi treatment (5 model ML, ROC-AUC/PR-AUC/RMSE/MSE/MAE/R2/MAPE)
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
python revisi_jwpe_2026-12-13.py                         # kinetika per run, event study, baku mutu, label pemulihan
python revisi_jwpe_ablation_2026-12-13.py
python revisi_jwpe_eval_tanpa_derau_2026-12-13.py

cd ../docs/paper
python buat_paper_jwpe_2026-12-13.py                     # naskah + suplemen (docx)
```

Run penuh berat: butuh berjam-jam sampai berhari-hari di CPU. Urutan paralel yang dipakai ada di `alat/*.sh`.
Tag dan argumen persisnya ada di docstring tiap skrip dan di `augmentasi_rlhf/README.md`.

`uji_tanam_realistis.py` skenario `pome` memakai `bioprocess_core.py` dari repo lain. Path-nya diatur lewat variabel
`POME_CORE` di dalam skrip. Skenario lain tidak memerlukannya.

## 5. Temuan utama (ringkas)

Ringkasan hasil, angka, dan batasan ada di `docs/paper/README_MASTER_2026-12-13.md`. Semua angka di naskah dihitung
dari CSV keluaran skrip, tidak diketik manual.

## 6. Memperbarui repo ini

Repo disinkronkan dari folder kerja dengan `docs/paper/sinkron_repo_pome_synthethis.py`. Skrip itu dijalankan di
folder kerja asal; opsi `--cek` hanya menampilkan perubahan tanpa menyalin. README.md, requirements.txt, dan
.gitignore di root repo ditulis langsung di repo ini.

# Baseline Generatif & Soft-Sensor — ITS-POME Mikroalga

Implementasi `RENCANA_IMPLEMENTASI.md`: baseline generatif (statistik → deep) untuk
**soft-sensor** (prediksi `COD`, `DO`, `pH`, `OD680` — tambahan `NH₃` — dari sensor
mudah diukur), diukur lewat **TSTR** dengan split **per kultivasi** + metrik
distribusi/struktur/fisis/temporal.

> **Keputusan desain (2026-10-17):** target = COD, DO, pH, **OD680**. `od680_estimasi`
> adalah **interpolasi** titik lab harian (PCHIP), **bukan** pengukuran independen →
> tidak boleh dipakai sebagai bukti kualitas generasi. Biomassa tidak dipakai sebagai
> target karena = `1.2487·OD680 + 0.0156` (informasi identik, tapi menyamarkan
> provenans). `NH₃` target tambahan **tanpa** pasangan lab. Provenans tiap target
> dideklarasikan di `src/features.py:TARGET_PROVENANCE`.

> Bagian **Hasil** diisi otomatis dari `outputs/` (semua angka berasal dari skrip,
> bukan manual). Jalankan `run_all.py` atau perintah §14.

## Struktur

```
generative_baseline/
├── config.yaml                     # beku: path, peran kolom, split, window, seed
├── run_all.py                      # jalankan seluruh pipeline lokal
├── requirements.txt                # dependensi (batas bawah)
├── requirements-lock.txt           # versi persis lingkungan pelaporan (B9 rubrik)
├── src/
│   ├── load.py                     # baca CSV jam / daftar / XLSX lab (+pembersihan)
│   ├── features.py                 # peran kolom, kolom turunan, kondisi treatment, DO_sat
│   ├── scaling.py                  # Preprocessor: detrend + skala robust (train-only)
│   ├── preprocess.py               # split, encoding, windowing, artefak npz
│   ├── verify_relations.py         # reproduksi tabel relasi §2.4 + ringkasan
│   ├── baselines/{base,var,copula,deep,diffusion}.py
│   ├── temporal.py                 # DTW + spektrum (PSD)
│   ├── tstr.py                     # TSTR + TRTR + OOD
│   ├── evaluate.py                 # distribusi/struktur/temporal/fisis/hafalan/lab
│   ├── simulator.py                # simulator mekanistik (kebenaran dasar)
│   ├── benchmark_sim.py            # uji non-melingkar vs kebenaran
│   ├── stats_tests.py              # uji berpasangan + CI + Holm + TOST (inferensial)
│   ├── report.py                   # -> outputs/LAPORAN_HASIL.md (rapor ringkas)
│   └── make_slides.py              # -> outputs/Progress_Temuan.pptx (deck progres)
├── audit_a3.py                     # uji perusakan-holdout (bukti anti-bocor, bisa dijalankan pihak ketiga)
├── check_review_angka.py           # pemeriksa angka REVIEW_MANDIRI.md terhadap outputs/*.csv
├── make_audit_bundle.py            # bungkus bahan audit -> audit_bundle.zip (~20 MB)
├── RUBRIK_EVALUASI_v2.md           # rubrik audit mandiri (siap diserahkan ke penilai)
├── REVIEW_MANDIRI.md               # peta klaim+bukti hasil review mandiri (untuk diperiksa pihak lain)
├── notebooks/colab_timevae_timegan.ipynb
├── data/processed/                 # dataset_hourly.npz + preprocessor.joblib
└── outputs/                        # metrik, tabel, gambar, LAPORAN_HASIL.md
```

## Menjalankan

```powershell
cd generative_baseline
pip install -r requirements.txt          # baseline statistik (tanpa torch)
python -m src.verify_relations           # relasi & ringkasan
python -m src.preprocess                 # -> data/processed/dataset_hourly.npz
python -m src.baselines.var              # baseline VAR (5 seed)
python -m src.baselines.copula           # baseline copula (5 seed)
python -m src.baselines.deep --epochs 120  # TimeVAE & TimeGAN (butuh torch)
python -m src.baselines.diffusion --epochs 60 --timesteps 100  # diffusion kondisional
python -m src.evaluate                   # distribusi/struktur/temporal/fisis/hafalan/lab (+per-kultur)
python -m src.tstr                       # TSTR + TRTR + OOD (+nilai per-lipatan)
python -m src.stats_tests                # uji berpasangan, CI bootstrap, Holm, TOST
python -m src.benchmark_sim              # uji non-melingkar vs kebenaran (simulator)
python -m src.report                     # -> outputs/LAPORAN_HASIL.md (rapor ringkas)
python -m src.make_slides                # -> outputs/Progress_Temuan.pptx (deck progres)
python audit_a3.py                       # bukti anti-bocor (perusakan-holdout, harus 0)
python make_audit_bundle.py              # -> audit_bundle.zip untuk penilai independen
# atau sekaligus:
python run_all.py
```

> **Rapor siap baca:** `outputs/LAPORAN_HASIL.md` merangkum seluruh CSV di `outputs/`
> menjadi tabel Markdown (ringkasan eksekutif, distribusi, struktur, fisis, hafalan,
> TSTR vs TRTR, OOD, daftar artefak). Dibuat oleh `python -m src.report`, jadi
> selalu sinkron dengan hasil skrip.
>
> **Bundel audit dapat dijalankan langsung:** `audit_bundle.zip` menyimpan data nyata
> (jam + daftar kultivasi) dan XLSX lab (`lab analog/`, sebagai jangkar lab) di
> `data_nyata/`; `src/load.py:path_in_workspace` mencarinya otomatis. Setelah
> diekstrak, `python audit_a3.py` dan `python check_review_angka.py` jalan tanpa
> menyalin CSV manual — dan dengan `pip install -r requirements-lock.txt`,
> `python -m src.tstr` juga bisa dijalankan ulang di bundel.

Deep juga bisa lewat Colab: unggah `data/processed/dataset_hourly.npz` (+ opsional
`config.yaml`) lalu jalankan `notebooks/colab_timevae_timegan.ipynb`.

## Prinsip pengunci (anti-bocor)

1. **Split per kultivasi** (leave-cultivation-out) — bukan per baris; jendela
   tumpang-tindih (efektif ≈ 14 deret, bukan ribuan sampel independen).
2. **K3 & K15 keluar dari pelatihan** → uji **OOD terpisah**; tidak digabung ke
   angka utama. Semua fitting (detrend, scaler) hanya pada kultivasi latih, dan
   **per lipatan** untuk TSTR.
3. **Kolom turunan tidak dibangkitkan** — dihitung dari induknya setelah generasi
   (`verify_relations.py` mengonfirmasi rumusnya eksak/hampir eksak).
4. **Tanpa fitur jam (hour-of-day)** — dinamika didorong fase kultur (`hari_ke`)
   & dosis treatment. Baris jam pertama diberi `hari_ke = ...` mentah + ternormalisasi.
5. **Pompa sparse** → encoding kumulatif + biner aktif.
6. **Diffusion kondisional** kini **diaktifkan** (`baselines/diffusion.py`) sebagai
   pembanding tambahan, tetapi tetap **di luar loop LOCO TSTR** (preprocessor
   global 14-kultivasi → akan bocor), dilaporkan pada distribusi/struktur/temporal/
   fisis/hafalan + OOD.
7. **Target turunan**: saat target berupa kolom turunan (mis. `biomassa_estimasi`),
   **induknya** (OD680) juga dibuang dari fitur — kalau tidak, prediktor hanya
   menghafal rumus identitas (kebocoran).

## Model

- **VAR/AR(1)-X** (`baselines/var.py`): OLS ber-ridge pada matriks lag **di dalam**
  tiap kultivasi + kondisi treatment; generasi mengondisikan kondisi nyata &
  state awal (baris residual pertama kultivasi latih).
- **Gaussian copula residual** (`baselines/copula.py`): marjinal empiris per
  variabel + korelasi serentak (copula Gaussian) + AR(1) temporal per variabel.
- **TimeVAE & TimeGAN ringkas** (`baselines/deep.py`, notebook): jendela 24 jam
  pada residual terskala; kondisi disuntikkan pada encoder/decoder & generator.
- **Diffusion kondisional** (`baselines/diffusion.py`): DDPM ringkas atas jendela
  residual, dikondisikan pada aktuator; dilaporkan di luar loop LOCO (lihat §5.6).
- **Simulator mekanistik** (`simulator.py`): ODE terkopel (biomassa/COD/NH3/DO)
  dengan kinetika **Haldane** sebagai **kebenaran dasar**; pembanding Monod dan
  Haldane **keduanya dikalibrasi** ke `observed` (*system identification*) supaya
  uji non-melingkar adil (`benchmark_sim.py`).

## Hasil

### 5.1 Metrik distribusi & struktur (mean ± std, 5 seed)

Semua sintetis diuji **hanya terhadap kultivasi latih** (K3/K15 terpisah).

| Model | KS rata-rata | Jarak korelasi (Frobenius) | ΔACF lag-1 | DTW rasio | PSD logdist | DO ≤ DO_sat | pH wajar | Baris ter-clip | Rasio hafalan |
|---|---|---|---|---|---|---|---|---|---|
| VAR | 0,112 | 1,189 | **0,0066** | 0,985 | **1,164** | **0,726** | 0,9996 | 0,239 | 8,82 |
| copula | 0,134 | 2,017 | 0,0102 | 1,211 | 1,310 | 0,846 | 0,9978 | 0,153 | 7,59 |
| **TimeVAE** | **0,062** | **0,444** | 0,0163 | **0,626** | 1,166 | 0,750 | **1,0000** | **0,017** | **3,13** |
| TimeGAN | 0,106 | 1,906 | 0,0287 | 1,112 | 1,374 | 0,795 | 0,9979 | 0,092 | 5,71 |
| diffusion | 0,147 | 1,953 | 0,0567 | 1,113 | 1,684 | 0,879 | **1,0000** | 0,076 | 5,81 |

> Baseline DO ≤ DO_sat pada **data nyata (14 kultur latih)** = 0,722 (supersaturasi
> fotosintesis memang umum). Jadi generator yang "patuh" ≈ 0,72–0,85, bukan 1,0 — dan
> `DO > DO_sat` **bukan** pelanggaran.
> ACF lag-1 nyata ≈ 0,98 dan dipertahankan sangat baik oleh VAR (Δ 0,007).
> "Baris ter-clip" = fraksi baris sintetis yang memuat nilai mustahil dan harus
> dipaksa masuk batas fisik (lihat §5.7); nol berarti generator tidak melanggar.
> Detail per variabel: `outputs/metrics_distribution.csv`,
> `outputs/metrics_structure.csv`, `outputs/metrics_temporal.csv`. Gambar: `outputs/figs/`.
> Dua gambar ringkas **siap-slide** (ukuran sudah disetel untuk deck, nilai tercetak di
> batang sehingga tabel tak diperlukan): `outputs/figs/fidelity_summary.png` dan
> `outputs/figs/physical_clip.png` — dibuat ulang tanpa menghitung ulang metrik lewat
> `python -m src.evaluate --figs-only`.

**Temuan:** TimeVAE paling dekat secara distribusi (KS) dan struktur korelasi
(Frobenius), VAR mempertahankan autokorelasi temporal terbaik. VAR/copula
menghasilkan **nilai mustahil** (mis. COD negatif) akibat detrend aditif tanpa
pembatas; setelah generasi, semua nilai mustahil **di-clip** ke batas fisik
(`PHYSICAL_BOUNDS`) dan fraksi baris yang tersentuh **dilaporkan apa adanya**
(kolom "Baris ter-clip") — jadi pelanggaran fisik tetap terlihat, bukan
disembunyikan. **Pelanggaran ini substansial** (VAR ≈ 24% baris, copula ≈ 15%)
dan merupakan **temuan besar**, bukan sekadar catatan — lihat §5.7 & Risiko; model
deep (TimeVAE/TimeGAN/diffusion) jauh lebih jarang melanggar (1,7–9,2%). Rasio TOC/COD & TSS/turbidity pada sintetis = 0 (konsisten,
karena turunan dihitung dari induknya, bukan dibangkitkan).

> **Status `1_illuminance(Lux)` & `Lampu (lux)` (butir A4):** keduanya kolom
> **turunan** (dihitung dari induk, bukan dibangkitkan). `Lampu (lux)` hadir di
> tabel sintetis (PWM × lux_max_pwm100/100). `1_illuminance` hanya bisa dihitung
> bila induk `1_irradiance(W/m2)` ada; pada tabel sintetis induknya sengaja
> dikeluarkan (keep-list `preprocess.py:assemble_synthetic`), jadi illuminance
> **tidak dimaterialisasi di sintetis** — itu *cakupan*, bukan kegagalan.
> Verifikasi atas lintasan nyata (galat 0, 5.696 baris) ada di `outputs/relations.csv`.

### 5.2 Uji hafalan (memorization)

Jarak minimum sintetis → latih dibandingkan jarak nyata → nyata (baseline
"jarak antar-record nyata" = 0,216 di ruang residual terskala). Semua model
memberi jarak **jauh di atas** baseline (ratio 3,13–8,82), jadi tidak ada
degenerasi berupa penyalinan record latih. TimeVAE paling "dekat" (ratio 3,13,
konsekuensi arsitektur autoencoder), tetap ~3× lipat jarak antar-record nyata.

### 5.3 Acuan lab harian & bias lintas-modalitas

| Pasangan (lab ~ sensor) | Spearman (mean, 15 kultivasi) | Rasio lab/sensor |
|---|---|---|
| `cod_lab ~ 1_cod` | 0,907 | **1,124** |
| `od680_lab ~ od680_estimasi` | 0,903 | 1,007 |
| `do_lab ~ 1_do` | 0,703 | 1,000 |
| `ph_lab ~ 1_ph` | 0,700 | 0,996 |
| `tds_lab ~ 1_tds` | 0,729 | 0,997 |
| `temp_air_lab ~ 1_temp_air` | 0,611 | 1,001 |

Korelasi tinggi (rank) tetapi **rasio COD lab/sensor = 1,12** → bias sistematis
lintas modalitas, persis peringatan rencana §9.5: gunakan Spearman/galat relatif,
bukan RMSE mentah. `od680_lab` **bukan** acuan independen: `od680_estimasi`
memang diinterpolasi dari titik lab itu, jadi rasio ≈ 1,00 adalah **definisi**,
bukan bukti kualitas. NH₃ tidak punya pasangan lab sama sekali.
Detail: `outputs/metrics_lab.csv` + `outputs/metrics_lab_per_kultivasi.csv`.

### 5.4 Utilitas — TSTR vs TRTR (leave-one-cultivation-out, 14 lipatan × 5 seed)

Protokol: untuk tiap lipatan, generator dilatih pada **13** kultivasi (detrend &
scaler per lipatan), prediktor di latih **pada sintetis** (TSTR) atau **pada nyata**
(TRTR = batas atas), di uji pada kultivasi yang di-hold-out. Fitur = sensor mudah
diukur (target & turunannya dibuang). **Spearman** (mean) adalah metrik utama
karena R² absolut antar-kultivasi sangat dipengaruhi offset level COD tiap kultur.

| Target | Prediktor | TRTR | VAR (TSTR) | copula (TSTR) |
|---|---|---|---|---|
| **COD** | xgb | **0,804** | 0,656 | 0,763 |
| COD | ridge | 0,745 | 0,714 | 0,667 |
| DO | xgb | **0,514** | 0,372 | 0,387 |
| DO | ridge | 0,376 | 0,305 | 0,384 |
| pH | xgb | 0,415 | 0,412 | 0,420 |
| **pH** | ridge | **0,507** | 0,398 | 0,354 |
| **OD680** | xgb | **0,549** | 0,367 | 0,210 |
| OD680 | ridge | 0,363 | 0,253 | 0,151 |
| NH₃ (tambahan) | xgb | 0,395 | 0,209 | 0,086 |
| NH₃ (tambahan) | ridge | 0,268 | 0,201 | 0,249 |

Target utama = **COD, DO, pH, OD680** (keputusan desain di atas); NH₃ adalah target
**tambahan** karena tidak punya pasangan lab. R² (setelah membuang bias konstan,
`r2_demeaned`) untuk COD **selalu negatif** (bahkan TRTR xgb = −0,40), menegaskan
bahwa **level absolut COD antar-kultivasi tidak bisa diprediksi dari sensor mudah
diukur** — yang bisa diprediksi adalah **urutannya** (rank), lihat juga
`outputs/tstr_results.csv`. Untuk pH, TSTR ≈ TRTR pada xgb (0,42 vs 0,42); untuk
DO xgb TSTR 0,37 vs TRTR 0,51. **NH₃ tetap target tersulit ditransfer**
(TSTR 0,09–0,25 vs TRTR 0,40) — sintetis belum menangkap dinamika NH₃ sebaik
bentuk nyatanya. **OD680** (interpolasi lab) punya selisih nyata (TSTR 0,37 vs
TRTR 0,55).

Acuan lab harian (prediksi TSTR seed-0, ridge): pada titik hari lab, **VAR COD
Spearman = 0,744** (vs COD lab = 0,780), copula **0,609** (vs lab 0,639); NH₃
var 0,204 / copula 0,234 (tanpa acuan lab) — konsisten dengan bias
lintas-modalitas §5.3. Tabel: `outputs/tstr_lab_points.csv`.

> **Catatan anti-bocor deep:** TimeVAE/TimeGAN tidak dimasukkan ke loop LOCO
> (artefak preprocessornya global 14-kultivasi, jadi hold-out satu kultivasi akan
> bocor). Deep dilaporkan pada distribusi/struktur/fisis/hafalan dan **OOD**
> (latih 14 → uji K3 & K15), di mana artefak 14-kultivasi tidak bocor ke OOD.
> **Konsekuensi yang harus dinyatakan tegas:** bukti **utilitas TSTR
> in-distribution hanya ada untuk 2 dari 5 model generatif (VAR & copula)** —
> deep/diffusion punya bukti kualitas (distribusi/struktur/fisis/hafalan) + OOD,
> bukan utilitas LOCO. Ini batas cakupan A3, bukan kelalaian.

> **Jangan baca tabel di atas sebagai "setara".** Uji ekuivalensi formal
> (TOST, margin ± 0,05; bagian **5.8**) memberi **0 dari 20** kombinasi yang lulus
> "setara", **5 berbeda melampaui margin**, dan **15 belum dapat disimpulkan**
> (CI lebih lebar daripada margin). Selisih titik yang terlihat kecil (mis. pH xgb
> 0,42 vs 0,42) karena itu sah disebut **"belum dapat dibedakan"**, bukan "setara".

### 5.5 Generalization gap OOD (K3 & K15)

Latih pada 14 kultivasi (termasuk bentuk wajar), uji pada K3 (rezim COD tinggi,
median ≈ 23.806 mg/L, tidak pernah dilihat) & K15 (46 jam). Spearman rata-rata K3&K15:

| Target | TRTR | VAR | copula | TimeVAE | TimeGAN | diffusion |
|---|---|---|---|---|---|---|
| COD | 0,449 | **0,600** | 0,082 | 0,370 | 0,495 | 0,515 |
| DO | 0,504 | 0,132 | 0,358 | 0,387 | 0,403 | **0,501** |
| pH | 0,237 | 0,467 | 0,447 | **0,582** | 0,513 | 0,536 |
| OD680 | 0,379 | 0,443 | −0,050 | **0,514** | 0,509 | 0,489 |
| NH₃ (tambahan) | −0,446 | −0,591 | 0,014 | 0,400 | **0,659** | 0,034 |

**Gap jelas:** pada K3, semua model (nyata maupun sintetis) kesulitan level
absolut (R² `r2_demeaned` sangat negatif, mis. TRTR COD K3 ≈ +0,5 tapi K15 ≈ −16),
sementara **rank** tetap informatif (VAR COD OOD Spearman 0,60 → bahkan melampaui
TRTR 0,45). Menariknya model **deep (TimeVAE/TimeGAN/diffusion)** sering **lebih
baik OOD** untuk pH, OD680 & COD (rank) — indikasi augmentasi sintetis membantu
saat rezim uji bergeser. Kasus NH₃ ekstrem: TRTR sendiri **negatif** (−0,45, gagal
antar-kultur) sedangkan **TimeGAN 0,66** → di sini sintetis justru mengalahkan
prediktor nyata. Ini **generalization gap** yang harus dilaporkan, bukan disembunyikan.
Detail penuh: `outputs/tstr_ood.csv`.

> **Catatan derau OOD:** OOD hanya 2 kultivasi (K3 = 90 jam, K15 = 46 jam; K3
> patologis dengan COD median ≈ 23.806 mg/L), jadi selisih Spearman ~0,05 masih
> berada dalam derau. Nilai sintetis yang melewati TRTR di OOD (mis. VAR COD 0,60
> vs TRTR 0,45; TimeGAN NH₃ 0,66 vs TRTR −0,45, yang TRTR-nya sendiri gagal
> antar-kultur) TIDAK boleh dibaca "sintetis mengalahkan batas atas": klaim
> "TRTR sebagai batas atas" hanya sah **in-distribution** pada set uji yang sama
> dan cukup besar. Bacaan yang tepat: OOD adalah laporan bentuk-umum antar-rezim,
> bukan peringkat model yang tegas.


### 5.6 Fidelity temporal — DTW & spektrum (PSD)

| Model | DTW rasio | PSD logdist |
|---|---|---|
| VAR | 0,985 | **1,164** |
| copula | 1,211 | 1,310 |
| **TimeVAE** | **0,626** | 1,166 |
| TimeGAN | 1,112 | 1,374 |
| diffusion | 1,113 | 1,684 |

DTW diukur per variabel pada pasangan nyata K vs sintetis K (deret diringkas 64
titik) dan dinormalisasi dengan jarak antar-kultur nyata (rasio ≈ 1 = sebanding
keragaman nyata). Spektrum memakai Welch (per jam). **TimeVAE** unggul di bentuk,
**VAR** sedikit unggul di spektrum (1,164 vs 1,166) dan di ACF; keduanya jauh di
atas baseline antar-kultur untuk bentuk (0,985). Detail: `outputs/metrics_temporal.csv`.

### 5.7 Kebenaran dasar — simulator mekanistik (uji non-melingkar)

Kebenaran dibangkitkan kinetika **Haldane** (ada suku inhibisi substrat);
`observed` = kebenaran + noise sensor AR(1). Kedua metode mekanistik (**Monod** =
tanpa suku inhibisi, dan **Haldane** = bentuk sama dengan pembangkit) **dikalibrasi
lebih dulu ke `observed`** (*system identification*; hanya memakai data yang tersedia
bagi praktisi, **bukan** kebenaran) supaya perbandingannya **adil**. 24 siklus ×
240 jam, ensemble 12:

| Metode | NRMSE ↓ | DTW ↓ | Coverage (target 0,90) |
|---|---|---|---|
| **haldane (terkalibrasi)** | **0,199** | **0,079** | 0,820 |
| monod (terkalibrasi) | 0,258 | 0,156 | 0,647 |
| observed (kebenaran+noise) | 0,342 | 0,180 | 0,787 |
| VAR(1) pada state | 0,616 | 0,337 | 0,910 |
| Gaussian iid | 0,781 | 0,489 | 0,862 |

Cara membaca (penting):

- **Bentuk benar menang meski keduanya dikalibrasi.** `haldane` (ber-inhibisi)
  mencapai NRMSE 0,199, lebih baik dari `monod` (tanpa inhibisi) 0,258 **dan** dari
  `observed` 0,342 (yang membawa noise sensor). Selisih 0,06 + DTW 0,156 vs 0,079
  adalah bukti **adil** bahwa dinamika kebenaran memang bergantung pada suku
  inhibisi — bukan keberuntungan parameter.
- **Kalibrasi dulu, baru nilai.** Sebelum dikalibrasi (parameter acak dari prior),
  Monod bisa meledak (NRMSE puluhan); itu prosedur lama yang **tidak adil** dan sudah
  diganti.
- VAR & Gaussian (generasi murni statistik) kalah karena tanpa struktur mekanik.
- **Cakupan yang dinyatakan:** hanya mekanistik + VAR/Gaussian yang diuji; model
  generatif lain (copula/TimeVAE/TimeGAN/diffusion) ber-ruang state berbeda sehingga
  tidak diuji di sini.
- Coverage `haldane` 0,820 belum menyentuh target 0,90 (interval sedikit sempit).
Detail: `outputs/metrics_groundtruth.csv`, gambar `outputs/figs/groundtruth_cycle.png`
(4 state), plus dua gambar siap-slide `outputs/figs/groundtruth_traj.png` (lintasan COD & DO)
dan `outputs/figs/groundtruth_nrmse.png` (NRMSE + coverage, dibaca dari CSV).


### 5.8 Uji signifikansi (statistik inferensial)
Tabel §5.1–§5.6 adalah **deskriptif** (mean ± std). Bagian ini menambah uji
**berpasangan** supaya peringkat antar-model tidak dibaca dari selisih angka titik.
Bahan mentah ditulis pipeline: `outputs/metrics_per_kultur.csv` (metrik per
kultivasi) dan `outputs/tstr_per_fold.csv` (metrik per lipatan). Hasil:
`outputs/stats_significance.csv`, `outputs/stats_metric_ci.csv`.

Aturan yang dipegang:

- **Unit uji = kultur** (14 kultur / lipatan). Lima seed adalah ulangan acak
  model pada data yang sama → dirata-ratakan **di dalam** unit, bukan dihitung
  sebagai sampel.
- **Wilcoxon signed-rank berpasangan** per metrik; **koreksi Holm** per keluarga uji
  (satu metrik × 10 pasangan, sebab 5 model).
- **CI 95% bootstrap** dengan *resample* **kultur** (B = 10.000), bukan baris.
- **Ekuivalensi TSTR ↔ TRTR** diuji lewat CI terhadap margin **± 0,05** pada
  Spearman yang dideklarasikan di muka — ambang 0,05 diambil dari catatan derau
  OOD (§5.5: "selisih Spearman ~0,05 ada dalam derau"), **bukan** dipilih setelah
  melihat hasil. Gagal menolak H₀ ≠ bukti setara.

Hasil pokok (dari `stats_significance.csv`):

| Hal | Hasil |
|---|---|
| Uji berpasangan kualitas generatif | **60 dari 100** pasangan bermakna setelah Holm |
| Distribusi (`ks`), struktur (`corr_frobenius`), bentuk (`dtw_ratio`), hafalan (`min_dist_synth`), clip (`clip_row_frac`) | **timevae** terbaik; semua berbeda bermakna dari 4 model lain (p_holm ≤ 0,033) kecuali `clip_row_frac` vs diffusion (p_holm 0,0664) |
| Autokorelasi (`acf_lag1_diff`) | **var** terbaik (0,0132) lalu copula (0,0173), timevae (0,0203) |
| Spektrum (`psd_logdist`) | **var** 1,1639 vs timevae 1,1663 → **tidak dapat dibedakan** (p_holm 0,9032); keduanya unggul atas 3 model lain |
| Kopling molase→COD, DO ≤ DO_sat, pH wajar | **tidak ada** pasangan yang berbeda setelah Holm → metrik ini belum bisa memeringkat model |
| Ekuivalensi TSTR ↔ TRTR (margin ± 0,05) | **0 setara**, **5 berbeda melampaui margin**, **15 belum dapat disimpulkan** (CI lebih lebar dari margin) |
| TSTR copula vs var | hanya bermakna di `xgb`–COD: copula lebih baik (Δ 0,1065; CI [0,0540; 0,1707]; p_holm 0,0061); 18 kombinasi lain belum dapat dibedakan |

Dua catatan yang wajib dibaca bersama angka di atas:

- **Estimator per-kultur ≠ estimator terkumpul.** Tiga metrik yang memang
  didefinisikan sebagai rata-rata antar-kultur (`dtw_ratio`, `psd_logdist`,
  `cod_molase_coupling`) menghasilkan angka **identik sampai 6 desimal** di kedua
  jalur — itu bukti pipeline konsisten. Sebaliknya `ks`/`corr_frobenius` bergantung
  ukuran sampel (terkumpul ≈ 5.560 baris vs per-kultur ≈ 400 baris), sehingga
  **nilai absolutnya berbeda** (mis. KS per-kultur 0,20–0,51 vs terkumpul
  0,06–0,15) dan urutannya bisa bergeser. Karena itu §15 laporan menguji
  *perbandingan antar-model pada kultur yang sama*, bukan mengklaim nilai absolut baru.
- **Lipatan LOCO berbagi 13 dari 14 kultur** → uji pada unit kultur bersifat
  **sedikit anti-konservatif** (p cenderung lebih kecil dari seharusnya). OOD
  (K3 & K15) hanya n = 2 → tidak diuji, tetap deskriptif di `tstr_ood.csv`.


## Risiko & keterbatasan (§12)

- **Deep kemungkinan tidak stabil**: n kultivasi latih = 14, jendela tumpang-tindih.
  Laporkan mean ± std antar-seed; arsitektur sengaja ringkas.
- **`1_bod` bukan identitas eksak** (≈ COD/2; rusak di K3) → tidak dipakai target.
- **Bias lintas-modalitas lab vs sensor**: COD lab ≠ COD sensor (lihat
  `outputs/metrics_lab*.csv`) → gunakan Spearman/galat relatif, bukan RMSE mentah.
- **Nilai mustahil di-clip, bukan dibiarkan**: setelah generasi, kolom berbatas fisik
  keras (`src/features.py:PHYSICAL_BOUNDS`) di-clip dan fraksinya dilaporkan sebagai
  `clip_row_frac`/`clip_frac_cod`. Nilai > 0 berarti generator **memang** menghasilkan
  nilai mustahil (mis. COD < 0) lalu dipaksa sah — itu temuan, bukan penyelesaian.
- **`DO > DO_sat` bukan pelanggaran** (supersaturasi fotosintesis nyata: data nyata
  hanya 72,2% ≤ DO_sat). `DO ≤ DO_sat` dilaporkan sebagai **perbandingan**, bukan syarat.
- **Baris OOD pada npz deep = isian nol** (`deep.py:256` `out = np.zeros_like(X)`, hanya
  slice kultur latih diisi). Metrik in-distribution kini **dibatasi ke kultur latih**;
  sebelumnya baris K3/K15 yang bukan hasil generasi ikut terhitung.
- **`od680_estimasi` bukan sensor independen** (interpolasi PCHIP titik lab harian);
  rasio lab≈estimasi ≈ 1,00 adalah **definisi**, bukan validasi.
- **NH₃ tidak punya pasangan lab** → tidak dapat divalidasi titik lab.
- **K8–K10 berpotensi closed-loop** (`sumber_treatment = ML`) → treatment tidak
  eksogen; **umpan-balik tidak dimodelkan** (batasan yang disengaja, bukan analisis
  tambahan yang sudah ada).
- **Neraca massa COD absolut tidak teridentifikasi** (volume kultur & COD molase
  tidak tercatat) → dilaporkan sebagai **kopling molase→COD** (proksi), bukan
  penutupan neraca penuh.
- **Uji kebenaran dasar**: kebenaran dibangkitkan kinetika **Haldane**; pembanding
  Monod dan Haldane **keduanya dikalibrasi** ke lintasan `observed` sebelum dinilai,
  jadi uji benar-benar non-melingkar **dan** adil (yang berbeda hanya bentuk `f_s`,
  bukan keberuntungan parameter). Cakupan yang dinyatakan: hanya mekanistik +
  VAR/Gaussian; model generatif lain (copula/TimeVAE/TimeGAN/diffusion) ber-ruang
  state berbeda dan tidak diuji di sini.

## Checklist anti-bocor

- [x] K3 & K15 tidak pernah masuk fitting (scaler, detrend, hyperparameter, training).
- [x] Tren & scaler di-fit **per lipatan** hanya dari kultivasi latih.
- [x] Fitur prediktor tidak berasal dari target, **anak turunannya, maupun induknya**
      (mis. target `od680_estimasi` → `biomassa_estimasi`/`berat_*` dibuang; target
      `biomassa_estimasi` → OD680 yang menjadi induknya dibuang agar tak menghafal identitas).
- [x] Metrik OOD (K3 & K15) dilaporkan **terpisah**, tidak digabung ke angka utama.
- [x] Metrik **in-distribution** hanya memakai sintetis kultur latih (baris OOD pada npz
      deep adalah isian nol, bukan hasil generasi).
- [x] Model deep/diffusion (preprocessor global) **tidak** masuk loop LOCO TSTR.
- [x] Detrend tidak mengintip kultivasi uji.
- [x] Pemilihan hyperparameter memakai data latih saja.
- [x] Batas fisik keras diterapkan & fraksi clip dilaporkan (bukan nilai negatif dibiarkan).

## Definisi selesai

1. `verify_relations.py` mereproduksi §2.4 tanpa error.
2. `dataset_hourly.npz` + preprocessor tersimpan; jumlah jendela (stride 1, kultur
   latih) 5238/4566/3222 untuk W=24/48/72 — **angka jendela bukan ukuran sampel**:
   jendela saling tumpang-tindih, informasi efektifnya ≈ 14 lintasan. Artefak W=24
   menyimpan 5328 = 5238 latih + 90 OOD (label eksplisit di `preprocess.py`).
3. Baseline VAR & copula menghasilkan sintetis + metrik.
4. Notebook Colab TimeVAE & TimeGAN jalan & menghasilkan sintetis.
5. Diffusion kondisional menghasilkan sintetis (`synth_diffusion_seed*.npz`).
6. `evaluate.py` menghasilkan tabel distribusi, struktur, **temporal (DTW/PSD)**,
   fisis (**kopling molase→COD**, **fraksi clip**), memorization, lab (mean ± std).
7. `tstr.py` menghasilkan TSTR vs TRTR + OOD untuk target **COD, DO, pH, OD680**
   (+ NH₃ sebagai tambahan tanpa validasi lab).
8. `benchmark_sim.py` menjalankan uji non-melingkar vs kebenaran simulator.
9. `report.py` menulis `outputs/LAPORAN_HASIL.md` (semua angka dari CSV).
10. Laporan ringkas (dokumen ini) memuat hasil, gap OOD, dan risiko §12.

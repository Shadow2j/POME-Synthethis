# augmentasi_rlhf

Proyek baru (6 Nov 2026): membangkitkan data **serupa 14 kultivasi nyata** (bukan kultur baru) di
resolusi dan fitur yang dipakai paket RLHF eksternal (`\UTAMA\paket_rlhf`, di luar repo ini), supaya bisa
langsung disambung ke pelatihan world model PETS di sana. Rencana lengkap: `../docs/RENCANA_AUGMENTASI_RLHF_2026-11-06.md`.

Dibuat terpisah dari `generative_baseline/` (yang resolusinya per jam dengan target COD/DO/pH/OD680) karena
proyek ini perlu resolusi 15 menit dan 12 fitur state + 5 fitur aksi milik `paket_rlhf/config.py`.

## Peta folder (dirapikan 14 Nov 2026)

- **Root**: modul & skrip pipeline yg masih dipakai/diimpor. Generator: `timevae_similar.py` (+`physics_filter.py`,
  `bangkitkan_skala.py`). Evaluasi: `evaluate_kualitas_sintetis.py`, `tabel_ringkas_ppt.py`, `evaluate_hafalan.py`,
  `evaluate_distribusi.py`, `slide_deret_waktu.py`. LOCO: `ml_loco.py`, `loco_distribusi.py`, `loco_gabung_seed.py`,
  `pembanding_nol.py`, `buat_excel_evaluasi.py`. PETS: `pets_loco.py`, `pets_waktu.py` (+`world_model.py`, `train.py`). Salinan paket_rlhf:
  `config.py`, `data_pipeline.py`. Lama tapi masih diimpor/dipakai notebook: `evaluate_utilitas_pets.py`,
  `ml_general_utility.py`, `low_confidence_select.py`, `assemble_final_dataset.py`.
- `alat/`: runner PowerShell (`run_*.ps1`, log ke `alat/log/`), skrip pembanding (`banding_*.py`), cek
  (`cek_v5_utuh.py`, `salin_cepat5.py`), uji asap. Dipindah dari scratchpad sesi supaya tidak hilang.
- `arsip_skrip/`: skrip sekali-pakai yg tidak diimpor apa pun (`diagnosa_*.py`, `ml_ratio_ablation.py`,
  `rebuild_selection_perfeature.py`). Jalankan dari folder ini (root): `python arsip_skrip/<nama>.py`.
- `notebooks/`: dijalankan pengguna, bukan Claude.
- `outputs/`: lihat `outputs/INDEKS.md` (pola nama, versi aktif = v5). Jangan pindah/ganti nama file di sana.
- Rencana berikutnya: `../docs/RENCANA_SINTETIS_PREDIKSI_2026-11-14.md`.
- Ringkasan alur generator yg berlaku sekarang (v5k5): `../docs/ALUR_AUGMENTASI.md`.

## Asal file

- `config.py`, `data_pipeline.py`: **copy persis** (`diff` identik) dari `paket_rlhf/config.py` dan
  `paket_rlhf/data_pipeline.py` per 6 Nov 2026, supaya definisi fitur/resampling sama persis dengan yang
  dipakai paket RLHF. Jangan edit tanpa menyinkronkan balik ke sana, atau catat di sini kalau sengaja beda.
- Dataset dipakai dari tempat aslinya di repo ini:
  `../Data Kultivasi Mikroalga K1-16/gabungan/GABUNGAN_sensor_menit.csv` (tidak perlu dicopy, sudah ada).
- Model TimeVAE akan di-porting dari `../generative_baseline/src/baselines/deep.py` (langkah berikutnya,
  belum dikerjakan).

## Sudah diverifikasi (6 Nov 2026)

`DataPipeline().read_and_resample_gabungan(...)` dari file hasil copy berhasil membaca dataset kita sendiri:
14 kultur (K3, K15 dikeluarkan), semua kolom `STATE_FEATURES`/`ACTION_FEATURES` ada, resample 15 menit benar.
K5 juga perlu dikeluarkan saat melatih (disisihkan untuk uji akhir RLHF, lihat memori
`keputusan-augmentasi-rlhf-6nov`).

## `timevae_similar.py` (porting TimeVAE, 6 Nov 2026)

Arsitektur TimeVAE diporting dari `../generative_baseline/src/baselines/deep.py`, dengan 3 perbaikan
dari `../docs/RENCANA_AUGMENTASI_RLHF_2026-11-06.md` langkah 2:
- (a) `gen_similar()` meng-encode jendela NYATA, bukan nol seperti `deep.gen_timevae` lama.
- (b) tren dihitung per kelompok pola (pulih/tidak pulih, label dari
  `../docs/HASIL_POLA_KULTIVASI_2026-11-05.md` langkah 2), bukan median semua kultur latih.
- (c) jam kalender (sin/cos) ditambahkan ke vektor kondisi.

State yang digenerate = `STATE_FEATURES` (12 kolom); aksi (`ACTION_FEATURES`) dicopy dari kultur
nyata (bukan digenerate), jadi aksi sintetis selalu dalam rentang yang teramati.

Cek cepat sudah lolos (`python timevae_similar.py --quick`): 2 kultur (K1 pulih, K2 tidak pulih),
W=16, 2 epoch -- rata-rata COD sintetis mendekati COD asli (K1: 511,3 vs 503,3; K2: 887,1 vs 906,1).

`timevae_similar.py` juga punya `run_full()` + `assemble_synthetic()`: melatih, generate, dan
merakit hasil ke kolom yang sama seperti `DataPipeline.read_and_resample_gabungan` (siap disambung
ke pipeline paket_rlhf). CLI: `python timevae_similar.py [--epochs 200] [--out outputs]`.

## `notebooks/bangkitkan_2000_kultivasi.ipynb` (7 Nov 2026)

Target baru dari pengguna (dikonfirmasi via klarifikasi -- bukan 2000 baris/transisi, tapi
**2000 lintasan kultivasi penuh**, sesuai kata "mas Irfan" RLHF butuh ribuan DATA KULTIVASI).
Dari 39 kultivasi (13 kultur x 3 seed) sebelumnya ke ~2000 (51x lipat).

**Tidak melatih TimeVAE 2000x** (akan makan puluhan jam) -- cuma beda antar kultivasi sintetis
adalah derau laten saat GENERATE (`gen_similar`'s `torch.manual_seed(seed+777)`), bukan model
yang beda. Jadi: latih **5 model** (seed 0-4 -- dikoreksi dari rencana awal 3 model setelah
pengguna mengingatkan konvensi 5 seed LOCO di `generative_baseline/config.yaml`; 5 model beda
menambah keragaman asli, bukan cuma derau generate di model yang sama), lalu generate ~31 ronde
per model (5 x 31 x 13 kultur = ~2015 kultivasi). Filter fisika diterapkan per model-batch
(bukan nunggu semua baris terkumpul) utk hemat memori.

Perkiraan: training 5x (~20 menit) + generate ~155 ronde (cepat, cuma forward pass) + filter.
Disk ~900 MB-1 GB, disimpan 5 file (`outputs/scale2000/synth_scale2000_m<seed>_filtered.csv`,
seed 0-4). Smoke test (target 20, 2 model, 2 epoch) lolos DUA KALI (sebelum & setelah koreksi
jadi 5 seed): filter fisika 13/13 kultivasi per ronde lolos, run_id unik per (model, ronde) sudah
benar -- dibersihkan setelah smoke test, BELUM dijalankan versi asli (training berat, pengguna
jalankan sendiri).

**Update 7 Nov 2026 -- sudah dijalankan pengguna, hasil divalidasi Claude:**
- Output: 2.007 kultivasi sintetis, 3.156.295 baris (5 file `synth_scale2000_m<seed>_filtered.csv`).
- Sebaran (`evaluate_distribusi.py`) SEHAT -- cuma 1 fitur (`do`, skew nyata ~0 jadi flip-tanda
  itu noise) ditandai, lebih baik dari percobaan 39-kultivasi (yang menandai `humidity` juga --
  makin banyak data, makin stabil statistiknya).
- Hafalan (DCR): ratio 8,28x, konsisten dgn temuan sebelumnya (7,8-8,2x) -- bukan hafalan.
- Seleksi low-confidence (`low_confidence_select.py --in outputs/scale2000/synth_scale2000_m*_filtered.csv`)
  jalan lancar di skala 3,15 juta baris (skor low-confidence tetap ~sama dgn baseline nyata,
  konsisten dgn temuan sebelumnya soal sinyal yang lemah).
- **Evaluasi kegunaan PETS dgn 157.532 transisi sintetis (top 5% dari pool 3,15 juta) -- HASIL
  LEBIH BAIK dari percobaan 18.381-transisi sebelumnya**: COD -10,5% (sebelumnya -6,4%), TOC
  -11,8% (sebelumnya -7,3%), BOD -9,3% (sebelumnya -6,1%). Tetap 10/12 fitur membaik, pH & NH3
  tetap sedikit memburuk (konsisten dgn temuan multi-seed sebelumnya: pH=noise, NH3=kecil tapi
  konsisten). **Kesimpulan: pool 2000 kultivasi memang memberi kandidat low-confidence yang lebih
  baik, bukan cuma menambah volume tanpa manfaat.** File: `outputs/scale2000/evaluasi_utilitas_pets.csv`,
  `outputs/scale2000/synth_transitions_top5pct.csv`.
- **Notebook penggabung langkah-langkah ini**: `notebooks/validasi_scale2000.ipynb` (dibuat
  setelah dijalankan manual via `Bash`, supaya pengguna bisa reproduksi/ulang sendiri). Semua 8
  sel kode sudah diverifikasi jalan nyata (termasuk 2 sel training berat, diuji dgn epoch kecil)
  sebelum diserahkan -- hasil uji-cepat sempat tertimpa ke file asli secara tidak sengaja,
  sudah diperbaiki dgn melatih ulang (angka akhir identik dgn hasil pertama: COD -10,5% dst).

## Perbandingan ke model RLHF yang SEBENARNYA ada di `paket_rlhf` (7 Nov 2026)

Permintaan pengguna: bandingkan ke performa model RLHF **lama** (checkpoint asli di
`paket_rlhf/checkpoints`, dilatih sebelum proyek augmentasi ini ada), bukan cuma ke baseline
buatan kita sendiri. **Catatan metodologis**: checkpoint lama tidak menyimpan standardizer-nya
sendiri, jadi direkonstruksi berdasar default resmi `paket_rlhf/main.py` (exclude cuma K3/K15,
held-out K8 -- K5 TIDAK dikeluarkan, beda dgn konvensi kita) -- asumsi wajar (sesuai default
script), bukan kepastian 100% krn command asli yang dipakai tidak diketahui.

**Hasil**: 9/12 fitur lebih baik dari model lama. COD -10,7%, TOC -11,5%, BOD -8,0% (perbaikan
substansial di fitur paling relevan utk dosis). pH (+2,1%, tapi selisih absolut cuma 0,0002),
NH3 (+0,18%), kelembapan (+0,26%) sedikit memburuk -- semua dlm skala noise yg sudah
diidentifikasi sebelumnya. **Kesimpulan: data sintetis 2000-kultivasi terbukti membuat model
lebih baik dari model yang SAAT INI terpasang di paket_rlhf, bukan cuma lebih baik dari baseline
buatan sendiri.** Tabel: `outputs/scale2000/perbandingan_model_lama_vs_baru.csv`.

## `notebooks/timevae_similar_training.ipynb` (6 Nov 2026)

Notebook untuk **pengguna** jalankan training penuh (13 kultur latih, beberapa seed) -- konvensi
repo ini: notebook dijalankan pengguna, `src`/modul boleh dijalankan Claude. Beda dari notebook
mandiri lain di `generative_baseline/notebooks/`: notebook ini **mengimpor** `timevae_similar.py`
(bukan menyalin ulang), karena modulnya sudah diuji lewat `--quick`. Kalau `timevae_similar.py`
diubah, jalankan ulang notebooknya -- tidak perlu disamakan manual.

Hasil tersimpan ke `outputs/synth_similar_seed<seed>.csv`.

## `notebooks/perbandingan_sintetis_vs_nyata.ipynb` (7 Nov 2026)

Notebook ringan (cuma MEMBACA hasil yang sudah ada + plot, bukan training) utk melihat
perbandingan nyata vs sintetis: deret waktu 4 kultur contoh, tabel sebaran (mean/std/skewness),
tabel dampak ke PETS, dan cek hafalan -- versi notebook dari dashboard Artifact yang dibuat sesi
ini. Sama spt notebook training, **mengimpor** modul (`timevae_similar`, `evaluate_distribusi`,
`evaluate_hafalan`), bukan menyalin ulang. Setiap sel sudah dites jalan nyata (bukan cuma dicek
valid JSON) sebelum diserahkan.

Training penuh 6 Nov 2026 (3 seed, 200 epoch) sudah dijalankan pengguna: 13 kultur sintetis per
seed, ~20.887 baris per seed, cepat (~1-3 menit/seed) karena modelnya kecil (`hid=64`, `latent=8`)
dan datanya kecil (~1.500-2.300 jendela/kultur) -- bukan tanda training gagal.

## `physics_filter.py` (filter fisika, 6 Nov 2026)

Menerapkan bagian 4 rencana. **Dua aturan di tabel rencana DIKOREKSI setelah dicek ke data nyata**
(bukan ditelan apa adanya):
- `do <= do jenuh`: **bukan** penolak baris. `generative_baseline/src/features.py` sudah sengaja
  tidak membatasi ini (supersaturasi fotosintesis nyata); dicek ulang di 13 kultur latih
  paket_rlhf, 71,6% baris nyata memenuhi `do<=do_jenuh*1,02` (28,4% TIDAK, dan itu wajar) --
  dipakai sbg metrik pembanding saja (`do_sat_frac`, `--real-baseline`).
- Korelasi pH-cahaya (negatif) & pH-NH3 (positif): `docs/HASIL_POLA_KULTIVASI_2026-11-05.md`
  "stabil tandanya" itu dipool PER GENERASI ALAT (K1-9 vs K10-16), bukan per kultur individual --
  dokumen yang sama juga bilang "pH dan NH3 tidak punya arah konsisten di kelompok manapun" per
  kultur. Menolak kultur sintetis berdasar tanda korelasinya sendiri akan ikut menolak ~setengah
  kultur NYATA juga (dicek manual). Jadi hanya dilaporkan dipool per generasi (`pooled_relation_checks`),
  tidak menolak kultur.

Yang betul-betul menolak sampel:
- Per baris: `STATE_FEATURES` (kecuali ph) < 0, atau ph luar [6.0, 10.5] (buffer karbonat).
- Per kultur sintetis: arah COD naik (bukan turun) sepanjang kultivasi -- terbukti 14/14 di data nyata.

Hasil pada 3 file training penuh: 0,8-2,8% baris ditolak (bukan 24-31% seperti percobaan pertama
sebelum koreksi di atas), 0 kultur ditolak, fraksi `do<=do_jenuh` sintetis (71,6-76,6%) dekat
baseline nyata (71,6%). Tersimpan di `outputs/filtered/synth_similar_seed<seed>_filtered.csv`.

## `evaluate_distribusi.py` (sebaran & skewness, 6 Nov 2026)

Permintaan pembimbing: jangan cuma bandingkan mean, cek juga sebaran (std) & bentuk (skewness)
nyata vs sintetis -- loss MSE di TimeVAE bisa "menghaluskan" data (mean cocok, sebaran/skewness
tidak) tanpa ketahuan kalau cuma lihat mean. Dicek dipool lintas semua kultur per fitur, hasil
pada 3 seed (data yang sudah difilter fisika):
- **Mean**: cocok di semua fitur (selisih umumnya <5%).
- **Std**: sintetis konsisten ~5-30% LEBIH KECIL dari nyata di semua fitur (TimeVAE menghaluskan
  sedikit -- diperiksa juga versi sebelum filter fisika: angkanya hampir sama, jadi ini dari
  TimeVAE-nya, bukan efek filter).
- **Skewness**: fitur proses (cod/bod/toc/tss/ph/nh3/tds, yang relevan utk rekomendasi dosis)
  selisihnya kecil-sedang (gap 0,05-0,5). `do` "berbalik tanda" di semua seed tapi skew nyata-nya
  sendiri ~0 (hampir simetris) jadi ini noise, bukan temuan nyata. **`humidity` (kelembapan udara,
  variabel ambien) salah arah skewness di 2/3 seed (gap >1,8)** -- tapi ini variabel ambien yang
  sudah didokumentasikan sbg prioritas rendah utk ditiru TimeVAE (`HASIL_POLA_KULTIVASI`: variabel
  target soft-sensor NH3/pH diprioritaskan di atas variabel ambien CO2/suhu-udara/kelembapan).
- **Kesimpulan**: cukup baik utk fitur yang relevan ke keputusan dosis, kelemahan pada kelembapan
  konsisten dengan kelemahan ambien yang sudah diketahui proyek ini, bukan temuan baru yang
  menghentikan. Tabel lengkap per fitur & per seed: `outputs/evaluasi_distribusi_*.csv`. Sel "cek
  cepat" di notebook juga sudah diupdate (per kultur, bukan dipool) dgn std+skew, bukan cuma mean.

## `low_confidence_select.py` (seleksi low-confidence ala ADLC, 6 Nov 2026)

`world_model.py` dicopy persis dari `paket_rlhf` (sama spt `config.py`/`data_pipeline.py`).
Checkpoint `pets_model_*.pt` TIDAK dicopy, dipakai dari lokasi asli `paket_rlhf/checkpoints`
(read-only, sama spt dataset) -- ensemble ini dilatih 5 Nov di transisi NYATA saja, sebelum data
sintetis ini ada. `TransitionStandardizer` di-fit ulang di sini dari transisi nyata (checkpoint
tidak menyimpan standardizer-nya).

Skor low-confidence = varians epistemik (ketidaksepakatan 5 model dinamika) dipool lintas 12
fitur state di ruang ternormalisasi, per baris. Hasil pada 3 file (sudah difilter fisika):
median skor sintetis (0,067-0,069) **hampir sama** dgn baseline nyata (0,068; sanity check --
ensemble dilatih di data nyata ini, jadi wajar rendah). **Catatan penting**: ini artinya data
sintetis "mode serupa" kita TIDAK banyak menjelajah daerah yang benar-benar baru/tak-pasti bagi
ensemble -- masuk akal karena generatornya memang didesain meniru jendela nyata (bukan sampling
seragam min-max spt ADLC asli yang bisa menjelajah lebih jauh). Jadi seleksi top-K% di sini masih
berguna sbg PERANGKINGAN relatif (window mana yang relatif paling beda), tapi bukan sinyal
low-confidence yang se-kuat ADLC asli. Rasio seleksi (`--top-frac`, default 0,3) masih STATIS --
ADLC asli pakai rasio DINAMIS dari umpan balik performa model hilir, itu BELUM dibangun (butuh
loop evaluasi langkah 5). Hasil: `outputs/selected/synth_similar_seed<seed>_selected.csv` (kolom
`epistemic_var_<fitur>` per fitur + `low_confidence_score` + `low_confidence_selected`).

## `evaluate_utilitas_pets.py` (evaluasi kegunaan, 6 Nov 2026)

Bagian paling penting yang membedakan "mengadaptasi ide ADLC" dari "sekedar klaim" -- latih
`PETSEnsemble` DENGAN vs TANPA data sintetis low-confidence, bandingkan Val RMSE di kultur yang
disisihkan (K8, metrik SAMA spt `paket_rlhf/main.py`). `train.py` dicopy persis dari `paket_rlhf`
(sama spt file lain). Checkpoint lama di `paket_rlhf/checkpoints` TIDAK dipakai sbg baseline --
komposisinya tidak bisa dipastikan sama (default `--exclude-runs` paket_rlhf cuma K3/K15, beda
dgn konvensi K5-disisihkan kita) -- jadi baseline & kondisi augmentasi DILATIH ULANG di sini dgn
komposisi data real yang SAMA-SAMA diketahui (11 kultur latih, K8 disisihkan), standardizer
di-fit sekali dari real saja dipakai utk kedua kondisi. Transisi sintetis diseleksi top-K% ULANG
di level TRANSISI (bukan baris mentah -- baris yg dipilih acak oleh `low_confidence_select.py`
jarang berurutan, jadi `build_transitions` butuh dibangun dulu dari SEMUA baris, baru top-K%
transisi dipilih dari skor baris awalnya).

**Hasil (satu kali latih, seed sintetis 0, top 30%)**: 9 dari 12 fitur Val RMSE-nya membaik
dengan augmentasi (COD -2,9%, TOC -3,9%, TSS -2,0%, suhu udara -2,9%, dll), 3 memburuk tipis
(pH +1,5%, TDS +0,15%, NH3 +0,11%). Semua perubahan KECIL (<4%), jadi ini **bukti awal yang
mendukung** (bukan menentang) klaim "augmentasi low-confidence membantu", tapi **belum bukti
final**: cuma 1 kali latih per kondisi (bootstrap `EnsembleTrainer` tak di-seed identik antar
kondisi krn ukuran data latih beda), bukan multi-fold + uji Wilcoxon per kultur spt yang
diminta rencana bagian 5. Tabel: `outputs/evaluasi_utilitas_pets.csv`.

## `evaluate_hafalan.py` (cek hafalan/DCR, 6 Nov 2026)

Metode diporting dari `generative_baseline/src/evaluate.py` (`_min_dist_chunked`/
`_memorization_core`) -- generik, tidak spesifik fitur hourly. Jarak sintetis->nyata terdekat
dibandingkan baseline jarak nyata->nyata terdekat (buang diri sendiri), di ruang `STATE_FEATURES`
yg diskalakan robust (median/MAD, skala SAMA spt saat training TimeVAE).

**Hasil (3 seed)**: ratio 7,8-8,2 -- jauh di atas 1, jadi **bukan hafalan** (sintetis tidak
menyalin titik nyata). **Catatan penting biar tidak disalahartikan**: ratio tinggi di sini
JANGAN dibaca sbg "datanya sangat berbeda/tidak mirip" -- baseline nyata->nyata-nya sendiri
kecil (0,13) karena data nyata berupa seri waktu 15-menit yg sangat berautokorelasi (titik
terdekat satu baris nyata hampir selalu baris 15 menit sebelum/sesudahnya di kultur yang sama,
hampir identik secara fisik). Jadi cek ini hanya menjawab "apakah hafalan?" (jawabannya: tidak),
bukan "seberapa mirip?" (itu sudah dijawab `evaluate_distribusi.py` & `physics_filter.py` di
atas). Tabel: `outputs/evaluasi_hafalan_dcr.csv`.

## `assemble_final_dataset.py` (deliverable akhir, 6 Nov 2026)

Menggabungkan transisi sintetis low-confidence (top 30%) dari 3 seed jadi SATU file, format
kolom SAMA dgn `paket_rlhf`'s `build_transitions()` (`run_id`, `is_treatment`, `timestamp`,
`s_<fitur>`, `a_<fitur>`, `delta_<fitur>`) -- siap `pd.concat` langsung dgn
`processed_transitions.csv` nyata di `paket_rlhf` (lihat pesan "Cara pakai" di akhir output
skrip). Hasil: **18.381 transisi sintetis terpilih** (13 kultur sintetis, gabungan 3 seed) --
dibanding ~19.539 transisi nyata latih, ini hampir MENGGANDAKAN volume data latih PETS, jauh di
atas target awal "ratusan-ribuan sampel" (lihat memori sesi `keputusan-augmentasi-rlhf-6nov`).
Tersimpan di `outputs/final/synth_transitions_terpilih.csv` -- **ini deliverable akhir** proyek
`augmentasi_rlhf` untuk disambung ke training PETS di `paket_rlhf`.

## Dipasang ke `paket_rlhf` & hasil nyata (6 Nov 2026)

Dgn persetujuan pengguna, dataset final DICOPY ke `paket_rlhf` (bukan dipindah/menimpa) dan
`evaluate_utilitas_pets.py --synth-combined outputs/final/synth_transitions_terpilih.csv` dijalankan
ulang dgn SELURUH 18.381 transisi gabungan (bukan cuma 1 seed spt pengecekan sebelumnya):

| | TANPA augmentasi | DENGAN augmentasi (18.381 transisi) |
|---|---|---|
| Data latih | 19.539 transisi nyata | 19.539 nyata + 18.381 sintetis = 37.920 |
| Fitur membaik | - | **10 dari 12** |

COD -6,4%, TOC -7,3%, BOD -6,1%, air_temp -2,8% (perbaikan lebih besar dari pengecekan 1-seed
sebelumnya yg cuma -1 s.d -4%); TDS & NH3 memburuk tipis (<0,2%, bisa diabaikan). **Kesimpulan:
augmentasi ini terindikasi membantu**, makin kuat sinyalnya dibanding sebelumnya karena datanya
lebih banyak -- tapi tetap masih "satu kali latih" (lihat keterbatasan di bagian
`evaluate_utilitas_pets.py` di atas), bukan uji statistik final.

File yang dicopy ke `paket_rlhf` (checkpoint ASLI `checkpoints/` TIDAK disentuh/ditimpa):
- `paket_rlhf/synth_transitions_terpilih.csv` -- data sintetis final.
- `paket_rlhf/checkpoints_dengan_augmentasi_rlhf/pets_model_*.pt` -- ensemble PETS baru, dilatih
  nyata+sintetis (checkpoint lama di `checkpoints/` tetap sbg pembanding "tanpa augmentasi").
- `paket_rlhf/evaluasi_utilitas_augmentasi_rlhf.csv` -- tabel perbandingan di atas.

## `notebooks/evaluasi_top50_multiseed.ipynb` (7 Nov 2026)

Lanjutan setelah diskusi "bisa ditingkatkan ga ya?" soal TDS/NH3 yang memburuk tipis. Notebook
training BERAT (30 model total: 3 ulangan seed training x 2 kondisi x 5 model ensemble, ~15-30
menit di CPU) utk pengguna jalankan sendiri -- mencoba dua hal sekaligus:
1. **top-frac 30% -> 50%** (batas maksimum ADLC sendiri), dihitung ulang dari skor low-confidence
   yang SUDAH ada (tidak generate ulang TimeVAE) -> 30.636 transisi sintetis (naik dari 18.381).
2. **Ulangi training 3x** (seed training beda-beda) utk cek apakah TDS/NH3 konsisten memburuk di
   SETIAP ulangan (sinyal nyata) atau berubah-ubah arah (noise) -- kolom `menang_x_dari_3` di
   tabel hasil menjawab ini langsung.

Setiap sel sudah divalidasi jalan nyata lewat uji cepat (epoch diperkecil, 1 ulangan) sebelum
diserahkan -- bukan cuma dicek valid JSON. Hasil (dari training SUNGGUHAN pengguna, bukan uji
cepat ini) tersimpan di `outputs/final/evaluasi_utilitas_pets_top50_multiseed.csv`; checkpoint
tiap ulangan di `outputs/multi_seed/` (terpisah dari `checkpoints_baseline`/`checkpoints_augmented`
punya percobaan top30% sebelumnya).

**Hasil pengguna (7 Nov 2026, 3 ulangan sungguhan, top-frac 50%)** -- kolom `menang_x_dari_3`
menjawab tuntas pertanyaan sesi sebelumnya ("itu noise atau beneran?"):
- **10 fitur konsisten membaik (3/3 ulangan)**: COD (-2,2%), BOD (-3,0%), TOC (-3,5%), TSS
  (-1,4%), DO, TDS, suhu air, suhu udara, kelembapan, radiasi matahari.
- **pH tidak konsisten (1/3)**: arahnya berubah-ubah antar ulangan dan besarnya nyaris nol
  (+0,54%) -- **terkonfirmasi noise**, bukan efek sistematis (di percobaan top30% 1-kali-latih
  sebelumnya pH & TDS keduanya terlihat "memburuk tipis"; sekarang TDS justru konsisten MEMBAIK
  dan hanya pH yang goyah -- menegaskan betapa riskannya menyimpulkan dari training sekali).
- **NH3 konsisten memburuk (0/3)**: SATU-SATUNYA fitur yg memburuk di semua ulangan -- efeknya
  nyata/sistematis, tapi besarnya tetap sangat kecil (+0,18%) sehingga masih bisa diabaikan
  secara praktis.
- **Kesimpulan**: menaikkan top-frac ke 50% + bukti 3 ulangan membuat klaim "augmentasi ini
  membantu" jauh lebih kuat dari percobaan 1-kali-latih sebelumnya -- 10/12 fitur terbukti
  konsisten, bukan kebetulan.

## Dipasang untuk produksi & bukti diperkuat di skala 2.000 kultivasi (7 Nov 2026)

Atas permintaan pengguna (menindaklanjuti slide "Rekomendasi" di deck `Perjalanan_Proyek_...`):

**1. Dataset produksi** -- `paket_rlhf/processed_transitions_augmented_2000kultivasi.csv`:
19.539 transisi nyata (K3/K15/K5 dikeluarkan, K8 disisihkan) + 157.531 transisi sintetis
terpilih (top 5% dari pool 2.007 kultivasi) = **177.070 transisi**. Ini PERSIS dataset yang
sudah melatih `paket_rlhf/checkpoints_dengan_augmentasi_rlhf_2000kultivasi/` -- checkpoint itu
sudah siap pakai, tidak perlu dilatih ulang kalau mau langsung dipakai produksi.

**2. Bukti kegunaan diperkuat -- 2 ulangan tambahan (seed 1, 2) di skala 157 ribu transisi
sintetis** (sebelumnya cuma 1 kali latih di skala ini), digabung dgn hasil seed 0 yg sudah ada:

| Kategori | Fitur | menang_x_dari_3 |
|---|---|---|
| **Konsisten membaik (3/3)** | COD (-9,2%), BOD (-8,5%), TOC (-9,6%), TSS (-1,4%), TDS (-0,1%), suhu udara (-1,4%), radiasi matahari (-0,3%) | 7 fitur |
| **Konsisten memburuk (0/3), tapi sangat kecil** | pH (+2,4%, selisih absolut cuma 0,0003), NH3 (+0,2%) | 2 fitur |
| **Tidak konsisten (2/3, noise)** | DO, suhu air, kelembapan -- semua <0,4% | 3 fitur |

**Temuan baru yang beda dari skala kecil**: di skala kecil (39 kultivasi, top-frac 50%), pH itu
NOISE (1/3, arah berubah-ubah). Di skala besar ini (2.000 kultivasi, top-frac 5%), pH ternyata
**konsisten** memburuk (0/3) -- bukan noise lagi, walau besarnya tetap bisa diabaikan secara
praktis (0,0003 pH unit). Ini dilaporkan apa adanya, tidak dipaksakan sama dgn temuan sebelumnya.

File: `outputs/scale2000/evaluasi_utilitas_pets_multiseed.csv`, dicopy ke
`paket_rlhf/evaluasi_utilitas_pets_multiseed_2000kultivasi.csv`. Checkpoint tiap ulangan baru di
`outputs/scale2000/multiseed/`.

## Eksperimen: bobot loss pH/NH3 dinaikkan saat training TimeVAE (7 Nov 2026)

Pertanyaan pengguna: kalau loss rekonstruksi pH & NH3 dibobot lebih besar (5x) saat training
TimeVAE, apakah fitur lain yang sudah akurat (COD dkk) ikut terganggu? Diuji LANGSUNG (bukan
ditebak) -- 2 training identik (data, seed, arsitektur sama persis), beda cuma bobot loss
per-kanal, dibandingkan MSE rekonstruksi akhir tiap kanal.

**Hasil: trade-off-nya TIDAK SEBANDING.** pH & NH3 membaik ~18% (MSE -18,6%/-18,1%), tapi
COD/BOD/TOC memburuk DRASTIS (+87,6%/+89,7%/+94,1% -- error hampir 2x lipat), fitur lain juga
ikut memburuk 16-58%. **Kesimpulan: menaikkan bobot loss BUKAN jalan yang tepat** -- latent
TimeVAE kita cuma 8 dimensi (kapasitas kecil), jadi "memaksa" fokus ke pH/NH3 (yg memang lebih
sulit krn tak ada hukum fisika yg memandu) menyedot kapasitas dari fitur yg justru paling
penting utk keputusan dosis. Ditolak sbg solusi; alternatif lain (seleksi low-confidence
per-fitur, smoothing statistik khusus NH3) masih bisa dicoba kalau diperlukan. File:
`outputs/eksperimen_bobot_ph_nh3.csv`.

## Koreksi: grafik deret-waktu & dashboard sempat pakai cuma 1 dari 5 model (8 Nov 2026)

`notebooks/perbandingan_sintetis_vs_nyata.ipynb` dan dashboard Artifact (dibuat sesi 7 Nov) ternyata
membaca `outputs/filtered/synth_similar_seed0_filtered.csv` -- file dari **percobaan awal skala
KECIL (39 kultivasi)**, bukan dari skala 2.007 -- padahal diklaim "berdasarkan 2.000 kultivasi".
Diperbaiki (8 Nov): gambar deret-waktu (`outputs/slide_perbandingan_deret_waktu.png`, dipakai juga
di deck) sekarang menggabung SEMUA 5 model skala 2.007 (147-155 varian per kultur contoh, bukan 1
varian seed-0), dengan pita p10-p90 utk menunjukkan rentang variasi. Dataset dashboard
(`series.csv`, blob artifact) juga diganti dgn versi yang sama. Pelajaran: kalau nanti ada klaim
"berdasarkan skala X", cek LANGSUNG path file yang dibaca, jangan cuma percaya nama variabel/komentar.

## Signifikansi aturan arah-COD di `physics_filter.py`, diukur ulang (8 Nov 2026)

Klaim awal "0 kultur ditolak" cuma benar utk percobaan skala KECIL (39 kultivasi, 3 seed -- tetap
akurat utk konteks itu). Di skala PRODUKSI PENUH (2.007 kultivasi), dicek ulang dari log
`notebooks/bangkitkan_2000_kultivasi.ipynb`: dari 5×31×13=2.015 kultivasi yang coba digenerate,
**8 ditolak (0,40%)** -- model seed 3: 397/403 lolos (6 ditolak), model seed 4: 401/403 lolos (2
ditolak), model seed 0/1/2: 403/403 (0 ditolak). Jadi aturan ini TIDAK 100% pasif -- di skala besar
dia memang menangkap sedikit kasus.

**Tapi signifikansinya utk akurasi TimeVAE tetap kecil**: 0,40% kultur yg ditolak itu terlalu
sedikit utk mempengaruhi statistik pooled (mean/std/skewness COD) secara berarti, dan akurasi COD
yang tinggi (gap mean cuma -0,20%, lihat tabel rinci sebaran) sudah ada SEBELUM filter ini bekerja.
**Kesimpulan: peran fisika di sini adalah jaring-pengaman/QC/sertifikasi kualitas (menjamin tidak
ada kultur dgn arah COD salah yg lolos), BUKAN sumber akurasi** -- akurasi tinggi TimeVAE datang
dari 3 perbaikan arsitektur (encode jendela nyata, tren per kelompok pola, kondisi jam kalender),
bukan dari dipaksa ikut hukum fisika. Dikuatkan juga oleh eksperimen bobot-loss di atas: mencoba
memaksa TimeVAE "lebih patuh fisika" (naikkan bobot pH/NH3) justru TERBUKTI merusak fitur lain.

## Celah seleksi low-confidence: kontribusi per-fitur ke skor gabungan (8 Nov 2026)

`low_confidence_score` di `low_confidence_select.py` adalah SATU angka hasil JUMLAH varians
epistemik ternormalisasi dari 12 fitur state. Direkonstruksi ulang (8 Nov) kontribusi tiap fitur
ke skor itu (rata-rata lintas transisi terpilih): `water_temp` 16,7%, `air_temp` 12,3%, `humidity`
11,7% -- variabel AMBIEN mendominasi -- sementara `nh3` cuma **4,2% (PALING KECIL dari 12 fitur)**
dan `ph` 10,2% (sedikit di atas rata-rata 8,3%).

**Kenapa ini masalah**: NH3 & pH adalah fitur yang paling lemah diprediksi PETS DAN paling berat
dijaga oleh controller RLHF (`paket_rlhf/mppi_controller.py`: pH masuk gerbang keselamatan Tier-1
yang tak bisa ditukar reward apapun; NH3 dapat bobot penalti reward TERBESAR dari 7 fitur,
-1,085). Tapi karena skor seleksi itu skalar gabungan yang didominasi variabel ambien, transisi yg
"terpilih sbg low-confidence" jarang terpilih KARENA NH3/pH-nya -- berbeda dari niat asli ADLC
(augmentasi diarahkan ke tempat model paling ragu). **Belum diperbaiki** -- opsi yang sudah
diidentifikasi tapi belum dikerjakan: seleksi low-confidence PER-FITUR (atau beri bobot lebih besar
ke varians epistemik pH/NH3 saat menjumlah skor), bukan skor gabungan rata/sama-berat spt sekarang.

## KRITIS -- kebocoran data di `evaluate_utilitas_pets.py`, ditemukan oleh kating pengguna (8 Nov 2026)

**Semua angka "augmentasi membantu X%" yang dilaporkan sampai 7 Nov (bagian-bagian di atas, juga
`paket_rlhf/TEMUAN_AUGMENTASI_RLHF_2026-11-07.md` §5 & `paket_rlhf/README.md`) TIDAK VALID.**
Ditemukan oleh kating pengguna lewat review kode independen (bukan oleh kita), diverifikasi
persis cocok angkanya, lalu diperbaiki hari ini.

**Akar masalah**: dua daftar kultur-yang-disisihkan yang dibuat terpisah dan tidak pernah
dicocokkan satu sama lain --
`timevae_similar.py`'s `RESERVED_TEST = {5}` (satu-satunya kultur yang disisihkan dari GENERATOR,
jadi K5 tidak pernah jadi sumber data sintetis) vs `evaluate_utilitas_pets.py`'s `VAL_RUN =
"kultivasi_8"` (kultur yang dipakai sbg target VALIDASI, dipilih krn ikut konvensi
`paket_rlhf/main.py --val-run kultivasi_8` yang sudah ada sebelum proyek augmentasi ini mulai).
Karena K8 **TIDAK** disisihkan dari generator, TimeVAE "mode serupa" (lihat bagian metode di atas)
membangkitkan sintetis DARI jendela nyata K8 sendiri -- lalu baris itu lolos filter fisika &
seleksi low-confidence & ikut masuk ke data latih "augmented", sebelum model yang sama diuji di
K8 ASLI. Model augmented secara efektif "mengintip" K8 lewat salinan sintetisnya sendiri sebelum
diuji di sana -- definisi tekstbuk dari kebocoran data (train/test contamination).

**Diverifikasi persis cocok dgn klaim kating** (dihitung langsung dari
`outputs/scale2000/synth_transitions_top5pct.csv`, 157.531 transisi sintetis terpilih yg ikut
dilatih sbg "augmentasi"): **25,67%** berasal dari `kultur_asli == 8` -- angka yang SAMA dengan
yang disebut kating ("25,7%"). K4+K8+K9 = 73,83% (≈kating's "74%"), K14 = 37 baris (cocok juga).
Dicek juga K5: **nol** kemunculan `kultur_asli == 5` di SEMUA 5 file model skala-2.007 -- K5
memang satu-satunya kultur yang 100% bersih, konsisten dgn `RESERVED_TEST`.

**Perbaikan**: `evaluate_utilitas_pets.py` diubah -- `VAL_RUN = "kultivasi_5"` (kultur uji yang
genuinely clean), `EXCLUDE_REAL = {3, 15}` (K8 boleh balik jadi kultur LATIH biasa, krn bukan lagi
kultur uji). Dilatih ulang dari nol (bukan nyambung checkpoint lama).

**Hasil terkoreksi (bebas-kebocoran, validasi di K5), 1 kali latih** -- `outputs/scale2000_k5fix/evaluasi_utilitas_pets.csv`:

| Fitur | RMSE tanpa aug. | RMSE dengan aug. | Selisih | Lebih baik? |
|---|---|---|---|---|
| COD | 39,29 | 39,28 | **-0,02%** | Ya (nyaris nol) |
| BOD | 19,35 | 19,41 | +0,31% | Tidak |
| TOC | 12,69 | 12,71 | +0,22% | Tidak |
| TSS | 148,59 | 148,63 | +0,03% | Tidak |
| pH | 0,0161 | 0,0162 | +0,96% | Tidak |
| DO | 0,0740 | 0,0739 | -0,11% | Ya (nyaris nol) |
| TDS | 43,39 | 43,60 | +0,49% | Tidak |
| NH3 | 1,254 | 1,222 | -2,50% | Ya (terbesar) |
| water_temp | 0,186 | 0,185 | -0,14% | Ya |
| air_temp | 0,152 | 0,152 | -0,12% | Ya |
| humidity | 0,352 | 0,351 | -0,26% | Ya |
| solar_radiation | 0,240 | 0,241 | +0,11% | Tidak |

**6/12 fitur membaik, tapi SEMUA perubahan <2,5%** -- jauh dari klaim lama (COD -9,2% s.d -10,7%,
BOD -8,0% s.d -8,5%, TOC -9,6% s.d -11,5%, "7-10/12 fitur"). **COD, fitur yang paling ditonjolkan
sbg "perbaikan besar", sekarang nyaris nol (-0,02%) begitu diuji di kultur yang benar-benar tidak
pernah tersentuh generator.** Ini membenarkan kritik kating: klaim perbaikan besar sebelumnya
sebagian besar (mungkin seluruhnya) adalah artefak kebocoran, bukan efek augmentasi yang nyata.

**Ulangan konsistensi (3 seed training: 0, 1, 2) -- koreksi KEDUA, lebih penting dari yang di
atas**: 2 ulangan pertama yang dijalankan sempat SALAH -- rerun dgn `seed=0` yang sama (hardcoded
di skrip) menghasilkan angka identik persis (CPU + seed tetap = deterministik), jadi itu bukan
cek konsistensi sama sekali. Ditambahkan `--train-seed` ke `evaluate_utilitas_pets.py`, diulang
benar dgn seed 1 & 2. Hasilnya (`menang_x_dari_3`, digabung dgn seed 0 di atas):

| Kategori | Fitur | Rentang selisih (3 seed) |
|---|---|---|
| **Konsisten membaik (3/3)** | COD, air_temp, humidity | COD -0,02% s.d -0,10% (nyaris nol); air_temp -0,12% s.d -0,73%; humidity -0,14% s.d -0,39% |
| **Konsisten memburuk (0/3), kecil** | BOD, TOC, TSS, TDS, radiasi matahari | semua +0,02% s.d +0,49% |
| **Tidak konsisten (noise)** | pH (1/3), DO (2/3), **NH3 (2/3)**, water_temp (2/3) | NH3 sempat -2,50% di seed 0 (dilaporkan sbg "efek terbesar" di versi awal koreksi ini) tapi TERNYATA +0,29% di seed 1 dan -0,07% di seed 2 -- outlier satu seed, bukan sinyal nyata |

**Kesimpulan jujur, final**: augmentasi data sintetis **TIDAK terbukti membantu secara meyakinkan**
begitu dievaluasi dgn benar (kultur uji bersih + multi-seed). Satu-satunya fitur yang konsisten
membaik dan besarnya nyata adalah air_temp/humidity -- keduanya variabel AMBIEN, bukan target
prioritas. COD konsisten membaik tapi nyaris nol (<0,1%). **NH3, fitur yang sempat terlihat
sbg bukti terkuat, ternyata noise** -- dan NH3+pH (dua fitur paling kritis utk keselamatan RLHF,
lihat bagian "Metrik penilaian RLHF kita" di `TEMUAN_AUGMENTASI_RLHF_2026-11-07.md` §9) TETAP
tidak terbukti terbantu sama sekali. File: `outputs/scale2000_k5fix_seed1/`,
`outputs/scale2000_k5fix_seed2/` (`outputs/scale2000_k5fix_run2/`, `_run3/` yang lama dihapus krn
salah/duplikat).

**Yang BELUM diperbaiki / masih perlu diputuskan**: dataset & checkpoint PRODUKSI (
`paket_rlhf/processed_transitions_augmented_2000kultivasi.csv` +
`checkpoints_dengan_augmentasi_rlhf_2000kultivasi/`) dibangun dgn konvensi LAMA yang sama
("K3/K15/K5 dikeluarkan, K8 disisihkan" -- lihat bagian "Dipasang untuk produksi" di atas). Untuk
deployment itu sendiri bukan masalah (model produksi memang sebaiknya dilatih dari data
sebanyak mungkin, tidak perlu menyisihkan apapun) -- tapi SEMUA bukti yang dipakai utk
mengklaim "checkpoint produksi ini lebih baik dari yang lama" berasal dari perbandingan yang
sekarang diketahui bocor. Belum diputuskan apakah checkpoint produksi perlu dilatih ulang dgn
komposisi data yang baru (msialnya ikut sertakan K8 tanpa menyisihkan K5, konsisten dgn hasil
terkoreksi di atas) -- ini pertanyaan terbuka utk pengguna.

## Perbaikan: seleksi low-confidence PER-FITUR, hasilnya POSITIF (9 Nov 2026)

Langsung menindaklanjuti temuan di atas ("skor gabungan salah sasaran, NH3 cuma nyumbang 4,2%"):
`rebuild_selection_perfeature.py` (baru) mengganti skor gabungan dgn **union top-5% TRANSISI per
fitur prioritas** (COD, pH, DO, NH3, TSS -- fitur yg dipakai di reward RLHF), dipilih dari varians
epistemik fitur ITU SENDIRI, bukan skor jumlah 12 fitur. Pakai ULANG varians epistemik yg sudah
dihitung di `outputs/scale2000/selected/*_selected.csv` (tidak perlu jalankan ulang PETSEnsemble
di 3,15 juta baris). Hasil seleksi baru: **603.469 transisi (19,15% dari pool)** -- hampir 4x lebih
besar dari seleksi lama (157.531, 5%, skor gabungan), krn tiap fitur ternyata menandai baris yg
BEDA sbg paling tidak pasti (union-nya jauh lebih besar dari 5% tunggal).

**Dievaluasi 5x (seed training 0-4) di K5 (bersih, sama spt koreksi kebocoran di atas)**:

| Fitur | Menang (dari 5) | Rata-rata selisih | Rentang |
|---|---|---|---|
| **pH** | **5/5** | **-0,66%** | -0,47% s.d -0,91% |
| **NH3** | **5/5** | **-0,74%** | -0,18% s.d -1,51% |
| Humidity | 5/5 | -0,25% | -0,10% s.d -0,49% |
| DO | 4/5 | -0,44% | -0,95% s.d +0,05% |
| TDS | 4/5 | -0,23% | -0,72% s.d +0,09% |
| Water_temp | 4/5 | -0,11% | -0,53% s.d +0,22% |
| BOD | 4/5 | -0,13% | -0,40% s.d +0,54% |
| COD | 3/5 | -0,12% | -0,48% s.d +0,31% |
| TOC | 3/5 | -0,08% | -0,38% s.d +0,25% |
| Air_temp | 3/5 | -0,27% | -0,62% s.d +0,23% |
| TSS | 0/5 | +0,24% | +0,17% s.d +0,31% |
| Radiasi matahari | 0/5 | +0,42% | +0,23% s.d +0,64% |

Jumlah fitur membaik per ulangan: 9/12, 10/12, 5/12, 8/12, 8/12 (rata-rata ~8/12) -- JAUH di atas
metode lama (rata-rata 3-4/12, dan yg konsisten cuma fitur ambien).

**Ini membuktikan diagnosisnya benar**: **pH dan NH3 -- dua fitur paling kritis utk keselamatan
RLHF (gerbang Tier-1 & bobot penalti terbesar, lihat `TEMUAN_AUGMENTASI_RLHF_2026-11-07.md` §9) --
sekarang KONSISTEN membaik di SEMUA 5 ulangan**, sesuatu yg tidak pernah terjadi di metode lama
(pH 1/3, NH3 2/3, dan besarnya NH3 lama cuma kebetulan satu seed). Besarnya juga jauh lebih berarti
(NH3 -0,74% rata-rata vs metode lama yg nyaris nol konsisten). TSS & radiasi matahari konsisten
sedikit memburuk (<0,5%, bisa diabaikan), tidak berubah dari sebelumnya.

File: `outputs/scale2000/synth_transitions_perfeature.csv` (603.469 transisi), evaluasi di
`outputs/scale2000_perfeature_seed{0-4}/evaluasi_utilitas_pets.csv`.

**Belum dikerjakan**: dataset & checkpoint PRODUKSI (`paket_rlhf/processed_transitions_augmented_
2000kultivasi.csv` + `checkpoints_dengan_augmentasi_rlhf_2000kultivasi/`) masih pakai seleksi LAMA
(skor gabungan, 157.531 transisi). Rekomendasi: ganti ke seleksi per-fitur ini (603.469 transisi)
krn terbukti lebih baik -- menunggu keputusan pengguna sebelum menimpa checkpoint produksi.

## Dua deck & dashboard yang merepresentasikan proyek ini (8 Nov 2026)

- **`KP-Mikroalga/Perjalanan_Proyek_Data_Sintetis_2026-11-07.pptx`** (13 slide, skrip
  `deck_build/build_perjalanan_proyek.js`) -- riwayat KRONOLOGIS seluruh proyek dari baseline
  generatif (`generative_baseline/`) sampai sekarang, 4 fase, utk dibagikan ke pembimbing.
- **`KP-Mikroalga/Progres_Augmentasi_RLHF_2026-11-07.pptx`** (16 slide, skrip
  `deck_build/build_augmentasi_rlhf_7nov.js`) -- direstrukturisasi 8 Nov atas permintaan
  pengguna ("fokus kita itu data sintetis") supaya metode+hasil data sintetis di depan (termasuk
  masalah TimeVAE "biasa" vs perbaikannya, rumus hukum fisika lengkap, tabel rinci sebaran skala
  penuh, perbandingan biasa-vs-filter-fisika), aplikasi ke RLHF dipindah ke belakang.
- **Dashboard Artifact** (claude.ai, interaktif) -- versi web dari perbandingan deret-waktu/sebaran/
  hafalan/utilitas di atas, datanya digabung dgn skrip di `notebooks/perbandingan_sintetis_vs_nyata.ipynb`.

## Literatur pendukung yang relevan (ditemukan/dibaca ulang 8 Nov 2026)

Dua paper di `Referensi/MD/` yang mendukung arah metode kita:
- **PRISM** (Sungkono, Muna, Sarno, **Mirda** dkk., 2026, *Ecological Informatics*,
  doi:10.1016/j.ecoinf.2026.104069) -- fisika (hukum Beer-Lambert) dipakai sbg SATU transformasi
  spesifik terbukti relevan (penyerapan cahaya per-panjang-gelombang di media keruh), bukan model
  generatif penuh, utk sintesis gambar fase pertumbuhan mikroalga POME. Pola yang SAMA dgn kita:
  fisika sbg alat terbatas yg terbukti, bukan hukum yg harus diikuti penuh. Catatan: salah satu
  penulisnya "Irfan Mirda" -- kemungkinan besar pembimbing yang sama.
- **García-Domínguez dkk. (2025, IEEE Access, doi:10.1109/ACCESS.2025.3642197)** -- bandingkan VAE
  vs GAN vs Copula utk data kultivasi mikroalga (Nannochloropsis oculata, 17 sampel asli -> 1.700
  sintetis): VAE menang di semua kriteria (JSD terendah, MSE prediktif terendah, paling stabil
  lintas 5 ulangan). Mendukung pilihan keluarga VAE (basis TimeVAE kita) utk data mikroalga kecil &
  kontinu -- tapi catatan: paper ini pakai VAE tabular biasa (bukan TimeVAE/data deret-waktu).

## Belum dikerjakan (tidak lagi prioritas, pengguna: "ga harus seperti asli, yang penting
arahnya aja", 6 Nov 2026 -- dicatat kalau suatu saat dibutuhkan)

- **Bukti statistik yang lebih kuat**: ulangi `evaluate_utilitas_pets.py` di beberapa seed
  sintetis & beberapa held-out run (bukan cuma K8), uji Wilcoxon per kultur spt rencana bagian 5.
- Rasio augmentasi dinamis (loop umpan balik performa, bukan top-K% statis).
- Perbandingan ke baseline ADLC-asli (uniform min-max sampling) & plain TimeVAE tanpa seleksi
  low-confidence.
- Integrasi otomatis ke `paket_rlhf/main.py` (sekarang manual: copy `synth_transitions_terpilih.csv`
  ke sana & `pd.concat` spt dicontohkan di atas).

## LOCO penuh 13 fold di ML standar (`ml_loco.py`, 12 Nov 2026)

13 kultur latih bergilir jadi uji; sintetis dari kultur uji (awalan `run_id`) dibuang DINAMIS per
fold (audit 0 baris, `outputs/ml_loco_audit_bocor.csv`). Rasio 1:1: hanya NH3 & TSS konsisten
membaik (LR 10/13, signifikan Holm); COD/BOD/TOC/pH/DO memburuk, terparah RandomForest (0/13).
Pool penuh (~27:1) lebih buruk. Batas: generator TimeVAE tetap dilatih dgn 13 kultur tsb.
Tabel: `outputs/ml_loco_ringkasan*.csv`.

## Kualitas data sintetis itu sendiri (`evaluate_kualitas_sintetis.py`, 12 Nov 2026)

Skala 2.007 kultivasi vs 13 kultur nyata (`outputs/kualitas_sintetis_*.csv`):
- **Sebaran & korelasi BAGUS**: KS 0,035-0,10, gap mean < 2%, std 0,82-0,97x (ekor sedikit
  terpangkas), rata2 |selisih korelasi| 0,036. Discriminator dgn state saja AUC 0,61.
- **Per kultur "serupa, bukan salinan"**: 100% (kultur x fitur) sintetis-k lebih mirip ke nyata-k
  drpd kultur nyata lain; DCR sintetis-k->nyata-k 0,31-0,86x jarak nyata-k->kultur lain.
- **Dinamika 15-menit RUSAK** (discriminator + perubahan 15-mnt AUC 0,999): 84% langkah sintetis
  berbentuk garis lurus sempurna (nyata 0-3%), segmen ~80 langkah/hari. Akar: `TimeVAE.decode`
  mengulang SATU vektor konstan ke 96 posisi (`h.repeat(1,1,W)`) lalu conv berpadding nol -> output
  residual konstan kecuali ~7 langkah di tiap tepi jendela; + tren `np.interp` linear = garis
  lurus. Siklus harian radiasi & NH3 hilang (amplitudo 0,36->0,05; 2,46->0,95). Perbaikan butuh
  decoder yang tahu posisi waktu (mis. kanal indeks waktu/positional encoding) + latih ulang.

## Decoder v2 + 2.015 kultivasi baru (`bangkitkan_skala.py`, 12 Nov 2026)

`timevae_similar.TimeVAE` diperbaiki: kanal per langkah (sin/cos jam + aksi terskala) ke encoder &
decoder, conv decoder berpadding replicate, generate dgn jendela tumpang-tindih stride W/2 + bobot
Hann, derau putih berkovarians dari data nyata (`white_noise_chol`), BOD/TOC dihitung ulang dari COD
(`derive_from_cod`). Output: `outputs/scale2000_v2/` (5 model x 403 kultivasi, semua lolos filter
fisika; data lama `outputs/scale2000/` tidak disentuh). Notebook `bangkitkan_2000_kultivasi.ipynb`
sekarang memanggil skrip ini.

Evaluasi (`kualitas_sintetis_v2_*.csv` vs `kualitas_sintetis_*.csv` lama): langkah garis lurus 84% ->
0%; KS perubahan 15-mnt 0,24-0,41 -> 0,004-0,23; discriminator per jam 0,99 -> 0,92; sebaran tetap
(KS <= 0,075, korelasi rata2 |selisih| 0,046). **Sisa**: discriminator gabungan 15-mnt masih 0,997,
terutama `solar_radiation` (sensor nyata bertangga, 36% langkah tak berubah; sintetis mulus, AUC
0,98) dan pH (0,89); std perubahan DO/TDS masih 1,5-1,6x nyata, NH3/radiasi 0,3-0,4x.
Turunan (transisi, seleksi low-confidence, per-fitur, LOCO) BELUM dibangun ulang dari data v2.

**Update -- emulasi sensor radiasi (12 Nov 2026)**: sensor radiasi K10-16 melapor bilangan bulat,
nilai 15-mnt = rata2 150 bacaan (pecahan nyata 100% kelipatan 1/150). `timevae_similar.
emulate_integer_sensor` meniru ini (bacaan = round(x + N(0, sigma)), sigma 0,11-0,14 dikalibrasi per
kultur dari % langkah tertahan nyata, `calibrate_solar_sensor`); K1-9 (ESP32, kontinu) tidak
diubah. `outputs/scale2000_v2/` dibangkitkan ulang (2.015 kultivasi, semua lolos filter). Hasil 5
model: discriminator radiasi 0,98 -> 0,78, gabungan 15-mnt 0,997 -> 0,977, per jam 0,918 -> 0,877,
state saja 0,643 -> 0,547; KS radiasi 0,068 -> 0,047. Sisa pembeda terbesar: pH (0,89), TSS
(0,82), COD (0,77).

**Update -- derau empiris (12 Nov 2026, versi final `outputs/scale2000_v2/`)**: derau Gaussian diganti
derau EMPIRIS per kultur (`timevae_similar.noise_pool`): komponen cepat (minus rata2 bergerak 1 hari)
dari residual nyata - rekonstruksi model, disampel block bootstrap 1 hari dgn sambungan cos/sin 16
langkah (`block_bootstrap`). Emulasi sensor diumumkan (`calibrate_sensors`) tapi hanya aktif utk
kanal yg >= 10% langkahnya tertahan (praktis radiasi K10-16, + TSS & NH3 K1): kisi "resolusi/150"
ada di SEMUA fitur karena nilai per-menit CSV dibulatkan lalu dirata-rata -- tak terlihat classifier.
Persiapan & satu ronde generate disatukan di `prepare_context` / `synthesize` (dipakai skrip, notebook,
`run_full`). Hasil 5 model (2.015 kultivasi, 0,6-1,4% baris dibuang filter fisika): discriminator
gabungan 15-mnt 0,999 (lama) -> **0,799**, per jam 0,990 -> 0,834, state saja 0,607 -> 0,517; rasio std
perubahan 15-mnt 0,86-1,45 (lama 0,36-2,95); KS perubahan <= 0,12 (lama 0,23-0,41). Sisa: pH
(discriminator 0,88), std sebaran sedikit menyempit (0,80-0,98), TSS/DO K1 & K12 kadang negatif dari
decoder sendiri (skala TSS K1 beda jauh; usulan: modelkan fitur positif di skala log).

## Generator v2 final + LOCO ML per-fold tanpa PETS (12 Nov 2026)

Tambahan di `timevae_similar.py`: fitur positif (`LOG_FEATURES` = COD, TSS, DO, TDS, NH3) dimodelkan
di skala log (tak ada lagi nilai negatif; derau empiris jadi multiplikatif), bootstrap derau LOKAL
(blok dari +-2 hari sekitar posisi yg sama, `NOISE_RADIUS`), dan pembulatan ke kisi pencatatan data
nyata (`record_lattice`; kisi ini TERLIHAT classifier pada perubahan 15-mnt pH/NH3). Hasil 5 model
(`kualitas_sintetis_v2_*.csv`, 2.015 kultivasi, 0 baris dibuang filter): discriminator gabungan
15-mnt 0,999 (lama) -> **0,631**, per jam 0,990 -> 0,737, per fitur 0,51-0,61; gap mean <= 2,6%,
KS <= 0,12, std 0,83-1,05x, korelasi |selisih| 0,036. Sisa: std perubahan 15-mnt COD 1,6x & NH3 1,8x.

`ml_loco.py` dirombak: tanpa PETS & tanpa seleksi low-confidence; mode bawaan `per-fold` MELATIH ULANG
TimeVAE per fold hanya dgn 12 kultur latih (kultur uji tak pernah dilihat generator), 3 ronde, sampel
acak rasio 1:1. Hasil (`ml_loco_ringkasan_gen_v2.csv`): augmentasi TIDAK memperbaiki prediksi di
kultur baru -- LR netral (median |selisih| <= 0,5%, kecuali NH3 +11%), RF memburuk utk COD/BOD/TOC/
TSS (+9..+11%, 1-4/13 fold membaik), HGB campuran (DO 11/13 membaik tapi -1,6%; NH3 +4,9%). Tidak
ada yg signifikan setelah Holm. Perbaikan NH3/TSS di LOCO lama (LR 10/13) HILANG di versi bersih
-> kemungkinan besar berasal dari kebocoran tidak langsung (generator lama sudah melihat kultur uji).

### TSTR LOCO generator v2 (13 Nov 2026)
`python ml_loco.py --latih sintetis --tag tstr_v2` (cache fold disalin dari `outputs/loco_gen_gen_v2/`):
model ML dilatih HANYA sintetis (jumlah = nyata latih), diuji di kultur nyata yg ditahan, dibanding latih
nyata. Hasil: `outputs/ml_loco_ringkasan_tstr_v2.csv`, `ml_loco_per_fold_tstr_v2.csv` (kolom `rmse_aug` = TSTR).
pH/DO/TDS/cuaca setara nyata; COD/BOD/TOC, TSS (RF) dan NH3 (LR/HGB) lebih buruk.
Tabel ala slide (mean/std/skew) v2: `outputs/kualitas_sintetis_v2_ringkas_ppt.csv`.

### LOCO distribusi tanpa ML (13 Nov 2026)
`python loco_distribusi.py --tag gen_v2`: versi LOCO tabel mean/std/skew slide. Per fold k, sintetis dari
generator tanpa K{k} vs nyata K{k}; patokan = nyata 12 kultur lain vs K{k}. Hasil:
`outputs/loco_distribusi_gen_v2_{per_fold,ringkasan}.csv`. Sintetis ~sejauh data nyata lain ke kultur baru
(KS median hampir sama), kecuali std COD (+25% vs +4%) dan mean DO (22% vs 14%).

### Generator v3 (13 Nov 2026): derau terkalibrasi + COD/NH3 linear
`timevae_similar.py`: (1) `noise_gain` mengecilkan derau empiris per (kultur, fitur) supaya std perubahan
15-mnt = nyata (bootstrap acak menghilangkan korelasi negatif derau-rekonstruksi -> varians menumpuk);
(2) COD & NH3 keluar dari `LOG_FEATURES` ke `NONNEG_LINEAR` (skala log memanjangkan ekor kanan).
Data: `outputs/scale2000_v3/` (5 x 403 kultivasi, 0 dibuang filter; default `bangkitkan_skala.py` kini v3,
v2 tidak tertimpa). Evaluasi: `kualitas_sintetis_v3_*`, `ml_loco_*_{gen_v3,tstr_v3}.csv`,
`loco_distribusi_gen_v3_*`. Std perubahan 15-mnt COD 1,57 -> 0,95x, NH3 1,75 -> 0,97x; skew NH3 0,81 (nyata 0,76);
TSTR NH3 LR +44 -> +11%, HGB +49 -> +1%. Mundur: discriminator per jam 0,74 -> 0,78, skew TSS 1,46 (nyata 0,91).

### Deck "Sintetis Mikroalga_Raymond Julius Pardosi.pptx" v3 (13 Nov 2026)
Dibangun dari `deck_build/`: `python mk_data_v3.py` (angka dari outputs/*.csv -> data_v3.json),
`python mk_build_v3.py` (turunkan build_sintetis_v3.js dari build_tugas_kelas_pome.js + mk_build_v3_lain.py),
`NODE_PATH=node_modules node build_sintetis_v3.js`. Tanpa PETS/ADLC; tambahan input: `slide_deret_waktu.py`
(-> outputs/slide_perbandingan_deret_waktu_v3.png) dan `evaluate_hafalan.py --in scale2000_v3/... --out-dir
outputs/hafalan_v3`. Versi 9 Nov tetap ada sbg `Tugas_Kelas_Augmentasi_Sintetis_POME_2026-11-09.pptx`.

### LOCO 5 seed generator (`loco_gabung_seed.py`, 13 Nov 2026)
Seed 1-4 dijalankan spt seed 0 (`ml_loco.py --gen-seed k --tag gen_v3_s{k}` / `--latih sintetis --tag tstr_v3_s{k}`,
`loco_distribusi.py --tag gen_v3_s{k}`), lalu `python loco_gabung_seed.py` -> `ml_loco_ringkasan_{gen,tstr}_v3_5seed.csv`,
`ml_loco_antar_seed_{gen,tstr}_v3.csv`, `loco_distribusi_gen_v3_5seed_*.csv`. RMSE_aug = rata-rata geometrik 5 seed per
(model, fold, fitur); unit uji tetap 13 fold. Catatan: merata-rata seed mengurangi derau, jadi efek kecil tapi konsisten
lebih mudah signifikan (mis. TSTR LR suhu/kelembapan +0,2-0,6%). Hasil: augmentasi 1 memburuk sig (LR TSS +1,1%),
1 membaik sig (HGB kelembapan -4,0%); TSTR RF COD/BOD/TOC tetap memburuk sig (+5,0/+6,1/+4,6%), RF COD per seed +1,3..+4,4%.
Distribusi: fitur >25% lebih buruk dari patokan = DO, TDS, suhu air, radiasi (seed 0: TSS, DO, TDS, radiasi).

### Generator v4 hibrida (13 Nov 2026): dinamika dalam-hari dari data nyata
Diagnosa `diagnosa_hubungan.py` (-> outputs/diagnosa_hubungan_*.csv): korelasi input->delta 15-mnt sudah sama
(nyata pun |r| <= ~0,1); yg beda: (1) BOD = 0,5 x COD membuat korelasi delta BOD-COD 1,00 (nyata 0,08);
(2) autokorelasi lag-1 delta (pola "naik-turun balik") DO -0,11 vs -0,39, TDS -0,14 vs -0,45; (3) pola harian
hilang (korelasi profil jam suhu air 0,09). v4 (`timevae_similar.py`, cadangan v3 di scratchpad sesi):
fitur `FAST_REAL` (COD/BOD/TOC/pH/DO/TDS/NH3) = bagian lambat decoder (rata2 1 hari) + bagian cepat residual
NYATA; BOD = rasio x COD lambat + derau BOD sendiri; blok derau diambil dari jam yg sama +-2 hari
(`block_bootstrap(period=96)`). TSS/radiasi/cuaca tetap skema v3 krn v4 penuh (seed 0, arsip
`outputs/_v4penuh/`) memperburuk RF TSS & radiasi -- pembagian ini dipilih SETELAH lihat LOCO seed 0.
LOCO 5 seed (`loco_gabung_seed.py --versi v4`): TSTR memburuk sig 9 -> 4 (LR COD/BOD/TOC +9% -> ~0%, RF TSS
+46% -> +22%, RF NH3 +21% -> +6%; tetapi LR NH3 +9,5% -> +16%, RF COD/BOD/TOC masih +4-5% tak sig);
augmentasi 1 memburuk sig (LR TSS +0,6%), 2 membaik sig (RF TDS -2,1%, HGB kelembapan -2,5%).
Distribusi: skew TSS memburuk (0,50 -> 0,81 vs patokan 0,50); DO/TDS gap mean tetap > patokan (masalah
level, bukan derau). Belum dicek: DCR/hafalan & discriminator v4 (perlu bangkitkan_skala ke folder baru).

### Diagnosa TSTR LR TSS & NH3 (`diagnosa_tss_nh3.py`, 13 Nov 2026)
Pipeline sama dgn ml_loco, v4 seed 0-4 x 13 fold. Penyebab utama = loncatan ekstrem, bukan hubungan
antar fitur di kondisi normal: memotong delta target sintetis ke kuantil 0,5-99,5 nyata -> TSTR LR TSS
+4,0% -> +0,2%, NH3 +12,1% -> -4,9% (median fold x seed). 0,5% langkah terbesar menyumbang 86% varians
delta NH3 (nyata & sintetis sama) dan 55% (nyata) vs 68% (sintetis) TSS. NH3: frekuensi & besar loncatan
sintetis = nyata (rasio 0,95-1,00); loncatan nyata > q99,9 hanya dari K8 (12) & K9 (9) = penanganan jam
09-11/15 (CLAUDE.md) -> hasil LR bergantung letak ~20 loncatan (antar seed +5..+27%). TSS: loncatan > q99,9
sintetis 1,8x nyata, maks 1,6x (kelebihan dari generator; nyata terbanyak K1). Hipotesis kolinearitas
TOC = 0,3175 x COD digugurkan (deviasi nyata diberikan ke s_toc: TSTR tak berubah).

## Generator v5 (v4 hibrida + TSS linear, 14 Nov)

- Perubahan tunggal dari v4: TSS dipindah dari `LOG_FEATURES` ke `NONNEG_LINEAR` (`timevae_similar.py`).
  Alasan: lonjakan di ruang log yang dipindah ke level TSS tinggi membesar (frekuensi lonjakan ekstrem
  1,8x nyata). NH3 dibiarkan: lonjakannya nyata (penanganan K8/K9).
- LOCO 5 seed: tag `gen_v5[_sK]`, `tstr_v5[_sK]`; ringkasan `ml_loco_ringkasan_{gen,tstr}_v5_5seed.csv`,
  `loco_distribusi_gen_v5_5seed_ringkasan.csv` (`python loco_gabung_seed.py --versi v5`).
- Hasil TSTR (median selisih RMSE, v3 / v4 / v5): RF TSS +46 / +22 / +15 %, HGB TSS +18 / +19 / +12 %,
  LR TSS +4,8 / +7,8 / +1,9 %. Signifikan lebih buruk (Holm): 9 / 4 / 3.
- Biaya: skew TSS LOCO 0,66 (v4 0,81, v3 dan pembanding nyata ≈0,50); nilai TSS rendah di K2/K6/K7 agak
  terlalu rendah. RF NH3 TSTR naik lagi (+23 %, tidak signifikan; antar seed bergantung ~20 lonjakan K8/K9).
- Belum diuji untuk v5: DCR/memorisasi dan diskriminator. (Sudah, lihat bawah.)

### DCR & diskriminator v5 (14 Nov)
`python bangkitkan_skala.py --out-dir outputs/scale2000_v5` (5 x 403 kultivasi, 0 dibuang filter; log
`outputs/scale2000_v5_log.txt`), lalu `evaluate_hafalan.py --in outputs/scale2000_v5/synth_*  --out-dir
outputs/hafalan_v5` dan `evaluate_kualitas_sintetis.py --synth-glob "outputs/scale2000_v5/synth_*_filtered.csv" --tag v5`
(-> `kualitas_sintetis_v5_*.csv`). Dibanding v3 (`hafalan_v3/`, `kualitas_sintetis_v3_*`):
- DCR global ratio v3 7,8-9,5 / v5 7,3-8,9 (aman). DCR per kultur median 0,54 / 0,53, maks 0,97 / 0,92.
- Diskriminator: 15-mnt state 0,53 / 0,56, state+delta+jam 0,55 / 0,60; per jam state 0,54 / 0,61, state+delta 0,78 / 0,68.
- Std perubahan 15-mnt semua fitur 0,95-1,03x (v3 TSS 1,19x); korelasi |selisih| rata2 0,031 / 0,033.
- **Salinan pola dalam-hari** (skrip sementara di scratchpad sesi 14 Nov, BELUM di outputs/; DCR per titik
  tidak menangkap ini). Bagian cepat = x - rata2 bergerak 1 hari.
  - Uji awal sejajar awal hari (`salin_cepat5.py`, 5 model x 30 run/kultur): % hari sintetis r > 0,9 dgn suatu
    hari nyata kultur asal v3 3-4 % / v5 30-33 %. **Menyesatkan**: v3 memakai blok bootstrap di posisi acak,
    jadi tiap "hari" v3 berisi 2 potongan blok; v4/v5 (`period=96`) sejajar jam sehingga salinannya utuh.
  - Uji bebas posisi (`salin_geser.py`, m0, 10 run/kultur, potongan 12 jam vs semua jendela geser nyata): median
    korelasi maks v3 0,80-0,94 / v5 0,82-0,92 (nyata vs nyata kultur sama, jarak >= 1 hari: 0,53-0,80); r > 0,9
    v3 19-68 % / v5 26-60 %; r > 0,99 v3 0,7-9,8 % / v5 2,4-13 %. Jadi **v3 sudah memakai ulang pola cepat
    nyata** (derau empiris sejak v2, 12 Nov); v5 tidak menambah banyak, hanya lebih banyak salinan hampir persis
    dan posisinya bergeser kelipatan 1 hari (v5 38-57 %, v3 ~1,5 %).
  - Diagnosa ruang model (`diag_tss_salin.py`, latih ulang seed 0 per konfigurasi): noise_gain ~1 di semua fitur,
    jadi penguat tidak meredam derau. TSS v5 terlihat "tersalin" hanya karena bootstrap kini sejajar jam.
  - Diskriminator per jam state 0,54 -> 0,61 (`diag_disc_jam.py`): tanpa TDS selisih v3-v5 hilang (0,615 / 0,616);
    TDS sendiri 0,47 -> 0,52, sejalan KS TDS 0,075 -> 0,097 dan gap mean -0,9 -> -2,0 %. Masalah level TDS, bukan
    pola cepat.
- **Letak lonjakan vs TSTR RF** (scratchpad 14 Nov: `cek_letak_lonjakan.py`, `cek_lonjakan_per_fitur.py`,
  `cek_level_sumber.py`; cache `loco_gen_tstr_v5` = seed 0 saja). Lonjakan = |delta| > q99,5 nyata latih.
  - K16 NH3 (RF RMSE nyata 0,16 vs sintetis 5,11): RF-sintetis meramal lonjakan di 4,9 % baris K16, 0 benar;
    RF-nyata 0 %. Lonjakan NH3 K8 nyata terjadi saat TSS ~3.229; di K8 sintetis saat TSS ~1.633, masuk rentang
    K16 (1.130-1.609). 38 % lonjakan sintetis di rentang TSS K16 vs 4 % nyata. pH K8 sintetis juga bergeser
    (median 8,8 vs 8,4).
  - K11 TSS (25,5 vs 87,2): lonjakan TSS dari K1 sintetis; NH3 K1 sintetis median 24 vs nyata 7,6; 15 % baris
    uji punya lonjakan sintetis di 20 tetangga terdekat vs 0,1 % nyata.
  - K16 radiasi: tidak jelas (paparan tetangga nyata justru lebih tinggi). RF-nyata juga meramal lonjakan palsu
    (K13 NH3 26 %, K1 NH3 32 %), jadi sebagian adalah ketidakstabilan RF.
  - Mekanisme: lonjakan ikut WAKTU asalnya (blok +-2 hari), tapi level lambat fitur lain dari decoder di waktu itu
    meleset, jadi lonjakan pindah ke kondisi lain. Usulan: pilih blok derau berdasar kemiripan kondisi lambat,
    bukan hanya waktu.

## Generator v6 (eksperimen, 14 Nov): blok derau dipilih menurut kemiripan kondisi — TIDAK dipakai
- Ide: dari usulan di atas. `timevae_similar.block_bootstrap(..., match=...)`: untuk fitur `FAST_REAL`, blok derau
  96 langkah dipilih acak dari 3 hari (`NOISE_MATCH_TOP`) di seluruh kultur sumber yang rata-rata kondisi lambatnya
  (semua fitur, `slow_part`) paling mirip dengan bagian lambat sintetis; fitur lain tetap seperti v5 (radius 192).
  Nyala hanya dgn env `TIMEVAE_NOISE_MATCH=1`; bawaan mati, flag mati identik dgn cache v5 (dicek fold 16, seed 0).
- v6a (semua fitur dicocokkan) menaikkan frekuensi lonjakan TSS 1,4-1,6x nyata, jadi diganti v6b (hanya FAST_REAL).
  Uji cepat seed 0 v6b (scratchpad `uji_cepat_v6b.py`): K16 NH3 lonjakan palsu RF 4,9 % -> 0 %, TSS saat lonjakan
  K8 1.613 -> 2.974. Tapi hasil 1 seed per fold sangat acak, jadi penilaian hanya dari LOCO 5 seed.
- LOCO 5 seed (`scratchpad/run_loco_v6.ps1`: env flag + `OMP_NUM_THREADS=2`, 5 seed paralel; tag `gen_v6[_sK]`,
  `tstr_v6[_sK]`; `python loco_gabung_seed.py --versi v6`). Audit bocor 0 di semua 10 run.
  - TSTR signifikan memburuk (Holm): v5 3, v6 4 (LR TSS, suhu air, suhu udara, kelembapan; semua <= +2,4 %).
  - Median TSTR RF: TSS 14,8 -> 22,9 %, NH3 23,2 -> 32,5 %, radiasi 8,6 -> 6,1 %. Fold terburuk RF: NH3 439 ->
    307 %, radiasi 192 -> 134 %, TSS 140 -> 122 %. K16 NH3 RF per seed: v5 3018/582/64/219/309 %, v6
    365/226/426/79/683 %: perbaikan rata-rata geometrik terutama karena seed 0 v5 yg ekstrem hilang.
  - Augmentasi: tetap netral (1 memburuk LR TSS +0,4 %, 2 membaik). Distribusi: KS DO 0,375 -> 0,355, lainnya mirip.
- Kesimpulan: v6 tidak lebih baik dari v5 secara keseluruhan (median RF TSS/NH3 justru memburuk), jadi v5 tetap
  generator aktif. Lonjakan palsu K16 NH3 ternyata bukan satu-satunya sebab TSTR RF buruk di fold tenang; sisa
  masalahnya varians RF + RMSE dasar yang kecil.

## Deck "Sintetis Mikroalga_Raymond Julius Pardosi.pptx" diperbarui ke v5 (14 Nov)
- Versi v3 disimpan sbg `Sintetis Mikroalga_Raymond Julius Pardosi_v3_2026-11-13.pptx` (root).
- Input baru: `python tabel_ringkas_ppt.py --tag v5 > outputs/v5_tabel_ppt.log` (skrip baru; mereproduksi
  `kualitas_sintetis_v3_ringkas_ppt.csv` persis, lalu menulis `kualitas_sintetis_v5_ringkas_ppt.csv`) dan
  `python slide_deret_waktu.py --synth-glob "outputs/scale2000_v5/synth_scale2000_m*_filtered.csv" --out
  outputs/slide_perbandingan_deret_waktu_v5.png`.
- `deck_build/`: `mk_data_v3.py`, `mk_build_v3.py` kini menerima `--versi` (bawaan v3) -> `data_<versi>.json`,
  `build_sintetis_<versi>.js`. Teks kesimpulan ML (daftar signifikan, RF terburuk, rentang median augmentasi) kini
  dirakit dari CSV, bukan teks v3. Teks metode yg beda antar versi ada di `mk_build_v3_lain.METODE`.
  Bangun: `python mk_data_v3.py --versi v5 && python mk_build_v3.py --versi v5 && NODE_PATH=node_modules node build_sintetis_v5.js`.

## Augmentasi v5 di world model PETS RLHF, LOCO 13 fold x 5 seed (`pets_loco.py`, 14 Nov)
- Sama dgn `ml_loco.py` (fold, sampel sintetis acak 1x nyata latih dari cache `loco_gen_gen_v5[_sK]`, audit bocor),
  model = `PETSEnsemble` + `EnsembleTrainer` (CPU: 35 epoch, batch 128, patience 10). Early stopping pakai 10% acak
  transisi nyata latih (bukan kultur uji, beda dgn `evaluate_utilitas_pets.py` lama). Seed k: cache gen_v5_sK + seed latih k.
  Gabung: `python pets_loco.py --gabung pets_v5` (RMSE baseline & augmentasi sama2 rata-rata geometrik 5 seed, krn
  baseline PETS juga berubah per seed) -> `outputs/pets_loco_{per_fold,ringkasan}_pets_v5_5seed.csv`,
  `pets_loco_antar_seed_pets_v5.csv`. Audit bocor 0 di 5 seed; ~3 mnt/fold, 5 seed paralel ~1,5 jam.
- Hasil: TIDAK ada fitur yg membaik signifikan. Memburuk signifikan (Holm) hanya fitur cuaca: suhu air +0,8 %,
  suhu udara +2,8 % (0/13 fold membaik), kelembapan +3,3 %. Fitur prioritas reward (COD, pH, DO, NH3, TSS): median
  -0,2 s.d. +0,8 %, tidak signifikan; NH3 per fold -22,8 % (K10) s.d. +26,9 % (K16). Konsisten dgn LR/RF/HGB:
  augmentasi "serupa" acak tidak menambah akurasi utk kultur baru.

## Seleksi low-confidence ala ADLC di PETS: LOCO & split waktu, 5 seed (14 Nov)
- ADLC (Sunaryono dkk. 2025, `Referensi/MD/Augmented Data Low Confidence ...md`): klasifikasi tabel, kNN menandai
  sampel latih berkeyakinan rendah (< 0,8), sampel itu diperbanyak dgn derau Gaussian, diuji K-fold CV (data uji dari
  populasi yg sama). Padanan regresi kita: `pets_loco.select_lowconf` = union top-5 % varians epistemik PETS
  (dilatih nyata saja, tanpa data uji) per fitur prioritas COD/pH/DO/NH3/TSS.
- (1) LOCO: `pets_loco.py --seleksi lowconf --tag pets_v5_lowconf[_sK]`, gabung `--gabung pets_v5_lowconf`.
  Tak ada fitur membaik signifikan; memburuk signifikan TSS +3,2 % (1/13 fold membaik, maks +50 %), suhu air +1,0 %,
  suhu udara +1,4 %, kelembapan +2,7 %, radiasi +1,6 %. COD/pH/DO median -0,1..+0,03 %, NH3 +0,7 % (-23..+76 %).
- (2) Split waktu (padanan cara uji ADLC): `pets_waktu.py --seed k --tag pets_waktu_v5[_sK]`, gabung `--gabung
  pets_waktu_v5`. 80 % awal tiap kultur latih, 20 % akhir uji; generator v5 dilatih ulang dari 80 % awal saja
  (`outputs/waktu_gen_v5[_sK]/`). Kondisi acak (1x nyata) & lowconf (rata2 7.677 transisi). Tak ada satu pun
  perubahan signifikan (unit 13 kultur); median semua fitur -0,8..+1,1 %; arah fitur prioritas berganti antar seed.
- Kesimpulan: augmentasi v5 (acak maupun ala ADLC) tidak menaikkan akurasi PETS, baik utk kultur baru maupun utk
  periode akhir kultur yg sudah dikenal. Hasil lama "pH/NH3 5/5 di K5" tidak terulang.

## Pembanding: TimeVAE biasa vs "serupa" v5 (14 Nov)
- Flag `TIMEVAE_MODE=biasa` (default `serupa`) di `timevae_similar.py`: jaringan & pelatihan sama, tapi z ~ N(0, I)
  (bukan mu + 0,3 eps dari jendela nyata) dan keluaran = decoder + tren saja (tanpa derau empiris, emulasi sensor,
  BOD/TOC turunan COD, lattice). Filter fisika tetap dipakai pipeline. Flag mati -> identik bit dgn cache v5 (thread
  default; `OMP_NUM_THREADS=2` memberi hasil sedikit beda).
- Skala 2000: `outputs/scale2000_biasa/`, `kualitas_sintetis_biasa_*`, `hafalan_biasa/`. LOCO 5 seed:
  `TIMEVAE_MODE=biasa`, tag `gen_biasa[_sK]` / `tstr_biasa[_sK]`, gabung `loco_gabung_seed.py --versi biasa`
  -> `ml_loco_*_{gen,tstr}_biasa_5seed.csv`, `loco_distribusi_gen_biasa_5seed_*`. Audit bocor 0 di 5 seed.
- Kemiripan: biasa mudah dibedakan (AUC 15 menit state+delta+jam 1,000 vs v5 0,595), sebaran terlalu sempit (gap std
  -6,9..-32,8 % vs v5 -2,0..-14,5 %), perubahan 15 menit terlalu halus (rasio std delta TSS 0,16, NH3 0,30, cuaca
  0,26-0,31; v5 0,95-1,03).
- TSTR LOCO: biasa 10 sig. lebih baik / 10 sig. lebih buruk (v5: 0 / 3). Lebih baik di fitur berderau (RF NH3 -43,8 %,
  radiasi -42,7 %, TSS -18,0 %, cuaca), lebih buruk di COD/BOD/TOC/pH (RF +5..+10 %).
- `pembanding_nol.py` (tebakan naif delta = 0) -> `outputs/pembanding_nol_per_fold.csv`,
  `pembanding_nol_ringkasan_tstr_{biasa,v5}_5seed.csv`: tebakan nol sudah mengalahkan RF nyata (NH3 -73,4 %, radiasi
  -47,9 %, TSS -18,3 %), dan TSTR biasa tidak pernah jauh lebih baik dari tebakan nol. Jadi "keunggulan" biasa = model
  menebak perubahan ~0 krn data latihnya halus, bukan belajar dinamika. Catatan: RMSE delta 15 menit fitur berderau
  didominasi derau sensor, sehingga tebakan nol adalah pembanding wajib di uji akurasi berikutnya.
- Deck (14 Nov): slide 17 baru "Pembanding: TimeVAE Biasa vs Mode Serupa" + 2 butir di Kesimpulan; angka dari
  `deck_build/mk_data_v3.py` (kunci `biasa` di data_v5.json). Cadangan deck sebelumnya:
  `Sintetis Mikroalga_Raymond Julius Pardosi_v5_2026-11-14.pptx`.
- Excel ringkasan (14 Nov): `python buat_excel_evaluasi.py` -> `outputs/evaluasi_sintetis_2026-11-14.xlsx` (14 sheet:
  ringkasan biasa vs v5, kualitas per fitur, diskriminator, DCR, LOCO TSTR/augmentasi/distribusi, tebakan nol, PETS,
  contoh 1 hari sintetis vs nyata + grafik, daftar kolom, sumber). Semua angka dibaca dari CSV; tidak menimpa file lama.
- Excel 15 Nov: default `--out` kini `outputs/evaluasi_sintetis_2026-11-15.xlsx` (20 sheet = 14 di atas + 6 sheet
  `Treatment_*`: ringkasan langkah 1 & 3, gerbang L1, saklar, L3 pasangan utama, RMSE vs tebakan nol, molase dosis besar).
  File 14 Nov tetap ada.
- PETS langkah 3 lima seed (15 Nov): `python uji_treatment.py --langkah 3 --model PETS --tag pets5 --pets-seed-penuh`
  (seed k = seed latih k utk `nyata` dan `nyata+v5`, + generator seed k utk `nyata+v5`; seed 0 dipakai ulang dari
  `uji_treatment_l3_pets_parts/`) -> `outputs/uji_treatment_l3_pets5_*`. Kesimpulan sama dgn seed 0: 0 efek palsu,
  tidak ada efek dosis PETS yg signifikan, dan PETS tidak pernah signifikan lebih baik dari tebakan nol (angka di
  `uji_treatment_l3_pets5_{ringkasan,rmse_ringkasan,dosis_besar}.csv`). Excel dgn PETS 5 seed:
  `outputs/evaluasi_sintetis_2026-11-15b.xlsx` (`buat_excel_evaluasi.py --pets-l3 pets5`, default sekarang).
- Apakah v5 membantu di uji treatment? `python banding_treatment_v5.py` -> `outputs/uji_treatment_l3_banding_v5_{rmse,efek}.csv`:
  banding langsung latih nyata+v5 vs nyata saja per model (LR/RF/HGB 5 seed generator vs 1; PETS 5 vs 5 seed).
  RMSE satu langkah di jendela dosis dan di luarnya (13 fold, Wilcoxon + Holm per model x jendela) dan galat efek
  dosis |prediksi - efek nyata L1| per kultur (pasangan fisika, horizon 1 & 4 jam). Hasil: hampir semua "tidak berbeda
  nyata"; yg signifikan sedikit dan kebanyakan v5 memperburuk (hitungan di kolom `kesimpulan`).
- Excel 15c (`outputs/evaluasi_sintetis_2026-11-15c.xlsx`): sheet
  `Treatment_Ringkasan` jadi 8 pertanyaan + jawaban singkat + angka kunci (jawaban diturunkan dari angka CSV), tabel lama
  pindah ke `Treatment_Rinci`, ditambah `Treatment_v5_Akurasi` dan `Treatment_v5_EfekDosis`.

## Uji treatment langkah 1: event study dosis di data nyata (`uji_treatment.py --langkah 1`, 14 Nov)
- Tugas: `../docs/PROMPT_UJI_TREATMENT_2026-11-14.md`. Data 15 menit sama dgn pipeline (13 kultur `FOLDS`). Kejadian =
  bin dosis > 0 (berjarak <= 1 jam digabung); efek = perubahan (rata2 1 jam sesudah horizon 1/4/24 jam - 1 jam sebelum)
  dikurangi median pembanding dari kultur sama (+-3 hari, jam kalender +-1 jam, jendela tanpa dosis). Bin tanpa data menit
  asli dan K4 sesudah 7 Nov 2025 12:00 dibuang. Rincian metode: docstring skrip. Keluaran `outputs/uji_treatment_l1_*`.
- Hasil: **gerbang GAGAL**: 0 baris primer (molase->COD, NaHCO3->pH, alga->TSS) lulus di unit kultur (Holm). Hanya alga->TSS
  24 jam (K10-16 dan K1-16) signifikan di unit kejadian (indikatif), tapi placebo radiasi pun "berefek" di 24 jam K10-16
  (molase), jadi horizon 24 jam tercampur fase kultur. Molase dgn harapan neraca massa >= 20 mg/L COD: median harapan vs
  efek ada di `uji_treatment_l1_dosis_besar.csv` (efek ~2-3 % dari harapan di 1-4 jam). Subset "bersih" hampir kosong krn
  NaHCO3/molase/alga hampir selalu diberikan bersamaan. Saklar aerasi/lampu hanya di K1, K2, K4, K9 (+K11 1 kali tak
  stabil); K4 = sistem mati-nyala bersamaan. Langkah 2 tidak dijalankan; langkah 3 dijalankan sbg cek "efek palsu" (bawah).
- Koreksi (14 Nov): dosis molase K10-16 TIDAK semuanya kecil. Ada 15 kejadian dgn harapan neraca massa >= 20 mg/L
  (median 37,9; K10 13, K12 1, K13 1; `uji_treatment_l1_dosis_besar.csv`), median efek +2,5 (1 jam) / +0,85 mg/L (4 jam).
  Median ~0 itu gabungan dua kelompok besar berlawanan (`uji_treatment_l1_kejadian.csv`): K10 dosis malam 00-04 (19-21 Apr,
  7 kejadian) COD +34..+70 (1 jam) dan +195..+235 (4 jam, ~5x harapan), K10 dosis siang (16 & 22 Apr, 6) -17..-464; K12/K13 ~0.
  Pola ini lebih cocok dgn pengaruh fase/jam yg tak tertangkap pembanding daripada efek molase.

## Uji treatment langkah 3: cek "efek palsu" world model (`uji_treatment.py --langkah 3`, 14-15 Nov)
- Keputusan pengguna 14 Nov: langkah 2 (generator) dilewati, langkah 3 hanya cek apakah world model **mengarang** efek dosis
  yg tidak ada di data. Modul `uji_treatment_l3.py`. LOCO sama dgn `ml_loco.py` (13 fold; standardizer dari data nyata latih;
  sintetis v5 rasio 1 dari cache `loco_gen_gen_v5[_sK]`, seed k = seed generator k). Untuk tiap kejadian dosis di
  `uji_treatment_l1_kejadian.csv` (horizon 1 & 4 jam): rollout model dari state nyata di awal kejadian dgn aksi nyata
  ("fakta"), dgn dosis itu dinolkan ("nol"), dan digandakan ("ganda"); aksi lain tetap. efek_model = selisih rata2 prediksi di
  jendela yg sama dgn langkah 1; z_model = efek_model / MAD pembanding langkah 1. `efek_palsu` = Holm(Wilcoxon per kultur,
  model != 0) < 0,05 dan median |z_model| >= 0,5. Juga RMSE satu langkah di jendela dosis [awal-1 jam, akhir+4 jam] vs di luar,
  dibanding tebakan delta = 0.
- Keluaran `outputs/uji_treatment_l3_{kejadian,ringkasan,dosis_besar,rmse_per_fold,rmse_ringkasan}.csv`, `_log.txt`,
  `_stdout.txt`, cache per fold `uji_treatment_l3_parts/` (resume). PETS: tag `pets` (`--model PETS --seeds 0`).
  `_dosis_besar.csv` ditambah sesudah run lewat `--besar-saja` (dibaca dari `_kejadian.csv`, tanpa melatih ulang).
- Hasil LR/RF/HGB (nyata dan nyata+v5, 5 seed): **tidak ada efek palsu** (0 dari 1.296 baris `ringkasan`; 0 baris dgn
  p_holm_model_kultur < 0,05). Model hampir mengabaikan dosis: |z_model| median <= 0,31 di semua baris primer, RF/HGB sering
  persis 0 (dosis di luar titik belah pohon; skenario ganda hampir selalu 0). LR konsisten tapi sangat kecil: molase -> COD
  turun di 12/12 kultur (berlawanan fisika, ~-0,2 mg/L), NaHCO3 -> pH naik 11/11, alga -> TSS naik; semua p_holm >= 0,05.
  Molase besar (harapan >= 20 mg/L, 34 kejadian; `_dosis_besar.csv`): median efek model -4,6..+1,1 mg/L, rasio thd harapan
  -0,085..0,019, tidak ada kejadian dgn efek model >= separuh harapan. Artinya model sama "buta"-nya dgn data (efek nyata
  ~2-3 % harapan), dan v5 tidak menambah respons dosis.
- RMSE di jendela dosis: model mengalahkan tebakan nol hanya di COD (HGB nyata, LR nyata+v5; Holm < 0,05), kalah jauh di NH3
  dan TSS, sama spt di luar jendela. Jendela dosis tidak lebih sulit/mudah secara khas.
- Hasil PETS (seed 0; nyata+v5 = generator seed 0; `uji_treatment_l3_pets_*`): sama, **tidak ada efek palsu** (0 dari 432
  baris, 0 p_holm < 0,05; |z_model| median <= 0,25 di baris primer). Molase -> COD sedikit turun (-0,01..-0,06 mg/L, 8-10 dari
  12 kultur turun), alga -> TSS +0,3..+1,2 mg/L; molase besar: median efek model -4,5..-0,5 mg/L (rasio -0,05..-0,01), 0
  kejadian >= separuh harapan. RMSE jendela dosis: tidak ada fitur yg lebih baik dari tebakan nol secara signifikan; NH3 kalah
  (nyata: skill -0,18, Holm 0,041).
- Implikasi RLHF: world model data nyata tidak memberi sinyal dosis (benar, krn data tidak punya), jadi planner PETS/MPPI
  hanya akan "melihat" efek dosis dari simulator `paket_rlhf/mock_data_generator` (asumsi, bukan data).

## Uji treatment langkah 2: apakah generator v5 bereaksi thd dosis? + ukuran percobaan (15 Nov)
- `python uji_treatment.py --langkah 2` (`uji_treatment_l2.py`): 5 model v5 (`outputs/scale2000_v5/*.pt`) dibangkitkan
  ulang per kejadian dosis langkah 1 dgn aksi asli / dinolkan / digandakan (seed laten, derau, sensor sama -> selisih
  hanya dari aksi). Cek reproduksi: ronde 0 identik dgn CSV skala 2000 (selisih <= 2e-12). Juga dihitung di jendela
  SEBELUM dosis (-1 & -24 jam) sbg cek sebab-akibat. -> `outputs/uji_treatment_l2_*`.
  Hasil: generator TIDAK buta dosis, tetapi responsnya tidak kausal (|efek| 1 jam sebelum dosis ~ sesudah), NaHCO3->pH
  berlawanan arah fisika, alga->TSS median ~0 dgn ekor besar, molase->COD searah tetapi molase besar jauh di atas efek
  nyata (angka di `uji_treatment_l2_{ringkasan,dosis_besar,sebelum_sesudah}.csv`). Artinya decoder mempelajari
  asosiasi dosis <-> level di jendela 24 jam (rata-rata aksi per jendela + conv dua arah), bukan sebab-akibat; jadi
  augmentasi v5 (termasuk seleksi low-confidence ala ADLC) tidak bisa mengajarkan efek dosis yg benar.
- `python ukuran_percobaan.py` -> `outputs/ukuran_percobaan_{mde,n_butuh}.csv`: efek minimal terdeteksi (per kejadian
  dan antar kultur) dari derau pembanding langkah 1. Daya uji data sekarang sudah cukup utk efek sebesar harapan
  neraca massa molase besar, jadi tidak terdeteksinya efek bukan karena data kurang banyak.

## v7: TimeVAE dgn aksi kausal (`TIMEVAE_AKSI=kausal`, 15 Nov)
- Opsi di `timevae_similar.py` (default mati -> v5 tidak berubah, reproduksi v5 seed 0 selisih 9e-13). Rata-rata aksi
  dibuang dari vektor kondisi; encoder/decoder utama hanya melihat jam kalender; aksi masuk lewat kepala titik-demi-titik
  (conv 1x1) atas filter peluruhan kausal 1/4/12/48 jam, hanya ke fitur kualitas air, ditambahkan SETELAH penghalusan.
- Jalankan: `alat/run_v7.ps1 -Tahap skala`, `-Tahap loco -Seed 0..4`, `-Tahap gabung`, lalu `python alat/banding_v7.py`
  (-> `outputs/banding_v5_v7_ringkas.csv`). Langkah 2 utk v7: env `UJI_L2_MODEL_DIR=outputs\scale2000_v7` +
  `TIMEVAE_AKSI=kausal`, `--tag v7`. Catatan: kolom `model` di `uji_treatment_l2_v7_*.csv` tertulis `TimeVAE_v5`
  (label lama; sudah diperbaiki di kode utk run berikutnya) -- isinya v7.
- Hasil (angka di `banding_v5_v7_ringkas.csv`): efek sebelum dosis tepat 0 (kausal); AUC pembeda & gap std lebih baik
  dari v5; DCR aman; augmentasi LOCO sama dgn v5; TSTR lebih banyak baris yg memburuk (terutama RandomForest COD/BOD/TOC).
  Respons dosis tetap kecil sekali dibanding harapan neraca massa: kepala aksi meniru data nyata, yg memang hampir
  tanpa efek dosis.
- Excel 15d (`outputs/evaluasi_sintetis_2026-11-15d.xlsx`, default `buat_excel_evaluasi.py` sekarang): kolom v7 di
  Ringkasan / Kualitas_per_fitur / Diskriminator / Hafalan_DCR / LOCO_* / Tebakan_Nol; 3 pertanyaan GENERATOR di
  Treatment_Ringkasan; sheet Treatment_L2_Generator & Treatment_L2_SebelumSesudah (langkah 2 v5 & v7); dosis besar
  langkah 2 masuk Treatment_DosisBesar.
- Deck 15 Nov: `Sintetis Mikroalga_Raymond Julius Pardosi_treatment_v7_2026-11-15.pptx` (root) = deck 14 Nov + 4 slide
  (uji treatment langkah 1, 3, 2; v7 vs v5) + kesimpulan baru. Dibangun `deck_build/mk_data_treatment.py` ->
  `data_treatment.json` -> `build_sintetis_treatment.js` (NODE_PATH=deck_build/node_modules). Deck 14 Nov tidak diubah.

## v5 + K5 (v5k5): K5 ikut dipakai, 14 kultur / 14 fold LOCO (`TIMEVAE_PAKAI_K5=1`, 15-16 Nov)

- Keputusan pengguna 15 Nov: LOCO harus menguji SEMUA kultur; K5 tidak lagi disisihkan utk uji akhir RLHF (K5 sudah
  terpakai utk validasi PETS 8-9 Nov). Yg tetap dikeluarkan: K3 (kelebihan molase) & K15 (tidak lengkap).
- Opsi `TIMEVAE_PAKAI_K5=1` di `timevae_similar.py` -> `RESERVED_TEST = set()`; default tetap `{5}` (13 kultur, hasil
  lama tidak berubah). `ml_loco.FOLDS` kini diturunkan dari `ALWAYS_EXCLUDE`/`RESERVED_TEST`; assert jumlah kultur latih
  di `ml_loco`, `pets_loco`, `uji_treatment_l3` = `len(FOLDS) - 1`; `loco_distribusi` memakai `ml_loco.FOLDS`.
- Generator: `alat/run_v7.ps1 -Versi v5k5` (TIMEVAE_AKSI=v5 + PAKAI_K5=1) `-Tahap skala | loco -Seed 0..4 | gabung`
  -> `scale2000_v5k5/`, `hafalan_v5k5/`, `kualitas_sintetis_v5k5_*`, `loco_gen_gen_v5k5[_sN]/`, `ml_loco_*_v5k5*`,
  `loco_distribusi_gen_v5k5*`, `pembanding_nol_*_v5k5_5seed`; `python alat/banding_v7.py v5 v5k5`
  -> `outputs/banding_v5_v5k5_ringkas.csv`.
- Uji treatment 14 kultur: `alat/run_k5_treatment.ps1 -Tahap l1|l2|l3|pets` (env UJI_L2_MODEL_DIR=scale2000_v5k5,
  UJI_L3_GEN=gen_v5k5) -> `uji_treatment_l1_k5_*`, `uji_treatment_l2_k5_*`, `uji_treatment_l3_k5_*`,
  `uji_treatment_l3_pets5_k5_*`; lalu `python banding_treatment_v5.py --tag k5`. Kolom `latih` tetap bertulis
  "nyata+v5" -- di file `_k5` artinya nyata + sintetis v5k5.
- Hasil (angka di `banding_v5_v5k5_ringkas.csv` & file `_k5`): kualitas setara v5 13 kultur (AUC 0,593 vs 0,595; DCR
  7,3-9,0); TSTR 1 lebih baik / 2 lebih buruk / 33 (v5: 0/3/33); augmentasi 1/0/35 (v5: 1/1/34). Langkah 1: 0/45 lulus
  (sama). Langkah 2: v5k5 juga TIDAK sebab-akibat (efek sebelum dosis ≈ sesudah), 0 efek palsu. Langkah 3 (LR/RF/HGB +
  PETS 5 seed, 14 fold): 2 baris efek palsu, keduanya LR latih data nyata saja, molase -> radiasi +0,011 (skenario nol &
  ganda; versi 13 kultur 0); tambah sintetis v5k5: akurasi membantu 1 / memperburuk 6 dari 96, efek dosis 0/72 beda nyata.
- Excel: `python buat_excel_evaluasi.py --k5` (dgn TIMEVAE_PAKAI_K5=1) -> `outputs/evaluasi_sintetis_2026-11-16_k5.xlsx`
  (kolom v5k5, treatment bertag k5; sheet baru LOCO_Skew & kolom "fold sintetis lebih dekat" di LOCO_Distribusi; rincian
  efek palsu di Treatment_Ringkasan no. 4).
- Deck: `deck_build/mk_data_v3.py` -> `data_v5k5.json`, `mk_data_treatment.py --k5` -> `data_treatment_k5.json`,
  `mk_build_k5.py` -> `build_sintetis_k5.js` (dari `build_sintetis_treatment.js`; jumlah kultur/fold/ronde dihitung dari
  data) -> `Sintetis Mikroalga_Raymond Julius Pardosi_K5_2026-11-16.pptx` (root, 22 slide). Deck lama tidak diubah.
- Excel HANYA versi terbaru: `python buat_excel_evaluasi.py --hanya-terbaru` (TIMEVAE_PAKAI_K5=1) ->
  `outputs/evaluasi_sintetis_2026-11-16_v5k5.xlsx`: hanya v5k5 (14 kultur) + uji treatment k5; tanpa kolom pembanding
  v5/v7/biasa dan tanpa sheet PETS (uji PETS LOCO augmentasi hanya pernah dijalankan dgn v5 13 kultur).
- Perbaikan 16 Nov `pembanding_nol.py`: cache RMSE tebakan nol dulu selalu `pembanding_nol_per_fold.csv` (13 kultur), jadi
  utk v5k5 fold K5 hilang diam-diam saat merge. Sekarang cache per set fold (`pembanding_nol_per_fold_14kultur.csv`) + assert
  fold lengkap. Hasil lama yg salah disimpan sbg `pembanding_nol_ringkasan_tstr_v5k5_5seed_SALAH_tanpaK5.csv`; yg benar
  `pembanding_nol_ringkasan_tstr_v5k5_5seed.csv` (kolom TSTR kini sama dgn LOCO_TSTR). Kolom "nyata lain" di LOCO_Distribusi
  juga kini per jumlah kultur (13 / 14).

## Cek log dosis: log pompa vs catatan treatment lab (`cek_log_dosis.py`, 16 Nov)

- Membandingkan kolom `Pump1/2/3 (mL)` di `GABUNGAN_sensor_menit.csv` (dipakai semua uji treatment) dgn kolom
  `... (mL).treatment` di `lab analog/Kultivasi N_Final Data.xlsx` -> `outputs/cek_log_dosis_2026-11-16.xlsx`
  (sheet Temuan, Ringkasan_per_Kultur, Per_Hari, Dampak_Harapan_COD, Contoh_K1, Log_Pompa, Pertanyaan_Tim, Sumber).
- Temuan: hanya K4 cocok; K1-K3, K5-K8 volume pompa > lab (contoh K1 26 Agu 2025 16:20: molase pompa 280 mL vs lab 3,5 mL;
  rasio berulang 80x/160x); K9-K16 file lab tidak mencatat volume (teks "ML"/"PROFILE_..."). Kalau volume lab yg benar,
  harapan kenaikan COD jauh lebih kecil -> "efek dosis tidak terlihat" bisa karena log pompa. Belum dikonfirmasi tim.
- Catatan: ketidakcocokan ini sudah terlihat 5 Nov dari lembar lab di folder data kultivasi; skrip ini hanya merapikannya
  per kultur/hari ke Excel. (13 Des: rujukan ke temuan ITS-POME dihapus; hanya data kultivasi nyata yang dipakai.)

## Analisis sebab-akibat treatment di data nyata (`analisis_sebab_treatment.py`, 17 Nov)

Melengkapi langkah 1. Data menit `GABUNGAN_sensor_menit.csv` + file lab, 14 kultur. Hanya membaca data;
keluaran `outputs/sebab_treatment_2026-11-17.xlsx` + `..._<lembar>.csv` (menolak menimpa xlsx). Angka di lembar
`Temuan` dihitung skrip. Isi: neraca volume, validitas sensor vs lab, lompatan per menit sekitar dosis (pembanding jam
yg sama ±1-3 hari) + uji pengenceran NH3 (tak butuh C_MOL), uji harian dgn ukuran lab, saklar lampu/aerator (laju pH/DO),
kebijakan dosis (keadaan sebelum dosis), lintas kultur (n = 14), daya deteksi, pertanyaan utk tim.
Hasil utama: tidak ada aksi yg terbukti berefek; nilai sensor di jam sampel = nilai lab di hampir semua kultur
(termasuk K10-16), TSS = 1,5 × kekeruhan, uji pengenceran NH3 rasio teramati/harapan ≈ 0 → volume pompa tak masuk reaktor.

## Analisis POLA treatment: jadwal, kebijakan, respons tertunda (`analisis_pola_treatment.py`, 18 Nov)

Data 15 menit pipeline, 14 kultur. Keluaran `outputs/pola_treatment_2026-11-18.xlsx` + `_<lembar>.csv` (Temuan, Jadwal_per_kultur,
Dosis_per_hari, Kombinasi, Rasio_molase_NaHCO3, Kebijakan, Respons_uji, Respons_kurva, Volume_vs_efek; menolak menimpa).
Metode di docstring: kebijakan & respons memakai pembanding jam kalender sama (±1 jam, ±3 hari, tanpa dosis ±1 jam),
unit = kultur, Holm; respons −24..+48 jam (lag negatif = placebo). Hasil (angka di lembar Temuan):
- Dua pola jadwal: K1-9 = dosis "manual" siang hari saja (06-18; 00-06 & 18-24 = 0 %), ±1 kejadian/hari, volume besar
  (median NaHCO3 30, alga 45 mL). K10-16 = dosis "otomatis" sepanjang hari, tiap ±2-3 jam, volume kecil (alga selalu 1,5 mL).
- Kombinasi: dosis hampir selalu bersama (K1-9 tiga-tiganya 55 %, NaHCO3+molase 31 %); bila molase & NaHCO3 bersama,
  volumenya sama persis di 88 % (K1-9) / 92 % (K10-16) -> kemungkinan satu resep / satu perintah pompa.
- Kebijakan: dgn pembanding jam sama, keadaan sebelum dosis TIDAK berbeda dari biasa (0 yg nyata). Temuan 17 Nov
  "dosis saat DO/pH rendah" kemungkinan efek jam dosis (pembanding 17 Nov tidak disamakan jamnya, unit kejadian).
- Respons −24..+48 jam: 0/126 uji sesudah dosis & 0/72 placebo nyata. Terbesar alga → TSS +48 jam (z +1,24, 9/13 kultur
  naik, Holm 1,0): tidak signifikan. Volume vs efek: gabungan 34/126 signifikan, semuanya negatif (artefak: volume besar
  hanya di K1-9); di dalam kultur 0/84.
- Artinya utk generator: yg bisa ditiru dari data = POLA AKSI (jadwal per generasi, kombinasi, rasio 1:1, volume), bukan
  respons state; respons dosis tetap harus dari asumsi kimia / tim.
- Daftar kebutuhan dari tim + bukti data nyata: `python buat_kebutuhan_tim.py` -> `docs/KEBUTUHAN_DATA_TREATMENT_2026-11-19.md`
  (7 kebutuhan; teks bukti diambil dari keterbatasan() & `pola_treatment_*` CSV; menolak menimpa). Berisi 14 tabel data
  lengkap (log pompa vs lab per kultur, neraca volume, 32 kejadian pengenceran NH3, data 15 menit contoh K1, sensor vs lab
  70 baris, TSS/kekeruhan per kultur, titik lab, uji efek 45 baris, kombinasi, rasio, jadwal, kebijakan).
  Catatan: kalimat "TSS = 1,5 x kekeruhan di semua kultur" di `analisis_sebab_treatment.py` diketik tangan; dihitung ulang
  dari data per menit: median rasio 1,5 di 13 kultur, K1 1,35 (rentang 1,2-1,5), korelasi 1,000 di semua.

## Cek data 5 detik di sekitar dosis (`analisis_5detik.py`, 19 Nov)

Hanya folder dataset `Data Kultivasi Mikroalga K1-16/per_kultivasi/Kxx/Kxx_sensor_5detik.csv` (bukan data ITS-POME), 14 kultur.
Keluaran `outputs/cek_5detik_2026-11-19.xlsx` + `_<lembar>.csv` (Temuan, Pompa_nyala, Sinyal_5detik, Sikat, Respons_ringkasan,
Respons_kejadian, Kejadian_dosis). Hasil (angka di lembar Temuan):
- 92 % nyala pompa hanya 1 baris 5 detik; K1 NaHCO3 600 mL dlm 5 detik (120 mL/detik): volume ditulis sbg total, bukan
  hasil ukur lama nyala. K10-16: dosis di menit :00 (~89 %), volume tetap (mis. K11 molase 0,77 mL 100 %) -> jadwal profil.
- pH & NH3 tampak pembacaan logger (ditahan 73-89 %, ~7-18 nilai unik/jam); COD, TDS, TSS, kekeruhan, BGA berubah hampir tiap
  baris dgn perubahan sangat mulus (autokorelasi perubahan +0,85..+0,99) -> bukan pembacaan mentah, walau README menyebut
  5 detik = "pembacaan asli". DO ~22 % garis lurus.
- Jejak sikat (tiap 2 jam) tidak terlihat; 41-47 % dosis mulai di menit pertama jam genap.
- Respons 5 & 30 menit: 0/13 nyata. Dosis >= 50 mL: NH3 rasio teramati/harapan 0,03 (5 mnt) / 0,12 (30 mnt), COD 0,13 / 0,05.
- Dipakai di `docs/KEBUTUHAN_DATA_TREATMENT_2026-11-19.md` (kebutuhan 1, 3, 4 diperkuat; kebutuhan 8 baru: kolom `AI_Source`
  & `status` yg dibuang dari dataset).

## Uji tanam efek: bisakah world model menangkap efek dosis yg sengaja ditanam? (`uji_tanam_efek.py`, 17 Nov)

Efek ditanam ke data nyata 15 menit (molase→COD, NaHCO3→pH, alga→TSS; lompatan menetap m × sd perubahan 15 menit
× min(v/v_ref, 3), m = 0/0,5/1/2/5/10), lalu LR/RF/HGB dilatih & di-rollout per fold LOCO (14 kultur) seperti
langkah 3. Keluaran `outputs/uji_tanam_efek_2026-11-17_{kejadian,ringkasan,kurva}.csv` + `_log.txt` + `_parts/`.
Hasil (K1-16, horizon 1 jam): RF & HGB menemukan efek pH dan COD sejak m = 0,5 (rasio model/tanam ≈ 1), efek TSS baru
sejak m = 2 (RF) / 5 (HGB); LR tidak menemukan efek apa pun (rasio < 0,07; respons dosis tertanam tidak linier).
m = 0: tidak ada efek palsu. Salah alamat hanya LR m = 10 (alga→pH). Per generasi (7 kultur) tidak signifikan karena n kecil.
Artinya: alat RF/HGB mampu menangkap efek dosis bila ada; tidak adanya efek di data nyata bukan karena alatnya buta.

Lanjutan dgn data sintetis (`--latih sint_tanam|sint_polos [--gen gen_v5k5]`, tag otomatis = nama latih): latih =
nyata tertanam + sintetis v5k5 rasio 1 (`random_state=k`, seed generator 0, cache `outputs/loco_gen_gen_v5k5/`);
`sint_tanam` = sintetis ikut ditanami efek yg sama (`tanam_transisi`: delta_f += langkah, s_f += kumulatif per run_id),
`sint_polos` = sintetis tanpa efek (apakah sintetis polos mengencerkan efek). Standardizer tetap dari nyata latih.
Keluaran `outputs/uji_tanam_efek_2026-11-17_{sint_tanam,sint_polos}_*`.
Hasil (K1-16, horizon 1 jam, m terkecil yg ditemukan RF / HGB): pH 0,5 / 0,5 di ketiga cara; COD nyata 0,5 / 0,5,
sint_tanam 0,5 / 0,5, sint_polos 2 / 0,5 (rasio m = 0,5 turun ke 0,39 / 0,56); TSS nyata 2 / 5, sint_tanam 1 / 0,5
(HGB rasio ≈ 1 di semua m), sint_polos 5 / 5. m = 0 tanpa efek palsu di semua cara; salah alamat hanya LR (nyata).
Artinya: sintetis berguna utk treatment hanya bila ikut membawa efek dosis; sintetis tanpa efek mengencerkannya.

PETS (`--model PETS`, cara `_fit_pets` uji_treatment_l3: 90 % nyata latih, 10 % validasi dalam, 35 epoch, seed 0; m = 0-5;
tag `pets`, `pets_sint_tanam`, `pets_sint_polos`): arah efek benar di 13/13 kultur di semua m > 0 (p_holm 0,004), tetapi
besarnya diremehkan. Rasio m = 5 (pH / COD / TSS): nyata 0,25 / 0,31 / 0,49; sint_tanam 0,62 / 0,46 / 0,68;
sint_polos 0,24 / 0,30 / 0,19. "Ditemukan" hanya sint_tanam (TSS m = 2, pH m = 5). m = 0 tanpa efek palsu (|z| ≤ 0,07).
Salah alamat: nyata NaHCO3→COD m = 5; sint_tanam molase→pH m = 2 (horizon 4 jam).
Excel evaluasi: `python buat_excel_tanam_efek.py` -> `outputs/uji_tanam_efek_2026-11-17_evaluasi.xlsx` (angka dari keenam
`_ringkasan`/`_kurva.csv`; menolak menimpa). Lembar Banding: m terkecil ditemukan (1 & 4 jam), rasio per m (hijau 0,5-2,
merah < 0,5), arah benar per kultur, jumlah salah alamat.

## Uji tanam efek realistis + uji kepekaan (`uji_tanam_realistis.py`, 18 Nov)

Efek yg ditanam meniru kimia dosis (rumus & asumsi lengkap di docstring): molase → COD/BOD/TOC (neraca massa C_MOL) dan
DO turun; NaHCO3 → pH (jenuh, total dibatasi 1,5 unit) dan TDS; alga → TSS; semua dosis mengencerkan konsentrasi
(perkalian, volume tetap 3 L). Kepekaan: 3 tingkat besar (C_MOL 5000/15000/50000, dst.) × waktu paruh menetap/12 j/2 j.
Efek sebenarnya dihitung langsung (tanam penuh − tanam dgn dosis dinolkan), dicek sama dgn rumus impuls (selisih ~1e-12)
sebelum batas fisik ditambahkan. `--latih sint_gen` melatih ulang generator v5k5 (ml_loco._generate_fold) dari 13 kultur
tertanam per fold → apakah sintetis ikut membawa efek. Catatan: pengenceran memakai volume log pompa (K10 4,7 L → faktor
0,21), padahal volume itu diragukan (lihat analisis sebab-akibat).

Hasil (K1-16, 1 jam; angka dari `outputs/uji_tanam_realistis_2026-11-18_<tag>_ringkasan.csv`):
- Latih nyata: RF/HGB menemukan efek mulai tingkat sedang dgn rasio ~1. Tingkat rendah (C_MOL 5000) di bawah noise.
  Alga → TSS ~0: kebanyakan dosis alga kecil (median 4 mL), model meramal 0; dosis besar tertangkap.
- PETS (latih nyata): 8/40 ditemukan, pH sangat diremehkan (rasio 0,07-0,21), salah alamat molase → pH (tinggi_2j).
- `sint_gen` gagal di tinggi_menetap (generator v5k5 menghasilkan NaN utk seluruh K5; DO tertanam tertahan 0 di 91 %
  waktu K5), jadi dijalankan 8 skenario. Pada 8 skenario yg sama, ditemukan/34: HGB nyata 30, sint_gen 25,
  sint_polos 20; RF 25 / 6 / 12. Median rasio 4 pasangan utama: HGB 1,07 / 0,78 / 0,55; RF 0,83 / 0,55 / 0,33.
  Sintetis dari generator yg dilatih ulang membawa SEBAGIAN efek (lebih baik dari sintetis lama, tetap di bawah nyata saja).
- Catatan skrip tanam: di tinggi_menetap DO tertahan 0, sehingga efek tanam molase → DO tercatat 0 (salah alamat HGB
  di sel itu adalah artefak ini).
- Excel: `python buat_excel_tanam_realistis.py [--tag ...] [--out ...]` -> `outputs/uji_tanam_realistis_2026-11-18_evaluasi.xlsx`
  (Penjelasan, Jumlah_ditemukan [termasuk perbandingan adil pada skenario yg sama], Besar_efek_tanam_z, Rasio_1jam &
  Status_1jam [hijau = ditemukan, merah = tidak], Salah_alamat [1 & 4 jam], Efek_palsu_tdk_ditanam, Ringkasan_semua).
  Salah alamat 4 jam: RF/HGB nyata NaHCO3 -> pH di rendah_2j (efek tanam sudah memudar, model masih meramal naik).
- Lanjutan (uji generator v7 kausal dgn cara sama): prompt sesi baru di `docs/PROMPT_UJI_TANAM_V7_2026-11-18.md`.

### Uji tanam realistis dgn generator v7 kausal (`--tag sint_gen_v7`, 18 Nov)

- Env `TIMEVAE_AKSI=kausal`, `TIMEVAE_PAKAI_K5=1` (kombinasi v7 + K5 pertama kali; uji asap 1 fold lolos, 0 NaN),
  logika skrip tidak diubah. Cache sintetis `outputs/uji_tanam_realistis_2026-11-18_gen_kausal/<skenario>/` (112 fold,
  0 NaN). 8 skenario sama dgn v5k5 (tanpa tinggi_menetap). Generator ~2 menit/fold, total ~5 jam.
- Hasil (K1-16, 1 jam, 8 skenario, ditemukan/34; angka dari `_ringkasan.csv` / lembar Jumlah_ditemukan
  `outputs/uji_tanam_realistis_2026-11-18_evaluasi_v7.xlsx`): HGB nyata 30, sint_gen v5k5 25, **sint_gen v7 20**,
  sint_polos 20; RF 25 / 6 / **7** / 12. Median rasio 4 pasangan utama: HGB 1,07 / 0,78 / **0,64** / 0,55;
  RF 0,83 / 0,55 / **0,38** / 0,33.
- Per pasangan (HGB, median rasio nyata / v5k5 / v7): molase→COD 1,39 / 0,91 / 0,89; molase→DO 1,12 / 0,85 / 0,50;
  NaHCO3→pH 1,12 / 0,87 / 0,82; NaHCO3→TDS 0,98 / 0,53 / 0,44 (ditemukan 6 / 3 / 1 dari 6); alga→TSS 0,04 / 0,04 / 0,32
  (tetap 0 ditemukan). Salah alamat v7: 0 (1 & 4 jam). Efek palsu terbesar pada pasangan tak ditanami:
  |z_model| 0,55 (HGB, tinggi_2j NaHCO3→TSS, 4 j) dan 0,64 (RF, tinggi_12j NaHCO3→BOD, 4 j), keduanya tidak signifikan (p_holm ≥ 0,05, jadi bukan salah alamat).
- Kesimpulan: hipotesis "kepala aksi kausal v7 belajar efek tertanam lebih baik" TIDAK terbukti. v7 lebih buruk dari
  v5k5 dan hampir setara sintetis tanpa efek; yg paling hilang efek menetap (NaHCO3→TDS) dan molase→DO.
  Rincian per pasangan dihitung ulang dari `_ringkasan.csv` (K1-16, model RF/HGB, ditanam, horizon 1).
- tinggi_menetap v7 (`--tag sint_gen_v7_tinggi_menetap`) GAGAL di fold pertama dgn error yg sama dgn v5k5
  (`ValueError: pvals ... contains NaNs` di `timevae_similar.emulate_integer_sensor`, via `apply_sensors`): nilai yg
  masuk emulasi sensor sudah NaN. Masalahnya ada di jalur generator bersama v5/v7, bukan di kepala aksi. Penyebab di
  dalam generator belum ditelusuri (dugaan: DO tertanam tertahan 0 berjam-jam). Hanya `_log.txt` + `_parts/` kosong
  yg tersisa (disimpan sbg jejak); tidak ada `_ringkasan.csv`.

### Skenario `pome`: rumus dosis pome-safe-rlhf (`--skenario pome`, 20 Nov)

Opsi baru di `uji_tanam_realistis.py` (default & 9 skenario lama tidak berubah; dicek: `nilai_tanam` identik, selisih 0).
Rumus dari `pome-safe-rlhf/DataSintesis/mock_data_generator.py` (+ `code/config.py`), konstanta di `POME` (docstring
di skrip): V 2500 mL, semua cairan mengencerkan; molase COD += 5000 x v/(V+v), tau 43,8 jam (k_fast_cod 0,38/hari),
DO -= 0,0032 x efek COD; NaHCO3 larutan 8,33 g/L -> pH dari kesetimbangan muatan (`solve_ph` mereka, dimuat dari path),
TDS += massa garam (menetap); alga TSS += 1519 x v/(V+v) (menetap). Tag `pome_nyata`, `pome_sint_gen` (sint_gen = v5k5
dilatih ulang, cache `uji_tanam_realistis_2026-11-18_gen_v5/pome/`).
- Dgn volume log pompa, efek median tiap pasangan di bawah ambang (median |z| <= 0,18 < 0,25): 0 pasangan "ditanam",
  jadi 0 ditemukan, 0 salah alamat. Artinya bila kimia pome-safe benar, efek COD/pH/TSS di data nyata memang di bawah
  noise (tak terlihatnya efek wajar), KECUALI pengenceran NH3 (tak bergantung kimia) yg tetap tidak teramati.
- Pada kimia ini NaHCO3 MENURUNKAN pH (dosis besar median z -1,35): pH reaktor 9-9,7 di atas pH larutan bikarbonat
  (~8,3), jadi bikarbonat menyangga turun. Berlawanan dgn asumsi skenario lama (pH naik).
- Dosis besar (|efek tanam| >= 1 sd perubahan 15 menit, 17-91 kejadian, 5-10 kultur; median rasio per kejadian, tanpa
  uji signifikansi): latih nyata HGB DO 0,99 / TDS 1,01 / pH 0,74 / COD 0,33; RF COD 0,59 / DO 1,10 / pH 0,32 / TDS 0,01.
  + sintetis v5k5: HGB TDS 0,02 / pH 0,12 / COD 0,60 / DO 0,55 -> sintetis kembali menghapus efek TDS menetap.

### Satu Excel evaluasi sintetis thd treatment (`buat_excel_treatment_sintetis.py`, 18 Nov)

`python buat_excel_treatment_sintetis.py` (TIMEVAE_PAKAI_K5=1) -> `outputs/evaluasi_treatment_sintetis_2026-11-18.xlsx`
(menolak menimpa). Lembar Ringkasan = tanya-jawab uji 1-4 (jawaban diturunkan dari angka CSV); uji 1-3 memakai
`buat_excel_evaluasi.treatment()` konfigurasi 14 kultur (file `_k5`, PETS 5 seed; langkah 2 v7 = 13 kultur), uji 4a dari
`uji_tanam_efek_2026-11-17_*_ringkasan.csv`, uji 4b dari `uji_tanam_realistis_2026-11-18_{nyata,sint_gen,sint_gen_v7,sint_polos}`
pada skenario yg dimiliki semua tag. Catatan: 2 efek palsu uji 3 berasal dari LR latih nyata saja (latih + v5k5: 0).
Lembar tambahan: `Cara_Menjelaskan` (urutan cerita presentasi, angka dari Ringkasan), `Keterbatasan` (12 kendala + bukti
dari `sebab_treatment_2026-11-17_*.csv`, `cek_log_dosis_2026-11-16.xlsx`, `uji_tanam_realistis_*`), `Contoh_Data_Nyata`
(data 15 menit K1 26 Agu 2025 sekitar dosis molase 280 mL pompa / 3,5 mL lab + harapan COD & NH3, 2 grafik). Di contoh
itu COD teramati +5,7 mg/L lebih cocok dgn harapan volume lab (+5,1) daripada volume pompa (+295); satu contoh saja.

### Excel analisis treatment: contoh data 5 detik (`buat_excel_analisis_treatment.py`, 21 Nov)

`python buat_excel_analisis_treatment.py` -> `outputs/analisis_treatment_2026-11-21.xlsx` (menolak menimpa). Lembar
`Penjelasan`, `Ringkasan_3_contoh` (K1 26 Agu 2025 560 mL, K10 16 Apr 2026 456 mL, K9 9 Mar 2026 324 mL: median
sebelum -10 mnt..-5 dtk vs sesudah +5..+30 mnt, harapan pencampuran NH3/COD dgn V 3000 dan 2500 mL, rentang normal
1 jam sebelum), `Banding_hari_lain` (data vs data tanpa harapan: perubahan saat dosis vs jam yg sama di hari -7..+7 tanpa
pompa +-1 jam; 3/15 pasangan di luar rentang: K10 COD & DO dgn 3 hari pembanding, K9 NH3 yg turun sebelum pompa), satu lembar data 5 detik per contoh (-60 mnt .. +4 jam, kolom harapan dicampur per baris pompa, 2
grafik), `Semua_dosis_kultur` (salinan `cek_5detik_2026-11-19_Respons_ringkasan.csv`: 0/26 nyata). Hasil: NH3 teramati
1,8% (K1) dan -1,4% (K10) dari penurunan pengenceran yg diharapkan; COD K1 0,9% dari kenaikan harapan.

## Efek dosis dgn pembanding sebelum dosis, lama efek, data bersih (26 Nov)
- `analisis_sebelum_sesudah_dosis.py` -> `outputs/sebelum_sesudah_dosis_2026-11-26*` (cara 1 = pembanding jam sama di hari
  SEBELUM dosis; cara 2 = tren 24 j sebelum dosis diperpanjang; z thd placebo per kultur; Holm per aksi x cara).
- Hasil: 0/108 nyata di tiap cara; kalibrasi placebo median 4 % p<0,05 (uji tidak bias). Petunjuk terkuat molase->COD
  cara 1: z naik +0,45 (1 j) s.d. +1,38 (12 j), 4 j 10/11 kultur naik p 0,003 tapi Holm 0,11; cara 2 searah tapi lemah
  (z +0,5..+0,7, p >= 0,69). Horizon >= 24 j: kejadian tanpa dosis lain sedikit (molase 24 j: 15 kejadian, 7 kultur).
- Lama efek tidak bisa ditetapkan dari data (kurva ditentukan 2-7 kultur sesudah ~24 j). Waktu paruh COD alami di periode
  >= 24 j sesudah dosis: median 98 j (K1-9 129, K10-16 87).
- Data bersih (valid & >= X j sesudah dosis apa pun): 12 j 3.545 j (65 %), 24 j 2.936 (54 %), 48 j 2.226 (41 %), 72 j 1.821
  (33 %). K10/K11/K14 hampir tanpa data bersih >= 24 j. Bin sebelum dosis pertama dihitung bersih (resep awal tidak dicatat).
- `ekspor_sintetis_sekitar_dosis.py` -> `outputs/sintetis_sekitar_dosis_2026-11-26.*`: nyata + sintetis v5k5 di sekitar
  931 kejadian dosis (aksi sintetis = salinan nyata, selisih 0).
- **Koreksi fase (26 Nov, `--fase` -> `outputs/sebelum_sesudah_dosis_2026-11-26_fase*`)**: dosis menumpuk di awal kultivasi
  (data lab: selang berdosis median hari 5 vs 11; COD awal +592 mg/L, 11/12 kultur; `analisis_lab_harian.py`). Placebo tanpa
  dosis di hari < 6 sudah memberi z COD cara 1 +0,34 (4 j, 9/13 kultur, p 0,04) -> placebo kini diambil dari +-2 hari sekitar
  kejadian. Hasil: 0/108 (cara 1) dan 0/78 (cara 2) nyata; kalibrasi placebo median 4 % / 3 %. Petunjuk molase->COD HILANG
  (z +0,08..+0,15 di 1-12 j) = artefak fase. Yg bertahan (tetap tidak lolos Holm): lonjakan TSS 1-2 j sesudah sesi dosis
  (cara 1 NaHCO3 9-10/12 kultur, cara 2 7/8) dan pH naik 1-4 j sesudah NaHCO3 (cara 1 z +0,46, 10/12 kultur; cara 2 tidak
  mengonfirmasi sesudah 2 j). Cara 2 di 24 j hanya 2-3 kultur, abaikan.
- `analisis_lab_harian.py` -> `outputs/lab_harian_2026-11-26*`: 220 selang antar sampel lab (14 kultur), dosis dari log
  pompa (kolom treatment lab hanya terisi K1-K3). Dgn vs tanpa dosis: 0/9 variabel signifikan; regresi FE kultur: NaHCO3 ->
  pH/EC/salinitas ~0; alga -> OD680 negatif & alga -> suhu air negatif (CI tak memuat 0) = efek fase, bukan dosis.
- **Data bersih per fitur (27 Nov, `buat_data_bersih_per_fitur.py` -> `outputs/data_bersih_per_fitur_2026-11-27*`)**:
  batas jam sejak dosis dari kurva respons terkoreksi fase (cara 1) + penalaran fisika: TSS 4 j, DO 8 j, pH 12 j, NH3 24 j,
  TDS/COD/BOD/TOC 48 j, cuaca 0 j. Dasar tiap batas di docstring skrip. Kurva: TSS naik 1-3 j (hilang 4 j, kedua cara),
  pH naik 1-7 j sesudah NaHCO3 (kembali 9-12 j), DO turun 2-4 j, NH3 turun tertunda 5-12 j (bukan pola pengenceran),
  TDS & COD naik mulai ~16 j dan menetap (keterlambatan cocok dgn interpolasi lab harian). Tidak ada yg lolos Holm.
- **Uji asumsi data bersih (27 Nov, `cek_asumsi_bersih.py` -> `outputs/cek_asumsi_2026-11-27*`)**:
  A. cuaca: 0/124 nyata, tetapi |median z| s.d. 0,9 (radiasi +0,90 di 6 j sesudah NaHCO3, 8/11 kultur; suhu air +0,3..+0,46)
  walau dosis tidak bisa mengubah cuaca -> kontrol negatif: pola TSS/pH sebesar z 0,3-0,5 tidak bisa dibedakan dari perancu
  (hari/jam dosis). Radiasi naik 2-8 j sesudah NaHCO3 bertepatan dgn pH naik 1-7 j -> pH bisa dari fotosintesis, bukan NaHCO3.
  B. BOD/COD 0,498-0,503, TOC/COD 0,3174-0,3175, korelasi level >= 0,998 -> turunan COD (terbukti).
  C. Keterlambatan COD/TDS bukan dari interpolasi lab: z sesudah - sebelum sampel lab berikutnya COD +0,04 (4/7), TDS +0,10
  (5/7), pH +0,20 (pembanding); lompatan 15 mnt di jam sampel lab COD/DO/pH/TDS justru 0,54-0,71x (0/14 kultur > 1), NH3 1,52x
  (11/14, p 0,002), TSS 1,46x (10/14) = gangguan pengambilan sampel.
  D. 24 j pertama: |perubahan 1 j| COD 9,5x periode bersih (12/12, Holm 0,005); lainnya ~1x (NH3 1,95x, tak sig).
  E. NH3 8 j sesudah sesi dgn molase z -0,67 (8/10 turun, p 0,01); tanpa molase +0,18 tapi hanya 4 kultur.
  -> `buat_data_bersih_per_fitur.py` versi 2 (`outputs/data_bersih_per_fitur_2026-11-27_v2*`): awal kultur dianggap dosis,
  NH3/TSS +-30 mnt sekitar sampel lab tidak bersih.
- **Durasi TSS/DO/pH dgn koreksi cuaca + bootstrap + pembanding nol (27 Nov, `durasi_tss_do_ph.py` ->
  `outputs/durasi_tss_do_ph_2026-11-27*`)**: radiasi & suhu air dikeluarkan lewat regresi di placebo (R2 0,13-0,26), lalu
  durasi = jam terakhir median z searah >= 0,25 (berhenti 2 jam berturut di bawah). Cara 1, koreksi cuaca: TSS 3 j (bootstrap
  50 % 2-3, 90 % 0-8; P(efek ada) 0,89; nol P(durasi >= 3 j) 0,042), DO 4 j (50 % 0-4, 90 % 0-5; P 0,66; nol 0,025), pH
  sesudah NaHCO3 6 j (50 % 4-6, 90 % 0-12; P 0,88; nol 0,011). Tanpa koreksi: TSS 3 j, DO 3 j, pH 7 j. Pola bertahan sesudah
  koreksi cuaca. Cara 2 (8-9 kultur) tidak mengonfirmasi pH & tidak stabil -> dasar = cara 1.
- **Perbaikan dasar lemah (27 Nov)**: `durasi_tss_do_ph.py` diumumkan (opsi `--fitur`, `--h-maks`, `--fase`, `--tag`; ukuran
  baru `akhir_efek` utk efek tertunda; dosis besar vs kecil). Run: `--fitur nh3 tds cod --h-maks 72 --tag nh3_tds_cod` dan
  `--fase 1 2 3 --tag tss_do_ph_kepekaan`. Hasil (cara 1, koreksi cuaca, z >= 0,25): NH3 sesudah sesi dgn molase 10 j
  (50 % 3-12, P 0,76, nol P 0,004), dosis besar lebih kuat 7/10 kultur (p 0,064); TDS & COD tidak ada efek dini, kenaikan
  tertunda tidak beda dari pembanding nol (P 0,23-0,43) -> batas 48 j hanya dasar fisika. Kepekaan fase: pH sesudah NaHCO3
  kokoh (6/6/10 j di +-2/3/1 hari, nol P <= 0,021); TSS 3/2/0 j; DO 4/0/0 j (tidak kokoh). TSS/DO/pH tidak bergantung besar
  dosis. `cek_data_bersih_v2.py`: data bersih COD/TDS condong ke fase akhir (hari 0-3: 18,5 % data valid vs 3,3 % data
  bersih; hari < 5 bersih hanya di 4 kultur); jendela sampel lab +-30 mnt didukung (pembanding jam kalender sama).
  -> `buat_data_bersih_per_fitur.py` v3 (`outputs/data_bersih_per_fitur_2026-11-27_v3*`): DO 8 -> 5 j, NH3 24 -> 20 j.
- **Data bersih v4 (27 Nov, keputusan pengguna: TDS & COD ikuti data)**: `outputs/data_bersih_per_fitur_2026-11-27_v4*`.
  TDS 1 j (durasi 0 j, tak ada efek terdeteksi), COD/BOD/TOC 4 j (durasi molase 1 j, 50 % 0-3) + COD/BOD/TOC baru bersih
  >= 24 j sesudah awal kultur. Bersih: TDS 84 %, COD 72 % jam valid (v3: 38 %). DO 5 j = keterbatasan data (DO dijangkarkan
  ke lab, aerator hampir selalu nyala, efek tidak kokoh antar jendela fase). v4 = versi yg dipakai.

## Modul dosis, langkah 1: apakah sintetis v5k5 membawa efek dosis nyata? (27 Nov)
- `durasi_tss_do_ph.py` opsi baru `--sumber sintetis --model m [--ronde v0] [--sint-dir ...]` (default `nyata`, hasil lama
  tidak berubah: run ulang nyata `_satuan_nyata` identik di versi koreksi cuaca, NH3/TDS/COD identik penuh). Kolom state
  diganti 1 run sintetis per kultur di timestamp sama; jadwal dosis, jam kalender & masker valid tetap nyata (dicek: aksi
  sintetis = nyata). Kurva kini juga memuat efek dlm satuan fitur (`median_efek_satuan`). 1 replikat = 1 model x ronde v0.
- `banding_durasi_sintetis.py` -> `outputs/banding_durasi_nyata_vs_v5k5_2026-11-27*` (cara 1, koreksi cuaca, fase +-2 h,
  z >= 0,25; luas efek = jumlah median efek satuan jam 1..durasi temuan nyata).
- Hasil (angka di lembar Ringkasan): sintetis v5k5 TIDAK meniru efek dosis. pH sesudah NaHCO3: durasi nyata 6 j vs
  sintetis median 2 j (rentang 0-9, nol P <= 0,05 di 1/5 replikat), luas efek 0,30x nyata. NH3 sesudah molase: 10 j vs 0 j
  (0-14), 0,18x. TSS: 3 j vs 0 j, luas berlawanan arah. DO: 4 j vs 0 j. Kontrol: COD (tanpa efek di nyata) di sintetis
  justru naik sesudah dosis (luas 3-4x nyata, sesi dosis nol P <= 0,05 di 3/5 replikat) = asosiasi dosis<->level yg
  dipelajari decoder (cocok dgn uji treatment langkah 2). TDS 0,3-0,7x, keduanya tidak bermakna.
- Keputusan: modul dosis eksplisit diperlukan (lanjut langkah 2). Catatan utk langkah 3/4: efek COD palsu bawaan v5k5
  tidak dihilangkan oleh kernel (kernel hanya menambah), jadi harus tetap dipantau sebagai kontrol negatif.
- **Catatan validitas (27 Nov)**: pembimbing meragukan efek dosis sintetis bisa divalidasi (tidak ada efek nyata yg
  lolos Holm; menanam kernel lalu mengecek efeknya kembali = uji melingkar). Keputusan pengguna: langkah 2-4 tetap
  dikerjakan, lalu cara validasi ditanyakan lagi ke pembimbing. Di evaluasi, uji melingkar dipisah dari uji yg tidak
  melingkar (kontrol negatif, kemiripan/TSTR, kernel LOCO tanpa kultur uji).

## Modul dosis, langkah 2-4: kernel dosis & generator v8 (27 Nov)
- **Langkah 2** `kernel_dosis.py` -> `outputs/kernel_dosis_2026-11-27_v2*` (v1 disimpan, tidak dipakai: selisih per jam
  bergerigi & faktor_atas salah tanda). Efek per kultur per jam (cara 1, koreksi cuaca, fase +-2 h, satuan fitur; dicek =
  lembar Kurva run nyata), median antar kultur, dihaluskan, dipotong di durasi temuan + taper 3 j. Kernel tambah = kurva
  nyata x (1 - luas sintetis v5k5 / luas nyata), rasio di [0, 1]; aturan B (keputusan pengguna): efek sintetis berlawanan
  arah = 0 -> kernel tidak pernah > efek nyata. Pengali acak per sesi U(0, faktor_atas), faktor_atas = min(p95 bootstrap /
  luas, 2). LOCO: kernel tanpa 1 kultur (kolom kultur_keluar). Hasil (Ringkasan): pH luas nyata +0,096 unit.j, v5k5 sudah
  membawa 22 % -> tambah +0,074 (puncak +0,019); NH3 -4,71 mg/L.j, 33 % -> -3,14 (puncak -0,62); TSS +15,2 mg/L.j, sintetis
  berlawanan arah -> +15,2 (puncak +6,2); DO -0,059, 84 % sudah dibawa -> -0,010 (modul DO mati). Catatan: kolom loco_rasio_*
  membagi luas LOCO dgn taper oleh luas tanpa taper (sedikit terlalu tinggi; banding dgn luas_tambah_dgn_taper).
- **Langkah 3** `timevae_similar.py` opsi `TIMEVAE_DOSIS=kernel` (default mati; `TIMEVAE_DOSIS_DO=1`, `TIMEVAE_DOSIS_FILE`):
  `tambah_kernel_dosis` dipanggil di `synthesize` SESUDAH `apply_sensors` & sebelum BOD/TOC + `record_lattice`. Sebelum sensor
  awalnya mengubah SEMUA fitur kultur berikutnya: `rng.multinomial` di emulasi sensor memakai jumlah angka acak yg bergantung
  nilai. Sesi dosis = bin aksi berjarak <= 1 j digabung; pH <- NaHCO3, NH3 <- molase (pengali x peringkat volume, rata2 1),
  TSS <- semua sesi; tumpang-tindih digabung MAKS searah; RNG terpisah per (seed, kultur). `bangkitkan_skala.py --muat-model
  DIR` (tanpa latih ulang) + menolak menimpa CSV. `alat/run_v7.ps1 -Versi v8` (+ `-Tahap kualitas`); versi lain kini selalu
  `TIMEVAE_DOSIS=""`. Cek: modul mati diulang identik; v8 vs `scale2000_v5k5_dimuat` fitur tanpa kernel selisih 0, 0 NaN,
  maks kernel pH 0,029 / NH3 2,4 / TSS 12,4.
- **Langkah 4.1 (uji MELINGKAR, efek yg ditanam muncul lagi)** -> `outputs/banding_durasi_nyata_vs_v8_2026-11-27*`
  (vs `_v5k5`): pH sesudah NaHCO3 median z jam 1-6 nyata 0,356 / v5k5 0,134 / v8 0,363, luas 0,30x -> 0,75x, durasi 2 -> 4 j
  (nyata 6), replikat nol P <= 0,05 1 -> 3 dari 5. NH3 sesudah molase luas 0,18x -> 0,65x tetapi z -0,083 -> -0,134 (nyata
  -0,447), durasi 0 -> 1 j. TSS luas -0,53x -> 0,60x, z -0,09 -> 0,016 (nyata 0,244), durasi 0 -> 0. Kontrol DO/TDS/COD:
  nilai tidak disentuh modul; selisih kecil di tabel berasal dari baris yg ditolak filter fisika berbeda (masker valid).
  Efek palsu COD bawaan v5k5 tetap (luas 3,2x / 4,3x).
- **Langkah 4.3** `dinamika_bin_bersih.py` -> `outputs/dinamika_bin_bersih_2026-11-27*`: di bin bersih v4 v8 = v5k5
  (kernel tidak bocor; batas bersih > panjang kernel). Sekitar dosis sebaran perubahan hampir tidak bergeser (std 1 j pH
  0,0200 -> 0,0203, nyata 0,0218; NH3 5,397 -> 5,400, nyata 5,72); KS NH3 1 j 0,066 -> 0,080. Efek terukur jauh di bawah
  fluktuasi alami (std perubahan 1 j pH 0,022 vs kernel total ~0,02 dlm 5 j; NH3 5,7 vs puncak 0,6 mg/L).
- **Langkah 4.2 (kemiripan & hafalan, 28 Nov)** `alat/run_v7.ps1 -Versi v8 -Tahap kualitas` -> `kualitas_sintetis_v8_*`,
  `hafalan_v8/evaluasi_hafalan_dcr.csv`: kemiripan tidak rusak, justru sedikit lebih dekat ke nyata daripada v5k5. AUC pembeda
  15 mnt (`state+delta+jam`) **0,567** (v5k5 0,593), per jam (`state+delta`) **0,653** (v5k5 0,664); gap mean maks 4,5 % (DO,
  sama), gap std −3,2..−16,5 % (v5k5 −3,1..−16,5 %), rasio std delta15 TSS/NH3/radiasi 1,02/0,97/0,99 (identik); DCR
  **7,23–8,59×** (semua 5 model AMAN; v5k5 7,35–8,99×).
- **Langkah 4.4 (LOCO + TSTR 5 seed, 28 Nov)** `alat/run_v7.ps1 -Versi v8 -Tahap loco -Seed 0..4` + `-Tahap gabung` ->
  `ml_loco_*_{gen,tstr}_v8_5seed.csv`, `loco_distribusi_gen_v8_5seed_*`, `pembanding_nol_ringkasan_tstr_v8_5seed.csv`: audit
  bocor **0** di 10 file (5 seed × 14 fold). Augmentasi (`gen_v8_5seed`): **1 lebih baik / 0 lebih buruk / 35 tidak berbeda**
  (identik v5k5; HGB pH −1,44 %, p_holm 0,037). TSTR (`tstr_v8_5seed`): **0 / 1 / 35** (v5k5 1/2/33; hanya LR `humidity`
  +0,11 %, p_holm 0,015). Setara v5k5, tidak memburuk signifikan.
- **Langkah 4.5 (kegunaan utk treatment, 28 Nov)** runner baru `alat/run_v8_45.ps1` (`-Tahap l3|tanam_polos|tanam_gen`;
  `uji_tanam_realistis.py` disesuaikan agar cache `TIMEVAE_DOSIS=kernel` terpisah ke `..._gen_v8/`):
  - **4.5a Uji treatment langkah 3** (`uji_treatment_l3_v8_*`, LR/RF/HGB, 5 seed, 14 fold, cache `gen_v8`): efek palsu pada
    `nyata + v8` = **0** dari 648 baris (2 baris `efek_palsu` di tabel hanya berasal dari `LR nyata`, identik `k5`); RMSE
    jendela dosis vs tebakan nol: 0 menang / 13 kalah (`k5`: 0 / 12). v8 tidak menambah efek palsu.
  - **4.5b Uji tanam realistis** (`uji_tanam_realistis_2026-11-18_{sint_gen_v8,sint_polos_v8}_*`, 8 skenario sama tanpa
    `tinggi_menetap`, K1-16, 1 jam, 0 NaN):
    - `sint_gen_v8` (v8 dilatih ulang di data tertanam): HGB ditemukan **25/34**, median rasio 4 pasangan utama **0,75**
      (v5k5 `sint_gen` 25/34, 0,78; v7 20/34, 0,64; nyata 30/34, 1,07); khusus **NaHCO3 → pH** HGB naik ke rasio **1,08 (5/5)**
      dari v5k5 0,87 (4/5), molase → DO 1,10 (4/4) vs 0,85 (4/4). RF ditemukan **14/34**, rasio **0,53** (lebih banyak dari
      v5k5 6/34 & v7 7/34). Salah alamat (1 & 4 j): 2 baris di horizon 4 j (`rendah_2j` RF NaHCO3→pH, `sedang_2j` HGB
      molase→DO; efek 2 j yg sudah memudar, pola sama dgn `nyata`).
    - `sint_polos_v8` (nyata tertanam + sintetis v8 dari data nyata): HGB **18/34**, rasio **0,53**, salah alamat 0 (8 sken.;
      vs `sint_polos` v5k5 20/34, 0,55, 0); RF **12/34**, rasio **0,33**, salah alamat 0 (identik v5k5).
- **Excel ringkasan evaluasi pola dosis (28 Nov)** `python buat_excel_evaluasi_dosis_v8.py` ->
  `outputs/evaluasi_sintetis_pola_dosis_2026-11-28.xlsx` (9 lembar: `Ringkasan`, `Pola_Dosis_Nyata`, `L4_1_Efek_Dosis` + 3 grafik
  kurva per jam, `L4_2_Kemiripan_DCR`, `L4_3_Dinamika_Bersih`, `L4_4_LOCO_TSTR`, `L4_5a_Treatment_L3`, `L4_5b_Tanam_Realistis`,
  `Sumber`; semua angka dibaca dari `outputs/*.csv`, menolak menimpa).
- **Cek ulang angka 4.2-4.5 (29 Nov)**: dihitung ulang dari CSV, cocok dgn butir di atas (AUC 0,567/0,653; DCR 7,23-8,59;
  LOCO 1/0/35, TSTR 0/1/35; audit bocor 0 di 10 file; efek palsu L3 hanya 2 baris `LR nyata` = k5; uji tanam HGB 25/34,
  RF 14/34, NaHCO3->pH HGB 1,08 (5/5)). Median rasio SEMUA pasangan tertanam HGB 0,77 (README 0,75 = 4 pasangan utama).
  **Keterbatasan 4.5b**: di `sint_gen_v8` kernel tetap dari data NYATA (`kernel_dosis_2026-11-27_v2`, default
  `TIMEVAE_DOSIS_FILE`), tidak diestimasi ulang dari data tertanam. Kenaikan NaHCO3->pH (0,87 -> 1,08) & RF (6 -> 14) bisa
  berasal dari kernel yg searah efek tanam, bukan dari v8 menangkap efek tanam -> belum bukti validasi. Uji yg tidak
  melingkar: estimasi ulang kernel dari data tertanam per skenario x fold, cek besarnya mengikuti efek yg ditanam.

## Excel dipindah ke `outputs/excels/` (29 Nov)
- 54 file `outputs/*.xlsx` dipindah ke `outputs/excels/` (CSV & folder tetap). Helper baru `jalur_excel.py`
  (`jalur_excel(p)`: `outputs/x.xlsx` -> `outputs/excels/x.xlsx`, folder dibuat) dipakai 19 skrip penulis Excel utk menulis
  DAN cek "menolak menimpa" (beberapa skrip, mis. `durasi_tss_do_ph.py`, `kernel_dosis.py`, hanya mengecek .xlsx sebelum
  menulis CSV -> tanpa ini run ulang akan menimpa CSV lama). Pembaca satu-satunya, `LOG_DOSIS` di
  `buat_excel_treatment_sintetis.py` (juga dipakai `buat_kebutuhan_tim.py`), ikut diarahkan. `--out` yg diisi manual tidak
  diubah. Cek: 4 skrip (kernel_dosis, banding_durasi_sintetis, durasi_tss_do_ph, dinamika_bin_bersih) tetap menolak menimpa
  dgn jalur `outputs\excels\...`; py_compile 20 file lolos.

## Akurasi kepatuhan sintetis thd pola dosis (`kepatuhan_pola_dosis.py`, 29 Nov)
- Dari keluaran durasi yg sudah ada (nyata `_satuan_nyata`, replikat `_satuan_<versi>_m0..m4`; cara 1, koreksi cuaca, fase
  +-2 h, z 0,25) -> `outputs/kepatuhan_pola_dosis_2026-11-29_*`. 10 pola; 'ada efek' = durasi >= 1 j & nol P <= 0,05 di nyata
  (5 ada: pH<-NaHCO3, pH<-sesi, NH3<-molase, TSS<-sesi, DO<-sesi; 5 tanpa: NH3<-sesi, TDS<-NaHCO3/sesi, COD<-molase/sesi).
  Cek per pola x replikat: deteksi, arah, besar (luas 0,5-2x), durasi (+-2 j) utk pola ada efek; deteksi & netral (|z| <
  0,25) utk pola tanpa efek. Akurasi = cek lolos / cek (150 cek per versi).
- Hasil (lembar Ringkasan): **v5k5 42 %** (pola ada efek 31 %, tanpa efek 64 %; deteksi 46, arah 60, besar 28, durasi 16,
  netral 56 %); v8 48 % (ada efek 42 %, tanpa efek 60 %) -- v8 MELINGKAR. Per pola v5k5 terendah TSS 20 %, NH3<-molase 25 %,
  COD<-sesi 30 % (efek COD palsu); tertinggi NH3<-sesi 90 %, TDS 70 %.
- Excel: lembar `Kepatuhan_Pola` di `outputs/excels/evaluasi_sintetis_pola_dosis_2026-11-29.xlsx` (versi 28 Nov disimpan).
- **v2 + patokan data nyata (29 Nov)** `kepatuhan_pola_dosis.py --nyata-boot 100` -> `outputs/kepatuhan_pola_dosis_2026-11-29_v2_*`
  (v1 disimpan): 100 replikat bootstrap 14 kultur nyata, prosedur sama (efek per kejadian sekali, per replikat median per
  kultur, durasi, nol 300x); dicek: tanpa resampel = CSV run nyata. Akurasi total: **nyata 68 %** (replikat 40-90 %, ada efek
  69,5 %, tanpa efek 65,1 %), v5k5 42 % (20-63 %), v8 48 % (23-70 %) -> v5k5 ~62 % dari patokan, v8 ~71 %. Catatan: cek
  `netral` (|z| < 0,25) tidak adil utk pola tanpa efek yg z nyatanya sendiri >= 0,25 (NH3<-sesi -0,32, TDS<-NaHCO3 0,27):
  nyata hanya 49 % di cek ini (NH3<-sesi 42 %). Bootstrap kultur memakai 14 kultur yg sama -> patokan cenderung optimistis.
  Excel: `outputs/excels/evaluasi_sintetis_pola_dosis_2026-11-29_v2.xlsx` lembar Kepatuhan_Pola.
- **Excel kepatuhan lengkap (29 Nov)** `python kepatuhan_pola_dosis.py --excel-saja` -> `outputs/excels/kepatuhan_pola_dosis_2026-11-29_v2_lengkap.xlsx`
  (dari CSV v2; file v2 tanpa lembar acuan disimpan). Lembar pertama `Pola_Acuan` = rincian analisis pola dosis nyata yg
  dipakai sbg acuan validasi: A cara analisis (teks), B 10 pola (status, durasi, bootstrap, nol P, z, luas; dari
  `durasi_*_satuan_nyata`), C kepekaan fase (`durasi_tss_do_ph_kepekaan`), D temuan pendukung (baris lembar Temuan
  `sebelum_sesudah_dosis_2026-11-26_fase`, `cek_asumsi_2026-11-27`, `lab_harian_2026-11-26`, `durasi_*_satuan_nyata`); lembar
  `Kurva_Acuan` = kurva per jam. Catatan: rentang bootstrap run `_satuan_nyata` sedikit beda dari run lama `durasi_tss_do_ph`
  (mis. pH<-NaHCO3 50 % 4-10 vs 4-6 j) krn urutan acak beda; durasi sama.
- **Halaman depan sederhana (29 Nov)** `python kepatuhan_pola_dosis.py --excel-saja` (akhiran bawaan kini `sederhana`) ->
  `outputs/excels/kepatuhan_pola_dosis_2026-11-29_v2_sederhana.xlsx`: lembar pertama `Efek_Dosis` = satu tabel dosis -> fitur
  (efek naik/turun/tidak ada, lama efek, besar efek di puncak dlm satuan asli = puncak median_efek_satuan jam 1..durasi,
  kultur searah di jam puncak, kekuatan bukti, keterangan 1 kalimat). Kekuatan bukti: kuat = durasi > 0 di ketiga jendela
  fase (+-1/2/3 h); sedang = 2 dari 3, atau lolos pembanding nol tanpa uji kepekaan (NH3); lemah = 1 dari 3; tidak ada =
  status tanpa efek. Hasil: pH<-NaHCO3 & pH<-sesi kuat; TSS & NH3<-molase sedang; DO lemah; NH3<-sesi, TDS, COD tidak ada.
  Puncak di tabel = kurva median nyata (belum dihaluskan/dikurangi v5k5), jadi lebih besar dari puncak kernel v8.

## Contoh data efek dosis: nyata vs v5k5 vs v8 (`contoh_efek_dosis.py`, 29 Nov)
- -> `outputs/excels/contoh_efek_dosis_2026-11-29_v2.xlsx` (+ CSV). Per pola utama (pH<-NaHCO3, NH3<-molase, TSS<-sesi)
  1 kejadian contoh = yg rata2 z jam 1..durasi paling dekat median semua kejadian (tipikal, bukan terbaik): K5 / K4 / K6.
  Deret 15 mnt -12..+24 j utk nyata, v5k5 (`scale2000_v5k5_dimuat`) & v8 (model m0 ronde v0) + rata2 1 jam, pembanding
  tanpa dosis (cara 1: jam kalender +-1 j dlm 7 hari sebelum, jendela bebas dosis, >= 2 pembanding; tanpa koreksi cuaca &
  placebo), efek vs pembanding, v8 - v5k5 (= kernel). Grafik: data vs pembanding nyata; efek vs pembanding 3 sumber.
- Pelajaran: perubahan mentah sesudah - sebelum ketiga contoh berlawanan arah pola (pH -0,004, NH3 +0,80, TSS -3,9) krn
  tren alami; vs pembanding NH3 -1,55 & TSS +25 searah pola, pH -0,04 masih berlawanan (z analisis +0,15 krn analisis juga
  mengurangi median placebo fase & koreksi cuaca). Satu contoh tidak cukup utk membaca efek; kernel v8 di contoh kecil
  (pH +0,003, NH3 -0,29, TSS +12) dibanding derau. v1 (`contoh_efek_dosis_2026-11-29.*`, tanpa pembanding) jangan dipakai.

## Contoh data nyata di sekitar dosis besar, semua fitur (`contoh_data_nyata_dosis.py`, 29 Nov)
- -> `outputs/excels/contoh_data_nyata_dosis_2026-11-29.xlsx`: sesi volume log pompa terbesar (>= 24 j data sebelum, satu
  sesi sekali): molase K1 hari 12 (280 mL + NaHCO3 280), molase K10 hari 6,8 (73 mL + NaHCO3 64 + alga 94; 42 bin dosis lain
  di jendela), NaHCO3 K8 hari 11 (557 mL + molase 263), alga K1 hari 5 (250 mL + NaHCO3 160). Perubahan mentah rata2 jam
  1-6 sesudah - 1 j sebelum (lembar Daftar): COD K1 -12, K10 -100 mg/L (molase besar, fisika: naik); TDS K8 -51 sesudah
  557 mL NaHCO3 (fisika: naik); TSS K1 -20 sesudah 250 mL alga (fisika: naik); TSS K1 +204 sesudah molase. Arah banyak yg
  berlawanan harapan fisika -> mendukung temuan 5 Nov (COD/DO/TDS K1-9 = interpolasi lab) & log pompa diragukan.
- **Alasan fitur belum dipakai sbg justifikasi (29 Nov)** `--excel-saja --akhiran sederhana_v2` ->
  `outputs/excels/kepatuhan_pola_dosis_2026-11-29_v2_sederhana_v2.xlsx`, lembar `Efek_Dosis` di bawah tabel efek
  (`alasan_tidak_dipakai`): COD/BOD/TOC, TDS, DO, NH3<-sesi tanpa molase (tidak dipakai) & cuaca (kontrol negatif). Kolom:
  harapan fisika, yg terlihat di data (angka dari `contoh_data_nyata_dosis_2026-11-29_Daftar.csv`, `durasi_*_satuan_nyata`,
  `cek_asumsi_2026-11-27_Temuan.csv`), alasan (K1-9 COD/DO/TDS = interpolasi lab, log pompa diragukan, stok tidak diketahui,
  aerator selalu nyala, dosis bersamaan), data yg dibutuhkan.

## Rincian per kultivasi pola dosis data nyata (`rincian_kultur_pola_dosis.py`, 29 Nov)
- Efek per kejadian = `kepatuhan_pola_dosis.efek_nyata()` (dicek: durasi/z/luas = CSV run nyata). Per pola x kultur: z rata2
  jam 1..durasi (dikali arah), searah / jelas (>= 0,25) / berlawanan, durasi 1 kultur; LOCO keluarkan 1 kultur (nol 300x).
- Hanya 11 kultur punya kejadian ber-pembanding (K1, K4-K10, K12-K14). pH <- NaHCO3 paling kokoh: 9/11 searah, 7 jelas,
  LOCO 11/11. DO paling rapuh: LOCO 4/11 (hilang bila salah satu dari 7 kultur dikeluarkan). TSS LOCO 8/11, NH3 <- molase 7/11.
- Keluaran: `outputs/rincian_kultur_pola_dosis_2026-11-29_{Ringkasan,Per_kultur,LOCO}.csv` (+ `_log.txt`),
  `outputs/excels/rincian_kultur_pola_dosis_2026-11-29.xlsx` (Ringkasan, Matriks berwarna pola x kultur, Per_kultur, LOCO, Penjelasan).
- **Kultur yg gugur (cek pH jam 1, 29 Nov)**: K2 = 1 kejadian, 0 dgn pembanding cara 1; K11 = 155 kejadian, 79 dgn pembanding,
  tetapi placebo hanya 16 (dosis di 44 % jam) -> tidak pernah >= 10 placebo dlm +-2 hari; K16 = 25 kejadian, 0 dgn pembanding
  (dosis di jam kalender tetap, jendela jam sama hari sebelumnya selalu ada dosis). Tipis: K14 3 kejadian (dosis di 76 % jam,
  placebo 44 -> z ekstrem), K12 3 dari 50.
  **Koreksi 30 Nov** (`rincian_kultur_pola_dosis.py --kultur`, syarat dihitung persis spt analisis): K11 gugur krn koreksi
  cuaca butuh >= 20 placebo per kultur (punya 16), bukan krn syarat +-2 hari; K16 BUKAN jadwal jam tetap: 25 dosisnya semua di
  hari 0,1-2,1 kultivasi tiap 2 jam -> jam sama di hari sebelumnya juga berisi dosis / belum ada data; K2: satu-satunya dosis
  0,5 jam sesudah kultivasi mulai. Tipis (<= 3 kejadian lolos): K1, K4, K12, K14.
- **Lembar alasan kultur (30 Nov)** `python rincian_kultur_pola_dosis.py --kultur` -> `outputs/rincian_kultur_pola_dosis_2026-11-29_Kultur.csv`
  (+ `_v2_log.txt`), `outputs/excels/rincian_kultur_pola_dosis_2026-11-29_v2.xlsx` (= v1 + lembar `Kultur_dipakai`: 14 kultur,
  jumlah kejadian yg lolos tiap syarat berurutan, % jam berisi dosis, hari dosis pertama-terakhir, selang, keterangan;
  cek otomatis: kultur yg lolos = kultur di Per_kultur).
- **Rencana lanjutan (disimpan, belum dikerjakan)**: analisis K2/K11/K16 tanpa pembanding sebelum dosis = arah MENTAH sesudah
  dosis. Wajib dipisah dari tren alami: (a) K16 dosis rapat di 2 hari pertama -> arah tercampur fase awal & siklus harian; pakai
  pembanding jam sama di hari LAIN mana pun (sesudah dosis juga) atau model harian per kultur; (b) K11 placebo seluruh
  kultivasi + koreksi tren fase (risiko bias fase 26 Nov); (c) K2 1 kejadian = studi kasus, bukan uji. Dilaporkan terpisah
  dari acuan 11 kultur (jangan digabung ke patokan 68 %).

## Deck progres pola dosis & v8 (29 Nov)
- `Progres_Pola_Dosis_v8_2026-11-29.pptx` (root KP-Mikroalga, 21 slide): evaluasi ML v5k5 -> analisis pola dosis nyata ->
  kepatuhan v5k5 & data nyata -> generator v8 & evaluasinya -> kesimpulan/pertanyaan pembimbing.
- Bangun ulang dari `deck_build/`: `python mk_data_progres_dosis.py` (semua angka dari `outputs/*.csv`, lewat
  `buat_excel_evaluasi_dosis_v8.muat_semua` & `kepatuhan_pola_dosis`) -> `data_progres_dosis_2026-11-29.json`, lalu
  `NODE_PATH=node_modules PPTX_SKILL_DIR=<folder skill pptx> node build_progres_dosis.js` (menolak menimpa; tema diterapkan
  dgn `apply_theme.js` skill pptx).

## Rancangan hukum dosis untuk model fisika (30 Nov 2026, belum dijalankan)
- `../docs/RANCANGAN_HUKUM_DOSIS_ODE_2026-11-30.md`: menyesuaikan `hybrid_ode.py` dengan temuan pola dosis.
  - H1: lonjakan COD dari molase dikecilkan atau dibuang, karena data tidak menunjukkan efek.
  - H2: kolam karbon molase -> serapan NH3 tertunda.
  - H3: modul pH dari NaHCO3.
  - Evaluasi LOCO tidak melingkar (E1–E5). Langkah 0: cek bentuk kurva NH3 sampai 48 jam.
  - Pelaksanaan menunggu persetujuan.

## Rancangan validasi kernel dosis v8 (30 Nov 2026, belum dijalankan)
- `../docs/RANCANGAN_VALIDASI_KERNEL_DOSIS_2026-11-30.md`:
  - U0: koreksi rata-rata pengali pH (0,74 -> 1; v8b, flag `TIMEVAE_DOSIS_RATA1`).
  - U1: uji pemulihan efek tanam di data nyata & sintetis (kepekaan alat ukur).
  - U2: LOCO prediktif kernel di kultur baru (tidak melingkar; didahulukan).
  - U3: estimasi ulang kernel di uji tanam.
  - U4: usulan percobaan lab terkendali.
  - Pelaksanaan menunggu persetujuan.

## Paket data deck progres "UTAMA (2).pptx" (30 Nov 2026)
- `python buat_paket_progres.py` (menolak menimpa) -> `../Data_Progres_Pola_Dosis_2026-11-30.zip` (14,7 MB, 90 file).
  - Isi: file sumber tiap slide, disalin apa adanya (folder 1-5).
  - Data nyata 15 mnt 14 kultur dari `load_cultures` (folder 6).
  - Sintetis v5k5 (`scale2000_v5k5_dimuat`) & v8: ronde v0 x model m0-m4 = set "5 replikat" analisis pola dosis (folder 7).
  - `README_ISI.md` berisi peta slide -> file dan catatan koreksi deck (alasan K16 slide 9, TSTR slide 4, pengali pH slide 17).

## Rencana memakai v8 untuk prediksi treatment RLHF (30 Nov 2026, belum dijalankan)
- `../docs/RENCANA_V8_UNTUK_RLHF_2026-11-30.md`: berlaku jika v8 lolos U2.
  - Isi: aksi RLHF = sesi dosis (waktu & jenis, bukan volume); PETS dilatih nyata + v8.
  - Variasi jadwal dosis di sintetis; ketidakpastian kernel (p5-p95) dibawa ke ensemble PETS.
  - Bukti: LOCO sekitar dosis vs nyata saja & tebakan nol.

## Validasi kernel dosis v8, U2 LOCO prediktif (`validasi_kernel_dosis.py --loco`, 30 Nov)
- Data nyata saja, tanpa generator. Per kultur k: kernel `nyata(H)` + durasi D dihitung ulang TANPA k (bentuk tidak
  bocor), dibandingkan dgn efek nyata kultur k (jam 1..D semua kultur) dan tebakan nol. Pasangan pH<-NaHCO3, NH3<-molase,
  TSS<-sesi dosis. Wilcoxon satu sisi (unit = kultur) + Holm; arah (binomial); cakupan rentang pengali v8/v8b
  (faktor_atas & rasio_sint dari `kernel_dosis_2026-11-27_v2_Ringkasan`, semua kultur); NH3: Spearman volume sesi vs efek.
- Cek: kernel semua kultur = `kernel_dosis_2026-11-27_v2_Kernel` (selisih < 1e-9), durasi = Durasi.csv.
- Keluaran: `outputs/validasi_kernel_dosis_2026-11-30_U2_{ringkasan,per_kultur,kurva,volume_nh3,Penjelasan}.csv`,
  `_log.txt`, `outputs/excels/validasi_kernel_dosis_2026-11-30_U2.xlsx`.
- **Hasil U2 (30 Nov): v8 TIDAK lolos** di ketiga pasangan (angka dari `..._U2_ringkasan.csv`).
  - Kernel menang dari tebakan nol: pH 6/11, NH3 8/11, TSS 7/11; Wilcoxon p 0,52 / 0,38 / 0,32 (Holm 0,96).
  - Arah sama: pH 8/11, NH3 7/11, TSS 8/11 (binomial p 0,11-0,27). Cakupan rentang pengali v8: 18 / 0 / 36 %.
  - Kemenangan NH3 semu: di 5 fold durasi tanpa k jatuh ke 3 j sehingga prediksi hampir 0 (skill <= 0,05); di fold dgn
    durasi 10-15 j kernel kalah jauh. Durasi NH3 tanpa k berkisar 3-15 j = bentuk kernel tidak stabil.
  - Besar efek antar kultur jauh lebih beragam dari kernel (rasio luas nyata/prediksi pH -3,5..7,4).
  - Uji volume NH3 tidak bisa dinilai: hanya 2 kultur punya >= 4 sesi molase lengkap.
  - Sesuai rancangan, kernel tidak disetel ulang sesudah melihat hasil ini.

## Penyebab variasi efek dosis (`sebab_variasi_efek_dosis.py`, 30 Nov)
- Lanjutan U2, data nyata. Hipotesis ditetapkan sebelum melihat hasil (docstring): H1 pH sebelum dosis (penyangga),
  H2 NH3 sebelum & hari kultivasi, H3 rezim tumbuh vs menurun, H4 generasi alat; penjelas umum volume (log pompa,
  diragukan), dosis bersamaan, siang/malam, radiasi & suhu air sebelum.
- Unit hasil = kejadian (luas efek jam 1..D, sama dgn kernel/U2). A: Spearman dalam kultur (unit uji = kultur) + Holm.
  B: rezim/generasi, Mann-Whitney per kultur. C: LOCO per kejadian, Huber berbobot 1/n per kultur vs konstan (padanan
  kernel) & nol; kriteria sama dgn U2.
- Keluaran: `outputs/sebab_variasi_efek_dosis_2026-11-30_{loco_ringkasan,asosiasi,kelompok,loco_per_kultur,kejadian,
  Penjelasan}.csv`, `_log.txt`, `outputs/excels/sebab_variasi_efek_dosis_2026-11-30.xlsx`.
- **Hasil (30 Nov): tidak ada penjelas yg menebak besar efek lebih baik dari konstan** (angka di `..._loco_ringkasan.csv`).
  - Terbaik: pH sebelum dosis 6/11 kultur, TSS sebelum dosis 6/11; semua p_holm = 1. "Semua penjelas" jauh lebih buruk
    (overfit; pH menang 1/11).
  - Rezim & generasi: Mann-Whitney p 0,23-1,0.
  - Kendala utama: kejadian dgn jendela efek lengkap & pembanding bersih sedikit (pH 33, NH3 32, TSS 59; 1-11 per
    kultur). Asosiasi dalam kultur hanya bisa dihitung di 0-5 kultur (>= 5 kejadian), jadi tidak bisa diuji.

## Uji derau antar kultur (`uji_derau_antar_kultur.py`, 30 Nov)
- Apakah sebaran besar efek dosis antar kultur > yg diharapkan dari derau saja? Hasil per kejadian = luas efek jam 1..D
  (tabel sama dgn `sebab_variasi_efek_dosis`, dicek identik). Statistik: 1,4826 x MAD (utama) & SD median per kultur.
- Null: per kultur ambil n_k luas placebo acak (jumlah kejadian sama, kultur sama), 1000x -> P(S_null >= S_teramati) dan
  rasio teramati / median null. Asumsi: efek aditif, derau kejadian ~ derau placebo, kejadian saling bebas.
- Keluaran: `outputs/uji_derau_antar_kultur_2026-11-30_{ringkasan,per_kultur,null,Penjelasan}.csv`, `_log.txt`,
  `outputs/excels/uji_derau_antar_kultur_2026-11-30.xlsx`.
- **Hasil (30 Nov): sebaran antar kultur tidak lebih besar dari derau secara signifikan** (`..._ringkasan.csv`).
  - Rasio teramati/null (MAD): pH 1,72 (P 0,095), NH3 1,42 (P 0,20), TSS 1,10 (P 0,42). Dengan SD: pH P 0,17, NH3 P 0,14,
    TSS P 0,66. pH ada petunjuk lemah beda antar kultur.
  - Kultur berlawanan arah (pH K7, K9, K13; NH3 K4, K5, K12; TSS K1, K7, K13): semua |z thd placebo| < 1. Harapan jumlah
    berlawanan dari derau saja (efek bersama = median, SE = MAD placebo/sqrt n, dihitung di sesi dari `_per_kultur.csv`):
    pH 1,6 / NH3 2,4 / TSS 3,2 vs teramati 3 / 3 / 3. Kandidat beda nyata: NH3 K12 (P 0,02), pH K9 (P 0,09).

## Kernel berbobot presisi, efek acak (`uji_efek_acak_kernel.py`, 30 Nov) -- ANALISIS PASCA-HASIL
- Dirancang SESUDAH U2 gagal; rancangan dikunci sebelum dijalankan: DerSimonian-Laird per pasangan (y = rata2 luas
  kejadian per kultur, v = SD placebo^2 / n), LOCO mu tanpa k vs nol & median tanpa bobot, kriteria sama U2, cakupan
  PI 95 %. Tanpa varian lain. Dilaporkan sbg eksploratif, bukan validasi.
- Input: `sebab_variasi_efek_dosis_2026-11-30_kejadian.csv`, `uji_derau_antar_kultur_2026-11-30_per_kultur.csv`.
- Keluaran: `outputs/uji_efek_acak_kernel_2026-11-30_{ringkasan,loco_ringkasan,per_kultur,Penjelasan}.csv` + Excel.
- **Hasil (30 Nov, pasca-hasil)** (`..._ringkasan.csv`, `..._loco_ringkasan.csv`):
  - pH: mu 0,174 ± 0,103 (mu/SE 1,7), tau 0,29, I2 86 %, Q p < 0,001. Beda antar kultur NYATA, didorong K14 (1 kejadian,
    NaHCO3 166 mL, z 7,3 dari mu tanpa k) & K10 (1 kejadian, z 3,6), dan K5/K9 (7 kejadian, efek ≈ 0, z −2,8/−3,0).
    Uji derau berbasis median/MAD (P 0,095) tidak menangkapnya krn tahan pencilan.
  - NH3: mu −3,9 ± 2,7, tau 3,0, I2 13 %, Q p 0,32 = sejalan dgn derau. TSS: mu 47 ± 21 (mu/SE 2,2), I2 48 %, Q p 0,039.
  - LOCO vs nol: menang 6/11, 7/10, 6/11 (p_holm 0,84-1) -> tidak lolos. Vs median tanpa bobot (gaya U2): NH3 10/10
    (p_holm 0,005), TSS 11/11 (0,003), pH 6/11 (0,83). Cakupan PI 95 %: 90-91 % di ketiga pasangan.

## Langkah 1: prediksi gerak alami tanpa dosis (`prediksi_gerak_alami.py`, 30 Nov)
- Bisakah derau 1 kejadian diturunkan dgn pembanding yg lebih baik? Hanya jendela PLACEBO (efek dosis tidak diintip ->
  tidak melingkar). Acuan = luas efek_koreksi placebo cara 1 (derau di U2 & efek acak). Pembanding: cara 2 (tren 24 j),
  Ridge & HGB LOCO per kultur (lag 1-24 j, jam, hari, cuaca t0 & serentak, pembanding cara 1 & tren cara 2 sbg penjelas);
  galat dipusatkan fase +-2 h spt pipeline.
- Kriteria dikunci: median rasio MAD antar 11 kultur <= 0,70 dan Wilcoxon satu sisi p_holm <= 0,05 (unit = kultur).
- Keluaran: `outputs/prediksi_gerak_alami_2026-11-30_{ringkasan,per_kultur,Penjelasan}.csv`, `_log.txt` + Excel.
- **Hasil (30 Nov)** (`..._ringkasan.csv`, ukuran MAD):
  - **pH LOLOS**: Ridge rasio 0,63, HGB 0,55; derau turun di 10/11 kultur, p_holm 0,009.
  - NH3 (Ridge 1,07, HGB 1,26) dan TSS (1,51 / 1,35) tidak; cara 2 lebih buruk dari cara 1 di ketiganya (1,56-2,04).
  - Catatan: model memakai level pH t0 & lag (kembali ke rata-rata). Bila NaHCO3 diberi saat pH rendah, sebagian
    kenaikan alami yg ditebak model bisa ikut mengurangi efek dosis -> dicek di langkah 2.

## Langkah 2: efek pH <- NaHCO3 dgn pembanding model + K11/K16/K2 (`langkah2_ph_pembanding_model.py`, 30 Nov)
- Rancangan dikunci sebelum dijalankan (docstring). HGB gerak alami pH TANPA penjelas pembanding cara 1/2 (tidak ada di
  jendela dosis K11/K16), dilatih di jendela placebo semua kultur kecuali kultur uji. Cek 0 di placebo: median rasio MAD
  <= 0,70 (kalau gagal, skrip berhenti).
- A (11 kultur, pasca-hasil): 33 kejadian, efek acak DL + LOCO vs nol, kriteria sama U2; pH sebelum dosis vs placebo.
- B (K11, K16, uji baru): efek rangkaian dosis NaHCO3 (jendela berjarak >= 6 j), satu sisi > 0, null placebo sendiri &
  pool kultur lain (10000x). C (K2): studi kasus 1 kejadian.
- Keluaran: `outputs/langkah2_ph_pembanding_model_2026-11-30_{cek_placebo,A_ringkasan,A_loco,A_kejadian,B_C_ringkasan,
  B_C_jendela,Penjelasan}.csv`, `_log.txt` + Excel.
- **Hasil (30 Nov)**:
  - Cek 0 lolos: median rasio MAD 0,56 (model tanpa penjelas pembanding).
  - **A: efek pH <- NaHCO3 HILANG dgn pembanding model**: mu −0,011 ± 0,020 (pembanding lama median 0,132); tau 0,
    I2 0 % (lama 86 %); efek positif di 3/11 kultur (lama 6/11); LOCO vs nol 6/11, p 0,65.
  - pH sebelum dosis lebih rendah dari pH placebo (median 8,82 vs 8,99; 7/11 kultur). Tafsiran: NaHCO3 diberi saat pH
    rendah, lalu pH naik alami (kembali ke rata-rata) -> pembanding cara 1 menganggapnya efek dosis.
  - B (uji baru): K11 rata2 efek +0,004 (52 jendela, 25 positif; P null pool 0,49; P null sendiri 0,001 tidak dipakai
    krn placebo sendiri hanya 20 jendela); K16 −0,130 (9 jendela, 3 positif; z −2,0; fase awal hari 0-2).
    Tidak ada bukti efek rangkaian dosis.
  - C: K2 tidak ada jendela yg bisa dihitung.
  - Akibat: pola acuan "pH naik sesudah NaHCO3" (dasar kernel v8 pH & uji kesetiaan efek dosis) kemungkinan besar
    perancu gerak alami, bukan efek kausal.

## Excel bukti data acak (`bukti_data_acak.py`, 30 Nov)
- `outputs/excels/bukti_data_acak_2026-11-30.xlsx`: lembar Ringkasan + Cara_baca + 6 lembar sumber (dibaca dari CSV
  analisis 30 Nov) + uji baru autokorelasi/Ljung-Box perubahan per jam di jam tanpa dosis (`..._uji_keacakan{,_ringkasan}.csv`).
- Hasil Ljung-Box: tolak derau putih di hampir semua kultur (pH 13/13, NH3 11/13, TSS 13/13). Dengan ratusan jam, uji
  ini peka korelasi kecil -> baca besar rho: pH rho_1 0,48 / rho_6 0,56 (gerak berlanjut, bisa ditebak); NH3 rho_1 0,15,
  lainnya ~0; TSS rho_1 −0,08 (khas derau ukur). Jadi NH3/TSS hampir tanpa pola, tetapi BUKAN derau putih sempurna.

## Efek lampu & aerasi (`analisis_lampu_aerasi.py`, 4 Des)
- Cek data per menit: tidak ada cahaya matahari (`1_irradiance` = `solar_radiation` datar sepanjang hari, ikut lampu ->
  sensor di bawah lampu). "Aerator/lampu mati" 1-2 menit tiap 23:00 (K6-K8, K10-K12, K16, sebagian K9) = kedipan logger,
  jadi hasil saklar lama (`analisis_sebab_treatment.py`, K12/K16) memakai artefak. Perlakuan sungguhan: gelap + aerator
  mati 6 j (00-06) / 12 j (18-06) di K1, K4, K5 (K2 1 episode); aerator saja K1 & K9 (23 & 52 j); lampu saja K1 (1);
  langkah level PWM (24 naik, 20 turun; terpakai 17 di K10-K12, sisanya ada dosis di jendela).
- Ukuran ABA (laju selama mati vs rata2 laju sebelum & sesudah) + level, z thd placebo jam kalender sama tanpa
  dosis/mati/langkah PWM; sintetis v5k5_dimuat & v8 ronde v0 m0-m4 dgn kejadian sama. Rincian: docstring.
- Keluaran `outputs/lampu_aerasi_2026-12-04_{Temuan,Penjelasan,Inventaris,Kejadian_nyata,Ringkasan_nyata,Banding_sintetis,
  Ringkasan_sintetis,Kejadian_sintetis}.csv`, `_log.txt`, `outputs/excels/lampu_aerasi_2026-12-04.xlsx`.
- Hasil (angka di lembar Temuan): kontrol positif lolos -- gelap -> irradiance turun (level −2,27 W/m2, z −70, 22 kejadian,
  Holm < 1e-5). pH, NH3, DO, TSS: tidak ada efek di kelas mana pun (gelap pH laju z −0,37, level +0,015; NH3 level +0,35;
  DO K1-9 = interpolasi lab). Sintetis v5k5 = v8 (kernel dosis tidak menyentuh lampu/aerasi): irradiance turun saat gelap
  di 5/5 replikat (level z −23,5), pH/NH3/DO juga tanpa efek -> sama dgn nyata.

## Paket progres 4 Des (`buat_paket_progres_2026-12-04.py`)
- `../Data_Progres_Pola_Dosis_2026-12-04.zip` = isi zip 30 Nov (folder 1-7, diambil dari `buat_paket_progres.py`) +
  `8_analisis_lanjutan_30nov` (analisis 30 Nov sesudah zip lama) + `9_lampu_aerasi`. README_ISI.md diberi bagian tambahan.

## Monod-TimeVAE langkah 1 (`monod_tren.py`, 6 Des)
- Rencana: `../docs/RENCANA_MONOD_TIMEVAE_2026-12-06.md` (dari masukan pembimbing 6 Des, `../docs/MASUKAN_PEMBIMBING_2026-12-06.md`).
- Monod (X = TSS, S = COD terurai, + fraksi COD inert) dipasang ke rata2 harian 14 kultur per kelompok pola, LOCO, vs
  tren median v5k5. Keluaran `outputs/monod_tren_2026-12-06_{parameter,per_kultur,ringkasan,kurva}.csv`, `_log.txt`,
  `outputs/excels/monod_tren_2026-12-06.xlsx`.
- Hasil (lembar ringkasan, nRMSE = RMSE harian / sd harian): COD Monod LOCO 0,56 vs median 0,58 (setara); TSS 1,17 vs
  0,91 (lebih buruk); Monod per kultur COD 0,28 / TSS 0,67. Parameter banyak menempel di batas (tidak teridentifikasi;
  Ks 20000 = orde-1). Langkah 2: bandingkan bentuk lebih sederhana (lihat rencana).

## Monod-TimeVAE langkah 2 (`monod_tren_v2.py`, 6 Des)
- Bentuk dibandingkan (LOCO, ukuran sama dgn langkah 1): a Monod penuh, b COD orde-1 (TSS tren median), c Monod Ks tetap
  20 mg COD/L (heterotrof ASM1, Henze dkk. 2000 IWA STR No. 9) + kopling TSS, d COD orde-1 + TSS logistik (pulih) /
  peluruhan (tidak pulih). Juga dipasang per kultur (sebaran parameter) + identifiabilitas (di batas, SE Jacobian).
- Keluaran `outputs/monod_tren_v2_2026-12-06_{parameter,identifikasi,per_kultur,ringkasan,kurva}.csv`, `_log.txt`,
  `outputs/excels/monod_tren_v2_2026-12-06.xlsx`.
- Hasil (lembar ringkasan/identifikasi; tabel di `../docs/RENCANA_MONOD_TIMEVAE_2026-12-06.md` langkah 2): COD orde-1
  nRMSE 0,55 vs median 0,58 (6/14 kultur lebih baik), k & f_inert tidak pernah di batas -> DIPILIH (setara, bukan lebih
  baik; per kelompok sedikit lebih buruk). Ks 20 (orde-0) lebih buruk 0,64. TSS logistik tidak teridentifikasi (q di
  batas 100 %); peluruhan tidak pulih teridentifikasi tetapi hanya 3/7 kultur membaik -> TSS tetap median.

## Prediksi treatment definisi B (`prediksi_treatment_b.py`, 6 Des)
- Arah pembimbing 6 Des: sensor -> 5 treatment, 5 model ML, metrik RMSE/MSE/MAE/R2/MAPE/AUC/ROC, nyata vs nyata + sintetis.
  Definisi B = "dosis apa yg baru diberikan di t?" (keputusan pengguna 6 Des; rancangan di docstring & `../docs/
  RENCANA_MONOD_TIMEVAE_2026-12-06.md` langkah 5). Unit = bin 15 mnt; input = 12 sensor, jendela t-1 j..t+6 j (acuan s[t-1]
  + selisih), TANPA kolom aksi; LOCO 14 kultur, uji hanya nyata; latih nyata vs nyata + v5k5 vs nyata + v8 (cache per fold
  `outputs/loco_gen_gen_{v5k5,v8}[_sS]`, generator & kernel tanpa kultur uji, ronde v0 ~ 1:1, 5 seed). Model: Linear/
  Logistic, Ridge, BayesianRidge/GaussianNB, XGBoost, LightGBM (bawaan; lightgbm 4.7.0 dipasang 6 Des). Varian fitur:
  lengkap, tanpa_irradiance (cek bocor lampu), sebelum_saja (KONTROL: hanya s[t-1] & s[t-4]-s[t-1], tanpa jejak sesudah).
- Dijalankan 4 bagian paralel (`--tag bagianN --tanpa-ringkasan`, log `alat/log/prediksi_treatment_b_bagianN.log`, ~80 mnt)
  lalu `--gabung bagian1..4`. Keluaran `outputs/prediksi_treatment_b_2026-12-06_{per_fold,info_fold,ringkasan,banding,roc,
  _log.txt}` (bagian: `_bagian{1..4}_{per_fold,roc_per_fold,info_fold,data}.csv`). `_uji_k4_*` = uji 1 fold awal (2 varian).
- Hasil (lembar ringkasan/banding):
  - Data nyata saja: deteksi dosis lemah. Median AUC NaHCO3 0,42-0,52 (= acak), molase terbaik 0,66 (linear), alga 0,67
    (ridge), sesi 0,58; PR-AUC hanya sedikit di atas prevalensi (molase 0,041 vs 0,016).
  - Kontrol sebelum_saja hampir sama (molase linear 0,65, alga ridge 0,61) -> sinyal lemah itu sebagian besar dari
    KONDISI sebelum dosis (fase/kultur), bukan dari jejak dosis di sensor. Sejalan dgn temuan efek dosis kecil (26-30 Nov).
  - Lampu/aerasi mati: hanya 4-5 fold punya kejadian; lampu_mati XGB 0,77 lengkap / 0,81 tanpa irradiance / 0,89
    sebelum_saja -> status gelap bertahan berjam-jam, jadi "terdeteksi" dari kondisi sebelum t (bukan deteksi perlakuan).
  - Sesudah sintesis (AUC): tidak ada perbaikan bermakna di varian lengkap (v5k5 vs nyata 153/305 pasangan fold lebih baik,
    min p_holm 0,76; v8 vs nyata 150/305, 0,88); selisih median <= 0,04.
  - v8 vs v5k5 (uji tidak melingkar kernel): sama (166/305, selisih median ~0,000, min p_holm 0,20) -> kernel dosis tidak
    membantu mendeteksi dosis di kultur nyata baru; v8 tetap eksploratif (sejalan U2 30 Nov).
  - Regresi volume / level: SEMUA model lebih buruk dari tebakan nol/median (R2 negatif; mis. alga RMSE ridge 1,42 vs
    tebakan 1,20); MAPE dosis 92-100 %. Sintetis menurunkan RMSE linear/ridge/bayes secara bermakna (alga, molase, NaHCO3,
    12-13/14 fold, Holm < 0,05) tetapi tetap di atas tebakan nol -> efek pengecilan prediksi (regularisasi), bukan sinyal.

## Monod-TimeVAE langkah 3: opsi tren COD orde-1 (`timevae_similar.py`, 6 Des)
- Env `TIMEVAE_TREN=orde1`: kolom COD tren median kelompok diganti orde-1 per kultur COD0*(f + (1-f) exp(-k t))
  (langkah 2); residual TimeVAE COD = nyata - orde-1 kultur sendiri; saat membangkitkan (k, f) dari kultur latih acak
  sekelompok + jitter log k N(0; 0,1) (RNG terpisah), COD0 kultur acuan; parameter terpakai di `ctx.tren_log`.
  Default mati -> v5k5 tidak berubah (dicek: keluaran `--quick` identik bit per bit).
- Uji asap orde1 `--quick`: 0 NaN, filter fisika tanpa penolakan, COD turun eksponensial. Rincian:
  `../docs/RENCANA_MONOD_TIMEVAE_2026-12-06.md` langkah 3. Belum ada keluaran di `outputs/` (langkah 4 menunggu persetujuan).

## Cadangan "v8 + filter fisika Monod" (`filter_monod.py`, 6 Des)
- Keputusan pengguna 6 Des: bila Monod-TimeVAE kurang bagus (tidak lebih baik dari v8), pakai TimeVAE v8 + filter fisika
  Monod. `filter_monod.saring(t, latih_ids)`: per run sintetis dipasang COD orde-1 (rata2 harian, hari = baris // 96);
  run dibuang bila k di luar [min, max] k kultur NYATA LATIH fold itu, f_inert > maks, atau nRMSE orde-1 > maks
  (pita tanpa kultur uji -> tidak bocor). Tidak membangkitkan ulang: memakai cache `outputs/loco_gen_gen_v8[_sS]`.
- `prediksi_treatment_b.py --gen v8fm` (+ banding v8fm vs nyata / v8 / monod); bawaan skrip tidak berubah.
  Cek awal (seed 0): fold K4 lolos 11/13 run (dibuang sintetis K1 k = 5,00 di batas, K11 k = 1,14 > maks 1,09).
  Belum dijalankan penuh (menunggu hasil Monod-TimeVAE).

## Draf paper & deck progres 6 Des
- `../docs/paper/buat_bab12_paper.py` -> `../docs/paper/Monod-TimeVAE_BAB1-2_2026-12-06.docx`: BAB I (Introduction)
  & II (Related Work), bahasa Inggris, template IEEE `../conference-template-letter (1).docx` (tidak diubah), 35 rujukan
  IEEE dari `../docs/PUSTAKA_REFERENSI_2026-12-06.md`; 10 rujukan di luar Referensi/ (ASM1, TimeVAE, XGBoost, LightGBM,
  VAR, SDV, VAE, TimeGAN, DDPM, RCGAN) perlu dicek. Prevalensi dosis & lama kultur dibaca dari
  `outputs/prediksi_treatment_b_2026-12-06_bagian1_data.csv`.
- `../deck_build/mk_data_progres_monod.py` (angka dari CSV -> json) + `../deck_build/build_progres_monod.js` (bagian deck,
  tema = deck pola dosis); disisipkan ke salinan `UTAMA (2).pptx` sesudah hasil langkah 4.

## Monod-TimeVAE langkah 4: LOCO ML 5 seed (6 Des)
- `ml_loco.py` dgn `TIMEVAE_TREN=orde1`, tag `gen_monod[_sS]` (cache `outputs/loco_gen_gen_monod[_sS]`), log
  `alat/log/monod_loco_s{0..4}.log`; audit kebocoran 0 di kelima seed. Gabungan 5 seed (hanya lengan gen, tanpa tstr):
  `python -c "from loco_gabung_seed import gabung_ml; gabung_ml('gen_monod')"`.
- `banding_loco_gen.py --a monod --b v8`: banding langsung dua generator per (model, fold, fitur) memakai
  `ml_loco._summarise` (v8 = "base"). Hasil: 0 dari 36 sel bermakna ke arah mana pun -> Monod-TimeVAE setara v8 di RMSE.
- Prediksi treatment Monod: `prediksi_treatment_b.py --gen monod --tanpa-nyata` 4 bagian (log
  `alat/log/prediksi_treatment_b_monod_bagian*.log`) + `--gabung ... --tag dengan_monod`. Monod vs v8: AUC 0/30 sel
  bermakna -> tidak lebih baik -> cadangan v8fm dijalankan (log `alat/log/prediksi_treatment_b_v8fm_bagian*.log`).
- Cadangan v8fm dijalankan penuh (4 bagian, `--gen v8fm --tanpa-nyata`, tag `v8fm_bagianN`) + `--gabung bagian1..4
  monod_bagian1..4 v8fm_bagian1..4 --tag dengan_v8fm`. Filter membuang 0-2 dari 13 run per fold/seed (terutama sintetis K1
  k tinggi, K5 f sedikit > maks). Hasil (varian lengkap, 30 sel): v8fm vs v8 AUC 0 bermakna; RMSE 3 sel bermakna LEBIH
  BURUK (regresi volume alga, model linear, +0,007-0,009 mL/bin: sintetis lebih sedikit -> tarikan ke nol berkurang).
  v8fm vs nyata AUC 0 bermakna. Kesimpulan: kedua jalur Monod setara v8.
- Deck: `../deck_build/data_progres_monod_2026-12-06.json` + `bagian_progres_monod_2026-12-06.pptx` disisipkan
  (PowerPoint COM `InsertFromFile` + `Designs.Load` supaya footer bagian baru tetap) ke salinan
  `../UTAMA_Progres_2026-12-06.pptx` (slide 22-31; `UTAMA (2).pptx` tidak diubah).

## Kualitas data Monod-TimeVAE vs v8 vs v5k5 (`kualitas_monod.py`, 7 Des)
- Distribusi: `loco_distribusi.py --tag gen_monod[_sS]` (TIMEVAE_PAKAI_K5=1, 14 fold) + `loco_gabung_seed.gabung_dist('gen_monod')`.
  KS sintetis vs kultur uji, banding berpasangan per fitur (Wilcoxon + Holm): monod vs v8 / v5k5 0 dari 12 fitur bermakna
  (median KS COD 0,315 vs 0,277, tidak bermakna). v8 vs v5k5 juga 0.
- Fisika COD (tiap run dipasang orde-1, pita = kultur nyata latih fold itu): lolos pita monod 86,4% vs v8 90,5% vs v5k5
  90,5% (monod lebih rendah bermakna, 49 dari 70 pasangan fold x seed). Penyebab: jitter k (sd 0,1 log) membuat run sedikit
  keluar min/maks k nyata, tersebar di semua kultur; kegagalan v8/v5k5 terkumpul di sintetis K1 & K5 (bentuk salah).
  nRMSE orde-1 > maks: monod 0,2% vs v5k5 2,5% (bentuk kurva monod paling pas). COD turun: 100% di ketiganya.
  Diagnosis dihitung dari `outputs/kualitas_monod_2026-12-07_fisika_per_run.csv`.
- Deck 7 Des: `../deck_build/mk_data_progres_monod.py` & `build_progres_monod.js` kini menulis versi `_2026-12-07`
  (+ slide kualitas data dari `kualitas_monod_2026-12-07_*.csv`, keputusan generator utama) -> disisipkan ke salinan
  `../UTAMA_Progres_2026-12-07.pptx` (slide 22-32). Versi 6 Des (`_2026-12-06`, `UTAMA_Progres_2026-12-06.pptx`) tetap ada.

## Malam 7 Des (pengguna tidur; urutan disetujui: Cara A -> kurva belajar -> 5 pembanding seed 0)
- **Cara A** (`timevae_similar.py`, env baru `TIMEVAE_TREN_KLIP=1`, bawaan mati): sesudah jitter, k orde-1 dipotong ke
  [min, maks] k kultur latih fold itu. Uji fold K1 seed 0 (`outputs/uji_klip_2026-12-07/`): lolos pita 31/39 -> 35/39.
  Generate ulang LOCO 5 seed: `ml_loco.py --tag gen_monodk[_sS] --gen-seed S` dgn TIMEVAE_TREN=orde1 TIMEVAE_TREN_KLIP=1
  (log `alat/log/monodk_loco_s*.log`; fold K1 seed 0 disalin dari uji, pengaturan sama).
- `prediksi_treatment_b.py`: `muat_sintetis` dipecah -> `sampel_transisi(t)` (dipakai ulang; keluaran dicek identik utk
  monod & v8fm fold K4); `GEN_SEMUA` + `monodk` + `PEMBANDING` (var, copula, timevae_polos, timegan, difusi) dan pasangan
  banding baru. Bawaan tidak berubah.
- `kurva_belajar.py`: prediksi treatment B dgn n = 3 / 6 / 13 kultur nyata latih (acak berlapis PULIH/TIDAK_PULIH, 2
  ulangan), nyata vs nyata + Monod-TimeVAE (monodk) yg DILATIH ULANG hanya dgn subset itu (cache
  `outputs/kurva_belajar_2026-12-07_gen/`); n = 13 memakai `loco_gen_gen_monodk`. Semua 14 kultur tetap kultur uji.
- `generator_pembanding.py --gen {var,copula,timevae_polos,timegan,difusi} --seed 0`: memanggil algoritma
  `../generative_baseline/src/baselines` apa adanya; adaptor 15 menit (detrend median harian + skala robust dari kultur
  latih fold, kondisi = 5 aksi + hari_ke, W 96 / stride 24, aksi disalin dari kultur asal, nilai dipotong ke min-maks nyata
  latih). Cache `outputs/loco_gen_gen_<g>/` (format ml_loco, 3 ronde). Log `alat/log/pembanding_<g>.log`; LOCO ML
  `alat/log/pembanding_loco_<g>.log`.
- `kualitas_pembanding.py` (seed 0; acuan bawaan monodk, sementara `--acuan monod --tag acuan_monod`): uji kualitas yg sama
  dgn kualitas_monod.py utk monod/v8/v5k5 + 5 pembanding, + keragaman (sd log k antar run per fold / sd antar 14 kultur nyata).
  Hasil acuan monod: lolos pita monod 88,3%, v8/v5k5 87,4%, VAR 96,5%, copula 93,0%, TimeVAE polos 97,4%, TimeGAN 98,4%,
  difusi 100%; TAPI keragaman k: monod 93%, v8/v5k5 116%, VAR 51%, copula 68%, TimeVAE polos/TimeGAN 48%, difusi 5%
  -> pembanding lolos krn seragam (mengikuti tren median). KS: 0-1 dari 12 fitur beda bermakna vs monod (difusi 1).
  `loco_distribusi.py --tag gen_<pembanding>` (seed 0) sudah dijalankan.
- Deck alur baru (permintaan pengguna 7 Des: fokus generator + kemiripan dgn data nyata, akurasi prediksi = uji kegunaan):
  `../deck_build/mk_data_progres_alur.py --versi a` + `build_progres_alur.js a` -> `bagian_progres_alur_2026-12-07a.pptx`
  disisipkan ke salinan `../UTAMA_Progres_2026-12-07_alur.pptx` (slide 22-33). Bagian yg run-nya belum selesai = "menyusul";
  versi berikut (b, ...) dibangun ulang sesudah monodk, 5 pembanding di prediksi/LOCO, dan kurva belajar selesai.
- **Monod-TimeVAE k dipotong (monodk) selesai** (5 seed x 14 fold, audit bocor 0): `gabung_ml('gen_monodk')`,
  `banding_loco_gen.py --a monodk --b monod|v8`, `loco_distribusi.py --tag gen_monodk[_sS]` + `gabung_dist`.
  LOCO soft-sensor 5 seed vs nyata 1/36 bermakna lebih baik, 0 lebih buruk; vs monod 0/36; vs v8 0/36.
  `kualitas_pembanding.py` (acuan monodk, tanpa tag): lolos pita monodk 91,0% (monod 88,3%, v8/v5k5 87,4%), keragaman 92%.
- Pembanding LOCO soft-sensor seed 0 (VAR, copula selesai): VAR 16/36 sel bermakna lebih baik vs nyata, copula 9/36
  (hanya model pohon; terbesar di sensor cuaca + NH3; COD/BOD/TOC ~1-1,5%). Dugaan: sintetis halus/seragam = peredam
  derau, bukan lebih mirip kultur nyata (keragaman VAR 51%).
- TSTR 15 menit (latih sintetis saja, uji nyata): `ml_loco.py --latih sintetis --tag tstr_<g>` utk monodk + 5 pembanding
  (cache disalin `loco_gen_gen_<g>` -> `loco_gen_tstr_<g>`, spt tstr_v5k5/v8). Log `alat/log/tstr_<g>.log`.
- Prediksi treatment monodk 4 bagian (tag `monodk_bagianN`) & `kurva_belajar.py --tag bagianN` diluncurkan.
- **Validasi pola dosis tanpa latih ulang**: `rakit_replikat_loco.py --gen <g> --seeds ...` merakit replikat 14 kultur
  ber-timestamp dari cache LOCO (kultur j dari fold berikutnya != j, ronde v0; aksi dicek = nyata; log `_log.csv`)
  -> `outputs/replikat_loco_<g>/synth_scale2000_m<s>_filtered.csv`; lalu `durasi_tss_do_ph.py --sumber sintetis
  --sint-dir outputs/replikat_loco_monodk --model m --tag {tss_do_ph,nh3_tds_cod}_satuan_monodk_m<m>` (nh3: `--fitur nh3
  tds cod --h-maks 72`). `kepatuhan_pola_dosis.py` opsi baru `--tag` (keluaran `<PRE>_<tag>_*`, bawaan tetap v2) &
  `--replikat` (bawaan 0-4). Catatan: tiap kultur sintetis dari model LOCO 13 kultur (termasuk kultur itu), replikat lama
  v5k5/v8 dari model 14 kultur.
- **Hasil kepatuhan pola dosis Monod-TimeVAE** (`kepatuhan_pola_dosis.py --versi monodk v5k5 v8 --nyata-boot 0 --tag monodk`
  -> `outputs/kepatuhan_pola_dosis_2026-11-29_v2_monodk_*` + excel): akurasi total monodk 52,7% (replikat 43-63%) vs v5k5
  42,0% vs v8 48,0% (melingkar); patokan nyata 68% (v2 lama). Ada efek 37% (v5k5 31, v8 42), tanpa efek 84% (64, 60);
  durasi 40% (16, 20), netral 84% (56, 56). Efek COD palsu v5k5 hilang: COD<-sesi 100% (v5k5 30%), COD<-molase 80% (60%).
  Lemah: TSS<-sesi 10% (v5k5 20, v8 35), DO<-sesi 25%.
- Kepatuhan pola dosis seed 0 semua generator: `kepatuhan_pola_dosis.py --versi monodk v5k5 v8 var copula timevae_polos
  timegan difusi --replikat 0 --nyata-boot 0 --tag pembanding_m0`: monodk 46,7, v5k5 63,3, v8 60,0, VAR 30, copula 30,
  TimeVAE polos 46,7, TimeGAN 46,7, difusi 40 %. 1 replikat terlalu berfluktuasi (v5k5 20-63% antar replikat) -> belum
  bisa disimpulkan; banding sah = 5 replikat (monodk 52,7 vs v5k5 42,0 vs v8 48,0).
- Deck versi b: `../deck_build/mk_data_progres_alur.py --versi b` (+ pola_dosis, rincian LOCO cuaca/kultur) +
  `build_progres_alur.js b` (+ slide validasi pola dosis, slide augmentasi soft-sensor) -> `../UTAMA_Progres_2026-12-07_alur_b.pptx`
  (slide 22-35). Versi a tetap ada (dibangun dgn kode sebelum penambahan ini).
- 7 Des (permintaan pengguna: deck jangan terlalu fokus COD): `kualitas_pembanding.py --keragaman-sensor` ->
  `outputs/kualitas_pembanding_2026-12-07_keragaman_sensor.csv` (sd rata2 sensor antar run / antar 14 kultur nyata, per fold,
  median). Median 12 sensor: monodk 88%, monod 89%, v8 87%, v5k5 86%, VAR 83%, TimeVAE polos 69%, copula 66%, TimeGAN
  55%, difusi 18% -> klaim alur b "hanya Monod yg keragamannya mendekati nyata" hanya benar utk laju COD (VAR 51%).
  `prediksi_treatment_b.py --gabung ... --seed-saja S` (opsi baru, bawaan tidak berubah). Deck (`build_progres_alur.js`,
  versi c nanti): slide model = TimeVAE 12 sensor + arah COD; kemiripan = KS 12 sensor vs kultur nyata lain; pola dosis =
  tabel 10 pola; pembanding = keragaman 12 sensor; slide "kenapa orde-1" ke lampiran.
- 7 Des: deck `UTAMA_Progres_2026-12-07_alur_b2.pptx` (35 slide; slide 22–35 dari `build_progres_alur.js b2`): alur b
  dengan fokus 12 sensor (lihat entri di atas); slide augmentasi soft-sensor: kolom keragaman 12 sensor, judul menyebut
  TimeVAE polos & Difusi memperburuk (6 & 13 sel bermakna lebih buruk). alur_b lama tidak diubah.
- 7 Des: `ml_loco_jendela.py` (baru): world model di jendela dosis. Sama dgn ml_loco (cache loco_gen_gen_<g>, rasio 1,
  random_state=k; "semua" cocok persis dgn ml_loco_per_fold_gen_monodk, dicek fold 4 Linear) + RMSE khusus transisi 0-6 j
  sesudah dosis NaHCO3/alga/molase + lengan tebakan nol. -> `outputs/ml_loco_jendela_2026-12-07_{per_fold,ringkasan}.csv`
  (monodk, v8, var). Alasan: "treatment prediction model" di judul = world model RLHF (dikonfirmasi pengguna 7 Des).
- 7 Des: evaluasi Monod-TimeVAE vs data nyata format slide v5k5 (29 Nov): `evaluate_hafalan.py --in
  outputs/replikat_loco_monodk/... --out-dir outputs/hafalan_monodk` (DCR 9,39-10,64x, 5/5 aman; dari 5 replikat x 14 kultur,
  tidak persis sebanding dgn v5k5 2.030 kultivasi), `banding_durasi_sintetis.py --versi monodk` ->
  `banding_durasi_nyata_vs_monodk_2026-11-27_*` (lama efek pH 2 j vs nyata 6; NH3/TSS/DO 0 j, luas berlawanan arah;
  COD<-molase luas 88% vs v5k5 318%), `evaluate_kualitas_sintetis.py --synth-glob outputs/replikat_loco_monodk/... --tag monodk`
  (pembeda; berjalan). Deck `UTAMA_Progres_2026-12-07_alur_b3.pptx` (39 slide; slide 26-29 baru: ringkasan uji vs nyata,
  per sensor, efek dosis, rincian kepatuhan). AUC pembeda & TSTR Monod masih "sedang".
- 7 Des: deck untuk DOSEN `UTAMA_Dosen_2026-12-07.pptx` (26 slide) = salinan `UTAMA (2).pptx` (judul slide 1 & footer
  layout diganti, slide 21 "tanya pembimbing" dihapus) + slide dari `deck_build/build_dosen.js b3` (latar belakang RLHF,
  alur & cara uji, lanjutan Monod-TimeVAE: model + hasil yg sudah selesai saja, kesimpulan). Catatan: k dipotong ke
  min-maks k kultur latih fold itu (timevae_similar.py baris ~642), bukan p10-p90.

## Paket progres 7 Des (`buat_paket_progres_2026-12-07.py`)
- `../Data_Progres_2026-12-07.zip` (5,3 MB, 24 file): README.md, 1_Deck (deck dosen + deck pembimbing b3), 2_Excel (01 pola
  dosis nyata, 02 efek dosis & kepatuhan v5k5/v8, 03 evaluasi v5k5 vs v8, 04 BARU `outputs/excels/evaluasi_monod_timevae_2026-12-07.xlsx`:
  Ringkasan, 5 pembanding, kemiripan & keragaman 12 sensor, pola dosis, efek dosis, world model per sensor, lampiran detektor
  dosis, tren COD, status uji), 3_Data (14 kultur nyata; 1 replikat m0 v5k5/v8/Monod). Zip lama tidak diubah.
- 7 Des: pembeda Monod-TimeVAE selesai (`kualitas_sintetis_monodk_*`): AUC 15 mnt 0,579 (v5k5 0,593, v8 0,567), per jam 0,673
  (v5k5 0,664, v8 0,653). Catatan: sintetis Monod = 5 replikat x 14 kultur, v5k5/v8 = 2.030 kultivasi -> tidak persis sebanding.
- 7 Des: `buat_paket_bukti_2026-12-07.py` -> `../Bukti_Progres_2026-12-07.zip` (20,6 MB, 117 file) utk deck final pengguna
  `UTAMA_2026-12-07.pptx` (= deck dosen, urutan kotak slide 24 diubah pengguna): folder bukti per slide, `00_Indeks_bukti.xlsx`
  (= `outputs/excels/indeks_bukti_progres_2026-12-07.xlsx`; angka kunci dihitung ulang dari CSV), Skrip/, Data/ (14 nyata,
  5 replikat v5k5/v8/Monod), 00_BACA_DULU.md (+ catatan: slide 11 alasan K16 salah; Ks batas pencarian; beda pembulatan).
- 7 Des: `ml_loco_jendela.py --gen monodk v8 var` selesai -> `outputs/ml_loco_jendela_2026-12-07_{per_fold,ringkasan}.csv`.
  Jendela 0-6 j setelah dosis, vs nyata (baik/buruk/sama): VAR 8/0/28 (HGB NH3 -17 %, TSS -9/-12 %), Monod 1/0/35, v8 0/0/36.
  Vs tebakan nol (kalah): nyata 12, v8 9, Monod 11, VAR 3 -> VAR menarik model ke arah tebakan nol (dugaan: efek
  regularisasi, bukan efek dosis). Kernel tidak dipasang ke generator (v8 tidak membantu di jendela dosis).
  Juga selesai: TSTR & augmentasi 5 pembanding seed 0 (`ml_loco_ringkasan_{gen,tstr}_<g>.csv`), kurva belajar
  (`kurva_belajar_2026-12-07_{ringkasan,banding}.csv`), prediksi treatment monodk (`prediksi_treatment_b_2026-12-06_dengan_monodk_*`).
- 7 Des: `analisis_dosis_respons.py` (sketsa pembimbing: X1-X3 dosis vs y1-y12, kurva vs menit per tingkat dosis, grid alga x
  molase) -> `outputs/analisis_dosis_respons_2026-12-07_{kejadian,korelasi,kurva_tingkat,grid}.csv`,
  `outputs/excels/analisis_dosis_respons_2026-12-07.xlsx`, `outputs/gambar_dosis_respons_2026-12-07/1-4_*.png`. 775 sesi dosis
  (84 bersih 2 j). Korelasi dalam kultur lemah (|median rho| <= 0,22); gabungan bermakna (Holm) hanya alga-pH -0,27 dan
  NaHCO3-NH3 -0,23 (terpengaruh beda skala volume antar kultur). Grid 3x3 tidak seimbang: alga & molase berdosis volume sama.

## 7 Des (malam): 5 seed VAR & Copula, uji campuran, pola waktu, kualitas 8 generator, deck versi c
- **5 seed VAR & Copula** (`alat/run_pembanding_5seed_2026-12-07.sh`: `generator_pembanding.py --gen {var,copula} --seed 1..4`
  -> `ml_loco.py --tag gen_<g>_s<k>`; audit bocor 0 di 8 run). Gabung 5 seed `loco_gabung_seed.gabung_ml('gen_<g>', tol=1e-5)`
  (opsi baru `tol`, bawaan 1e-9 tetap; RMSE_base Linear beda <= 5e-6 antar seed krn pembulatan BLAS) ->
  `ml_loco_{per_fold,ringkasan}_gen_{var,copula}_5seed.csv`, `ml_loco_antar_seed_gen_{var,copula}.csv`;
  `banding_loco_gen.py --a {var,copula} --b monodk`. Hasil vs nyata (baik/buruk/sama dari 36): **VAR 16/0/20** (15 sel
  bermakna di >= 4 seed, 9 di 5 seed), **Copula 7/1/28** (RF BOD +2,9 % lebih buruk), Monod 1/0/35. VAR vs Monod langsung:
  VAR lebih baik 18/36. Sel VAR: RF/HGB NH3 (-12/-24 %), radiasi (-27/-5 %), suhu udara, kelembapan, suhu air, DO, TDS,
  HGB TSS/pH; COD/BOD/TOC tidak.
- **`ml_loco_campur.py`** (baru): world model LOCO 5 seed, lengan nyata / +VAR / +Monod / +campur (50 % VAR + 50 % monodk,
  total rasio 1) x jendela semua & 0-6 j sesudah dosis + tebakan nol; seed digabung rata-rata geometrik; 3 proses paralel
  (`alat/run_campur_2026-12-07.sh`, --folds, lalu `--ringkas`). -> `ml_loco_campur_2026-12-07_{a,b,c}_per_fold.csv`,
  `ml_loco_campur_2026-12-07_{per_fold_gabung,ringkasan}.csv`. Hasil (baik/buruk/sama vs nyata): semua waktu VAR 16/0/20,
  campur 16/0/20, Monod 1/0/35; jendela dosis VAR 11/0/25 (5 sensor cuaca; NH3 -28 %, TSS, COD -1,8 %, TOC -1,6 % HGB),
  campur 7/0/29, Monod 1/0/35. Campur vs VAR: beda bermakna 1/72 sel. Kalah dari tebakan nol di jendela dosis: nyata 12,
  Monod 13, VAR 5, campur 7; VAR menang dari nol hanya di COD/BOD/TOC (~2 %, semua waktu). Tafsiran: perbaikan VAR
  terutama efek regularisasi (sensor cuaca tidak dipengaruhi dosis ikut membaik; NH3/TSS tetap kalah dari tebakan nol).
- **`uji_temporal_pembanding.py`** (baru): autokorelasi perubahan per jam lag 1/6/12/24 + Ljung-Box Q(24), 12 sensor x
  14 kultur, replikat LOCO m0 8 generator vs kultur asal; Wilcoxon + Holm. Replikat m0 v5k5 & v8 dirakit dari cache LOCO
  (`rakit_replikat_loco.py --gen {v5k5,v8} --seeds 0`). -> `uji_temporal_pembanding_2026-12-07_m0_{per_kultur,ringkasan,
  generator,banding_monodk}.csv`. Jarak ACF median: v5k5 0,16, v8 0,16, monodk 0,18, VAR 0,21, copula 0,22, difusi 0,28,
  TimeVAE polos 0,32, TimeGAN 0,37; uji beda bermakna dari nyata (dari 60): monodk 9, v5k5/v8 10, VAR 27, copula 33,
  TimeGAN 39. Vs monodk tidak ada generator lebih dekat; lebih jauh: VAR 2, copula 5, TimeVAE polos 7, difusi 6, TimeGAN 12
  dari 12 sensor. v5k5 = v8 (kernel hanya mengubah bin sekitar dosis).
- **Kualitas 8 generator, replikat m0** (`alat/run_kualitas_8gen_2026-12-07.sh`): `evaluate_kualitas_sintetis.py --tag
  pembanding_<g>_m0` (AUC pembeda) + `evaluate_hafalan.py --out-dir outputs/hafalan_pembanding_<g>_m0` (DCR; folder harus
  dibuat dulu). AUC 15 mnt state+delta+jam: v8 0,59, v5k5 0,59, monodk 0,62, copula 0,90, VAR 0,94, TimeGAN 0,99,
  TimeVAE polos 1,00, difusi 1,00. DCR semua >= 8x (aman). Ringkasan satu tabel: **`ringkasan_8_generator.py`** ->
  `ringkasan_8_generator_2026-12-07.csv` (keragaman, KS, AUC, DCR, ACF, world model seed 0 & 5 seed, TSTR, kepatuhan m0).
- **Deck versi c**: `../deck_build/mk_data_tambahan_c.py` -> `data_tambahan_2026-12-07c.json`; `build_tambahan_c.js` (tema
  build_dosen) -> `bagian_tambahan_2026-12-07c.pptx` (5 slide: tabel 8 generator, VAR vs AUC, jendela dosis + campuran,
  pola waktu, kesimpulan baru); disisipkan lewat PowerPoint COM ke salinan `../UTAMA_2026-12-07c.pptx` (30 slide) sesudah
  slide 25, kesimpulan lama (slide 26) dibuang; slide 11 alasan K16 dibetulkan (±25 dosis di hari 0,1-2,1 tiap ±2 jam,
  dicek dari data: 26 bin dosis); kotak slide 25 "Sedang berjalan" -> "Sudah selesai". UTAMA_2026-12-07.pptx tidak diubah.
- Kesimpulan jujur: Monod-TimeVAE (bersama v5k5/v8) paling mirip data nyata & pola waktunya, tetapi tidak menaikkan world
  model. VAR menaikkan world model di 5 seed meski datanya paling mudah dikenali palsu -> efek regularisasi, bukan efek
  dosis. Campuran 50/50 = kandidat data latih world model; belum diuji di PETS/RLHF.

## PETS/RLHF dgn data campuran + seed 1-4 pembanding deep (8 Des 2026)
- **`pets_loco_campur.py`** (baru): world model PETS (`PETSEnsemble`, cara latih = `pets_loco.py`: validasi dalam 10 %,
  35 epoch, CPU batch 128), LOCO 14 fold x 5 seed; per fold 1 baseline nyata + lengan +VAR, +Monod, +campur 50/50 (sampel
  sintetis sama dgn `ml_loco_campur.py`, random_state=k). Seed s = cache generator s = seed latih PETS. Jendela semua &
  dosis 0-6 j. Baris berformat ml_loco_campur -> gabung dgn `ml_loco_campur.py --prefix pets_loco_campur --ringkas ...`
  (opsi `--prefix` baru; bawaan tetap ml_loco_campur). Runner: `alat/run_pets_campur_2026-12-08.sh` (10 proses).
  Keluaran: `pets_loco_campur_2026-12-08_s<k>{a,b}_{per_fold,audit_bocor}.csv`,
  `pets_loco_campur_2026-12-08_{per_fold_gabung,ringkasan}.csv`.
- Seed 1-4 TimeVAE polos / TimeGAN / difusi: `alat/run_pembanding_deep_5seed_2026-12-08.sh` (mulai sesudah PETS selesai;
  `generator_pembanding.py` -> `ml_loco.py --tag gen_<g>_s<k>`).
- **Hasil PETS (5 seed, audit bocor 0; `pets_loco_campur_2026-12-08_ringkasan.csv`, baik/buruk/sama dari 12 sensor vs
  nyata):** semua waktu VAR 1/0/11 (TDS -0,4 %), campur 0/0/12, Monod 0/2/10 (suhu udara +2,5 %, kelembapan +1,9 %);
  jendela dosis 0-6 j VAR 0/0/12, campur 0/0/12, Monod 0/3/9 (suhu udara, kelembapan, suhu air). Campur vs Monod: campur
  lebih baik 3/12 (semua) & 3/12 (jendela dosis), semua sensor cuaca/TDS; campur vs VAR: campur lebih buruk 2/12 (suhu
  udara +0,5 %, DO +0,2 %). Vs tebakan nol (semua waktu): nyata kalah 4, VAR menang 3 (COD/BOD/TOC ~-2 %) kalah 4, campur
  menang 3 (COD/BOD/TOC) kalah 9, Monod kalah 7. Tafsiran: perbaikan VAR di LR/RF/HGB (16/36) TIDAK terbawa ke PETS
  (ensemble jaringan saraf + validasi dalam sudah punya regularisasi sendiri) -> mendukung tafsiran "efek regularisasi".
  Utk world model RLHF yg dipakai (PETS) tidak ada generator yg menaikkan akurasi; Monod sedikit memperburuk sensor cuaca.
- **Seed 1-4 TimeVAE polos / TimeGAN / difusi selesai** (audit bocor 0 di 12 run). Gabung `gabung_ml('gen_<g>', tol=1e-5)` ->
  `ml_loco_{per_fold,ringkasan}_gen_<g>_5seed.csv`, `ml_loco_antar_seed_gen_<g>.csv`; `banding_loco_gen.py --a <g> --b monodk`.
  World model (36 sel, baik/buruk/sama vs nyata): TimeVAE polos 2/10/24 (seed 0: 1/6/29), TimeGAN 0/14/22 (0/10/26), difusi
  0/13/23 (0/13/23): memburuk konsisten, terutama RF/HGB COD/BOD/TOC/pH/DO/TDS. Vs Monod: lebih buruk 15, 18, 18 dari 36.
- `ringkasan_8_generator.py` dapat opsi `--tanggal` (bawaan 2026-12-07 tetap) + kolom PETS (var & monodk) ->
  `ringkasan_8_generator_2026-12-08.csv` (kolom wm_*_5seed kini lengkap 8 generator).
- **Deck 8 Des**: `../deck_build/mk_data_tambahan_d.py` -> `data_tambahan_2026-12-08.json`; `build_tambahan_d.js` (salinan versi c
  + slide PETS, grafik/tabel 5 seed, judul dipendekkan, kesimpulan baru) -> `bagian_tambahan_2026-12-08.pptx` (6 slide);
  disisipkan lewat PowerPoint COM ke salinan `../UTAMA_2026-12-08.pptx` (31 slide; slide 26-31 menggantikan 26-30 versi c).
  UTAMA_2026-12-07c.pptx tidak diubah.

## Uji kualitas 8 generator dgn SEMUA seed (9 Des 2026)
- Runner `alat/run_kualitas_5seed_2026-12-09.sh` (status `alat/log/kualitas_5seed_status.log`; tanpa galat): replikat LOCO m1-m4
  (`rakit_replikat_loco.py --gen <g> --seeds 1 2 3 4`, 7 generator, semua 14/14 kultur) -> AUC pembeda + DCR
  (`kualitas_sintetis_pembanding_<g>_m<s>_*`, `hafalan_pembanding_<g>_m<s>/`), durasi efek dosis (`durasi_*_satuan_<g>_m<s>`),
  TSTR seed 1-4 (`ml_loco.py --latih sintetis --tag tstr_<g>_s<s>`, cache disalin dari gen; audit bocor 0 di 24 run; gabung
  `gabung_ml('tstr_<g>', tol=1e-5)`), keragaman sensor (`kualitas_pembanding.py --keragaman-sensor --seed s --tag s<s>`; opsi
  `--seed` baru, bawaan 0), pola waktu (`uji_temporal_pembanding.py --seed s`), kepatuhan pola dosis 5 replikat
  (`kepatuhan_pola_dosis.py --versi <8 gen> --replikat 0 1 2 3 4 --nyata-boot 0 --tag pembanding_5rep`).
- **`ringkasan_8_generator_5seed.py`** (baru) -> `ringkasan_8_generator_5seed_2026-12-09.csv` (rata2 + min/maks antar seed).
  Rata2 5 seed (AUC | jarak ACF | beda bermakna temporal dari 60 | TSTR baik/buruk/sama | kepatuhan % (min-maks)):
  monodk 0,60 | 0,18 | 10,2 | 0/2/34 | 52,7 (43-63); v5k5 0,58 | 0,16 | 14,6 | 1/2/33 | 42,0 (20-63); v8 0,57 | 0,16 |
  14,4 | 0/1/35 | 48,0 (23-70); VAR 0,94 | 0,20 | 27,4 | 15/2/19 | 33,3 (20-47); copula 0,88 | 0,22 | 31,8 | 3/3/30 |
  40,0 (30-70); TimeVAE polos 1,00 | 0,33 | 31,6 | 1/19/16 | 42,7 (27-57); TimeGAN 0,99 | 0,38 | 39,4 | 0/28/8 | 48,0
  (30-67); difusi 1,00 | 0,28 | 28,8 | 0/29/7 | 38,0 (33-40). DCR semua >= 7,7x. Keragaman 12 sensor: monodk/v5k5/v8 90 %,
  VAR 81 %, TimeVAE polos 68 %, copula 62 %, TimeGAN 61 %, difusi 18 %.
- Pola waktu vs monodk per replikat (sensor lebih jauh, dari 12): VAR 0-2, copula 3-5, TimeVAE polos 5-12, difusi 5-8,
  TimeGAN 12; v5k5/v8 tidak pernah lebih jauh, kadang lebih dekat (0-3 sensor).
- Kesimpulan: urutan seed 0 terulang di 5 seed. Monod-TimeVAE paling konsisten mirip nyata dlm pola waktu (beda bermakna
  paling sedikit, rentang 9-12) dan kepatuhan pola dosis rata2 tertinggi dgn replikat terburuk paling tinggi (43 %), tetapi
  rentang kepatuhan antar generator tumpang tindih (n = 5 replikat) -> bukan bukti bermakna.
- Deck: `../deck_build/mk_data_tambahan_e.py` -> `data_tambahan_2026-12-09.json`; `build_tambahan_e.js` (salinan d; tabel 8
  generator + kolom kepatuhan, slide pola waktu, kesimpulan pakai rata2 5 seed) -> `bagian_tambahan_2026-12-09.pptx`, disisipkan
  ke salinan `../UTAMA_2026-12-09.pptx` (31 slide; slide 26-31 menggantikan versi 8 Des). UTAMA_2026-12-08.pptx tidak diubah.

## Notebook EDA pola & efek dosis (9 Des 2026)
- **`notebooks/eda_pola_efek_dosis_2026-12-09.ipynb`** (dibangun oleh `notebooks/_buat_nb_eda_2026-12-09.py`; dijalankan penuh
  tanpa galat). Data nyata 14 kultur (bin 15 mnt). Isi: tren harian, pola siang-malam, korelasi perubahan per jam, sumber
  variasi (antar vs dalam kultur), pola sesi dosis (bin dosis <= 30 mnt = 1 sesi), efek dosis = event study vs plasebo
  (tanpa dosis 1 j sebelum - 12 j sesudah, jam +-1 j, fase +-2 hari), unit uji = kultur (Wilcoxon + Holm lintas 12 sensor).
  Metrik tambahan: efek baku (efek / sebaran plasebo) & kesepakatan arah fisika. Kontrol negatif = suhu udara & kelembapan
  (solar_radiation = 1_irradiance = cahaya di sensor air, ikut lampu/kekeruhan -> bukan kontrol).
- Keluaran: `outputs/eda_pola_dosis_2026-12-09/` (CSV + config.json + `gambar/` PNG & PDF; sel gambar hanya membaca berkas).
- Hasil: 1.382 sesi (NaHCO3 615, molase 532, alga 235; K11/K14/K12/K10 = 74 %); 538 sesi punya plasebo cocok, 79 % di
  antaranya diikuti dosis lain <= 6 j. Bermakna 1/144 uji (alga -> TDS 1 j, +23,7 mg/L). Pasangan berharapan fisika tidak
  ada yg bermakna, kesepakatan arah 38-77 %. Suhu air & TDS naik 6-12 j sesudah SEMUA jenis dosis (efek baku 0,5-0,9) ->
  lebih mungkin efek waktu/rutinitas pemberian. Variasi antar kultur dominan utk NH3 (rasio 5,7), TDS (4,0), pH (1,8);
  COD/BOD/TOC didominasi tren turun (rasio 0,51). Perubahan per jam COD-TOC rho 0,99.
- Catatan utk deck lama: slide jendela dosis (7 Des) menyebut "radiasi" sbg sensor cuaca; sebenarnya cahaya di sensor air
  (dipengaruhi lampu & kekeruhan), jadi bukan kontrol murni.


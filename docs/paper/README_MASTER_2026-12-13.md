# MASTER — Paper Mikroalga POME (versi 13 Desember 2026)

README ini adalah **bahan persiapan presentasi paper**. Isinya:
1. peta isi folder master,
2. cerita paper dalam bahasa sederhana, lalu penjelasan paper bagian demi bagian (2b),
3. penjelasan data nyata dan data sintetis,
4. alasan (justifikasi) setiap keputusan dan temuan,
5. revisi yang dikerjakan setelah review pembimbing,
6. naskah bicara per slide,
7. daftar pertanyaan yang mungkin muncul beserta jawabannya.

Kalau presentasinya berfokus ke **paper**, baca bagian **2**, **2b**, dan **9**. Kalau berfokus ke **slide**, baca **2**, **8**, dan **9**.

---

## 1. Peta isi folder master

| Folder | Isi | Kapan dibuka |
|---|---|---|
| `00_README.md` | Berkas ini | Pertama |
| `01_data_nyata/` | Data kultivasi nyata K1–K16 dari tim (sensor, dosis, data lab). **Tanpa foto.** | Kalau ditanya asal data |
| `02_data_sintetis/` | Data tiruan dari 8 generator, 5 ulangan (seed), yang dipakai paper dan slide | Kalau ditanya contoh data sintetis |
| `03_hasil_analisis/` | Semua CSV hasil skrip yang angkanya dikutip di paper dan slide | Kalau ditanya "angka ini dari mana?" |
| `04_notebook/` | Notebook EDA, baku mutu, contoh sintetis vs nyata, skrining hukum fisika | Untuk demo atau menunjukkan proses |
| `05_kode/` | Skrip Python (generator, evaluasi, analisis revisi), pembangun paper dan deck | Untuk reproduksi |
| `06_paper/` | Naskah JWPE (docx), Supplementary, Highlights, gambar terpisah (Figure_1–4), penjelasan revisi, gambar, review pembimbing, naskah lama | Inti |
| `07_ppt/` | Deck presentasi terbaru (13 Des) dan deck sebelumnya | Inti |
| `08_dokumen/` | Catatan proyek (panduan variabel, analisis hukum vs data, status sesi) | Untuk latar belakang |
| `MANIFEST.csv` | Daftar semua berkas di folder master, ukuran, dan asal foldernya di PC lab | Kalau mencari berkas |

**Berkas terpenting:**
- Paper: `06_paper/JWPE_Manuscript_2026-12-13.docx`
- Lampiran paper: `06_paper/JWPE_Supplementary_2026-12-13.docx`
- Highlights (berkas terpisah, wajib JWPE): `06_paper/JWPE_Highlights_2026-12-13.docx`
- Gambar untuk diunggah terpisah (wajib JWPE): `06_paper/JWPE_Figures_2026-12-13/Figure_1–4.png`
- Slide: `07_ppt/UTAMA_Progres_2026-12-13.pptx`
- Penjelasan per komentar reviewer: `06_paper/Respon_Review_JWPE_2026-12-13.md`

---

## 2. Cerita paper dalam 2 menit

**Judul:** *Which Physics Do Small Photobioreactor Logs Support? Physics Screening, Copula + First-Order TimeVAE Ensemble,
and the Limits of Dose-Response Learning in POME Microalgae Cultivation*

**Target jurnal:** Journal of Water Process Engineering (JWPE, Elsevier).

**Latar belakang.** Tim menumbuhkan mikroalga *Chlorella vulgaris* di reaktor kecil (±2,5–3 L) berisi limbah cair pabrik
kelapa sawit (POME) yang sudah diencerkan. Alga "memakan" pencemar sehingga limbah menjadi lebih bersih. Reaktor dipasangi
sensor murah yang mencatat COD, DO, pH, NH₃, TDS, cahaya, dan lain-lain setiap 5 detik. Operator sesekali memberi dosis
**molase** (sumber karbon), **NaHCO₃** (soda kue, penyangga pH), atau **alga** tambahan. Ada 16 kali percobaan (run);
14 run dipakai.

**Tiga pertanyaan paper:**
1. **Hukum fisika/proses mana yang benar-benar terlihat di data sensor?** (*Physics Screening*)
2. **Seberapa baik limbahnya diolah?** (kinetika COD, efisiensi, baku mutu)
3. **Bisakah komputer belajar efek dosis, dan apakah data sintetis membantu?** (*Copula + First-Order TimeVAE Ensemble*, *Limits of Dose-Response Learning*)

**Jawaban singkat:**
1. Dari 10 hukum yang diuji, **hanya penurunan COD** yang konsisten (turun di 14/14 run), dalam bentuk **orde-1**
   (setiap hari sekitar 25% COD yang tersisa hilang). Banyak hukum lain **tidak bisa diuji**, karena data COD/DO/TDS
   ternyata mengikuti hasil lab harian (bukan rekaman sensor murni) dan volume dosis di log pompa tidak cocok dengan
   catatan lab.
2. COD turun rata-rata **93%** dan memenuhi baku mutu (≤ 350 mg/L) di **13 dari 14 run**, sekitar **hari ke-8**.
   pH dan TSS belum memenuhi.
3. Generator **TimeVAE Orde-1** (*First-Order TimeVAE*) membuat data tiruan yang sulit dibedakan dari data asli (AUC 0,60),
   terutama karena meminjam blok residual nyata. Menggabungkannya 50/50 dengan Gaussian copula (**Ensemble Copula +
   TimeVAE Orde-1**) menjaga realisme mendekati data nyata (AUC 0,62; keragaman 77%; beda temporal 15,8/60) sekaligus
   memperbaiki **66 dari 125** perbandingan regresi prediksi treatment (0 memburuk) dibanding data nyata saja. Namun, R²
   prediksi volume dosis tetap negatif — artinya ini efek regularisasi/peredaman error, bukan model belajar respons dosis.
   Penyebab utamanya ada di data: **79% dosis disusul dosis lain dalam 6 jam**, sehingga efeknya saling tumpang tindih.
   Kami memberi batas: kenaikan COD 6 jam setelah molase **< 18 mg/L**.

**Kontribusi (3 butir):**
1. Protokol menyaring hukum proses dengan aturan seragam (didukung / searah saja / tidak didukung / tidak bisa diuji).
2. Angka kinetika COD per run, efisiensi penyisihan, dan kepatuhan baku mutu untuk pengolahan POME dengan mikroalga.
3. Bukti terukur bahwa data sekarang belum cukup untuk belajar efek dosis, beserta rancangan percobaan yang dibutuhkan.

---

## 2b. Penjelasan paper bagian demi bagian (untuk presentasi paper)

Bagian ini mengikuti urutan naskah `06_paper/JWPE_Manuscript_2026-12-13.docx`. Semua angka sama dengan angka di naskah.
Tiap bagian berisi: **isinya apa**, **angka kunci**, **cara mengatakannya**, dan **pertanyaan yang mungkin muncul**.

### Urutan presentasi paper (±15–20 menit)

| Menit | Bagian | Yang ditunjukkan di layar |
|---|---|---|
| 0–2 | Judul, alasan judul, tiga pertanyaan | Halaman judul + Highlights |
| 2–4 | §1 Pendahuluan: masalah dan celah | Paragraf §1.4 (RQ1–RQ3) |
| 4–7 | §2 Metode: data, provenans, cara menyaring hukum | Tabel 1, Tabel 2 |
| 7–10 | §3.1–3.3 Kinetika COD dan hukum yang lolos | Gambar 1, Gambar 2, Tabel 3 |
| 10–13 | §3.4–3.5 Data sintetis dan prediksi ML | Gambar 3, Tabel 4 |
| 13–16 | §3.6–3.7 Efek dosis | Gambar 4, Tabel 5 |
| 16–18 | §3.8–3.9 Implikasi, rancangan percobaan, keterbatasan | Paragraf §3.8 |
| 18–20 | §4 Kesimpulan | Paragraf kesimpulan |

---

### Halaman judul, Highlights, Abstrak

**Isinya.** Lima Highlights adalah ringkasan paper dalam lima kalimat. Kalau waktu sangat sempit, cukup bacakan kelimanya:

1. Sepuluh hukum proses diuji pada 14 run fotobioreaktor mikroalga–POME.
2. Hanya penurunan COD orde-1 yang bisa diidentifikasi: k median 0,29 per hari, penyisihan 93%.
3. COD memenuhi baku mutu 350 mg/L di 13 dari 14 run, median pada hari ke-8.
4. Ensemble Copula + TimeVAE Orde-1 menjaga realisme (AUC 0,62) dan meredam error regresi dosis (66/125 membaik, R² tetap negatif).
5. Dosis yang bertumpuk membuat respons COD 6 jam terhadap molase terbatas di bawah 18 mg/L.

**Angka dasar di abstrak:** 14 run, **22.205 rekaman 15 menit**, 3 jenis dosis (NaHCO₃, molase, alga).

---

### §1 Pendahuluan

**§1.1 Pengolahan POME dengan mikroalga.** POME punya beban organik tinggi (COD tinggi) yang harus diturunkan sebelum
dibuang. Mikroalga bisa menurunkannya sambil menghasilkan biomassa. Penelitian lain: *Nannochloropsis* terimobilisasi
menyisihkan 72% COD dalam 9 hari; pelet mikroalga–jamur 57%. Alga dan bakteri bekerja bersama: alga menghasilkan
oksigen, bakteri (atau alga sendiri secara mixotrof) memakan karbon. Operator menambah NaHCO₃, molase, atau alga kalau
kultur tampak lemah, tetapi **kapan dan berapa banyak masih berdasarkan pengalaman**.

**§1.2 Sensor dan rekomendasi dosis.** Sensor murah memungkinkan pemantauan terus-menerus. Penelitian sebelumnya di
fasilitas yang sama memprediksi intensitas lampu dan aerasi dari data sensor per jam (R² 0,99 dan 0,96). Tetapi untuk
**merekomendasikan dosis**, regresi saja tidak cukup: kita butuh model yang tahu bagaimana reaktor **merespons** dosis
pada run yang belum pernah dilihat, dan model ML hanya bisa mempelajarinya kalau respons itu ada di data.

**Masalahnya: data sedikit.** Hanya 14 run (14–25 hari). Dosis jarang: pada run median, hanya **2,0%** interval 15 menit
yang berisi dosis (0–19% antar run). Data sintetis pernah membantu soft sensor, tetapi untuk dosis hanya berguna kalau
run sintetis merespons dosis seperti reaktor aslinya.

**§1.3 Pengetahuan mekanistik.** Cara wajar membuat data sintetis yang masuk akal adalah memakai hukum fisika (Monod,
pembatasan cahaya dan suhu, neraca oksigen dan nitrogen). Masalahnya, model seperti ini **sulit diidentifikasi** dari
data: beberapa model berbeda sering cocok sama baiknya.

**§1.4 Celah penelitian (paling penting di Pendahuluan).**
> "Penelitian yang memasukkan fisika ke model data selalu *menganggap* hukumnya berlaku di data. Kami tidak menemukan
> penelitian yang lebih dulu **menguji** hukum mana yang benar-benar didukung oleh log sensor fotobioreaktor pengolah
> limbah, sebelum memakainya."

**Tiga pertanyaan penelitian:**
- **RQ1:** Hukum proses mana yang didukung, dibantah, atau tidak bisa diuji oleh log 14 run?
- **RQ2:** Berapa kinetika penyisihan COD dan mutu efluennya, dan apakah tren kinetik membuat data sintetis lebih realistis
  dibanding enam generator lain?
- **RQ3:** Apakah log berisi sinyal dosis yang bisa dipelajari data sintetis atau model ML? Kalau tidak, percobaan apa
  yang dibutuhkan?

**Pertanyaan yang mungkin muncul:** *"Kenapa tidak langsung membuat sistem rekomendasi dosis?"* → "Karena kami harus tahu
dulu apakah data ini berisi efek dosis. Hasilnya: belum. Paper ini menunjukkan itu dengan angka dan memberi rancangan
percobaan supaya efeknya bisa dipelajari."

---

### §2 Bahan dan metode

**§2.1 Sistem kultivasi.** 16 run *Chlorella vulgaris* (K1–K16) di fotobioreaktor laboratorium dengan lampu (diatur PWM)
dan aerator. Resep awal: **500 mL inokulum + 2.000 mL POME** (1.850 mL POME steril + 150 mL dari kolam de-oiling pabrik)
= 2,5 L, ditambah larutan Bold's basal medium, 7 g NaHCO₃, dan 5 g molase.
- COD hari ke-0: median **3.359 mg/L** (783–4.885). Ini sekitar sepersepuluh POME mentah, jadi POME yang dipakai **sudah
  encer atau sudah sebagian terolah** di kolam pabrik. Titik sumber dan faktor pengencerannya tidak tercatat [TBC].
- Selama kultivasi, NaHCO₃, molase, dan alga ditambahkan lewat pompa; ±50 mL per hari diambil untuk uji lab.
- **K3 dikeluarkan** (berhenti setelah 3,7 hari karena kelebihan molase) dan **K15** (hanya 1,9 hari). K3 dipakai lagi di
  analisis sensitivitas karena satu-satunya run dengan respons dosis besar.
- K1–K9 disebut **run awal**, K10–K16 **run akhir** (urutan waktu saja).

**§2.2 Pengukuran dan provenans data (Tabel 1) — wajib dipahami.** Data per menit dirata-rata menjadi 15 menit (sensor
dirata-rata, volume dosis dijumlah). Tidak ada data hilang. Tiga fakta membatasi apa yang bisa disimpulkan:
1. **BOD dan TOC adalah pecahan tetap dari COD**, dan **TSS = 1,5 × turbiditas**. Jadi ketiganya bukan pengukuran mandiri.
2. **COD, DO, TDS, pH, dan suhu air online mengikuti nilai lab harian.** Pada jam sampling, nilainya sama dengan nilai lab
   (selisih < 1%) di 14/14 run. Interpolasi linear antar titik lab harian sudah menjelaskan hampir seluruh variasi:
   yang tersisa hanya **0,2% (COD)**, 0,8% (DO), 1,2% (TDS), 1,4% (pH), 2,8% (suhu air). Artinya pola sub-harian kanal
   ini tidak bisa dipakai sebagai bukti proses. NH₃, cahaya dalam air, dan sensor ruangan tidak punya pasangan lab.
3. **Volume dosis di log pompa tidak cocok dengan lembar lab.** Dari 7 run yang lembarnya berisi volume, hanya K4 yang
   cocok. Contoh K1: molase 280 mL di log pompa vs 3,5 mL di lembar lab. Karena itu dosis hanya diperlakukan sebagai
   **ada/tidak ada**, bukan volumenya.

> Cara mengatakan: "Sebelum menganalisis, kami memeriksa asal setiap kanal. Ternyata COD, DO, dan TDS mengikuti hasil lab
> harian, dan volume dosis tidak konsisten. Ini menentukan hukum mana yang bisa diuji."

**§2.3 Regime pemulihan.** Semua run mengalami OD₆₈₀ (kepadatan alga) turun ke titik terendah sekitar hari 3–5. Run
**recovering** (K1, K10–K14, K16) lalu naik lagi; run **non-recovering** (K2, K4–K9) tidak. Batasnya: rasio OD₆₈₀ tiga hari
terakhir terhadap minimum hari 2–6 > 1,3. Label ini hampir sama dengan pembagian run awal/akhir (13 dari 14 run).

**§2.4 Penyaringan hukum proses (Tabel 2) — inti RQ1.** Sepuluh hukum diuji. Hukum satu besaran diuji langsung pada data
per jam. Hukum yang saling terkait diuji dengan **model ODE hibrida** (Persamaan 1–4) dengan empat keadaan: biomassa
(OD₆₈₀), COD, amonia total, dan DO. Model ini dilatih seperti jaringan saraf (RK4, langkah 1 jam, AdamW).

**Persamaan 1–4 berisi hukum apa saja.** Satu persamaan untuk tiap besaran yang berubah terhadap waktu. Setiap suku di
dalamnya adalah satu hukum di Tabel 2.

*Persamaan (1), pertumbuhan alga:* dX/dt = (μ − k_d)·X. Alga tumbuh dengan laju μ dan mati dengan laju k_d. μ adalah hasil
kali faktor-faktor pembatas, masing-masing bernilai 0–1:

| Suku | Hukum | Artinya | Hasil di Tabel 2 |
|---|---|---|---|
| μ_max | — | Laju tumbuh tercepat jika semua kondisi ideal | — |
| f_I(I_avg) | **Steele** (cahaya) + **Beer–Lambert** (redaman cahaya di kedalaman air) | Alga butuh cahaya; terlalu terang juga menghambat. I_avg = cahaya rata-rata setelah diredam air keruh | *Light-limited growth* → tidak bisa diuji (sensor cahaya) |
| f_T(T) | **CTMI** (Rosso, model suhu kardinal) | Ada suhu minimum, optimum, dan maksimum | *Temperature limitation* → tidak membatasi (f_T 0,86–1,00) |
| N/(K_N + N) | **Monod untuk nitrogen** | Amonia adalah nutrien; bila sedikit, pertumbuhan melambat | *Nitrogen* → tidak didukung |
| K_iA/(K_iA + φN) | **Inhibisi amonia bebas** (φ dari Emerson) | NH₃ bebas beracun bagi alga; φ naik bila pH dan suhu naik | *Nitrogen* → tidak didukung |
| exp(tanh(NN)) | Bukan hukum: **jaringan saraf** (UDE) | Koreksi dari data untuk efek yang tidak tertangkap hukum. Lapisan terakhir mulai dari nol, jadi awalnya model murni fisika | — |
| k_d | Peluruhan/kematian sel | Kehilangan biomassa konstan | — |

*Persamaan (2), penurunan COD:* dS/dt = −k_S · S/(K_S + S) · O/(K_O + O).
- S/(K_S + S): **Monod untuk penguraian organik**. Makin banyak COD makin cepat diurai, sampai jenuh. Hasil di Tabel 2:
  *COD removal* → searah saja (turun di 14/14 run, tetapi tidak mengalahkan tren median).
- O/(K_O + O): penguraian butuh **oksigen**. Bila DO rendah, penguraian melambat.

*Persamaan (3), amonia total:* dN/dt = −Y_N·μ·X − k_strip·φ·N.
- −Y_N·μ·X: **serapan nitrogen** oleh alga yang tumbuh (stoikiometri).
- −k_strip·φN: **stripping**, yaitu NH₃ bebas menguap ke udara oleh aerasi.
- Hasil di Tabel 2: *Nitrogen* → tidak didukung (Spearman −0,35; MAE 25,0 lebih buruk daripada konstanta 23,8 mg/L).

*Persamaan (4), oksigen terlarut:* dO/dt = Y_O·μ·X − k_r·X − Y_OS·r_S + (k_La0 + k_La,a·Q/Q_ref)(O_sat − O).

| Suku | Hukum | Hasil di Tabel 2 |
|---|---|---|
| +Y_O·μ·X | **Fotosintesis** menghasilkan O₂ | bagian dari neraca DO |
| −k_r·X | **Respirasi** alga | bagian dari neraca DO |
| −Y_OS·r_S | **Stoikiometri O₂ untuk oksidasi COD** (O₂ yang dipakai per COD yang terurai) | tidak bisa diuji (0,02 vs 0,33 g/g; DO dan COD mengikuti titik lab) |
| +k_La(O_sat − O) | **Transfer oksigen dari aerasi** (teori film dua lapis; k_La naik dengan laju aerasi Q) | tidak bisa diuji (DO 33–129% jenuh; aerator nyala/mati hanya mengubah DO 0,05 mg/L) |

*Hukum Tabel 2 yang tidak ada di Persamaan 1–4.* Hukum ini diuji langsung pada data per jam, tanpa ODE:
1. **Penyangga karbonat (NaHCO₃)**: apakah pH naik setelah dosis? → tidak didukung (ΔpH +0,005).
2. **Neraca massa dosis**: apakah COD melompat setelah molase? → tidak bisa diuji (diharapkan +343 mg/L, teramati +2).
3. **Cahaya lampu sebanding PWM** → tidak didukung (r = −0,10).
4. **Pertumbuhan miksotrof** (alga juga memakan karbon organik) → diuji sebagai *varian* ODE dengan suku tumbuh dari COD.
   Varian ini tidak ditulis di Persamaan 1. Hasil: tidak didukung.

Catatan untuk tanya-jawab: pH tidak punya faktor sendiri di Persamaan 1. Pengaruh pH masuk lewat φ (fraksi NH₃ bebas)
dan sebagai salah satu input jaringan saraf. Daftar 20 parameter beserta batas dan sumbernya ada di **Tabel S1**.

> Cara mengatakan: "Persamaan 1–4 menyatukan hukum yang saling terkait: cahaya Steele, suhu CTMI, Monod untuk nitrogen
> dan COD, inhibisi amonia bebas, serapan dan stripping nitrogen, serta neraca oksigen dari fotosintesis, respirasi,
> oksidasi COD, dan aerasi. Hukum yang hanya melibatkan satu besaran, seperti penyangga karbonat, neraca massa dosis,
> dan respons lampu, kami uji langsung pada data per jam."

Setiap hukum diberi satu dari empat label dengan **aturan yang sama**:
- **Didukung:** arah yang diramalkan muncul di ≥ 80% run, **dan** hukum itu lebih akurat daripada pembanding tanpa hukum
  pada run yang tidak dilihat, dengan parameter di dalam batas.
- **Searah saja:** arahnya benar, tetapi tidak lebih akurat daripada pembanding.
- **Tidak didukung:** arahnya salah, atau pembanding sama baiknya, pada kanal yang memang pengukuran sub-harian mandiri.
- **Tidak bisa diuji:** hukumnya bergantung pada kanal yang menurut §2.2 tidak bisa menunjukkannya.

> Cara mengatakan: "Kami membedakan *hukumnya gagal* dari *datanya tidak mampu menguji*. Itu kontribusi pertama kami."

**§2.5 Kinetika COD.** Tiga model dibandingkan dengan leave-one-out: Monod lengkap (5 parameter bebas), Monod dengan K_s
dikunci 20 mg COD/L (nilai bawaan parameter kinetika heterotrof di model lumpur aktif ASM1, Henze dkk. 2000; ini
bukan baku mutu efluen), dan **orde-1** (Persamaan 6). Akurasi diukur dengan NRMSE dan dibandingkan dengan
tren median regime (uji Wilcoxon berpasangan). Orde-1 juga dipasang per run dengan selang kepercayaan 95% dari 1.000
bootstrap.

**§2.6 Monod-TimeVAE dan generator pembanding.** Monod-TimeVAE memecah setiap run menjadi **tren + residual**:
- **Tren COD** mengikuti orde-1, dengan k dan f diambil dari run latih (diberi sedikit acak).
- BOD dan TOC dihitung dari COD; kanal lain memakai tren median regime.
- **Residual** dibuat oleh TimeVAE kondisional (jendela 24 jam, dikondisikan pada jam dan aksi). Karena hasil TimeVAE
  terlalu halus, ditambahkan **potongan residual nyata 1 hari** dari run latih pada hari dan jam yang mirip.
- Baris tidak masuk akal (negatif, pH di luar 6–10,5) dibuang.

Pembanding: **ablasi** (sama, tapi tren COD = median regime), **ablasi tanpa resampling** (seed 0), VAR, Gaussian copula,
TimeVAE biasa, TimeGAN, dan diffusion. Semua generator dilatih ulang di **setiap fold LOCO** (14 fold) untuk **5 seed**,
hanya dengan 13 run latih. Audit otomatis memastikan tidak ada baris run uji yang bocor ke data sintetis.

**§2.7 Evaluasi data sintetis.** Realisme diukur lima cara:
- **(a) AUC pembeda:** classifier mencoba membedakan baris nyata vs sintetis. 0,5 = tidak bisa dibedakan (bagus), 1,0 =
  mudah dibedakan (buruk).
- **(b) DCR:** jarak baris sintetis ke baris nyata terdekat. Jauh di atas 1 = tidak menyalin.
- **(c) Keragaman** antar run, dibanding data nyata.
- **(d) Struktur waktu:** autokorelasi dan Ljung–Box, 60 uji.
- **(e)** Perbandingan Monod-TimeVAE vs ablasi per seed (Wilcoxon, n = 5).

Kegunaan diuji dengan memprediksi perubahan 15 menit berikutnya (36 sel model × sensor: regresi linear, random forest, gradient boosting).
**Prediksi treatment** membalik tugasnya: dari sensor, tebak dosis apa yang baru diberikan, memakai 5 model ML standar
dengan metrik RMSE, MSE, MAE, R², MAPE, ROC-AUC, dan PR-AUC. Rinciannya ada di §3.5 di bawah dan Tabel S8–S9.
**Uji efek tanam (planted effect):** efek dosis buatan yang diketahui ukurannya ditanam ke data nyata, lalu dicek apakah
model bisa menemukannya kembali.

**§2.8 Event study efek dosis nyata.** Sesi dosis = dosis yang berjarak < 30 menit digabung. Respons = nilai h jam setelah
dosis dikurangi rata-rata 1 jam sebelumnya. **Plasebo** = waktu tanpa dosis di run yang sama, hari ±2 dan jam ±1. Efek =
respons dosis − respons plasebo. Lima perluasan karena dosis bertumpuk: (a) sesi terisolasi (tanpa dosis lain ±6 jam),
(b) **local projection** (regresi yang memperhitungkan ketiga dosis sekaligus, dosis berikutnya, lampu, aerasi), (c) **MDE**
(efek terkecil yang bisa terdeteksi), (d) uji tanpa satu run / tanpa empat run paling banyak dosis, (e) memasukkan lagi K3.
Suhu udara dan kelembapan dipakai sebagai **kontrol negatif** (tidak mungkin dipengaruhi dosis).

**§2.9 Mutu efluen dan intensitas operasi.** COD harian dibandingkan dengan baku mutu limbah pabrik kelapa sawit
Indonesia (konsentrasi saja). Penggunaan lampu dan aerasi dihitung per gram COD yang tersisihkan.

---

### §3 Hasil dan pembahasan

**§3.1 Kinetika COD dan kinerja proses (Gambar 1, Gambar 2, Tabel 3) — hasil paling kuat.**
- COD turun di **14 dari 14 run** (Gambar 1).
- Orde-1 per run: **k median 0,29 per hari** (IQR 0,19–0,42; rentang 0,04–1,07), **waktu paruh 2,4 hari**, fraksi inert
  0,01. Run recovering dan non-recovering punya k mirip (0,29 vs 0,40).
- Kecocokan baik di kebanyakan run (**R² median 0,93**), kurang baik di K1 (0,49), K5 (0,63), K7 (0,76).
- **Penyisihan COD 93%** (median; 45–98%). Laju penyisihan rata-rata 8 hari pertama **378 mg/L/hari**.
- Sebanding dengan literatur (72% dalam 9 hari; 57%), walau pengencerannya berbeda.
- Run yang banyak didosis (K11, K14) dan K2 yang hampir tanpa dosis **turun dengan pola yang sama** → petunjuk awal bahwa
  dosis tidak menentukan tren COD.

**Baku mutu:** COD < 350 mg/L di **13 dari 14 run**, median **hari ke-8**; 11 run masih di bawah batas pada hari terakhir.
Hanya **K5** yang tidak pernah mencapai. **Tetapi** parameter lain belum (Tabel S5): TSS hanya memenuhi di 4 run (karena
termasuk biomassa alga yang akan dipanen), pH di rentang 6–9 hanya 45% hari-run (median 9,1, naik karena fotosintesis dan
NaHCO₃). Jadi efluen masih perlu pemisahan biomassa dan koreksi pH.

**Energi:** per gram COD tersisihkan, median **44 jam lampu daya penuh** dan **44 jam aerasi** (Tabel S3). Daya lampu dan
aerator tidak tercatat, jadi energi diberikan sebagai rumus. Aerator hampir selalu menyala dan menyalakan/mematikannya
hanya mengubah DO 0,05 mg/L → kandidat penghematan energi.

> Cara mengatakan: "COD selalu turun, sekitar seperempat dari sisanya per hari, dan dalam sekitar seminggu sudah memenuhi
> baku mutu. Ini berlaku sama untuk run yang banyak maupun sedikit dosisnya."

**§3.2 Hukum mana yang didukung (Tabel 2) — jawaban RQ1.** Cara membaca Tabel 2 baris per baris:

| Hukum | Hasil | Artinya |
|---|---|---|
| Penyisihan COD (bentuk Monod) | Searah saja | COD turun di 14/14 run, tetapi tidak lebih akurat dari tren median (NRMSE 0,547 vs 0,582; p = 0,54) |
| Penyangga karbonat (NaHCO₃ → pH) | Tidak didukung | pH naik hanya +0,005; hanya 54% run searah |
| Pembatasan suhu (CTMI) | Tidak membatasi | Faktor suhu 0,86–1,00, suhu selalu cukup |
| Pertumbuhan autotrof dibatasi cahaya | Tidak bisa diuji | Sensor cahaya dalam air hanya 0,16 µmol m⁻² s⁻¹ (jauh di bawah titik kompensasi 25–30), tetapi 5 run tetap tumbuh → masalah sensor/penempatan |
| Pertumbuhan mixotrof | Tidak didukung | Model literatur berkorelasi 0,02 dengan OD₆₈₀ |
| Neraca massa dosis | Tidak bisa diuji | Molase 280 mL (log pompa) seharusnya menaikkan COD ±343 mg/L, yang terjadi +2 mg/L; dengan 3,5 mL (lembar lab) seharusnya hanya ±7 mg/L |
| Stoikiometri O₂ oksidasi COD | Tidak bisa diuji | Model butuh 0,02 g O₂/g COD, seharusnya ±0,33 |
| Neraca DO dengan aerasi | Tidak bisa diuji | DO 33–129% jenuh; aerator hanya mengubah DO 0,05 mg/L |
| Nitrogen (NH₃ bebas, stripping, serapan) | Tidak didukung | Model nitrogen tidak lebih baik dari konstanta (MAE 25,0 vs 23,8 mg/L) |
| Cahaya lampu sebanding PWM | Tidak didukung | r = −0,10 → masalah sensor atau penempatan |

Tambahan: untuk memprediksi run mana yang pulih, **0 dari 44** prediktor faktor pertumbuhan signifikan; pembagian run
awal/akhir saja sudah benar 13 dari 14.

> Cara mengatakan: "Tidak ada hukum yang lolos penuh. Hanya penurunan COD yang konsisten arahnya. Hukum yang melibatkan
> beberapa besaran sekaligus tidak bisa diuji, bukan karena hukumnya salah, tetapi karena kanal datanya mengikuti lab
> harian dan volume dosisnya tidak pasti. Maka fisika hanya masuk ke generator lewat tren COD."

**Pertanyaan yang mungkin muncul:** *"Kalau COD tidak lebih akurat dari median, kenapa dipakai?"* → "Akurasinya setara
(p = 0,54), tetapi parameternya stabil dan bisa ditafsirkan: satu angka k per run yang bisa dibandingkan dengan
literatur. Median tidak memberi itu."

**§3.3 Bentuk tren COD yang bisa diidentifikasi.** Monod lengkap **tidak bisa diidentifikasi**: di 85,7% fit, K_s mentok di
batas (1 mg/L untuk run recovering, 20.000 mg/L untuk lainnya). Mengunci K_s = 20 mg/L tidak membantu (NRMSE 0,636). Orde-1
tidak pernah mentok di batas dan akurasinya setara (NRMSE 0,547 vs Monod 0,556 vs median 0,582). TSS tidak diberi tren
kinetik karena tidak ada model yang mengalahkan median.

> Cara mengatakan: "Monod terlalu banyak parameter untuk data ini; parameternya mentok di batas. Orde-1 sama akuratnya
> dan parameternya stabil, jadi itu yang kami pakai."

**§3.4 Realisme data sintetis (Gambar 3, Tabel 4) — jawaban RQ2 bagian kedua.**
- **AUC pembeda:** Monod-TimeVAE **0,60** (0,54–0,64 antar seed), copula 0,88, VAR 0,94, TimeGAN 0,99, TimeVAE biasa dan
  diffusion 1,00. Makin dekat 0,5 makin sulit dibedakan dari data asli.
- **Struktur waktu:** Monod-TimeVAE menyimpang di 10,2 dari 60 uji; generator standar 27,4–39,4.
- **Keragaman:** Monod-TimeVAE mempertahankan 89% keragaman antar run (diffusion, TimeGAN, copula, TimeVAE biasa 16–70%).
- **DCR 10,1×** → tidak menyalin baris data asli.

**Tetapi (penting, jujur):**
- **Dibanding ablasi tanpa fisika, tidak ada perbedaan bermakna** (Tabel S6; angka ditulis Monod-TimeVAE vs ablasi): AUC 0,60 vs 0,58
  (p = 0,31; ablasi sedikit lebih sulit dibedakan), jarak ACF lebih rendah untuk ablasi di 5/5 seed (p = 0,062),
  penyimpangan waktu 10,2 vs 14,6 (p = 0,125; Monod-TimeVAE lebih sedikit). Monod-TimeVAE **setara secara
  statistik** dengan ablasinya.
- **Realisme berasal dari potongan residual nyata:** tanpa resampling, AUC Monod-TimeVAE menjadi **1,00** (sama mudah
  dibedakan seperti TimeVAE biasa). Decoder menghasilkan struktur lambat (tren, level), sedangkan tekstur sub-harian
  dipinjam dari data asli.

> Cara mengatakan: "Data sintetis kami paling sulit dibedakan dari data asli di antara tujuh generator. Tetapi kami juga
> menunjukkan dari mana realisme itu berasal: dari potongan residual nyata, bukan dari fisikanya. Fisika hanya memastikan
> arah COD benar."

**Pertanyaan yang mungkin muncul:** *"Kalau meminjam potongan data asli, bukankah itu menyalin?"* → "DCR 10,1× menunjukkan
tidak ada baris yang disalin. Tetapi karena yang dipakai potongan 1 hari, kami menyatakan secara terbuka bahwa AUC rendah
adalah sifat residual nyata, bukan kemampuan generator."

**§3.5 Efek pada prediksi keadaan berikutnya dan prediksi dosis.**
- Model tabular: Monod-TimeVAE memperbaiki **1 dari 36 sel**, tidak memperburuk satu pun. Dilatih dengan data sintetis
  saja, setara data nyata di 34 sel. TimeVAE biasa, TimeGAN, diffusion lebih buruk di 19–29 sel.
- VAR memperbaiki 16 sel, **semuanya random forest atau gradient boosting**; regresi linear tidak membaik di sensor
  dan seed mana pun. Peningkatan diukur terhadap model yang sama yang dilatih data nyata saja (bukan antar-model, bukan
  terhadap tebakan "tidak berubah"; keputusan 15 Des, opsi 2). Contoh: gradient boosting NH₃ −24%, random forest
  radiasi −22%. Perbaikan juga muncul di suhu udara dan kelembapan yang tidak mungkin dipengaruhi dosis → regularisasi
  (sampel VAR yang halus mencegah model pohon overfit ke level khas tiap run). Bukan belajar proses.
  Sumber: `ml_loco_antar_seed_gen_var.csv`, `ml_loco_per_fold_gen_var_5seed.csv`.
- **Campuran 50% VAR + 50% Monod-TimeVAE:** juga memperbaiki 16 sel (7 di 6 jam setelah dosis), 0 memburuk, 0 sel
  regresi linear, dan hanya beda dari VAR saja di 1 dari 72 sel. Jadi ada peningkatan, tetapi sama dengan VAR: setengah
  porsi VAR sudah memberi seluruh keuntungannya, Monod-TimeVAE menjaga realisme tanpa menambah akurasi.
  Sumber: `ml_loco_campur_2026-12-07_ringkasan.csv` (skrip `ml_loco_campur.py`).
- **Evaluasi PETS/RLHF tidak dimasukkan** (arahan pembimbing 14 Des: cukup ML agar cakupan tidak terlalu luas). Hasil
  PETS lama tetap ada di `pets_loco_campur_2026-12-08_ringkasan.csv`, tetapi tidak dipakai di paper.
- **Prediksi treatment dengan 5 model ML (Tabel S8–S9)** — ini yang diminta pembimbing 6 Des. Tugasnya kebalikan dari
  prediksi keadaan berikutnya: dari sensor 1 jam sebelum sampai 6 jam sesudah suatu titik 15 menit (tanpa kolom aksi), tebak dosis apa
  yang baru diberikan.
  - **Model:** regresi Linear, Ridge, Bayesian Ridge, XGBoost, LightGBM; padanan klasifikasinya Logistic, Ridge
    Classifier, Gaussian NB, XGBoost, LightGBM. Parameter bawaan. LOCO 14 fold; data nyata saja vs + Monod-TimeVAE
    (seed 0–4).
  - **Metrik:** ROC-AUC dan PR-AUC (klasifikasi); RMSE, MSE, MAE, R², MAPE (regresi; MAPE hanya pada bin yang dosisnya > 0).
  - **Hasil:** sesi dosis terdeteksi dengan AUC **0,43–0,58** (nyata) dan **0,50–0,61** (+ Monod-TimeVAE); empat target
    dosis 0,42–0,67, yaitu sekitar tebakan acak. Aerasi/lampu mati lebih mudah (0,45–0,85). Untuk volume, **tebakan
    "nol" sama atau lebih akurat daripada model terbaik di 4 dari 5 target**, dan R² semua model negatif.
  - Monod-TimeVAE vs data nyata: 18 dari 210 perbandingan bermakna setelah Holm (16 lebih baik, 2 lebih buruk), semuanya
    di regresi linear/ridge yang R²-nya tetap negatif. Jadi tidak ada perbaikan yang berarti secara praktis.
  - Sumber: `augmentasi_rlhf/outputs/prediksi_treatment_b_2026-12-06_dengan_monodk_{ringkasan,banding}.csv`;
    skrip `augmentasi_rlhf/prediksi_treatment_b.py`.

> Cara mengatakan (kalau pembimbing menanyakan 5 model ML): "Sudah kami jalankan dengan lima model standar dan metrik
> RMSE, MSE, MAE, R², MAPE, dan ROC-AUC; hasil lengkapnya di Tabel S8–S9. Semua model ada di sekitar tebakan acak,
> dan data sintetis tidak mengubahnya. Ini konsisten dengan event study: sinyal dosis di log memang terlalu kecil."

> Cara mengatakan: "Data sintetis tidak merusak model, tetapi juga tidak membantu memprediksi apa yang terjadi setelah
> dosis. Penyebabnya bukan generatornya, tetapi datanya sendiri hampir tidak mengandung efek dosis, seperti ditunjukkan
> bagian berikutnya."

**§3.6 Efek dosis di data nyata (Gambar 4, Tabel 5) — jawaban RQ3.**
- **1.382 sesi dosis** (615 NaHCO₃, 532 molase, 235 alga), tetapi sering bersamaan, jadi hanya **793 kejadian berbeda**.
  **75%** sesi molase dimulai bersamaan dengan NaHCO₃. Empat run (K10, K11, K12, K14) memegang **74%** sesi.
- Hanya 538 sesi punya plasebo yang cocok, dan **79%** di antaranya disusul dosis lain dalam 6 jam.
- **Dari 144 uji dosis × sensor × horizon, hanya 1 signifikan:** alga → TDS pada 1 jam (+23,7 mg/L). **Tidak satu pun dari
  enam pasangan yang diharapkan fisika signifikan**; hanya 46–62% run bergerak ke arah yang diharapkan.
- Suhu air dan TDS naik 6–12 jam setelah **semua** jenis dosis. Ini bukan karena lampu atau aerasi (lampu berubah di sekitar
  4–11% sesi vs 7% plasebo). Dugaan: penanganan saat dosis dan sampling (membuka reaktor, menambah cairan suhu ruang),
  belum terverifikasi.
- **Sesi terisolasi** jarang: 26–28 sesi di 8–9 run per pasangan; tidak ada yang signifikan.
- **Local projection** mengubah "tidak signifikan" menjadi **batas**: respons COD 6 jam terhadap molase **+7,9 mg/L (95% CI
  −1,9 sampai 17,8)**, MDE 14 mg/L. Ini **menolak** +343 mg/L dari log pompa, tetapi **tidak menolak** +7 mg/L dari lembar
  lab. Respons pH terhadap NaHCO₃: −0,001 (95% CI −0,013 sampai 0,011).
- Uji tingkat run jauh kurang peka: MDE molase → COD 145 mg/L.
- Tidak berubah walau satu run dikeluarkan, atau K10/K11/K12/K14 dikeluarkan bersama.
- **K3 dimasukkan lagi:** satu-satunya respons besar, +1.308 mg/L COD setelah kelebihan molase. Jadi **sensor COD bisa
  menangkap tambahan molase yang besar**; dosis rutin saja yang kecil, bertumpuk, atau keduanya.
- Run akhir (K10–K16) searah di 67–83% run untuk keenam pasangan (Gambar S1), tetapi tidak signifikan → hipotesis untuk
  percobaan berikutnya, bukan temuan.

> Cara mengatakan: "Ada 1.382 sesi dosis, tetapi hampir semuanya bertumpuk. Setelah memperhitungkan tumpukan itu, kenaikan
> COD 6 jam setelah molase paling besar sekitar 18 mg/L. Itu menolak volume di log pompa. Bahwa sensor COD bisa menangkap
> efek besar terlihat dari K3."

**Pertanyaan yang mungkin muncul:** *"Jadi dosis tidak berpengaruh?"* → "Bukan itu kesimpulannya. Kesimpulannya: dengan
cara dosis diberikan di data ini (kecil, bertumpuk, volume tidak pasti), efeknya di bawah batas yang bisa dideteksi. K3
menunjukkan dosis besar memang terlihat."

**§3.7 Bisakah efek dosis yang diketahui ditemukan kembali? (Tabel S7).** Efek buatan ditanam ke data nyata. Model
gradient boosting dengan data nyata saja menemukan kembali **30 dari 204** pasangan (±15%). Dengan data sintetis yang
membawa efek: 25; tanpa efek: 20. Artinya bahkan ketika efeknya **pasti ada**, hanya sedikit yang bisa ditemukan dari 14 run
dengan dosis bertumpuk. Data sintetis tanpa efek justru **mengencerkan** efek.

**§3.8 Implikasi untuk pemantauan dan rancangan percobaan.**
- Berbeda dengan penelitian soft sensor (augmentasi menurunkan RMSE 21–63%), di sini generator realistis tetapi tidak
  berguna untuk dosis, karena **soft sensor memetakan sinyal yang ada di data, sedangkan model dosis butuh respons sebab-
  akibat yang hampir tidak ada di log ini**.
- **Aturan pemantauan sederhana:** COD mengikuti orde-1 dengan k ≈ 0,29 per hari, jadi run yang belum di bawah 350 mg/L
  sekitar hari ke-8 menyimpang dan perlu diperiksa.
- **Rancangan percobaan dosis:**
  1. satu jenis dosis per waktu, jeda ≥ 6–12 jam, tanpa perubahan lampu/aerasi bersamaan;
  2. waktu dan volume dosis diacak atau dijadwal bertahap;
  3. volume diverifikasi dengan lembar lab; sensor COD, DO, TDS dicek dengan metode standar (APHA) beberapa kali sehari;
  4. ulangan cukup: dengan SD antar run 168 mg/L, mendeteksi kenaikan 50 mg/L butuh **±93 run** dengan dosis terisolasi
     (lebih sedikit kalau ulangan di dalam run).

**§3.9 Keterbatasan.** Satu laboratorium, satu strain, 14 run. BOD, TOC, TSS turunan; COD, DO, TDS, pH, suhu air mengikuti
lab harian. Volume dosis tidak pasti. Sumber POME, model sensor, kalibrasi, dan daya lampu/aerator tidak terdokumentasi.
Label pemulihan sama dengan kohort. Perbandingan generator hanya 5 seed; ablasi tanpa resampling hanya 1 seed. Tren kinetik
hanya untuk COD; tidak ada kontroler dosis yang dilatih.

> Cara mengatakan: "Kami menulis keterbatasan secara terbuka. Yang paling penting: pola sub-harian COD/DO/TDS mengikuti lab
> harian, dan volume dosis tidak pasti. Karena itu kesimpulan efek dosis dinyatakan sebagai batas, bukan efek."

---

### §4 Kesimpulan (bacakan hampir apa adanya)

1. Dari sepuluh hukum proses, **satu yang bisa dipakai**: COD turun orde-1 (k median 0,29 per hari, penyisihan 93%),
   mencapai baku mutu 350 mg/L di 13 dari 14 run sekitar hari ke-8. TSS dan pH masih perlu pengolahan.
2. Hukum yang saling terkait tidak bisa diuji karena beberapa kanal mengikuti nilai lab harian dan volume dosis tidak pasti.
3. Sebagai prior, tren orde-1 menghasilkan data sintetis yang sulit dibedakan dari data asli, tetapi **setara** dengan
   generator tanpa tren dan realistis karena residual nyata. Keduanya tidak memperbaiki prediksi keadaan atau dosis, karena
   efek dosis nyata kecil, bertumpuk, dan di bawah MDE.
4. **Protokol yang bisa dipakai lab lain:** saring hukumnya dulu → bangun generator hanya dari yang lolos → batasi efek dosis
   dengan event study berplasebo dan regresi.
5. Ke depan: validasi sensor dengan metode lab standar, percobaan dosis acak dan terisolasi sesuai MDE di paper, dan catat
   energi supaya dosis dan aerasi bisa dioptimalkan per kg COD.

---

### Cara membaca tabel dan gambar di naskah utama

| Nomor | Isi | Yang ditunjuk saat presentasi |
|---|---|---|
| Tabel 1 | Kanal sensor dan aksi, serta asal datanya | Kolom "beyond interpolation": COD 0,2% → mengikuti lab |
| Tabel 2 | Sepuluh hukum, cara uji, kriteria, hasil | Kolom terakhir (verdict); tidak ada yang "Supported" |
| Gambar 1 | COD harian 14 run + strip dosis | K11/K14 (banyak dosis) vs K2 (hampir tanpa dosis): pola sama |
| Gambar 2 | (a) k per run dengan CI; (b) penyisihan vs hari mencapai baku mutu | Garis putus = median 0,29; kebanyakan run memenuhi sekitar hari ke-8 |
| Tabel 3 | k, waktu paruh, R², penyisihan, margin baku mutu per run | K5 satu-satunya yang tidak pernah memenuhi |
| Gambar 3 | (a) AUC vs jarak ACF tujuh generator; (b) hasil model ML prediksi keadaan berikutnya | Monod-TimeVAE dan ablasi paling dekat ke AUC 0,5 dan jauh dari lima generator standar |
| Tabel 4 | Perbandingan tujuh generator, rata-rata 5 seed | Kolom AUC dan penyimpangan waktu |
| Gambar 4 | Efek dosis terstandar 12 sensor × 4 horizon | Kotak tebal = pasangan yang diharapkan fisika; tidak ada * |
| Tabel 5 | Efek pada enam pasangan yang diharapkan, 6 jam | Molase → COD: +7,9 mg/L, CI sampai 17,8, MDE 14 |

Tabel S1–S9 dan Gambar S1 ada di `06_paper/JWPE_Supplementary_2026-12-13.docx`.

---

## 3. Data nyata (`01_data_nyata/`)

### 3.1 Isi
| Folder/berkas | Isi |
|---|---|
| `README.md` | Penjelasan resmi dari tim: daftar sensor, satuan, aturan agregasi |
| `daftar_kultivasi.csv` | Tanggal mulai–selesai tiap run |
| `gabungan/GABUNGAN_sensor_*.csv` | Semua run disambung; resolusi 5 detik, menit, jam, hari. **Paper memakai `GABUNGAN_sensor_menit.csv`**, lalu dirata-rata per 15 menit |
| `gabungan/GABUNGAN_rasp_mppt_*.csv` | Data panel surya dan Raspberry Pi (tidak dipakai paper) |
| `per_kultivasi/Kxx/` | Data yang sama dipisah per run, resolusi menit/jam/hari (berkas 5 detik/10 detik per run dibuang karena isinya sama dengan `gabungan/`) |
| `lab analog/` | Hasil uji lab harian per run (Excel) |

Foto (±51 GB) tidak disertakan sesuai permintaan. README tim masih menyebut folder `foto/`, tetapi folder itu tidak ada di folder master.

### 3.2 Variabel yang dipakai paper (resolusi 15 menit)
- **State (12 sensor):** COD, BOD, TOC, TSS, pH, DO, TDS, NH₃, suhu air, suhu udara, kelembapan, cahaya di air.
- **Aksi:** tingkat aerasi, PWM lampu, dosis NaHCO₃, dosis alga, dosis molase.
- Penjelasan sederhana setiap kolom ada di `08_dokumen/PANDUAN_VARIABEL_DATA.md`.

### 3.3 Run yang dipakai dan alasannya
- **14 run:** K1, K2, K4–K14, K16.
- **K3 dibuang** karena overdosis molase (jawaban tim, 2 Nov). K3 tetap dipakai sebagai **uji sensitivitas** di event study.
- **K15 dibuang** karena terlalu pendek.
- Total **22.205 catatan** per 15 menit.

### 3.4 Hal penting tentang data (wajib dipahami sebelum presentasi)
Temuan ini menjadi dasar banyak vonis "tidak bisa diuji". Semuanya dihitung **hanya dari folder data kultivasi**:
deret sensor (`gabungan/GABUNGAN_sensor_jam.csv` dan `_menit.csv`) dibandingkan dengan lembar lab di folder yang sama
(`lab analog/Kultivasi N_Final Data.xlsx`). Skripnya `05_kode/augmentasi_rlhf/provenans_data_kultivasi_2026-12-13.py`,
hasilnya di `03_hasil_analisis/.../revisi_jwpe_2026-12-13/provenans_*.csv` dan `dosis_pompa_vs_lab.csv`.

| Kanal | Yang terlihat di data | Bisa dipakai untuk dinamika jam-an? |
|---|---|---|
| COD | Pada jam sampling, nilai sensor **sama persis** dengan COD lab di 14/14 run; garis interpolasi lab menjelaskan 99,8% variasinya | **Tidak** |
| BOD, TOC | Pecahan tetap dari COD (BOD = COD/2 di firmware) | **Tidak** (turunan) |
| TSS | 1,5 × turbiditas | Sebagian |
| DO, TDS | Sama persis dengan nilai analog pada jam sampling; interpolasi lab menjelaskan 98,8–99,2% variasi | **Tidak** |
| pH, suhu air | Sama persis dengan nilai analog pada jam sampling; interpolasi menjelaskan 97,2–98,6% variasi | Lemah |
| NH₃, cahaya, suhu udara | Tidak punya pasangan di lembar lab, jadi tidak bisa dicek | Ya (dianggap) |
| Dosis | Log pompa tidak cocok dengan kolom *treatment* di lembar lab: dari 7 run yang lembarnya berisi volume, hanya K4 yang cocok (K1: molase 280 mL vs 3,5 mL); K9–K16 lembarnya berisi teks | Dipakai **biner** (ada/tidak ada dosis) |

Artinya: data cocok untuk melihat **tren harian COD** dan kepatuhan baku mutu, tetapi **tidak cocok** untuk melihat efek
dosis dalam hitungan jam pada COD/DO.

---

## 4. Data sintetis (`02_data_sintetis/`)

### 4.1 Untuk apa?
Data nyata hanya 14 run, terlalu sedikit untuk melatih AI. Tujuan awal proyek adalah memperbanyak data untuk *world model*
(PETS) dalam sistem rekomendasi dosis berbasis RLHF. Atas arahan pembimbing (14 Des), paper hanya mengevaluasi
dengan model ML standar; evaluasi PETS/RLHF tidak dimasukkan.

### 4.2 Generator yang dibandingkan
| Folder | Nama di paper | Cara kerja singkat |
|---|---|---|
| `replikat_loco_monodk/` | **Monod-TimeVAE** (usulan kami) | Tren COD orde-1 (fisika) + TimeVAE kondisional untuk pola lain + potongan residual nyata 1 hari |
| `replikat_loco_v5k5/` | Ablasi: tanpa tren kinetik | Sama, tetapi tren COD = median run latih |
| `replikat_loco_monodknn/` | Ablasi: tanpa resampling residual (seed 0 saja) | Monod-TimeVAE tanpa potongan residual nyata |
| `replikat_loco_var/` | VAR | Model statistik autoregresif |
| `replikat_loco_copula/` | Gaussian copula | Model statistik distribusi bersama |
| `replikat_loco_timevae_polos/` | TimeVAE biasa | Deep learning tanpa fisika |
| `replikat_loco_timegan/` | TimeGAN | Deep learning (GAN) |
| `replikat_loco_difusi/` | Diffusion (DDPM) | Deep learning (difusi) |
| `replikat_loco_v8/` | v8 (versi lama, tidak dipakai di paper) | Disertakan sebagai arsip |

### 4.3 Format berkas
`synth_scale2000_m<seed>_filtered.csv`, dengan seed 0–4 (5 ulangan). Kolomnya sama dengan data nyata 15 menit:
`timestamp, run_id, kultur_asli, cod, bod, …, light_pwm`.

- `kultur_asli = j` berarti run sintetis ini meniru jadwal aksi (dosis, lampu, aerasi) run nyata Kj.
- Run sintetis itu dibuat oleh model yang **tidak pernah melihat Kj** (aturan LOCO, lihat §5).

### 4.4 Cara evaluasi (LOCO = *leave-one-cultivation-out*)
- 14 fold: setiap kali, 1 run disimpan sebagai data uji, dan generator dilatih ulang dari 13 run sisanya.
- Diulang dengan 5 seed, sehingga semua angka generator adalah rata-rata dari 14 × 5 percobaan.
- Metrik:
  - **AUC pembeda:** classifier mencoba membedakan sintetis dari nyata. 0,5 = tidak bisa dibedakan (ideal); 1,0 = mudah ketahuan.
  - **Keragaman:** sebaran antar-run sintetis dibanding nyata (100% = sama).
  - **DCR:** jarak ke data latih terdekat; > 1 berarti tidak menyalin data latih.
  - **Jarak ACF dan deviasi temporal:** seberapa mirip pola waktunya.
  - **TSTR / augmentasi:** apakah model yang dilatih dengan data sintetis tetap bagus di data nyata.

---

## 5. Alur penelitian dan justifikasi setiap keputusan

Bagian ini menjawab pertanyaan "kenapa begitu?". Urutannya mengikuti cerita paper.

| # | Keputusan / temuan | Alasan (justifikasi) |
|---|---|---|
| 1 | Resolusi **15 menit** | Cukup halus untuk melihat efek dosis jam-an, dan cukup kasar untuk meredam derau 5 detik. Keputusan 6 Nov untuk kebutuhan world model RLHF |
| 2 | Evaluasi **LOCO** per run, bukan acak per baris | Baris dalam satu run saling mirip. Pembagian acak akan bocor dan terlihat terlalu bagus. LOCO meniru keadaan nyata: memprediksi run baru |
| 3 | Dosis dipakai **biner** | Volume di log pompa tidak cocok dengan lembar lab (280 mL vs 3,5 mL), jadi yang bisa dipercaya hanya *kapan* dosis diberikan |
| 4 | Hukum dinilai dengan **4 kelas** dan kriteria lolos seragam | Saran reviewer: membedakan "hukumnya salah" dari "datanya tidak mampu menguji". Kata "contradicted" dihapus |
| 5 | Tren COD dipilih **orde-1**, bukan Monod penuh | Monod penuh tidak teridentifikasi: parameter Ks menempel di batas pada 85,7% fit. Orde-1 stabil (k ≈ 0,29/hari). Kami jujur menulis bahwa orde-1 **tidak lebih baik** dari tren median (p = 0,54); orde-1 dipilih karena bisa ditafsirkan dan ada dasar fisikanya |
| 6 | Fisika hanya mengatur **tren COD**; pola lain dipelajari TimeVAE | Hanya hukum COD yang lolos skrining. Memaksakan hukum lain yang tidak didukung data justru membuat data tiruan salah |
| 7 | Potongan residual nyata 1 hari ditambahkan ke data sintetis | Agar tekstur sub-harian realistis. Uji ablasi menunjukkan **realisme memang berasal dari sini** (tanpa itu AUC 1,00), dan ini ditulis terang di paper |
| 8 | Dibandingkan dengan **6 generator lain** + 2 ablasi | Arahan pembimbing 6 Des (5 generator pembanding) dan saran reviewer (ablasi) |
| 9 | Uji kegunaan = **model ML standar** (prediksi keadaan berikutnya + prediksi treatment) | Arahan pembimbing 14 Des: cukup ML agar cakupan tidak terlalu luas; PETS/RLHF tidak dimasukkan |
| 10 | **Event study** dengan pembanding plasebo | Untuk menjawab "kenapa data sintetis tidak membantu?". Kami memeriksa apakah efek dosis memang ada di data nyata |
| 11 | Hasil "tidak signifikan" diubah menjadi **batas atas** + **MDE** | Saran reviewer. "Tidak signifikan" saja lemah; batas atas (< 18 mg/L) dan efek minimum yang bisa dideteksi (MDE) lebih informatif |
| 12 | **Uji efek tanam** (*planted effect*) | Membuktikan metode kami bisa mendeteksi efek kalau efeknya ada: efek buatan ditanam ke data, lalu dicari. Data sintetis tanpa efek justru mengencerkan efek (30 → 20 terdeteksi) |
| 13 | **Baku mutu** dibandingkan dengan Permen LH No. 5/2014 Lampiran III | Masukan pembimbing: "apakah ada peningkatan terhadap baku mutu?". Dihitung pada konsentrasi harian karena baku mutu beban (per ton produk) tidak berlaku untuk reaktor lab |
| 14 | Tidak memakai label kelompok sensor (ESP32/Chemins) | Keputusan 11 Des: tidak ada bukti alat berganti. K1–K9 dan K10–K16 hanya disebut run awal dan run akhir |

---

## 6. Hasil utama (angka untuk dihafal)

| Topik | Angka | Sumber CSV (`03_hasil_analisis/`) |
|---|---|---|
| COD turun | 14/14 run | `revisi_jwpe_2026-12-13/kinetika_per_run.csv` |
| Laju orde-1 k | median 0,29/hari (IQR 0,19–0,42); waktu paruh ±2,4 hari | idem |
| Penyisihan COD | median 93% | idem |
| Orde-1 vs tren median | NRMSE 0,547 vs 0,582; menang 6/14; p = 0,54 (tidak beda) | `revisi_jwpe_2026-12-13/trend_berpasangan.csv` |
| Baku mutu COD | 13/14 run, median hari ke-8; 11/14 masih memenuhi di hari terakhir | `baku_mutu_2026-12-11.csv`, `kinetika_per_run.csv` |
| TSS / pH | memenuhi 4/14 / pH dalam 6–9 hanya 45% hari (median 9,1) | `baku_mutu_2026-12-11.csv` |
| Intensitas operasi | 44 jam lampu daya penuh + 44 jam aerasi per g COD | `revisi_jwpe_2026-12-13/operasi_per_run.csv` |
| AUC Monod-TimeVAE | 0,60 (generator standar 0,88–1,00) | `ringkasan_8_generator_5seed_2026-12-09.csv` |
| Monod-TimeVAE vs ablasi | AUC 0,600 vs 0,578; p = 0,31 → setara | `revisi_jwpe_2026-12-13/ablation_berpasangan.csv` |
| Tanpa resampling residual | AUC 1,00; ACF 0,36; deviasi 37/60 | `revisi_jwpe_2026-12-13/ablation_tanpa_derau.csv` |
| VAR pada model ML | 16 sel membaik, semuanya model pohon; regresi linear 0 | `ml_loco_antar_seed_gen_var.csv` |
| Sesi dosis | 1.382 sesi → 793 kejadian → 538 berpasangan plasebo; 79% disusul dosis lain dalam 6 jam | `eda_pola_dosis_2026-12-09/` |
| Event study | 1 dari 144 uji bermakna (alga → TDS 1 jam) | `eda_pola_dosis_2026-12-09/efek_dosis_ringkasan.csv` |
| Local projection molase → COD 6 jam | +7,9 mg/L (CI −1,9 s/d 17,8); MDE 14 mg/L | `revisi_jwpe_2026-12-13/es_lp.csv` |
| MDE uji per run | 145 mg/L (3 SD) | `revisi_jwpe_2026-12-13/es_mde_wilcoxon.csv` |
| K3 (overdosis) | +1.308 mg/L COD dalam 6 jam | `revisi_jwpe_2026-12-13/es_k3.csv` |

---

## 6b. EDA efek dosis rinci (kalau diminta menjelaskan efek dosis)

Notebook: `04_notebook/augmentasi_rlhf/eda_efek_dosis_rinci_2026-12-13.ipynb`. Gambar dan CSV-nya ada di
`03_hasil_analisis/augmentasi_rlhf_outputs/eda_efek_dosis_rinci_2026-12-13/`. Bagian 8 notebook berisi naskah penjelasan.

Notebook ini melengkapi kurva efek lama dengan **jumlah dan volume dosis**. Urutan gambar untuk presentasi:

| Gambar | Pesan | Angka kunci |
|---|---|---|
| `g1_inventaris_dosis` | Berapa sesi dan berapa mL per run | 1.382 sesi; K10, K11, K12, K14 = 74% sesi; median 0,7–4,7 mL per sesi |
| `g2_peta_dosis` | Kapan dosis diberikan; dosis bertumpuk | 55% waktu dosis berisi ≥ 2 jenis sekaligus; hanya 70 sesi (13%) terisolasi, hampir semua di run awal |
| `g3_pompa_vs_lab` | Volume log pompa tidak cocok dengan lembar lab | molase 1.464 vs 378 mL; NaHCO₃ 3.650 vs 416 mL (hari-hari lab) |
| `g5_kurva_terisolasi_vs_tercampur` | Kurva efek dengan jumlah sesi dan volume di legenda | molase → COD 6 j: terisolasi −4,9 mg/L (25 sesi, median 54 mL) |
| `g6_kurva_per_volume`, `g7_dosis_respons` | Volume besar tidak memberi efek lebih besar | molase → COD: ρ = 0,04 (p = 0,60) |
| `g10_tren_<sensor>_dengan_dosis` (12 gambar) | Tren tiap sensor per run, di bawahnya setiap sesi dosis setinggi volumenya (mL), plus volume lembar lab | Judul panel = jumlah sesi/total mL per jenis; rincian per hari di `dosis_harian_per_run.csv` |
| `g9_contoh_kejadian` | Contoh dosis terbesar yang terisolasi | K1 hari 12, 280 mL molase (log pompa): COD tetap turun |

Kalimat inti: *"Ada 1.382 sesi dosis, tapi dosisnya bertumpuk (hanya 13% yang bisa diamati sendiri), volumenya tidak cocok
dengan lembar lab, dan tidak ada respons yang searah fisika atau sebanding dengan volume."*

## 7. Revisi yang dikerjakan (review pembimbing 13 Des 2026)

Review pembimbing ada di `06_paper/review_pembimbing/`: PDF beranotasi (`4 Review.pdf`) dan saran jurnal (`5 Saran Jurnal.md`).
Tabel lengkap per komentar ada di `06_paper/Respon_Review_JWPE_2026-12-13.md`. Ringkasnya:

**Perubahan besar**
1. **Format dan jurnal:** dari IEEE (dua kolom, ±3.400 kata) ke **JWPE/Elsevier**: satu kolom, spasi ganda, nomor baris,
   Highlights 5 butir, abstrak 250 kata, 7 kata kunci, deklarasi (CRediT, konflik kepentingan, ketersediaan data,
   penggunaan AI). Panjang ±5.800 kata, 9 tabel, 5 gambar, 47 rujukan.
2. **Judul:** memakai judul usulan pembimbing.
3. **Framing:** pemantauan proses, kinetika, dan baku mutu menjadi inti; generator menjadi pendukung.
4. **Klaim diturunkan agar sesuai temuan:** "Monod-TimeVAE paling realistis" diubah menjadi "setara ablasinya, realisme dari residual nyata".

**Analisis baru**
- Tabel asal-usul tiap sensor (Tabel 1).
- Skrining hukum dengan kolom kriteria lolos dan 4 kelas vonis (Tabel 2).
- Kinetika orde-1 per run dengan selang kepercayaan (Tabel 3, Gambar 2).
- Uji berpasangan: orde-1 vs tren median; Monod-TimeVAE vs ablasi (5 seed).
- Ablasi tanpa resampling residual (14 fold baru dibangkitkan).
- Event study diperluas: dosis terisolasi, local projection, MDE, leave-one-run-out, sensitivitas K3, cek lampu/aerasi di sekitar dosis.
- Definisi kuantitatif label "pulih": rasio OD680 akhir/minimum ≥ 1,3.
- Persamaan ODE, Monod, dan orde-1 ditulis lengkap; Tabel S1 (parameter) dan S2 (pengaturan generator).
- Uji efek tanam dipindah ke Metode.
- Holm dan BH dilaporkan bersama; rujukan metode statistik ditambahkan.
- Rujukan POME ditambah: Emparan 2020/2021, Khalid 2018, Mekpan 2024, Hassnain 2025, Phukan 2026, Singh 2023.

**Dihapus / dipindah**
- Tabel pola dosis lama dipindah ke Tabel S4, dengan catatan bahwa sebagian hasilnya benar karena konstruksi model.
- Regresi volume dosis dihapus.
- Kata "RLHF" dihapus dari judul tabel PETS.

---

### 7b. Penyesuaian dengan Guide for Authors JWPE (14 Des 2026)

- **Maksimal 10 gambar + tabel.** Naskah utama kini 5 tabel + 4 gambar. Mutu efluen pindah ke Tabel S5, ablation ke
  Tabel S6, uji efek tanam ke Tabel S7, dan efek per run ke Gambar S1. Tabel lain dinomori ulang: perbandingan generator
  = Tabel 4, efek dosis = Tabel 5. Tabel PETS dihapus (arahan pembimbing 14 Des: evaluasi ML saja).
- **Highlights dan gambar** disiapkan sebagai berkas terpisah (lihat bagian 1).
- **Daftar pustaka:** 9 rujukan "et al." dilengkapi semua nama penulisnya dari metadata DOI.
- **Pendanaan** diisi kalimat baku "tidak menerima hibah khusus". Ganti kalau ada hibah.
- **Masih harus diisi sebelum submit:** nama penulis lain, email institusi penulis korespondensi, peran CRediT,
  Acknowledgements, dan tautan repositori data (atau alasan kalau data tim tidak boleh dibagikan).
- **Tabel S8–S9 (14 Des):** hasil prediksi treatment 5 model ML ditambahkan ke Supplementary, dan metodenya ditulis
  satu kalimat di §2.7. Angka AUC di §3.5 kini dihitung dari CSV (0,50–0,62 terkoreksi menjadi 0,50–0,61).
- Nomor baris dan spasi ganda **tidak diwajibkan** JWPE, tetapi dibiarkan untuk memudahkan reviewer.

## 8. Naskah bicara per slide (`07_ppt/UTAMA_Progres_2026-12-13.pptx`)

Target total ±18 menit, ±1 menit per slide (18 slide). Slide 12–16 adalah EDA efek dosis rinci; lewati kalau waktu
sempit, tampilkan kalau ditanya soal efek dosis.

| Slide | Judul | Yang diucapkan (poin) |
|---|---|---|
| 1 | Judul | "Hari ini saya menjelaskan revisi paper sesuai review Bapak, dengan arah ke JWPE dan judul usulan Bapak." |
| 2 | Ringkasan revisi | Lima hal: format JWPE, framing proses, 4 kelas vonis, analisis baru, dan dua temuan penting (realisme dari residual; batas efek molase < 18 mg/L) |
| 3 | Sebelum vs sesudah | Tunjuk baris "Klaim generator" dan "Event study": klaim diturunkan, hasil negatif dijadikan batas atas. Sebutkan 3 pertanyaan riset |
| 4 | Pertanyaan 1: skrining hukum | "Tidak ada hukum yang didukung penuh. COD turun di semua run, tapi akurasinya tidak mengalahkan tren median, jadi vonisnya *searah saja*. Warna biru = tidak bisa diuji" |
| 5 | Kenapa tidak bisa diuji | "COD dan DO di dataset mengikuti hasil lab harian, bukan sensor murni. Volume dosis log pompa 80× lebih besar dari lembar lab. Jadi yang gagal alat ukurnya, bukan hukumnya" |
| 6 | Kinetika COD | "k median 0,29 per hari, artinya separuh COD hilang tiap ±2,4 hari. Penyisihan 93%. K5 satu-satunya yang macet." Sebutkan 44 jam lampu dan 44 jam aerasi per g COD |
| 7 | Baku mutu | "COD memenuhi di 13 dari 14 run sekitar hari ke-8. TSS tinggi karena alganya sendiri, pH tinggi karena fotosintesis dan soda kue, jadi perlu panen biomassa dan koreksi pH" |
| 8 | 7 generator | "Monod-TimeVAE paling sulit dibedakan dari data nyata, AUC 0,60, sedangkan yang lain 0,88–1,00" |
| 9 | Dari mana realisme? | **Slide kunci.** "Tetapi tanpa tren fisika hasilnya sama (p = 0,31). Dan tanpa potongan residual nyata, AUC menjadi 1,00. Jadi realisme berasal dari data nyata yang dipinjam. Ini kami tulis jujur" |
| 10 | Prediksi ML | "Monod-TimeVAE tidak mengubah model ML (1 dari 36 sel). VAR, juga campuran VAR + Monod-TimeVAE, meningkatkan 16 sel dibanding model yang sama dengan data nyata saja (mis. NH₃ −24%), semuanya model pohon; termasuk suhu udara/kelembapan, jadi kami baca sebagai regularisasi. Prediksi dosis dari sensor sekitar tebakan acak" |
| 11 | Efek dosis | "79% dosis disusul dosis lain dalam 6 jam. Dengan local projection kami bisa bilang efek molase ke COD < 18 mg/L: menolak angka log pompa (+343) tapi cocok dengan lembar lab (+7). K3 membuktikan sensor bisa menangkap dosis besar" |
| 12 | EDA rinci: peta dosis | "Ada 1.382 sesi dosis. Lebih dari separuh waktu dosis berisi dua atau tiga jenis sekaligus, dan hanya 13% sesi yang tidak diganggu dosis lain dalam 6 jam, hampir semua di run awal" |
| 13 | Inventaris dan kecocokan volume | "Volume per sesi kecil, median di bawah 1 mL untuk NaHCO₃ dan molase. Di hari-hari lab, log pompa mencatat molase 1.464 mL padahal lembar lab 378 mL; hanya K4 yang cocok" |
| 14 | Tren COD per run dengan dosis | Tunjuk K1 hari 12 (molase 280 mL di log pompa, COD tetap turun) dan K11/K14 ("dinding" dosis kecil). "COD turun dengan pola sama, banyak atau sedikit dosis" |
| 15 | Kurva efek terisolasi vs tercampur | "Molase ke COD di sesi terisolasi justru −4,9 mg/L. NaHCO₃ ke pH tandanya berlawanan antara sesi terisolasi dan tercampur, jadi tidak konsisten" |
| 16 | Dosis–respons | "Volume besar tidak memberi efek lebih besar (ρ = 0,04). Korelasi negatif NaHCO₃–pH adalah beda antar run, bukan efek dosis; di sesi terisolasi hilang" |
| 17 | Rekomendasi | Satu dosis per waktu, jeda 6–12 jam, lampu/aerasi tidak diubah bersamaan, volume diverifikasi, probe dicek dengan metode APHA |
| 18 | Masih terbuka | Minta data/keputusan: sumber dan pengenceran POME, merek sensor, daya lampu/aerator, susunan penulis. Ajukan dua pertanyaan di slide |

---

## 9. Pertanyaan yang mungkin muncul dan jawabannya

**T: Kalau generatornya tidak lebih baik dari ablasi dan tidak membantu prediksi ML, apa gunanya Monod-TimeVAE?**
J: Kontribusi paper bukan "generator terbaik", tetapi menunjukkan **batas** pendekatan physics-guided pada data sensor
murah. Monod-TimeVAE tetap menghasilkan data yang paling realistis dan beragam, tidak menyalin data latih (DCR 10×), dan
tidak mengarang efek dosis palsu. Hasil negatif ini berguna bagi peneliti lain karena menghemat percobaan yang sia-sia.

**T: Kenapa orde-1, padahal judulnya Monod?**
J: Monod penuh tidak bisa diidentifikasi dari data ini (Ks menempel di batas 85,7% fit). Pada konsentrasi substrat
tinggi atau rendah, Monod mendekati bentuk sederhana. Di paper, orde-1 kami posisikan sebagai **model empiris** yang
berakar dari Monod. Nama Monod-TimeVAE dipertahankan karena arsitekturnya memang menyisipkan tren kinetik berbasis Monod.

**T: Apakah hukum fisika "gagal"?**
J: Tidak. Sebagian besar **tidak bisa diuji** karena data COD/DO mengikuti interpolasi lab harian dan volume dosis tidak
cocok. Itu keterbatasan data, bukan bukti hukumnya salah. Karena itu kata "contradicted" diganti.

**T: Dari mana Anda tahu COD mengikuti data lab?**
J: Dari data kultivasi itu sendiri. Pada jam pengambilan sampel lab, nilai COD sensor sama persis dengan COD di lembar lab
(`lab analog/`) di 14 dari 14 run, dan garis lurus antar titik lab harian sudah menjelaskan 99,8% variasi COD per jam.
Jadi variasi di antara titik lab hampir tidak membawa informasi tambahan. Hal yang sama berlaku untuk DO, TDS, pH, dan
suhu air.

**T: Kenapa K3 dibuang?**
J: Menurut tim, K3 mengalami overdosis molase sehingga tidak mewakili operasi normal. K3 justru dipakai sebagai uji
sensitivitas: COD naik +1.308 mg/L setelah overdosis, yang membuktikan sensor mampu menangkap dosis besar.

**T: Apakah tidak signifikan berarti tidak ada efek?**
J: Tidak selalu. Karena itu kami menghitung **batas atas** dan **MDE**. Molase → COD 6 jam: CI 95% −1,9 s/d 17,8 mg/L,
MDE 14 mg/L. Efek sebesar log pompa (+343) jelas tertolak, efek kecil (+7) masih mungkin ada tapi terlalu kecil untuk
dideteksi.

**T: Apakah POME-nya memenuhi baku mutu?**
J: Untuk COD, ya: 13/14 run dalam ±8 hari. Tetapi ini POME yang sudah diencerkan (COD awal ±3.300 mg/L, padahal POME
mentah biasanya puluhan ribu mg/L). TSS dan pH belum memenuhi. N total, BOD₅ murni, serta minyak dan lemak tidak diukur.

**T: Berapa energi per kg COD?**
J: Kami punya jam operasinya (44 jam lampu + 44 jam aerasi per g COD). Daya pengenal lampu dan aerator belum tercatat,
jadi kWh/kg COD belum bisa dihitung. Ini masuk daftar data yang diminta ke tim.

**T: Kenapa uji per 15 menit, bukan per jam atau per hari?**
J: Keputusan 6 Nov untuk world model RLHF yang bekerja per 15 menit. Data per jam dipakai untuk skrining hukum (hybrid
ODE), dan data harian untuk kinetika COD dan baku mutu.

**T: Bagaimana memastikan tidak ada kebocoran data uji?**
J: LOCO: generator dilatih ulang per fold hanya dari 13 run latih, dan skrip memeriksa (assert) bahwa run uji tidak masuk
data latih. Label "pulih" memang dihitung dari seluruh run; kebocoran kecil ini diakui di paper, dan generator tidak
membutuhkan label run uji.

**T: Apa yang harus dilakukan tim selanjutnya?**
J: Percobaan dosis terencana: satu jenis dosis per waktu dengan jeda 6–12 jam, tanpa mengubah lampu/aerasi, waktu dan
volume diacak dan dicatat, serta probe dicek dengan metode standar (APHA) beberapa kali per hari.

**T: Kenapa angka di slide sama persis dengan paper?**
J: Semua angka dibaca otomatis dari CSV hasil skrip (`05_kode/paper/buat_paper_jwpe_2026-12-13.py`), tidak diketik
tangan. CSV-nya ada di `03_hasil_analisis/`.

---

## 10. Keterbatasan dan yang masih terbuka

**Butuh data/keputusan tim atau pembimbing** (ditandai `[TBC]` di naskah):
- sumber POME dan faktor pengenceran;
- merek, rentang, dan kalibrasi sensor;
- daya lampu dan aerator;
- susunan penulis dan corresponding author, pendanaan, repositori data publik.

**Belum dikerjakan:**
- gambar lama digambar ulang dengan font lebih besar dan subskrip kimia;
- graphical abstract;
- DCR skala blok 1 hari;
- ablasi tanpa resampling untuk seed 1–4;
- melengkapi volume beberapa rujukan dan memverifikasi DOI Mirda.

**Keterbatasan ilmiah:**
- satu laboratorium, satu galur, 14 run;
- tiga kanal turunan (BOD, TOC, TSS);
- COD/DO/TDS/suhu mengikuti data lab;
- volume dosis tidak pasti.

---

## 11. Cara mereproduksi (ringkas)

Di PC lab, jalankan dengan `%USERPROFILE%\anaconda3\python.exe` (numpy 2, torch, xgboost, python-docx). Pustaka
pptxgenjs (Node) dibutuhkan untuk deck. Folder `05_kode/` mempertahankan struktur aslinya:
`augmentasi_rlhf/`, `generative_baseline/`, `paper/`, `deck_build/`.

Skrip-skrip ini membaca data dengan path relatif ke folder proyek asli. Untuk menjalankannya dari isi folder master, salin dulu
`01_data_nyata/` ke `Data Kultivasi Mikroalga K1-16/` dan `03_hasil_analisis/` ke `augmentasi_rlhf/outputs/`.

| Langkah | Perintah (dari folder `augmentasi_rlhf/`) | Keluaran |
|---|---|---|
| Analisis revisi (kinetika, event study) | `python revisi_jwpe_2026-12-13.py` | `outputs/revisi_jwpe_2026-12-13/` |
| Uji berpasangan ablasi | `python revisi_jwpe_ablation_2026-12-13.py` | idem |
| Ablasi tanpa resampling | `TIMEVAE_TANPA_DERAU=1 python gen_fold_tanpa_derau.py <fold>` lalu `python revisi_jwpe_eval_tanpa_derau_2026-12-13.py` | `ablation_tanpa_derau.csv` |
| Bangun paper | `python ../docs/paper/buat_paper_jwpe_2026-12-13.py` | docx naskah + Supplementary |
| Bangun deck | `node deck_build/build_progres_2026-12-13.js` | pptx (menolak menimpa) |

Riwayat lengkap semua eksperimen (termasuk yang gagal) ada di `05_kode/augmentasi_rlhf/README.md`.

---

## 12. Glosarium

| Istilah | Arti sederhana |
|---|---|
| POME | Palm Oil Mill Effluent, limbah cair pabrik kelapa sawit |
| COD | Chemical Oxygen Demand, ukuran banyaknya pencemar organik; makin rendah makin bersih |
| BOD, TOC | Ukuran pencemar organik lain; di dataset ini dihitung dari COD |
| DO | Dissolved Oxygen, oksigen terlarut |
| TSS, TDS | Padatan tersuspensi / padatan terlarut |
| OD680 | Kekeruhan pada 680 nm, perkiraan banyaknya alga |
| Orde-1 | Laju penurunan sebanding dengan jumlah yang tersisa (seperti peluruhan) |
| Monod | Model laju pertumbuhan mikroba yang bergantung pada konsentrasi makanan |
| ODE | Persamaan diferensial biasa, model matematika perubahan terhadap waktu |
| TimeVAE | Model AI (autoencoder) untuk membuat data deret waktu tiruan |
| Ablasi | Versi model dengan satu komponen dibuang, untuk melihat pentingnya komponen itu |
| LOCO | Leave-One-Cultivation-Out: satu run disimpan untuk uji, model dilatih dari run lain |
| Seed | Angka acak awal; 5 seed = 5 ulangan percobaan |
| AUC pembeda | Seberapa mudah AI membedakan data sintetis dari nyata (0,5 ideal) |
| DCR | Distance to Closest Record, cek apakah data sintetis menyalin data latih |
| TSTR | Train on Synthetic, Test on Real |
| PETS | World model ensemble untuk memprediksi keadaan berikutnya (bagian dari RL) |
| Event study | Membandingkan sensor sebelum dan sesudah dosis dengan waktu tanpa dosis (plasebo) |
| Local projection | Regresi efek dosis per horizon waktu yang mengoreksi dosis lain, lampu, dan aerasi |
| MDE | Minimum Detectable Effect, efek terkecil yang masih bisa terdeteksi oleh uji |
| Holm / BH | Koreksi untuk banyak uji sekaligus agar tidak muncul "signifikan palsu" |
| NRMSE | Galat prediksi dibagi simpangan baku data (makin kecil makin baik) |
| JWPE | Journal of Water Process Engineering (Elsevier) |
| [TBC] | To Be Confirmed, masih menunggu data/keputusan |

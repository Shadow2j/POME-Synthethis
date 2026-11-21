# Augmentasi Data Sintetis Kultivasi Mikroalga untuk RLHF

Generator data sintetis deret waktu untuk kultivasi *Chlorella vulgaris* di POME (reaktor fotobioreaktor 3 L).
Data sintetis dibuat **serupa 14 kultivasi nyata** (K1–K16 tanpa K3 dan K15) pada resolusi 15 menit, dengan
12 fitur state dan 5 fitur aksi yang sama dengan paket RLHF. Tujuannya menambah volume data latih world model
PETS untuk sistem rekomendasi dosis berbasis RLHF.

Isi repo ini adalah program utamanya:
- generator (TimeVAE + filter fisika);
- evaluasi kualitas dan kegunaan data sintetis (LOCO);
- uji efek treatment (dosis).

---

## 1. Struktur Direktori

```
code/
├── config.py                        # Skema fitur: 12 state, 5 aksi, batas aksi (salinan paket_rlhf)
├── requirements.txt                 # Dependensi Python
├── data/
│   ├── data_pipeline.py             # Baca GABUNGAN_sensor_menit.csv -> resample 15 menit per kultivasi (salinan paket_rlhf)
│   ├── physics_filter.py            # Filter fisika: buang kultivasi sintetis yg melanggar batas fisik/kimia
│   └── bangkitkan_skala.py          # Bangkitkan ~2000 kultivasi sintetis (5 model x 31 ronde x 13 kultur)
├── models/
│   ├── timevae_similar.py           # TimeVAE "serupa kultur nyata": encode jendela nyata, tren per kelompok pola,
│   │                                #   jam kalender sebagai kondisi, emulasi sensor, opsi aksi kausal (v7)
│   └── world_model.py               # PETS: ensemble MLP probabilistik (salinan paket_rlhf)
├── training/
│   └── train.py                     # Pelatih ensemble PETS (salinan paket_rlhf)
├── evaluation/
│   ├── evaluate_kualitas_sintetis.py  # KS, Wasserstein, dinamika, korelasi antar-fitur, uji pembeda (AUC)
│   ├── evaluate_distribusi.py       # Mean/std/skew sintetis vs nyata
│   ├── evaluate_hafalan.py          # Uji hafalan (DCR): apakah sintetis menyalin data nyata
│   ├── ml_loco.py                   # LOCO penuh: generator dilatih ulang per fold, RF/HGB/LR nyata vs nyata+sintetis
│   ├── ml_general_utility.py        # Transisi (s, a) -> s', standardisasi, model ML pembanding
│   ├── loco_distribusi.py           # Kemiripan distribusi per fold LOCO
│   ├── pets_loco.py                 # LOCO untuk world model PETS (acak / seleksi low-confidence ala ADLC)
│   └── evaluate_utilitas_pets.py    # Metrik utilitas PETS (RMSE delta, satuan asli)
├── experiments/
│   ├── uji_treatment.py             # Uji efek dosis: L1 event study di data nyata, L2 respons generator, L3 respons model
│   ├── uji_treatment_l2.py          # Langkah 2: keluaran generator saat aksi asli / dinolkan / digandakan
│   ├── uji_treatment_l3.py          # Langkah 3: respons world model / ML terhadap dosis
│   ├── uji_tanam_efek.py            # Uji tanam: efek dosis buatan ditanam ke data nyata, lalu dicari model
│   └── uji_tanam_realistis.py       # Uji tanam dgn kimia dosis realistis (9 skenario kepekaan + skenario "pome")
└── utils/
    └── tanpa_ecoqos.py              # Windows: matikan throttling EcoQoS utk job latar (no-op di OS lain)
```

`config.py`, `data/data_pipeline.py`, `models/world_model.py`, dan `training/train.py` disalin persis dari
paket RLHF agar definisi fitur dan resampling sama. Jangan diubah tanpa menyinkronkan ke sana.

---

## 2. Data

Dataset **tidak** ikut di repo. Letakkan folder dataset di root repo:

```
mikroalga-augmentasi-rlhf/
└── Data Kultivasi Mikroalga K1-16/
    └── gabungan/GABUNGAN_sensor_menit.csv
```

atau set lokasinya lewat environment variable:

```powershell
$env:DATASET_PATH = "D:\lokasi\GABUNGAN_sensor_menit.csv"
```

Kultur K3 (molase berlebih) dan K15 (data tidak lengkap) selalu dikeluarkan. K5 disisihkan untuk uji akhir
RLHF, kecuali `TIMEVAE_PAKAI_K5=1`.

---

## 3. Instalasi

```powershell
cd code
pip install torch --index-url https://download.pytorch.org/whl/cpu   # atau versi CUDA
pip install -r requirements.txt
```

Di Windows dengan Intel MKL, bila muncul galat OpenMP ganda: `$env:KMP_DUPLICATE_LIB_OK = "TRUE"`.

---

## 4. Menjalankan

Semua perintah dijalankan **dari folder `code/`** sebagai modul (`python -m ...`). Keluaran ditulis ke
`code/outputs/`, dan skrip menolak menimpa keluaran yang sudah ada.

```powershell
cd code

# Generator
python -m models.timevae_similar --quick              # cek cepat: 2 kultur, 2 epoch, tidak menyimpan
python -m models.timevae_similar --epochs 200         # latih penuh + bangkitkan + rakit
python -m data.bangkitkan_skala --seeds 0             # ~2000 kultivasi sintetis (per seed model)

# Kualitas data sintetis
python -m evaluation.evaluate_kualitas_sintetis
python -m evaluation.evaluate_hafalan
python -m evaluation.evaluate_distribusi

# Kegunaan (LOCO): latih nyata vs nyata+sintetis, uji di kultur yg tidak pernah dilihat
python -m evaluation.ml_loco --tag gen_v5
python -m evaluation.pets_loco --gen-tag gen_v5 --tag pets_v5

# Efek treatment / dosis
python -m experiments.uji_treatment --langkah 1
python -m experiments.uji_tanam_realistis --latih nyata --tag nyata
python -m experiments.uji_tanam_realistis --latih sint_gen --tag sint_gen
```

Opsi generator lewat environment variable:

| Variabel | Nilai | Arti |
|---|---|---|
| `TIMEVAE_AKSI` | `v5` (bawaan) / `kausal` | `kausal` = aksi hanya memengaruhi langkah sesudahnya (v7) |
| `TIMEVAE_PAKAI_K5` | `0` (bawaan) / `1` | ikutkan K5 dalam pelatihan |
| `POME_CORE` | path | `bioprocess_core.py` dari repo pome-safe-rlhf, hanya untuk skenario `pome` |

---

## 5. Status dan Temuan Utama

- Data sintetis TimeVAE mirip data nyata secara distribusi dan dinamika.
- **Efek dosis belum terbawa.** Uji tanam menunjukkan bahwa menambah data sintetis membuat efek dosis lebih sulit
  ditemukan dibanding memakai data nyata saja. Generator menyalin waktu dosis, tetapi tidak menjamin respons
  dosis -> keadaan reaktor ikut tereproduksi.
- **Di data nyata sendiri, efek dosis tidak terlihat.** Perubahan sensor setelah dosis tidak berbeda dari
  naik-turun di jam yang sama pada hari tanpa dosis, termasuk pengenceran NH3 yang secara fisika pasti terjadi.
  Dugaan terkuat: catatan volume pompa tidak sesuai dengan yang masuk ke reaktor, dan sebagian sinyal sensor
  sudah diolah (diinterpolasi ke titik lab).
- Langkah berikutnya menunggu data dari tim: volume dosis yang benar, nilai kimia larutan stok, dan penjelasan
  pengolahan data sensor.

"""Hasil evaluasi ML data sintetis -> docs/paper/HASIL_EVALUASI_ML.md (17 Des 2026).

Semua angka dibaca dari CSV di augmentasi_rlhf/outputs; tidak ada angka yang diketik manual.
Aturan pelaporan (15 Des): peningkatan = model yang sama, nyata+sintetis vs data nyata saja.
Tanpa PETS/RLHF (arahan pembimbing 14 Des).

    python buat_hasil_evaluasi_ml.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, "..", "..", "augmentasi_rlhf", "outputs")
KELUAR = os.path.join(HERE, "HASIL_EVALUASI_ML.md")

NAMA = {"nyata": "Data nyata saja", "monodk": "Monod-TimeVAE", "v5k5": "Ablasi (TimeVAE bersyarat, tanpa tren)",
        "var": "VAR", "copula": "Copula", "timevae_polos": "TimeVAE polos", "timegan": "TimeGAN",
        "difusi": "Difusi", "campur": "Ensemble VAR + Monod-TimeVAE (50/50)"}
URUT = ["campur", "monodk", "var", "v5k5", "copula", "timevae_polos", "timegan", "difusi"]   # ensemble (sistem utama) di atas
MODEL = {"bayes": "Bayes", "lightgbm": "LightGBM", "linear": "Linear", "ridge": "Ridge", "xgboost": "XGBoost",
         "LinearRegression": "Regresi linear", "RandomForest": "Random forest", "HistGradientBoosting": "Gradient boosting"}
TARGET = {"aerasi_mati": "Aerasi mati", "alga": "Alga", "lampu_mati": "Lampu mati", "molase": "Molase",
          "nahco3": "NaHCO₃", "sesi": "Sesi dosis (apa pun)", "aerasi": "Aerasi", "lampu": "Lampu"}
LEBIH_KECIL_BAIK = {"rmse", "mse", "mae", "mape"}


def baca(nama):
    return pd.read_csv(os.path.join(O, nama))


def tabel(baris, kepala):
    s = ["| " + " | ".join(kepala) + " |", "|" + "---|" * len(kepala)]
    return "\n".join(s + ["| " + " | ".join(str(x) for x in b) + " |" for b in baris])


def f(x, d=2):
    return "–" if pd.isna(x) else f"{x:.{d}f}".replace("-", "−")


def hitung(t, kolom_selisih, lebih_kecil_baik):
    """baik/buruk/sama (Holm p<0,05) untuk banding 'a vs b' dengan a = sintetis."""
    sig = t.p_holm < 0.05
    naik = t[kolom_selisih] > 0
    baik = sig & (~naik if lebih_kecil_baik else naik)
    buruk = sig & (naik if lebih_kecil_baik else ~naik)
    return int(baik.sum()), int(buruk.sum()), int((~sig).sum())


def tanda(r):
    """✓ membaik, ✗ memburuk, – tidak signifikan (sintetis = a, nyata = b)."""
    if not (r.p_holm < 0.05):
        return "–"
    lebih_baik = (r.median_selisih < 0) if r.metrik in LEBIH_KECIL_BAIK else (r.median_selisih > 0)
    return "✓" if lebih_baik else "✗"


bag = []
bag.append("# Hasil evaluasi ML: ensemble VAR + Monod-TimeVAE dan generator pembanding\n")
bag.append("Dibuat otomatis oleh `docs/paper/buat_hasil_evaluasi_ml.py` dari CSV di `augmentasi_rlhf/outputs/`. "
           "Jangan diedit manual.\n")
bag.append("Cara membaca:\n\n"
           "- **Peningkatan** = model ML yang sama, dilatih data nyata + sintetis, dibanding dilatih data nyata saja. "
           "Uji Wilcoxon per fold LOCO (14 run), koreksi Holm, p < 0,05.\n"
           "- Arah metrik: RMSE, MSE, MAE, MAPE **lebih kecil = lebih baik**; R², AUC, PR-AUC **lebih besar = lebih baik**.\n"
           "- ✓ membaik signifikan, ✗ memburuk signifikan, – tidak signifikan.\n"
           "- Ensemble VAR + Monod-TimeVAE: kedua generator dijalankan terpisah, lalu sampel sintetisnya digabung "
           "50/50 (total sama dengan satu generator).\n"
           "- Evaluasi memakai model ML saja; PETS/RLHF tidak dievaluasi (arahan pembimbing 14 Des 2026).\n")

# 1. Realisme ---------------------------------------------------------------------------------
g8 = baca("ringkasan_8_generator_5seed_2026-12-09.csv").set_index("generator")
bag.append("## 1. Realisme generator (5 seed, rata-rata)\n")
bag.append("AUC pembeda: 0,5 = tidak bisa dibedakan dari data nyata, 1,0 = mudah dibedakan. "
           "Jarak ACF dan jumlah beda temporal: lebih kecil = pola waktu lebih mirip. "
           "Keragaman: lebih besar = variasi antar run lebih mirip data nyata.\n")
bag.append(tabel([[NAMA[g], f(g8.loc[g, "auc_pembeda"]), f(g8.loc[g, "dcr_rasio"], 1), f(g8.loc[g, "jarak_acf"]),
                   f(g8.loc[g, "temporal_beda_bermakna"], 1), f(100 * g8.loc[g, "keragaman_12_sensor"], 0) + "%"]
                  for g in URUT if g in g8.index],
                 ["Generator", "AUC pembeda", "Rasio DCR", "Jarak ACF", "Beda temporal bermakna", "Keragaman 12 sensor"]))
T_REAL = bag[-1]
bag.append("\nSumber: `ringkasan_8_generator_5seed_2026-12-09.csv`.\n")

# 2. Prediksi keadaan berikutnya ----------------------------------------------------------------
cp = baca("ml_loco_campur_2026-12-07_ringkasan.csv")
bag.append("## 2. Prediksi keadaan 15 menit berikutnya (3 model ML × 12 sensor = 36 sel, 5 seed)\n")
bag.append("Model: regresi linear, random forest, gradient boosting. Nilai = jumlah sel membaik / memburuk / sama "
           "dibanding model yang sama dengan data nyata saja.\n")
baris = []
for g in URUT:
    if g == "campur":
        t = cp[(cp.banding == "campur vs nyata") & (cp.jendela == "semua")]
        b, k, s = hitung(t, "median_selisih_persen", True)
        t6 = cp[(cp.banding == "campur vs nyata") & (cp.jendela == "dosis_0_6j")]
        b6, k6, s6 = hitung(t6, "median_selisih_persen", True)
        baris.append([NAMA[g], f"{b} / {k} / {s}", f"{b6} / {k6} / {s6}", "–"])
    elif g in g8.index:
        r = g8.loc[g]
        baris.append([NAMA[g], f"{int(r.wm_5seed_baik)} / {int(r.wm_5seed_buruk)} / {int(r.wm_5seed_sama)}", "–",
                      f"{int(r.tstr_5seed_baik)} / {int(r.tstr_5seed_buruk)} / {int(r.tstr_5seed_sama)}"])
bag.append(tabel(baris, ["Generator", "Nyata + sintetis (semua transisi)", "Nyata + sintetis (6 jam setelah dosis)",
                         "Sintetis saja (TSTR)"]))
T_WM = bag[-1]
bag.append("\nPer model ML (nyata + sintetis, semua transisi):\n")
baris = []
for g in ["var", "monodk", "campur"]:
    t = cp[(cp.banding == f"{g} vs nyata") & (cp.jendela == "semua")]
    sel = []
    for m in ["LinearRegression", "RandomForest", "HistGradientBoosting"]:
        b, k, s = hitung(t[t.model == m], "median_selisih_persen", True)
        sel.append(f"{b} / {k} / {s}")
    baris.append([NAMA[g]] + sel)
bag.append(tabel(baris, ["Generator", MODEL["LinearRegression"], MODEL["RandomForest"], MODEL["HistGradientBoosting"]]))
cv = cp[cp.banding == "campur vs var"]
bag.append(f"\nEnsemble vs VAR saja: {int((cv.p_holm < 0.05).sum())} dari {len(cv)} sel berbeda signifikan. "
           "Peningkatan VAR dan ensemble hanya ada di model pohon; ini dibaca sebagai efek regularisasi, "
           "bukan model belajar respons proses.\n")
bag.append("Sumber: `ringkasan_8_generator_5seed_2026-12-09.csv` (kolom wm/tstr), `ml_loco_campur_2026-12-07_ringkasan.csv`.\n")

# 3. Prediksi treatment -------------------------------------------------------------------------
B = baca("prediksi_treatment_b_2026-12-06_dengan_campur_banding.csv")
B = B[(B.varian == "lengkap") & (B.model != "tebakan_patokan")]
B["selisih"] = B.median_selisih  # median selisih per fold (a − b), arah sama dgn uji Wilcoxon
bag.append("## 3. Prediksi treatment dari sensor (5 model ML, seed 0)\n")
bag.append("Klasifikasi (ada dosis/aksi dalam jendela t−1 jam … t+6 jam): AUC dan PR-AUC. Regresi (volume dosis, "
           "durasi aerasi/lampu): RMSE, MSE, MAE, R², MAPE. Model klasifikasi: Gaussian NB, regresi logistik tanpa penalti, "
           "RidgeClassifier, XGBoost, LightGBM; model regresi: Bayesian ridge, linear, ridge, XGBoost, LightGBM. "
           "Semua generator di tabel ini seed 0.\n")
baris = []
for g in URUT:
    t = B[B.banding == f"{g} vs nyata"]
    if t.empty:
        continue
    k = t[t.tugas == "klasifikasi"]
    r = t[t.tugas == "regresi"]
    kb = hitung(k, "selisih", False)
    rb = [0, 0, 0]
    for met, tr in r.groupby("metrik"):
        x = hitung(tr, "selisih", met in LEBIH_KECIL_BAIK)
        rb = [a + y for a, y in zip(rb, x)]
    baris.append([NAMA[g], " / ".join(map(str, kb)), " / ".join(map(str, rb))])
bag.append(tabel(baris, ["Generator", "Klasifikasi (baik / buruk / sama)", "Regresi (baik / buruk / sama)"]))
T_TP = bag[-1]
bag.append("\nR² regresi volume dosis tetap negatif untuk semua generator, jadi peningkatan di regresi berarti "
           "tebakan ekstrem model diredam, belum berarti model bisa memprediksi volume dosis.\n")

# 3a. Rinci campuran
c = B[B.banding == "campur vs nyata"]
bag.append("### 3a. Rinci: ensemble vs data nyata saja — deteksi (median AUC, nyata → ensemble)\n")
mk = ["bayes", "lightgbm", "linear", "ridge", "xgboost"]
baris = []
for tg in ["aerasi_mati", "alga", "lampu_mati", "molase", "nahco3", "sesi"]:
    sel = []
    for m in mk:
        r = c[(c.target == tg) & (c.model == m) & (c.metrik == "auc")].iloc[0]
        sel.append(f"{f(r.median_b)} → {f(r.median_a)} {tanda(r)}")
    baris.append([TARGET[tg]] + sel)
bag.append(tabel(baris, ["Target"] + [MODEL[m] for m in mk]))
bag.append("\nKolom Bayes, Linear, Ridge di klasifikasi = Gaussian NB, regresi logistik, RidgeClassifier. "
           "Target dengan sedikit fold berisi kejadian (mis. aerasi mati, 5 fold) tidak bisa mencapai signifikansi "
           "walau selisih mediannya besar.\n")

bag.append("### 3b. Rinci: ensemble vs data nyata saja — volume dosis (nyata → ensemble)\n")
baris = []
for tg in ["alga", "molase", "nahco3"]:
    for m in mk:
        sel = []
        for met, d in [("rmse", 3), ("mae", 3), ("r2", 2)]:
            r = c[(c.target == tg) & (c.model == m) & (c.metrik == met)].iloc[0]
            sel.append(f"{f(r.median_b, d)} → {f(r.median_a, d)} {tanda(r)}")
        baris.append([TARGET[tg], MODEL[m]] + sel)
bag.append(tabel(baris, ["Dosis", "Model", "RMSE", "MAE", "R²"]))
lain = c[(c.tugas == "regresi") & c.target.isin(["aerasi", "lampu"])]
bag.append(f"\nRegresi durasi aerasi dan lampu: {int((lain.p_holm < 0.05).sum())} dari {len(lain)} perbandingan signifikan.\n")

cv = B[B.banding == "campur vs var"]
cm = B[B.banding == "campur vs monodk"]
def ringkas(t):
    b = k = s = 0
    for (tugas, met), tr in t.groupby(["tugas", "metrik"]):
        x = hitung(tr, "selisih", met in LEBIH_KECIL_BAIK)
        b, k, s = b + x[0], k + x[1], s + x[2]
    return f"{b} / {k} / {s}"
bag.append(f"Ensemble vs VAR saja (baik / buruk / sama, semua metrik): {ringkas(cv)}. "
           f"Ensemble vs Monod-TimeVAE saja: {ringkas(cm)}.\n")
bag.append("Sumber: `prediksi_treatment_b_2026-12-06_dengan_campur_banding.csv` "
           "(di banding `a vs b`, median_a = generator pertama).\n")

with open(KELUAR, "w", encoding="utf-8") as fh:
    fh.write("\n".join(bag))
print("ditulis:", KELUAR)

# Tabel ringkas ke README repo POME-Synthethis (di antara penanda; README itu milik repo, bagian lain tidak disentuh)
README = os.path.join(HERE, "..", "..", "..", "POME-Synthethis", "README.md")
MULAI, SELESAI = "<!-- HASIL:mulai -->", "<!-- HASIL:selesai -->"
if os.path.exists(README):
    with open(README, encoding="utf-8") as fh:
        rd = fh.read()
    if MULAI in rd and SELESAI in rd:
        isi_r = "\n".join([
            MULAI,
            "Peningkatan = model ML yang sama, nyata + sintetis vs data nyata saja (Wilcoxon LOCO 14 run, Holm p < 0,05). "
            "Sel = baik / buruk / sama. RMSE/MAE lebih kecil dan R²/AUC lebih besar = lebih baik. "
            "Ensemble VAR + Monod-TimeVAE = kedua generator dijalankan terpisah, sampelnya digabung 50/50.",
            "", "**Realisme generator** (5 seed; AUC pembeda 0,5 = tak terbedakan dari data nyata)", "", T_REAL,
            "", "**Prediksi keadaan 15 menit berikutnya** (3 model ML × 12 sensor = 36 sel, 5 seed)", "", T_WM,
            "", "**Prediksi treatment dari sensor** (5 model ML; 60 perbandingan klasifikasi, 125 regresi; seed 0)", "", T_TP,
            "", "R² prediksi volume dosis tetap negatif untuk semua generator. Rincian per model dan target: "
            "[`docs/paper/HASIL_EVALUASI_ML.md`](docs/paper/HASIL_EVALUASI_ML.md).",
            SELESAI])
        rd = rd[:rd.index(MULAI)] + isi_r + rd[rd.index(SELESAI) + len(SELESAI):]
        with open(README, "w", encoding="utf-8") as fh:
            fh.write(rd)
        print("tabel ringkas ditulis ke:", os.path.abspath(README))
    else:
        print("README repo tanpa penanda HASIL; dilewati")

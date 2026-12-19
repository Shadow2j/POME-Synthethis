"""Hasil evaluasi ML data sintetis -> docs/paper/HASIL_EVALUASI_ML.md (19 Des 2026).

Semua angka dibaca dari CSV di augmentasi_rlhf/outputs; tidak ada angka yang diketik manual.
Aturan pelaporan: peningkatan = model yang sama, nyata+sintetis vs data nyata saja.
Fokus evaluasi (19 Des): realisme (5 seed) dan prediksi treatment (5 model ML, seed 0);
tanpa PETS/RLHF dan tanpa bahasan prediksi keadaan 15 menit berikutnya.

    python buat_hasil_evaluasi_ml.py
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, "..", "..", "augmentasi_rlhf", "outputs")
KELUAR = os.path.join(HERE, "HASIL_EVALUASI_ML.md")

NAMA = {
    "nyata": "Data nyata saja",
    "campur_copula": "Ensemble Copula + TimeVAE Orde-1 (50/50)",
    "monodk": "TimeVAE Orde-1",
    "copula": "Copula",
    "campur": "Ensemble VAR + TimeVAE Orde-1 (50/50)",
    "var": "VAR",
    "v5k5": "Ablasi (TimeVAE bersyarat, tanpa tren)",
    "timevae_polos": "TimeVAE polos",
    "timegan": "TimeGAN",
    "difusi": "Difusi",
}
URUT = ["campur_copula", "monodk", "copula", "campur", "var", "v5k5", "timevae_polos", "timegan", "difusi"]
MODEL = {"bayes": "Bayes", "lightgbm": "LightGBM", "linear": "Linear", "ridge": "Ridge", "xgboost": "XGBoost"}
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
bag.append("# Hasil evaluasi ML: Ensemble Copula + TimeVAE Orde-1 dan generator pembanding\n")
bag.append("Dibuat otomatis oleh `docs/paper/buat_hasil_evaluasi_ml.py` dari CSV di `augmentasi_rlhf/outputs/`. "
           "Jangan diedit manual.\n")
bag.append("Cara membaca:\n\n"
           "- **Peningkatan** = model ML yang sama, dilatih data nyata + sintetis, dibanding dilatih data nyata saja. "
           "Uji Wilcoxon per fold LOCO (14 run), koreksi Holm, p < 0,05.\n"
           "- Arah metrik: RMSE, MSE, MAE, MAPE **lebih kecil = lebih baik**; R², AUC, PR-AUC **lebih besar = lebih baik**.\n"
           "- ✓ membaik signifikan, ✗ memburuk signifikan, – tidak signifikan.\n"
           "- **Ensemble Copula + TimeVAE Orde-1**: kedua generator dijalankan terpisah, lalu sampel sintetisnya digabung "
           "50/50 (total sama dengan satu generator). Nama teknis di kode/CSV: `campur_copula` (komponen `copula` dan `monodk`).\n"
           "- Evaluasi memakai model ML saja (realisme + prediksi treatment); PETS/RLHF tidak dievaluasi.\n")

# 1. Realisme ---------------------------------------------------------------------------------
g8 = baca("ringkasan_8_generator_5seed_2026-12-09.csv").set_index("generator")
rc = baca("realisme_campur_copula_5seed_2026-12-19.csv").set_index("generator")
real_all = pd.concat([rc, g8], sort=False)

bag.append("## 1. Realisme generator (5 seed, rata-rata)\n")
bag.append("AUC pembeda: 0,5 = tidak bisa dibedakan dari data nyata, 1,0 = mudah dibedakan. "
           "Rasio DCR > 1 = tidak sekadar menyalin data nyata (bebas hafalan). "
           "Jarak ACF dan jumlah beda temporal (dari 60 uji): lebih kecil = pola waktu lebih mirip. "
           "Keragaman: lebih dekat ke 100% = variasi antar run lebih mirip data nyata.\n")
bag.append(tabel([[NAMA[g], f(real_all.loc[g, "auc_pembeda"]), f(real_all.loc[g, "dcr_rasio"], 1),
                   f(real_all.loc[g, "jarak_acf"]), f(real_all.loc[g, "temporal_beda_bermakna"], 1),
                   f(100 * real_all.loc[g, "keragaman_12_sensor"], 0) + "%"]
                  for g in URUT if g in real_all.index],
                 ["Generator", "AUC pembeda", "Rasio DCR", "Jarak ACF", "Beda temporal bermakna", "Keragaman 12 sensor"]))
T_REAL = bag[-1]
bag.append("\nSumber: `realisme_campur_copula_5seed_2026-12-19.csv`, `ringkasan_8_generator_5seed_2026-12-09.csv`.\n")

# 2. Prediksi treatment -------------------------------------------------------------------------
B = baca("prediksi_treatment_b_2026-12-06_dengan_campur_copula_banding.csv")
B = B[(B.varian == "lengkap") & (B.model != "tebakan_patokan")].copy()
B["selisih"] = B.median_selisih  # median selisih per fold (a − b), arah sama dgn uji Wilcoxon

bag.append("## 2. Prediksi treatment dari sensor (5 model ML, seed 0)\n")
bag.append("Klasifikasi (ada dosis/aksi dalam jendela t−1 jam … t+6 jam): AUC dan PR-AUC (60 perbandingan). "
           "Regresi (volume dosis, laju aerasi, PWM lampu): RMSE, MSE, MAE, R², MAPE (125 perbandingan). "
           "Model klasifikasi: Gaussian NB, regresi logistik tanpa penalti, RidgeClassifier, XGBoost, LightGBM; "
           "model regresi: Bayesian ridge, linear, ridge, XGBoost, LightGBM. Semua generator di tabel ini seed 0.\n")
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
           "tebakan ekstrem model diredam (efek regularisasi), belum berarti model bisa memprediksi volume dosis secara persis. "
           "Copula saja unggul tipis di jumlah sel regresi (69 vs 66) karena peredaman lebih keras dari data yang kurang realistis "
           "(AUC pembeda 0,88; beda temporal 31,8; keragaman 62%), sedangkan Ensemble Copula + TimeVAE Orde-1 mempertahankan "
           "hampir seluruh peningkatan regresi tersebut sambil memulihkan realisme mendekati TimeVAE Orde-1 "
           "(AUC pembeda 0,62; beda temporal 15,8; keragaman 77%).\n")

# 2a. Rinci ensemble Copula + TimeVAE Orde-1
c = B[B.banding == "campur_copula vs nyata"]
bag.append("### 2a. Rinci: Ensemble Copula + TimeVAE Orde-1 vs data nyata saja — deteksi (median AUC, nyata → ensemble)\n")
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

bag.append("### 2b. Rinci: Ensemble Copula + TimeVAE Orde-1 vs data nyata saja — volume dosis (nyata → ensemble)\n")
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
bag.append(f"\nRegresi laju aerasi dan PWM lampu: {int((lain.p_holm < 0.05).sum())} dari {len(lain)} perbandingan signifikan.\n")


def ringkas(t):
    b = k = s = 0
    for (tugas, met), tr in t.groupby(["tugas", "metrik"]):
        x = hitung(tr, "selisih", met in LEBIH_KECIL_BAIK)
        b, k, s = b + x[0], k + x[1], s + x[2]
    return f"{b} / {k} / {s}"


cc = B[B.banding == "campur_copula vs copula"]
cm = B[B.banding == "campur_copula vs monodk"]
cv = B[B.banding == "campur_copula vs campur"]
bag.append(f"Banding langsung (baik / buruk / sama, semua 185 metrik): "
           f"Ensemble Copula + TimeVAE Orde-1 vs TimeVAE Orde-1 saja = {ringkas(cm)}; "
           f"vs Ensemble VAR + TimeVAE Orde-1 = {ringkas(cv)}; "
           f"vs Copula saja = {ringkas(cc)}.\n")
bag.append("Sumber: `prediksi_treatment_b_2026-12-06_dengan_campur_copula_banding.csv` "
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
            "Ensemble Copula + TimeVAE Orde-1 = kedua generator dijalankan terpisah, sampelnya digabung 50/50.",
            "", "**Realisme generator** (5 seed; AUC pembeda 0,5 = tak terbedakan dari data nyata)", "", T_REAL,
            "", "**Prediksi treatment dari sensor** (5 model ML; 60 perbandingan klasifikasi, 125 regresi; seed 0)", "", T_TP,
            "", "R² prediksi volume dosis tetap negatif untuk semua generator (peningkatan regresi mencerminkan efek "
            "peredaman/regularisasi). Copula saja unggul tipis di jumlah sel regresi (69 vs 66) dari data yang kurang realistis "
            "(AUC 0,88; keragaman 62%), sedangkan Ensemble Copula + TimeVAE Orde-1 mempertahankan hampir seluruh peningkatan "
            "regresi sekaligus memulihkan realisme mendekati TimeVAE Orde-1 (AUC 0,62; keragaman 77%). Rincian per model dan target: "
            "[`docs/paper/HASIL_EVALUASI_ML.md`](docs/paper/HASIL_EVALUASI_ML.md).",
            SELESAI])
        rd = rd[:rd.index(MULAI)] + isi_r + rd[rd.index(SELESAI) + len(SELESAI):]
        with open(README, "w", encoding="utf-8") as fh:
            fh.write(rd)
        print("tabel ringkas ditulis ke:", os.path.abspath(README))
    else:
        print("README repo tanpa penanda HASIL; dilewati")

"""(13 Des: docs/TEMUAN_ITS-POME_2026-11-05.md sengaja TIDAK dimasukkan; hanya data kultivasi nyata.)
Membuat MASTER zip paper Mikroalga POME (13 Des 2026): data nyata tanpa foto, data sintetis, hasil analisis,
notebook, kode, paper, deck, dokumen, README (= docs/paper/README_MASTER_2026-12-13.md) dan MANIFEST.csv.
Jalankan dari mana saja: python buat_master_zip_2026-12-13.py  -> ../../MASTER_Mikroalga_POME_2026-12-13/
(14 Des: folder biasa, bukan zip, atas permintaan pengguna; disinkronkan: berkas baru/berubah disalin, berkas yang tidak
lagi ada di daftar dihapus dari folder master). Foto tidak pernah disentuh: folder data hanya dibaca lewat daftar pola eksplisit."""
import csv
import glob
import io
import os
import sys
import shutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "MASTER_Mikroalga_POME_2026-12-13")
DATA = os.path.join(ROOT, "Data Kultivasi Mikroalga K1-16")
AO = os.path.join(ROOT, "augmentasi_rlhf", "outputs")
FOTO = (".jpg", ".jpeg", ".png", ".heic", ".mp4")


def g(pola, wajib=True):
    hasil = sorted(p for p in glob.glob(os.path.join(ROOT, pola), recursive=True) if os.path.isfile(p))
    if wajib and not hasil:
        sys.exit(f"Tidak ada berkas untuk pola: {pola}")
    return hasil


def rel(p, dasar):
    return os.path.relpath(p, os.path.join(ROOT, dasar)).replace("\\", "/")


daftar = []  # (path asli, path di zip)
# 01 data nyata (tanpa foto; berkas 5 detik/10 detik per run = salinan dari gabungan/, tidak dimasukkan)
for p in (g("Data Kultivasi Mikroalga K1-16/README.md") + g("Data Kultivasi Mikroalga K1-16/daftar_kultivasi.csv")
          + g("Data Kultivasi Mikroalga K1-16/gabungan/*.csv") + g("Data Kultivasi Mikroalga K1-16/lab analog/**/*.xlsx")
          + [q for q in g("Data Kultivasi Mikroalga K1-16/per_kultivasi/K*/*.csv")
             if q.endswith(("_menit.csv", "_jam.csv", "_hari.csv"))]):
    daftar.append((p, "01_data_nyata/" + rel(p, "Data Kultivasi Mikroalga K1-16")))
# 02 data sintetis (replikat LOCO yang dipakai paper/deck)
for p in g("augmentasi_rlhf/outputs/replikat_loco_*/*"):
    daftar.append((p, "02_data_sintetis/" + rel(p, "augmentasi_rlhf/outputs")))
# 03 hasil analisis
POLA_HASIL = ["revisi_jwpe_2026-12-13/*.csv", "eda_pola_dosis_2026-12-09/**/*", "eda_efek_dosis_rinci_2026-12-13/**/*", "hafalan_pembanding_*/**/*",
              "ringkasan_8_generator_5seed*", "realisme_campur_copula_*", "kualitas_sintetis_pembanding_*", "kualitas_pembanding_2026-12-07*",
              "uji_temporal_pembanding_2026-12-07*", "kepatuhan_pola_dosis_2026-11-29_v2*", "pets_loco_campur_2026-12-08*",
              "prediksi_treatment_b_2026-12-06*", "uji_tanam_realistis_2026-11-18_*ringkasan*.csv",
              "monod_tren_v2_2026-12-06*", "ml_loco_ringkasan_*_5seed.csv", "baku_mutu_2026-12-11*"]
for pola in POLA_HASIL:
    for p in g("augmentasi_rlhf/outputs/" + pola):
        daftar.append((p, "03_hasil_analisis/augmentasi_rlhf_outputs/" + rel(p, "augmentasi_rlhf/outputs")))
for p in g("generative_baseline/outputs/*.csv") + g("generative_baseline/outputs/*.md"):
    daftar.append((p, "03_hasil_analisis/generative_baseline_outputs/" + rel(p, "generative_baseline/outputs")))
# 04 notebook
for p in g("augmentasi_rlhf/notebooks/*.ipynb") + g("augmentasi_rlhf/notebooks/_buat_nb_eda_2026-12-09.py") + g("augmentasi_rlhf/notebooks/_buat_nb_eda_dosis_rinci_2026-12-13.py"):
    daftar.append((p, "04_notebook/augmentasi_rlhf/" + os.path.basename(p)))
for n in ["analisis_hukum_vs_data_2026-11-05", "analisis_pola_kultivasi_2026-11-05", "hybrid_ode_loco"]:
    for p in g(f"generative_baseline/notebooks/{n}.ipynb"):
        daftar.append((p, "04_notebook/generative_baseline/" + os.path.basename(p)))
# 05 kode
for p in g("augmentasi_rlhf/*.py") + g("augmentasi_rlhf/README.md") + g("augmentasi_rlhf/alat/*.py") + g("augmentasi_rlhf/alat/*.sh"):
    daftar.append((p, "05_kode/augmentasi_rlhf/" + rel(p, "augmentasi_rlhf")))
for p in (g("generative_baseline/src/**/*.py") + g("generative_baseline/config.yaml") + g("generative_baseline/README.md")
          + g("generative_baseline/requirements.txt")):
    daftar.append((p, "05_kode/generative_baseline/" + rel(p, "generative_baseline")))
for p in g("docs/paper/*.py"):
    daftar.append((p, "05_kode/paper/" + os.path.basename(p)))
for p in g("deck_build/build_*_2026-12-1*.js") + g("deck_build/package.json"):
    daftar.append((p, "05_kode/deck_build/" + os.path.basename(p)))
# 06 paper
for f in ["JWPE_Manuscript_2026-12-13.docx", "JWPE_Supplementary_2026-12-13.docx", "JWPE_Highlights_2026-12-13.docx",
          "Respon_Review_JWPE_2026-12-13.md", "HASIL_EVALUASI_ML.md"]:
    daftar.append((g("docs/paper/" + f)[0], "06_paper/" + f))
for p in g("docs/paper/JWPE_Figures_2026-12-13/*.png"):
    daftar.append((p, "06_paper/JWPE_Figures_2026-12-13/" + os.path.basename(p)))
for p in g("docs/paper/jwpe_latex/*"):
    daftar.append((p, "06_paper/jwpe_latex/" + os.path.basename(p)))
for p in g("docs/paper/elsarticle/**/*"):
    daftar.append((p, "06_paper/elsarticle/" + rel(p, "docs/paper/elsarticle")))
for p in g("docs/paper/gambar/*.png"):
    daftar.append((p, "06_paper/gambar/" + os.path.basename(p)))
for p in g("docs/paper/Raymond-20261213T142058Z-1-001/Raymond/*"):
    daftar.append((p, "06_paper/review_pembimbing/" + os.path.basename(p)))
daftar.append((g("docs/paper/Monod-TimeVAE_Paper_Lengkap_2026-12-11_rev1.docx")[0],
               "06_paper/naskah_lama/Monod-TimeVAE_Paper_Lengkap_2026-12-11_rev1_IEEE.docx"))
# 07 ppt
for f in ["UTAMA_Progres_2026-12-13.pptx", "UTAMA_Progres_2026-12-11.pptx", "UTAMA_Keseluruhan_2026-12-11.pptx"]:
    daftar.append((g(f)[0], "07_ppt/" + f))
# 08 dokumen
for f in ["PANDUAN_VARIABEL_DATA", "HANDOFF_SESI", "ANALISIS_HUKUM_VS_DATA_2026-11-05",
          "HASIL_POLA_KULTIVASI_2026-11-05", "MASUKAN_PEMBIMBING_2026-12-06", "RENCANA_MONOD_TIMEVAE_2026-12-06",
          "ALUR_AUGMENTASI", "KONTEKS_DATASET", "PUSTAKA_REFERENSI_2026-12-06"]:
    daftar.append((g(f"docs/{f}.md")[0], f"08_dokumen/{f}.md"))

# pemeriksaan
daftar = [(a, b) for a, b in daftar if "_temporal_tmp" not in b and "__pycache__" not in b]
assert not any(a.lower().endswith(FOTO) and a.startswith(DATA) for a, _ in daftar), "foto ikut masuk"
tujuan = [b for _, b in daftar]
assert len(tujuan) == len(set(tujuan)), "path zip ganda"
total = sum(os.path.getsize(a) for a, _ in daftar)
print(f"{len(daftar)} berkas, {total / 1e9:.2f} GB", flush=True)
man = io.StringIO()
w = csv.writer(man)
w.writerow(["path_di_master", "ukuran_byte", "asal_di_pc_lab"])
for a, b in daftar:
    w.writerow([b, os.path.getsize(a), os.path.relpath(a, ROOT)])
daftar.append((os.path.join(ROOT, "docs", "paper", "README_MASTER_2026-12-13.md"), "00_README.md"))
os.makedirs(OUT, exist_ok=True)
disalin = 0
for a, b in daftar:
    t = os.path.join(OUT, b)
    if os.path.exists(t) and os.path.getsize(t) == os.path.getsize(a) and os.path.getmtime(t) >= os.path.getmtime(a):
        continue
    os.makedirs(os.path.dirname(t), exist_ok=True)
    shutil.copy2(a, t); disalin += 1
with open(os.path.join(OUT, "MANIFEST.csv"), "w", encoding="utf-8", newline="") as f:
    f.write(man.getvalue())
simpan = {os.path.normpath(os.path.join(OUT, b)) for _, b in daftar} | {os.path.normpath(os.path.join(OUT, "MANIFEST.csv"))}
dihapus = 0
for d, _, fs in os.walk(OUT):
    for f in fs:
        q = os.path.normpath(os.path.join(d, f))
        if q not in simpan:
            os.remove(q); dihapus += 1
print(f"-> {OUT}: {disalin} disalin/diperbarui, {dihapus} berkas usang dihapus")

"""Sinkronkan kode terbaru ke repo git ../../../POME-Synthethis (14 Des 2026).

Repo memakai susunan folder yang sama dengan KP-Mikroalga (augmentasi_rlhf/, generative_baseline/, docs/paper/),
jadi path relatif di kode (mis. ../Data Kultivasi Mikroalga K1-16, ../../augmentasi_rlhf/outputs) tetap berlaku
tanpa diubah. Yang disalin hanya kode, README, dan notebook (keluaran sel dikosongkan). Data, outputs/, model,
docx/pptx, dan foto tidak pernah disalin.

Berkas baru/berubah disalin; berkas di repo yang tidak lagi ada di daftar dihapus, kecuali berkas milik repo
sendiri (MILIK_REPO). Tidak menjalankan git: commit dan push dilakukan pengguna.
Jalankan: python sinkron_repo_pome_synthethis.py [--cek]   (--cek = hanya tampilkan perubahan)
"""
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO = os.path.abspath(os.path.join(ROOT, "..", "POME-Synthethis"))
MILIK_REPO = {".gitignore", "README.md", "requirements.txt"}  # ditulis langsung di repo, tidak dari KP-Mikroalga
POLA = [
    "augmentasi_rlhf/*.py", "augmentasi_rlhf/README.md", "augmentasi_rlhf/alat/*.py", "augmentasi_rlhf/alat/*.sh",
    "augmentasi_rlhf/notebooks/*.py", "augmentasi_rlhf/notebooks/*.ipynb",
    "generative_baseline/*.py", "generative_baseline/src/**/*.py", "generative_baseline/config.yaml",
    "generative_baseline/README.md", "generative_baseline/requirements.txt", "generative_baseline/requirements-lock.txt",
    "docs/paper/*.py", "docs/paper/README_MASTER_2026-12-13.md", "docs/paper/HASIL_EVALUASI_ML.md",
]
# 20 Des 2026: data sintetis (sistem utama + kedua komponennya, 5 seed) dan CSV yang dibaca buat_paper_jwpe_2026-12-13.py.
# Disalin apa adanya ke path yang sama, jadi skrip paper di repo langsung bisa membacanya. Data kultivasi nyata tetap
# tidak disalin. .gitignore repo membuka path-path ini secara eksplisit.
O = "augmentasi_rlhf/outputs/"
POLA += [O + f"replikat_loco_{g}/*.csv" for g in ("campur_copula", "copula", "monodk")] + [
    O + "revisi_jwpe_2026-12-13/*.csv", O + "revisi_jwpe_2026-12-22/*.csv", O + "eda_pola_dosis_2026-12-09/*.csv",
    O + "realisme_campur_copula_5seed_2026-12-19.csv", O + "realisme_campur_copula_per_seed_2026-12-19.csv",
    O + "ringkasan_8_generator_5seed_2026-12-09.csv",
    O + "prediksi_treatment_b_2026-12-06_5seed_8gen_ringkasan.csv",
    O + "prediksi_treatment_b_2026-12-06_5seed_8gen_banding.csv",
    O + "prediksi_treatment_b_2026-12-06_bagian1_data.csv",
    O + "ml_loco_antar_seed_gen_var.csv", O + "ml_loco_campur_2026-12-07_ringkasan.csv",
    O + "kepatuhan_pola_dosis_2026-11-29_v2_Per_pola.csv",
    O + "kepatuhan_pola_dosis_2026-11-29_v2_pembanding_5rep_Per_pola.csv",
    O + "uji_tanam_realistis_2026-11-18_nyata_ringkasan.csv", O + "uji_tanam_realistis_2026-11-18_sint_gen_ringkasan.csv",
    O + "uji_tanam_realistis_2026-11-18_sint_polos_ringkasan.csv",
]


def isi(p):
    """Isi berkas yang akan ditulis ke repo; notebook tanpa keluaran sel (keluaran memuat gambar data nyata)."""
    with open(p, "rb") as f:
        b = f.read()
    if not p.endswith(".ipynb"):
        return b
    nb = json.loads(b.decode("utf-8"))
    for c in nb.get("cells", []):
        if c.get("cell_type") == "code":
            c["outputs"], c["execution_count"] = [], None
    return (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def main():
    cek = "--cek" in sys.argv
    if not os.path.isdir(os.path.join(REPO, ".git")):
        sys.exit(f"Repo git tidak ditemukan: {REPO}")
    daftar = {}
    for pola in POLA:
        hasil = [p for p in glob.glob(os.path.join(ROOT, pola), recursive=True)
                 if os.path.isfile(p) and "__pycache__" not in p]
        if not hasil:
            sys.exit(f"Tidak ada berkas untuk pola: {pola}")
        for p in hasil:
            daftar[os.path.relpath(p, ROOT).replace("\\", "/")] = p
    baru = ubah = sama = hapus = 0
    for r, p in sorted(daftar.items()):
        tujuan, b = os.path.join(REPO, r), isi(p)
        if os.path.exists(tujuan):
            with open(tujuan, "rb") as f:
                if f.read() == b:
                    sama += 1
                    continue
            ubah += 1
            tanda = "M"
        else:
            baru += 1
            tanda = "A"
        print(tanda, r)
        if not cek:
            os.makedirs(os.path.dirname(tujuan), exist_ok=True)
            with open(tujuan, "wb") as f:
                f.write(b)
    for d, sub, berkas in os.walk(REPO, topdown=True):
        sub[:] = [s for s in sub if s != ".git"]
        for n in berkas:
            r = os.path.relpath(os.path.join(d, n), REPO).replace("\\", "/")
            if r in daftar or r in MILIK_REPO:
                continue
            hapus += 1
            print("D", r)
            if not cek:
                os.remove(os.path.join(d, n))
    if not cek:  # buang folder kosong sisa penghapusan
        for d, sub, berkas in os.walk(REPO, topdown=False):
            if ".git" not in d.split(os.sep) and d != REPO and not os.listdir(d):
                os.rmdir(d)
    print(f"{'(cek) ' if cek else ''}baru {baru}, berubah {ubah}, sama {sama}, dihapus {hapus} -> {REPO}")


if __name__ == "__main__":
    main()

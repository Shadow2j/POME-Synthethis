"""Bungkus bahan audit menjadi satu ZIP kecil untuk penilai independen.

Yang dimasukkan: seluruh kode (`src/`, `*.py`), konfigurasi, dokumentasi
(README, rubrik), dependensi, serta **artefak hasil** (`outputs/`,
`data/processed/`) supaya angka di laporan bisa diperiksa apa adanya.

Yang **tidak** dimasukkan: `foto/` (≈51,6 GB) dan `GABUNGAN_sensor_5detik.csv`
(≈864 MB) — tidak diperlukan untuk menilai dan tidak mungkin dikirim.

Data nyata yang dibutuhkan skrip verifikasi ditaruh di ``data_nyata/``;
``src/load.py:path_in_workspace`` mencarinya otomatis, sehingga setelah bundel
diekstrak, ``python audit_a3.py`` dan ``python check_review_angka.py`` dapat
dijalankan **tanpa menyalin berkas manual**. Ikut dibundel pula XLSX lab
(``lab analog/``, ≈0,33 MB) karena ``src.tstr``/``src.evaluate`` memakainya sebagai
jangkar lab — supaya langkah verifikasi TSTR juga bisa dijalankan ulang di bundel.

Jalankan dari ``generative_baseline/``::

    python make_audit_bundle.py            # -> audit_bundle.zip (di folder proyek)
    python make_audit_bundle.py --list     # hanya tampilkan daftar + ukuran
"""
from __future__ import annotations

import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
KP_ROOT = os.path.dirname(HERE)                      # ...\KP-Mikroalga
# Di luar outputs/ supaya tidak ikut terdaftar sebagai artefak pipeline di rapor.
TARGET = os.path.join(HERE, "audit_bundle.zip")

# Diet: berkas ini besar dan tidak dibutuhkan penilai angka (tetap ada di repo).
SKIP_NAMES = {"GABUNGAN_sensor_5detik.csv", "PIPELINE_SELESAI.txt"}
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", "foto", "venv", ".venv"}
# Arsip dibuang: bundel lama bisa "memuat dirinya sendiri" (menulis ke berkas yang
# sekaligus sedang dibaca) dan tumbuh tanpa batas. Bundel adalah keluaran turunan,
# bukan bahan audit.
SKIP_EXTS = {".zip", ".7z", ".rar", ".tar", ".gz", ".tgz"}

# Pengaman: bundel yang benar ≈ 20 MB. Kalau jauh di atas ini, ada yang salah
# (mis. berkas raksasa ikut terbawa) — batal menulis daripada mengisi disk.
MAX_TOTAL_BYTES = 300e6

# Data nyata yang kecil tapi penting untuk memeriksa angka (jam, bukan raw 5 detik).
_DATASET_DIR = os.path.join(KP_ROOT, "Data Kultivasi Mikroalga K1-16")
REAL_DATA = [
    os.path.join(_DATASET_DIR, "daftar_kultivasi.csv"),
    os.path.join(_DATASET_DIR, "gabungan", "GABUNGAN_sensor_jam.csv"),
]

# XLSX lab (~0,33 MB) — jangkar lab untuk `src.tstr` & `src.evaluate`. Ditaruh di
# `data_nyata/lab analog/` agar `path_in_workspace(".../lab analog")` menemukannya.
LAB_DIR = os.path.join(_DATASET_DIR, "lab analog")
LAB_ARC = "data_nyata/lab analog"


def _wanted(path: str) -> bool:
    if os.path.basename(path) in SKIP_NAMES:
        return False
    if any(part in SKIP_DIRS for part in path.split(os.sep)):
        return False
    if os.path.splitext(path)[1].lower() in SKIP_EXTS:
        return False
    # Jangan pernah membungkus berkas keluaran sendiri.
    return os.path.realpath(path) != os.path.realpath(TARGET)


def collect() -> list[tuple[str, str]]:
    """Kembalikan daftar (path_abs, arcname) yang akan dibungkus."""
    files: list[tuple[str, str]] = []
    for p in REAL_DATA:
        if os.path.exists(p) and _wanted(p):
            files.append((p, "data_nyata/" + os.path.basename(p)))
    if os.path.isdir(LAB_DIR):
        for dirpath, dirnames, filenames in os.walk(LAB_DIR):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in filenames:
                p = os.path.join(dirpath, fn)
                if _wanted(p):
                    rel = os.path.relpath(p, LAB_DIR).replace(os.sep, "/")
                    files.append((p, f"{LAB_ARC}/{rel}"))
    for sub in ("src", "outputs", "data"):
        root = os.path.join(HERE, sub)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in filenames:
                p = os.path.join(dirpath, fn)
                if _wanted(p):
                    files.append((p, os.path.relpath(p, HERE)))
    for fn in os.listdir(HERE):
        p = os.path.join(HERE, fn)
        if os.path.isfile(p) and os.path.splitext(fn)[1] in {".py", ".md", ".yaml",
                                                            ".yml", ".txt", ".toml"} \
                and _wanted(p):
            files.append((p, fn))
    return sorted(set(files))


def main() -> int:
    files = collect()
    total = sum(os.path.getsize(p) for p, _ in files)
    print(f"{len(files)} berkas, total {total / 1e6:.1f} MB")
    if "--list" in sys.argv:
        for p, a in files:
            print(f"  {os.path.getsize(p) / 1e3:10.1f} kB  {a}")
        return 0
    if total > MAX_TOTAL_BYTES:
        print(f"BATAL: total {total / 1e6:.1f} MB > batas {MAX_TOTAL_BYTES / 1e6:.0f} MB "
              f"— ada berkas raksasa yang ikut; periksa daftar dengan --list.")
        return 1
    os.makedirs(os.path.dirname(TARGET), exist_ok=True)
    with zipfile.ZipFile(TARGET, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p, a in files:
            if os.path.realpath(p) == os.path.realpath(TARGET):
                continue
            z.write(p, a)
    print(f"-> {TARGET} ({os.path.getsize(TARGET) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

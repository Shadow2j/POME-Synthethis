"""Tahap 0 — pembacaan & validasi data (CSV jam + daftar kultivasi + XLSX lab).

Semua path relatif di ``config.yaml`` diresolusi terhadap *root workspace*
(satu level di atas folder proyek), karena berkas data berada di
``Data Kultivasi Mikroalga K1-16/``.

Nama kolom memuat spasi & tanda kurung -> selalu diakses via header persis,
mis. ``df["1_cod(mg/L)"]`` dan ``df["Lampu (PWM%)"]``.
"""
from __future__ import annotations

import os
import pandas as pd
import numpy as np
import yaml

# .../generative_baseline/src/load.py
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE = os.path.dirname(PROJECT_DIR)


# --------------------------------------------------------------------------- #
# Konfigurasi & path
# --------------------------------------------------------------------------- #
def load_config(path: str | None = None) -> dict:
    """Baca ``config.yaml`` (default di folder proyek)."""
    if path is None:
        path = os.path.join(PROJECT_DIR, "config.yaml")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def path_in_workspace(rel: str) -> str:
    """Resolusi path relatif agar berfungsi di repo maupun di bundel audit.

    Dicoba berurutan, dan yang pertama **ada** dipakai:
      1. root workspace (repo asli: ``KP-Mikroalga/<rel>``);
      2. folder proyek (bundel: ``generative_baseline/<rel>``);
      3. ``data_nyata/<nama_berkas>`` (bundel audit menaruh data nyata di sini).

    Kalau tak satu pun ada, dikembalikan kandidat pertama supaya pesan galat tetap
    menunjuk lokasi yang diharapkan. Ini yang membuat bundel bisa dijalankan tanpa
    menyalin CSV manual.
    """
    if os.path.isabs(rel):
        return rel
    rel_os = rel.replace("/", os.sep)
    candidates = [os.path.join(WORKSPACE, rel_os),
                  os.path.join(PROJECT_DIR, rel_os),
                  os.path.join(PROJECT_DIR, "data_nyata", os.path.basename(rel_os))]
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return candidates[0]


# --------------------------------------------------------------------------- #
# Tabel jam
# --------------------------------------------------------------------------- #
def validate_hourly(df: pd.DataFrame, n_cultures: int = 16) -> dict:
    """Validasi dasar tabel jam; menaikkan ValueError bila menyimpang.

    Cek: 5.696 baris, 0 nilai hilang, tiap kultivasi delta = 1 jam, 16 kultivasi.
    """
    stats = {
        "n_rows": int(len(df)),
        "n_null": int(df.isna().sum().sum()),
        "n_cultures": int(df["kultivasi"].nunique()),
    }
    if stats["n_rows"] != 5696:
        raise ValueError(f"jumlah baris jam harus 5696, dapat {stats['n_rows']}")
    if stats["n_null"] != 0:
        raise ValueError(f"tabel jam harus 0 nilai hilang, dapat {stats['n_null']}")
    if stats["n_cultures"] != n_cultures:
        raise ValueError(f"jumlah kultivasi harus {n_cultures}, dapat {stats['n_cultures']}")
    bad = []
    for k, d in df.groupby("kultivasi"):
        dt = d.sort_values("timestamp")["timestamp"].diff().dropna()
        if not (dt == pd.Timedelta(hours=1)).all():
            bad.append(int(k))
    if bad:
        raise ValueError(f"celah waktu (delta != 1 jam) pada kultivasi {bad}")
    return stats


def load_hourly(cfg: dict, validate: bool = True) -> pd.DataFrame:
    """Muat ``GABUNGAN_sensor_jam.csv`` (35 kolom) dengan timestamp ter-parse."""
    path = path_in_workspace(cfg["data"]["sensor_hourly"])
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["kultivasi", "timestamp"]).reset_index(drop=True)
    if validate:
        validate_hourly(df)
    return df


def load_daftar(cfg: dict) -> pd.DataFrame:
    """Muat ``daftar_kultivasi.csv`` (metadata + ``lux_max_pwm100``)."""
    path = path_in_workspace(cfg["data"]["daftar"])
    df = pd.read_csv(path)
    df["mulai"] = pd.to_datetime(df["mulai"])
    df["selesai"] = pd.to_datetime(df["selesai"])
    return df.set_index("kultivasi")


def culture_lengths(df: pd.DataFrame) -> dict[int, int]:
    return {int(k): int(v) for k, v in df.groupby("kultivasi").size().items()}


# --------------------------------------------------------------------------- #
# Data lab analog (XLSX) — pembersihan
# --------------------------------------------------------------------------- #
# target_key -> predikat pencocokan nama kolom yang dinormalkan (huruf kecil)
_LAB_COLUMNS: dict[str, callable] = {
    "hari":            lambda c: c == "hari",
    "tanggal":         lambda c: c == "tanggal",
    "cod_lab":         lambda c: c.startswith("cod"),
    "bod_lab":         lambda c: c.startswith("bod"),
    "od680_lab":       lambda c: "optical density" in c,
    "ph_lab":          lambda c: c.startswith("ph"),
    "do_lab":          lambda c: c.startswith("do ") or c.startswith("do("),
    "tds_lab":         lambda c: c.startswith("tds"),
    "temp_air_lab":    lambda c: "suhu air" in c,
    "light_lab":       lambda c: "intensitas cahaya" in c and "treatment" not in c,
    "temp_udara_lab":  lambda c: "suhu udara" in c,
    "rh_lab":          lambda c: "kelembapan" in c,
    "pressure_lab":    lambda c: "tekanan" in c,
    "ec_lab":          lambda c: c.startswith("ec "),
    "sg_lab":          lambda c: "specific gravity" in c,
    "salinity_lab":    lambda c: "salinity" in c,
    "orp_lab":         lambda c: "orp" in c,
    "aerasi_tr":       lambda c: "aerasi" in c,
    "nahco3_tr":       lambda c: "sodium" in c or "bikarbonat" in c,
    "microalgae_tr":   lambda c: "microalgae" in c,
    "molase_tr":       lambda c: "molase" in c,
    "lightjam_tr":     lambda c: "intensitas cahaya" in c and "treatment" in c,
}

# kolom treatment (untuk mengambil label sumber: manual / ML / profile)
_TREATMENT_KEYS = ["aerasi_tr", "nahco3_tr", "microalgae_tr", "molase_tr", "lightjam_tr"]


def _match_column(norm_name: str) -> str | None:
    for key, pred in _LAB_COLUMNS.items():
        if pred(norm_name):
            return key
    return None


def clean_lab_sheet(raw: pd.DataFrame, kultivasi: int) -> pd.DataFrame:
    """Bersihkan satu sheet lab: normalkan nama, koersi numerik, label treatment.

    Sel yang berisi **tanggal** (misalignment entri) menjadi NaN lewat koersi.
    """
    norm = {c: str(c).strip().lower().replace("oc", "c").replace("(°c)", "(c)")
            for c in raw.columns}
    mapping: dict[str, str] = {}
    for c, nc in norm.items():
        key = _match_column(nc)
        if key is not None and key not in mapping.values():
            mapping[c] = key

    out = pd.DataFrame(index=raw.index)
    for c, key in mapping.items():
        out[key] = raw[c]
    out["kultivasi"] = kultivasi

    # label sumber treatment: ambil string non-numerik apa pun pada kolom treatment
    def row_source(row):
        for k in _TREATMENT_KEYS:
            if k in row.index:
                v = row[k]
                if isinstance(v, str) and v.strip() and not _is_number(v):
                    vl = v.strip().lower()
                    if "ml" in vl:
                        return "ML"
                    if "profile" in vl:
                        return "profil"
                    return "lain"
        return "manual"

    tr_cols = [k for k in _TREATMENT_KEYS if k in out.columns]
    if tr_cols:
        out["sumber_treatment_lab"] = out.apply(row_source, axis=1)

    # koersi numerik (kolom tanggal -> NaN; label ML/PROFILE -> NaN)
    for c in out.columns:
        if c in ("sumber_treatment_lab", "kultivasi"):
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce")

    if "tanggal" in out.columns:
        out["tanggal_raw"] = out["tanggal"]
        out = out.drop(columns=["tanggal"])
    return out


def _is_number(v: str) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def load_lab(cfg: dict, cultures: list[int] | None = None) -> pd.DataFrame:
    """Muat & bersihkan semua ``Kultivasi N_Final Data.xlsx`` (N=1..16).

    Mengembalikan satu DataFrame dengan kolom ternormalisasi + ``kultivasi``.
    K0 **tidak** dipakai. Mengembalikan DataFrame kosong bila berkas tak ada.
    """
    lab_dir = path_in_workspace(cfg["data"]["lab_dir"])
    glob_pat = cfg["data"]["lab_glob"]
    if cultures is None:
        cultures = list(range(1, 17))
    frames = []
    for n in cultures:
        path = os.path.join(lab_dir, glob_pat.format(n=n))
        if not os.path.exists(path):
            continue
        raw = pd.read_excel(path, sheet_name=0)
        frames.append(clean_lab_sheet(raw, n))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    _cfg = load_config()
    _df = load_hourly(_cfg)
    print("Statistik tabel jam:", validate_hourly(_df))
    print("Panjang kultivasi:", culture_lengths(_df))

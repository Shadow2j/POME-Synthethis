"""Filter fisika untuk data sintetis augmentasi RLHF.

Acuan: ``docs/RENCANA_AUGMENTASI_RLHF_2026-11-06.md`` bagian 4 ("Batasan fisika: hanya yang
relevan dan terbukti") -- dipakai sebagai filter/penolak sampel, bukan sebagai model yang harus
diikuti data. Setiap aturan dicek ulang di data NYATA (bukan ditelan dari tabel rencana apa
adanya) -- dua aturan berikut direvisi setelah dicek (lihat catatan di tiap bagian):

Batasan per BARIS (rentang fisik, ditolak jika melanggar):
  - Semua ``STATE_FEATURES`` kecuali ``ph`` >= 0 (nilai negatif mustahil).
  - ``ph`` dalam rentang buffer karbonat [6.0, 10.5] (``PH_LOW``/``PH_HIGH``, sama seperti
    ``generative_baseline/src/evaluate.py``).
  - ``do`` <= DO jenuh TIDAK dipakai sbg penolak baris (lihat catatan di ``do_saturation_mgL``) --
    hanya dilaporkan sbg metrik pembanding.

Batasan per KULTUR SINTETIS (tren, bukan per baris -- butuh lintasan waktu, ditolak jika melanggar):
  - COD turun dari awal ke akhir kultivasi (Monod/penyisihan COD, terbukti 14/14 kultur nyata,
    ``docs/HASIL_POLA_KULTIVASI_2026-11-05.md`` baris "Tren harian": "COD turun 14/14").

Dilaporkan sbg metrik evaluasi saja, BUKAN penolak (lihat catatan di ``pooled_relation_checks``):
  - Korelasi pH-cahaya & pH-NH3 -- "stabil tandanya" di HASIL_POLA berarti stabil PER GENERASI
    ALAT setelah DIPOOL lintas-kultur, bukan per kultur individual (dokumen yang sama juga
    menulis "pH dan NH3 tidak punya arah konsisten di kelompok manapun" per kultur). Menolak
    kultur sintetis satu-persatu berdasarkan tanda korelasinya sendiri akan menolak kultur NYATA
    juga (dicek manual: dari 13 kultur latih, hanya ~6-7 yang tandanya sesuai arah "stabil" itu).

TIDAK dipakai (sesuai rencana, semua gagal di analisis pola 5-6 Nov atau tak relevan di fitur
15-menit paket_rlhf): arah OD680 per kelompok & relasi turbidity-OD680 (OD680/turbidity bukan
bagian ``STATE_FEATURES`` paket_rlhf -- tidak ikut dimuat ``load_cultures``), pertumbuhan vs
cahaya (Steele/Haldane), neraca COD-O2-DO, efek dosis molase/NaHCO3, dinamika NH3, CTMI suhu,
pH kardinal.

Jalankan:
    python physics_filter.py                          # filter semua outputs/synth_similar_seed*.csv
    python physics_filter.py --in outputs/synth_similar_seed0.csv --out-dir outputs/filtered
    python physics_filter.py --real-baseline           # tambahan: hitung ulang baseline DO_sat nyata
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

from config import STATE_FEATURES

PH_LOW, PH_HIGH = 6.0, 10.5           # buffer karbonat (generative_baseline/src/evaluate.py)
DO_SAT_TOL = 1.02                      # toleransi 2% (generative_baseline/src/evaluate.py)
DEFAULT_PRESSURE_HPA = 1013.25         # paket_rlhf tak punya kolom tekanan -> asumsikan tekanan baku
NONNEG_FEATURES = [c for c in STATE_FEATURES if c != "ph"]
GENERASI_LAMA = set(range(1, 10))      # K1-9: sensor ESP32 lama
GENERASI_BARU = set(range(10, 17))     # K10-16: sensor Chemins baru


def salinity_from_tds(tds_ppm) -> np.ndarray:
    """Perkiraan salinitas (ppt) dari TDS (ppm) -- sama seperti generative_baseline/src/features.py."""
    return np.asarray(tds_ppm, dtype=float) / 1806.0


def do_saturation_mgL(temp_c, pressure_hpa=DEFAULT_PRESSURE_HPA, salinity_ppt=0.0) -> np.ndarray:
    """DO jenuh (mg/L), Benson & Krause (1984) -- diporting dari generative_baseline/src/features.py.

    Dipakai sbg METRIK PEMBANDING saja (tidak menolak baris): ``generative_baseline/src/features.py``
    sengaja tidak membatasi DO terhadap DO_sat karena supersaturasi fotosintesis itu NYATA --
    dicek ulang di sini atas 13 kultur latih paket_rlhf: 28,4% baris nyata punya DO > DO_sat*1,02
    (``physics_filter.real_do_sat_baseline``), jadi menolak baris sintetis karena ini akan
    menghukum pola nyata, bukan kesalahan generator.
    """
    t = np.asarray(temp_c, dtype=float)
    tk = t + 273.15
    ln_c = (
        -139.34411 + 1.575701e5 / tk - 6.642308e7 / tk ** 2
        + 1.243800e10 / tk ** 3 - 8.621949e11 / tk ** 4
    )
    c = np.exp(ln_c)
    c = c * np.exp(
        -np.asarray(salinity_ppt, dtype=float) * (0.017674 - 10.754 / tk + 2140.7 / tk ** 2)
    )
    p_mmhg = np.asarray(pressure_hpa, dtype=float) * 0.750062
    log_ph2o = 8.10765 - 1750.286 / (235.0 + t)
    ph2o = 10.0 ** log_ph2o
    c = c * (p_mmhg - ph2o) / (760.0 - ph2o)
    return c


def do_sat_frac(frame: pd.DataFrame) -> float:
    """Fraksi baris dengan do <= do_sat*1,02 (makin dekat ke baseline nyata = makin wajar)."""
    sal = salinity_from_tds(frame["tds"])
    do_sat = do_saturation_mgL(frame["water_temp"], DEFAULT_PRESSURE_HPA, sal)
    return float((frame["do"].to_numpy(dtype=float) <= do_sat * DO_SAT_TOL).mean())


def real_do_sat_baseline(dataset_path=None, exclude=None) -> float:
    """Hitung ulang baseline nyata (fraksi do <= do_sat*1,02) dari 13 kultur latih -- pembanding
    untuk ``do_sat_frac`` pada data sintetis. Impor ``timevae_similar`` di dalam fungsi (lazy)
    supaya torch tidak wajib dimuat hanya untuk menjalankan filter."""
    from models.timevae_similar import load_cultures, DATASET_PATH

    cultures = load_cultures(dataset_path or DATASET_PATH, exclude=exclude)
    real = pd.concat(cultures.values(), ignore_index=True)
    return do_sat_frac(real)


def row_violations(frame: pd.DataFrame) -> pd.DataFrame:
    """Pelanggaran rentang fisik KERAS per baris (dipakai utk menolak baris).

    Kolom boolean per aturan + ``total`` (jumlah pelanggaran). ``do`` TIDAK dicek di sini --
    lihat ``do_sat_frac`` (dilaporkan, tidak menolak)."""
    out = pd.DataFrame(index=frame.index)
    for col in NONNEG_FEATURES:
        out[f"neg_{col}"] = frame[col].to_numpy(dtype=float) < 0
    out["ph_luar_rentang"] = (frame["ph"] < PH_LOW) | (frame["ph"] > PH_HIGH)
    out["total"] = out.sum(axis=1)
    return out


def run_direction_checks(frame: pd.DataFrame) -> pd.DataFrame:
    """Per kultur sintetis (``run_id``): arah COD turun (dipakai utk menolak kultur) + korelasi
    pH-cahaya/pH-NH3 (dilaporkan sbg diagnostik saja, lihat ``pooled_relation_checks``).

    Dihitung per lintasan waktu lengkap (bukan per jendela pendek) -- arah ini baru bermakna pada
    skala kultivasi penuh (hari), bukan 24 jam.
    """
    rows = []
    for run_id, g in frame.groupby("run_id"):
        g = g.sort_values("timestamp")
        t_hari = (g["timestamp"] - g["timestamp"].iloc[0]).dt.total_seconds().to_numpy() / 86400.0
        cod = g["cod"].to_numpy(dtype=float)
        cod_slope = np.polyfit(t_hari, cod, 1)[0] if len(g) > 1 else np.nan

        light = g["solar_radiation"].to_numpy(dtype=float)
        ph = g["ph"].to_numpy(dtype=float)
        nh3 = g["nh3"].to_numpy(dtype=float)
        ph_light_corr = np.corrcoef(ph, light)[0, 1] if light.std() > 0 and ph.std() > 0 else np.nan
        ph_nh3_corr = np.corrcoef(ph, nh3)[0, 1] if nh3.std() > 0 and ph.std() > 0 else np.nan

        rows.append({
            "run_id": run_id,
            "kultur_asli": g["kultur_asli"].iloc[0],
            "n_baris": len(g),
            "cod_slope_per_hari": cod_slope,
            "cod_turun": bool(cod_slope < 0) if np.isfinite(cod_slope) else None,
            "ph_cahaya_corr": ph_light_corr,
            "ph_nh3_corr": ph_nh3_corr,
        })
    return pd.DataFrame(rows)


def pooled_relation_checks(frame: pd.DataFrame) -> dict:
    """Korelasi pH-cahaya & pH-NH3 DIPOOL per generasi alat (bukan per kultur individual) --
    ini yang dimaksud "stabil tandanya" di ``docs/HASIL_POLA_KULTIVASI_2026-11-05.md`` bagian
    "Hubungan antar-variabel". Hanya dilaporkan (metrik evaluasi), tidak menolak sampel."""
    out = {}
    for label, ids in (("generasi_lama_K1_9", GENERASI_LAMA), ("generasi_baru_K10_16", GENERASI_BARU)):
        sub = frame.loc[frame["kultur_asli"].isin(ids)]
        if sub.empty:
            continue
        out[f"ph_cahaya_corr_{label}"] = float(sub["ph"].corr(sub["solar_radiation"]))
        out[f"ph_nh3_corr_{label}"] = float(sub["ph"].corr(sub["nh3"]))
    return out


def filter_synthetic(frame: pd.DataFrame, drop_bad_runs: bool = True):
    """Terapkan filter fisika: tolak BARIS yang melanggar rentang keras, lalu (opsional) tolak
    KULTUR sintetis yang arah COD-nya salah (``cod_turun is False``; ``None`` = tak bisa dinilai,
    dianggap LOLOS, bukan ditolak).

    Return (frame_bersih, laporan: dict) -- laporan juga menyediakan metrik evaluasi langkah 5
    rencana ("pelanggaran fisika: % sampel", korelasi pH-cahaya/pH-NH3 per generasi, fraksi DO<=jenuh).
    """
    n0 = len(frame)
    rv = row_violations(frame)
    bersih = frame.loc[rv["total"] == 0].copy()
    n_row_ok = len(bersih)

    rd = run_direction_checks(frame)
    bad_runs = set(rd.loc[rd["cod_turun"] == False, "run_id"]) if drop_bad_runs else set()
    bersih = bersih.loc[~bersih["run_id"].isin(bad_runs)].copy()

    laporan = {
        "n_baris_awal": n0,
        "n_baris_lolos_rentang": n_row_ok,
        "frac_baris_melanggar_rentang": 1.0 - n_row_ok / n0 if n0 else 0.0,
        "per_aturan_rentang": {c: float(rv[c].mean()) for c in rv.columns if c != "total"},
        "do_leq_sat_frac_sintetis": do_sat_frac(frame),
        "n_kultur_sintetis_awal": frame["run_id"].nunique(),
        "kultur_sintetis_ditolak_arah_cod": sorted(bad_runs),
        "n_baris_akhir": len(bersih),
        "frac_baris_akhir_dari_awal": len(bersih) / n0 if n0 else 0.0,
        "arah_cod_per_kultur": rd,
        "korelasi_pooled_per_generasi": pooled_relation_checks(frame),
    }
    return bersih, laporan


def _print_laporan(seed_label: str, laporan: dict) -> None:
    print(f"=== {seed_label} ===")
    print(f"  baris awal: {laporan['n_baris_awal']}")
    print(
        f"  melanggar rentang fisik (nilai<0 / ph luar [{PH_LOW},{PH_HIGH}]): "
        f"{laporan['frac_baris_melanggar_rentang']*100:.2f}% "
        f"({laporan['n_baris_awal'] - laporan['n_baris_lolos_rentang']} baris)"
    )
    for rule, frac in laporan["per_aturan_rentang"].items():
        if frac > 0:
            print(f"    - {rule}: {frac*100:.3f}%")
    print(
        f"  do <= do_jenuh*1,02 (dilaporkan, bukan ditolak): "
        f"{laporan['do_leq_sat_frac_sintetis']*100:.1f}% (bandingkan baseline nyata, lihat --real-baseline)"
    )
    for k, v in laporan["korelasi_pooled_per_generasi"].items():
        print(f"    - {k}: {v:+.3f}")
    print(
        f"  kultur sintetis ditolak (arah COD naik, bukan turun): "
        f"{laporan['kultur_sintetis_ditolak_arah_cod'] or '(tidak ada)'}"
    )
    print(
        f"  baris akhir: {laporan['n_baris_akhir']} "
        f"({laporan['frac_baris_akhir_dari_awal']*100:.2f}% dari awal)"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inputs", nargs="*", default=None,
                     help="file synth_similar_seed*.csv; default: semua di outputs/")
    ap.add_argument("--out-dir", default=os.path.join("outputs", "filtered"))
    ap.add_argument("--keep-bad-runs", action="store_true",
                     help="jangan tolak kultur sintetis yang arah COD-nya salah (hanya filter baris)")
    ap.add_argument("--real-baseline", action="store_true",
                     help="hitung ulang baseline do<=do_jenuh dari data nyata sbg pembanding")
    args = ap.parse_args(argv)

    if args.real_baseline:
        frac = real_do_sat_baseline()
        print(f"baseline nyata: do <= do_jenuh*1,02 pada {frac*100:.1f}% baris (13 kultur latih)\n")

    inputs = args.inputs or sorted(glob.glob(os.path.join("outputs", "synth_similar_seed*.csv")))
    if not inputs:
        print("Tidak ada file synth_similar_seed*.csv ditemukan di outputs/.", file=sys.stderr)
        return 1

    os.makedirs(args.out_dir, exist_ok=True)
    for path in inputs:
        frame = pd.read_csv(path, parse_dates=["timestamp"])
        bersih, laporan = filter_synthetic(frame, drop_bad_runs=not args.keep_bad_runs)
        _print_laporan(os.path.basename(path), laporan)

        out_path = os.path.join(args.out_dir, os.path.basename(path).replace(".csv", "_filtered.csv"))
        bersih.to_csv(out_path, index=False)
        print(f"  -> {out_path} ({len(bersih)} baris)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

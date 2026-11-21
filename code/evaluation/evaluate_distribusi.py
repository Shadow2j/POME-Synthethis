"""Bandingkan bentuk sebaran (mean, std, skewness) data sintetis vs nyata -- bukan cuma mean.

Alasan (lihat diskusi sesi 6 Nov 2026): model generatif yang dilatih dengan loss MSE (termasuk
``TimeVAE`` kita) punya kelemahan klasik "menghaluskan"/menarik ke rata-rata -- rata-rata bisa
cocok padahal sebaran dan bentuk (skewness) datanya sudah jauh dari data nyata, kehilangan nilai
ekstrem yang justru penting (spike NH3, lonjakan DO, dll). Mean saja tidak akan menangkap ini.

Skewness dihitung dengan ``pandas.Series.skew()`` (Fisher-Pearson, disesuaikan bias).

Jalankan:
    python evaluate_distribusi.py                       # semua outputs/filtered/*_filtered.csv
    python evaluate_distribusi.py --in outputs/synth_similar_seed0.csv   # file tertentu (boleh belum difilter)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import pandas as pd

from config import STATE_FEATURES

GAP_SKEW_WARN = 1.0   # selisih |skew_sintetis - skew_nyata| di atas ini ditandai sbg peringatan
FLIP_WARN = True        # tanda beda arah (skew_real & skew_synth beda tanda) juga ditandai


def ringkas(real: pd.Series, synth: pd.Series) -> dict:
    return {
        "n_nyata": int(real.notna().sum()),
        "n_sintetis": int(synth.notna().sum()),
        "mean_nyata": float(real.mean()),
        "mean_sintetis": float(synth.mean()),
        "std_nyata": float(real.std()),
        "std_sintetis": float(synth.std()),
        "skew_nyata": float(real.skew()),
        "skew_sintetis": float(synth.skew()),
    }


def bandingkan_distribusi(real_frame: pd.DataFrame, synth_frame: pd.DataFrame,
                           cols=STATE_FEATURES) -> pd.DataFrame:
    """Satu baris per fitur: mean/std/skew nyata vs sintetis (dipool lintas semua kultur)."""
    rows = []
    for col in cols:
        r = ringkas(real_frame[col], synth_frame[col])
        r["fitur"] = col
        r["gap_skew"] = abs(r["skew_sintetis"] - r["skew_nyata"])
        r["skew_berbalik_tanda"] = (r["skew_nyata"] * r["skew_sintetis"]) < 0
        r["peringatan"] = r["gap_skew"] > GAP_SKEW_WARN or (FLIP_WARN and r["skew_berbalik_tanda"])
        rows.append(r)
    cols_order = ["fitur", "mean_nyata", "mean_sintetis", "std_nyata", "std_sintetis",
                  "skew_nyata", "skew_sintetis", "gap_skew", "skew_berbalik_tanda",
                  "peringatan", "n_nyata", "n_sintetis"]
    return pd.DataFrame(rows)[cols_order]


def _load_real(dataset_path=None, exclude=None) -> pd.DataFrame:
    from models.timevae_similar import load_cultures, DATASET_PATH

    cultures = load_cultures(dataset_path or DATASET_PATH, exclude=exclude)
    return pd.concat(cultures.values(), ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inputs", nargs="*", default=None,
                     help="file sintetis; default: outputs/filtered/*_filtered.csv, lalu outputs/synth_similar_seed*.csv")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args(argv)

    inputs = args.inputs
    if inputs is None:
        inputs = sorted(glob.glob(os.path.join("outputs", "filtered", "*_filtered.csv")))
        if not inputs:
            inputs = sorted(glob.glob(os.path.join("outputs", "synth_similar_seed*.csv")))
    if not inputs:
        print("Tidak ada file sintetis ditemukan.", file=sys.stderr)
        return 1

    print("Memuat data nyata (13 kultur latih) sbg pembanding...")
    real = _load_real()

    for path in inputs:
        synth = pd.read_csv(path, parse_dates=["timestamp"])
        tabel = bandingkan_distribusi(real, synth)
        label = os.path.basename(path)
        print(f"\n=== {label} ===")
        with pd.option_context("display.width", 160, "display.max_columns", None):
            print(tabel.round(3).to_string(index=False))
        n_warn = int(tabel["peringatan"].sum())
        if n_warn:
            fitur_warn = tabel.loc[tabel["peringatan"], "fitur"].tolist()
            print(f"  -> PERINGATAN: {n_warn} fitur skewness-nya menyimpang jauh dari nyata: {fitur_warn}")
        else:
            print("  -> tidak ada fitur dengan skewness menyimpang jauh dari nyata.")

        out_path = os.path.join(args.out_dir, "evaluasi_distribusi_" + label)
        tabel.to_csv(out_path, index=False)
        print(f"  -> disimpan ke {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

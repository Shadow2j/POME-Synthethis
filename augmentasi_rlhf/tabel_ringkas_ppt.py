"""Tabel slide "Perbandingan Akurasi Data Sintetis vs Nyata" (mean/std/skew per fitur, semua sintetis
digabung vs semua nyata 13 kultur). Dibuat ulang 14 Nov 2026: skrip asli tabel v3 tidak tersimpan; skrip ini
mereproduksi ``outputs/kualitas_sintetis_v3_ringkas_ppt.csv`` (dicek sebelum dipakai utk v5).

Jalankan:  python tabel_ringkas_ppt.py --tag v5
  -> outputs/kualitas_sintetis_<tag>_ringkas_ppt.csv, dan baris "n_sintetis n_kultivasi n_nyata" di stdout
     (disimpan ke outputs/<tag>_tabel_ppt.log oleh pemanggil, dibaca deck_build/mk_data_v3.py).
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from evaluate_kualitas_sintetis import _real, _synth
from config import STATE_FEATURES


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True, help="versi generator, mis. v5 (baca outputs/scale2000_<tag>/)")
    ap.add_argument("--out", default=None, help="bawaan outputs/kualitas_sintetis_<tag>_ringkas_ppt.csv")
    args = ap.parse_args(argv)
    out = args.out or os.path.join("outputs", f"kualitas_sintetis_{args.tag}_ringkas_ppt.csv")
    if os.path.exists(out):
        raise SystemExit(f"{out} sudah ada; tidak ditimpa")

    real = _real()
    syn = _synth(os.path.join("outputs", f"scale2000_{args.tag}", "synth_scale2000_m*_filtered.csv"))
    print(len(syn), syn.run_id.nunique(), len(real))
    rows = []
    for f in STATE_FEATURES:
        r, s = real[f], syn[f]
        rows.append({"fitur": f, "mean_nyata": r.mean(), "mean_sintetis": s.mean(),
                     "gap_mean_persen": (s.mean() / r.mean() - 1) * 100,
                     "std_nyata": r.std(), "std_sintetis": s.std(),
                     "gap_std_persen": (s.std() / r.std() - 1) * 100,
                     "skew_nyata": r.skew(), "skew_sintetis": s.skew()})
    t = pd.DataFrame(rows)
    t.to_csv(out, index=False)
    print(t.round(3).to_csv(index=False))


if __name__ == "__main__":
    main()

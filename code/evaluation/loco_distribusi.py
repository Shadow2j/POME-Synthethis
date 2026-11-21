"""LOCO distribusi TANPA ML (13 Nov 2026): versi LOCO dari tabel "Perbandingan Akurasi Data Sintetis vs
Nyata" (mean/std/skew) yang dulu hanya divalidasi ke satu kultur.

Per fold k (13 fold): sintetis = keluaran generator yang dilatih ulang TANPA kultur k (cache
``outputs/loco_gen<tag>/synth_transitions_fold{k}.csv`` dari ``ml_loco.py``, kolom state ``s_*``),
dibandingkan dgn data nyata kultur k (15 mnt). Patokan: data nyata 12 kultur latih yang sama vs kultur k
-- kalau sintetis sama dekatnya ke k seperti data nyata lain, sintetis sudah "sebaik data nyata" utk
kultur yg belum pernah dilihat.

Metrik per fitur: gap mean %, gap std %, skew, KS (2 sampel). Keluaran:
``outputs/loco_distribusi{tag}_per_fold.csv`` dan ``..._ringkasan.csv``.

Jalankan:  python loco_distribusi.py --tag gen_v2
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from config import STATE_FEATURES
from models.timevae_similar import DATASET_PATH, load_cultures

from evaluation.ml_loco import FOLDS  # noqa: E402  (13 fold, atau 14 dgn TIMEVAE_PAKAI_K5=1)


def _stats(ref: pd.Series, x: pd.Series, prefix: str) -> dict:
    return {f"{prefix}_mean": x.mean(), f"{prefix}_std": x.std(), f"{prefix}_skew": x.skew(),
            f"{prefix}_gap_mean_persen": (x.mean() / ref.mean() - 1) * 100,
            f"{prefix}_gap_std_persen": (x.std() / ref.std() - 1) * 100,
            f"{prefix}_ks": ks_2samp(ref, x).statistic}


def summarise(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan lintas fold per fitur (median 13 fold + jumlah fold sintetis lebih dekat dari patokan)."""
    g = per_fold.groupby("fitur", sort=False)
    summ = pd.DataFrame({
        "median_abs_gap_mean_sintetis": g["sintetis_gap_mean_persen"].apply(lambda s: s.abs().median()),
        "median_abs_gap_mean_nyata_lain": g["nyata_lain_gap_mean_persen"].apply(lambda s: s.abs().median()),
        "median_gap_std_sintetis": g["sintetis_gap_std_persen"].median(),
        "median_gap_std_nyata_lain": g["nyata_lain_gap_std_persen"].median(),
        "median_ks_sintetis": g["sintetis_ks"].median(),
        "median_ks_nyata_lain": g["nyata_lain_ks"].median(),
        "n_fold_ks_sintetis_lebih_dekat": g.apply(lambda d: int((d.sintetis_ks < d.nyata_lain_ks).sum())),
        "median_skew_nyata_k": g["nyata_k_skew"].median(),
        "median_abs_selisih_skew_sintetis": g.apply(lambda d: (d.sintetis_skew - d.nyata_k_skew).abs().median()),
        "median_abs_selisih_skew_nyata_lain": g.apply(lambda d: (d.nyata_lain_skew - d.nyata_k_skew).abs().median()),
        "n_fold_skew_sintetis_lebih_dekat": g.apply(
            lambda d: int(((d.sintetis_skew - d.nyata_k_skew).abs() < (d.nyata_lain_skew - d.nyata_k_skew).abs()).sum())),
    }).reset_index()
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="gen_v2", help="cache outputs/loco_gen_<tag>/")
    args = ap.parse_args(argv)

    cultures = load_cultures(DATASET_PATH)
    rows = []
    for k in FOLDS:
        synth = pd.read_csv(os.path.join("outputs", f"loco_gen_{args.tag}", f"synth_transitions_fold{k}.csv"),
                            usecols=["kultur_asli"] + [f"s_{c}" for c in STATE_FEATURES])
        assert k not in set(synth["kultur_asli"]), f"bocor: sintetis dari K{k} di fold K{k}"
        test = cultures[k]
        others = pd.concat([cultures[j] for j in FOLDS if j != k])
        for c in STATE_FEATURES:
            ref = test[c]
            rows.append({"fold_uji": k, "fitur": c, "nyata_k_mean": ref.mean(), "nyata_k_std": ref.std(),
                         "nyata_k_skew": ref.skew(),
                         **_stats(ref, synth[f"s_{c}"], "sintetis"), **_stats(ref, others[c], "nyata_lain")})
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(os.path.join("outputs", f"loco_distribusi_{args.tag}_per_fold.csv"), index=False)

    summ = summarise(per_fold)
    summ.to_csv(os.path.join("outputs", f"loco_distribusi_{args.tag}_ringkasan.csv"), index=False)
    print(summ.round(3).to_csv(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

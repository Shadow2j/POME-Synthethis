"""Gambar slide "Data Sintetis vs Nyata -- Deret Waktu" (13 Nov 2026, generator v3).
K1 (pulih) & K2 (tidak pulih): rata-rata harian nyata vs rata-rata semua varian sintetis kultur itu
(5 model x 31 ronde), pita = persentil 5-95 antar varian.

Jalankan:  python slide_deret_waktu.py --synth-glob "outputs/scale2000_v3/synth_scale2000_m*_filtered.csv"
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from timevae_similar import DATASET_PATH, load_cultures

KULTUR = [(1, "pulih"), (2, "tidak_pulih")]
FITUR = [("cod", "COD"), ("ph", "pH"), ("do", "DO"), ("nh3", "NH3")]


def _daily(df: pd.DataFrame, group: str | None) -> pd.DataFrame:
    df = df.copy()
    keys = [group] if group else []
    t0 = df.groupby(group)["timestamp"].transform("min") if group else df["timestamp"].min()
    df["hari"] = ((df["timestamp"] - t0) / pd.Timedelta(days=1)).astype(int)
    return df.groupby(keys + ["hari"])[[f for f, _ in FITUR]].mean().reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synth-glob", default="outputs/scale2000_v3/synth_scale2000_m*_filtered.csv")
    ap.add_argument("--out", default=os.path.join("outputs", "slide_perbandingan_deret_waktu_v3.png"))
    args = ap.parse_args(argv)

    cultures = load_cultures(DATASET_PATH)
    cols = ["timestamp", "run_id", "kultur_asli"] + [f for f, _ in FITUR]
    synth = pd.concat(pd.read_csv(p, usecols=cols, parse_dates=["timestamp"])
                      for p in sorted(glob.glob(args.synth_glob)))

    fig, axes = plt.subplots(2, 4, figsize=(20, 7.5))
    for row, (k, pola) in enumerate(KULTUR):
        real = _daily(cultures[k].reset_index()[["timestamp"] + [f for f, _ in FITUR]], None)
        sk = synth[synth.kultur_asli == k]
        sd = _daily(sk, "run_id")
        n_var = sk.run_id.nunique()
        g = sd.groupby("hari")
        for col, (f, nama) in enumerate(FITUR):
            ax = axes[row, col]
            lo, hi, mean = g[f].quantile(0.05), g[f].quantile(0.95), g[f].mean()
            ax.fill_between(mean.index, lo, hi, color="#C0392B", alpha=0.15, linewidth=0)
            ax.plot(real.hari, real[f], color="#1B2A49", lw=2.2, label="Nyata")
            ax.plot(mean.index, mean.values, color="#C0392B", lw=2, ls="--",
                    label=f"Sintetis (rata2, {n_var} varian)")
            ax.set_title(f"K{k} ({pola}) — {nama}", fontsize=12)
            if row == 0 and col == 0:
                ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print("->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

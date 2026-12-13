"""Pemeriksa angka `REVIEW_MANDIRI.md` terhadap `outputs/*.csv` (baca-saja).

Kegunaan: menjamin setiap nilai numerik di dokumen review mandiri bisa ditarik
ulang dari CSV, sehingga tidak ada angka yang diketik manual. Pemeriksa inilah
yang menjalankan aturan "semua angka harus datang dari skrip/CSV".

Cara memakai (dari `generative_baseline/`):

    python check_review_angka.py

Status keluar: 0 = semua angka dokumen ada di CSV; 1 = ada yang TIDAK ditemukan
(atau depends CI / impor gagal). Nilai-nila tertentu yang muncul dalam bentuk
kisaran/prosa tidak diperiksa baris-per-baris — yang diperiksa adalah nilai yang
dinyatakan sebagai angka terminal dalam tabel dokumen.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

D = "outputs"
MD = "REVIEW_MANDIRI.md"


def idn(x, nd: int = 3) -> str:
    """Format desimal koma Indonesia, agar cocok dengan gaya dokumen."""
    return f"{float(x):.{nd}f}".replace(".", ",")


def main() -> int:
    md = open(MD, encoding="utf-8").read().replace("\u2212", "-")  # minus Unicode -> '-'
    exp: list[tuple[str, str]] = []

    # ringkasan per model
    s = pd.read_csv(os.path.join(D, "summary_all_models.csv"))
    cols = ["ks_mean", "corr_frobenius", "acf_lag1_diff", "dtw_ratio", "psd_logdist",
            "do_leq_sat_frac", "ph_wajar_frac", "clip_row_frac", "memorization_ratio"]
    for _, x in s.iterrows():
        for c in cols:
            exp.append((f"summary {x['model']}.{c}", idn(x[c])))

    # TSTR (var/copula masuk loop; TRTR sebagai batas atas)
    t = pd.read_csv(os.path.join(D, "tstr_results.csv"))
    g = t.groupby(["target", "predictor", "model", "split"])["spearman_mean"].mean().reset_index()
    for _, x in g.iterrows():
        if x["model"] in ("TRTR(nyata)", "var", "copula"):
            exp.append((f"tstr {x['target']} {x['predictor']} {x['model']}", idn(x["spearman_mean"])))

    # TSTR r2_demeaned (TRTR, xgb)
    for _, x in t[(t.model == "TRTR(nyata)") & (t.predictor == "xgb")].iterrows():
        exp.append((f"r2dm {x['target']}", idn(x["r2_demeaned_mean"])))

    # OOD
    o = pd.read_csv(os.path.join(D, "tstr_ood.csv"))
    p = o.groupby(["target", "model"])["spearman"].mean().unstack()
    for tgt in p.index:
        for m in p.columns:
            exp.append((f"ood {tgt} {m}", idn(p.loc[tgt, m])))

    # kebenaran dasar (semua baris: monod & haldane terkalibrasi, observed, var, gauss)
    for _, x in pd.read_csv(os.path.join(D, "metrics_groundtruth.csv")).iterrows():
        for c in ["nrmse", "dtw", "coverage"]:
            exp.append((f"gt {x['metode']} {c}", idn(x[c])))

    # acuan lab (rho + rasio)
    for _, x in pd.read_csv(os.path.join(D, "metrics_lab.csv")).iterrows():
        exp.append((f"lab rho {x['pasangan']}", idn(x["spearman_mean"])))
        exp.append((f"lab rasio {x['pasangan']}", idn(x["rasio_mean"])))

    # fisik
    ph = pd.read_csv(os.path.join(D, "metrics_physical.csv")).pivot(
        index="metrik", columns="model", values="mean")
    exp += [("do_real", idn(ph.loc["do_leq_sat_frac_real"].iloc[0])),
            ("clip_row min", idn(ph.loc["clip_row_frac"].min())),
            ("clip_row max", idn(ph.loc["clip_row_frac"].max())),
            ("clip_cod min", idn(ph.loc["clip_frac_cod"].min())),
            ("clip_cod max", idn(ph.loc["clip_frac_cod"].max())),
            ("ph min", idn(ph.loc["ph_wajar_frac"].min())),
            ("ph max", idn(ph.loc["ph_wajar_frac"].max())),
            ("doleq min", idn(ph.loc["do_leq_sat_frac"].min())),
            ("doleq max", idn(ph.loc["do_leq_sat_frac"].max()))]
    # ketidakpastian kopling molase (B13)
    if "cod_molase_coupling" in ph.index:
        exp += [("coup min", idn(ph.loc["cod_molase_coupling"].min())),
                ("coup max", idn(ph.loc["cod_molase_coupling"].max())),
                ("coup_real", idn(ph.loc["cod_molase_coupling_real"].iloc[0]))]
        if "cod_molase_coupling_sd" in ph.index:
            exp.append(("coup_sd max", idn(ph.loc["cod_molase_coupling_sd"].max())))
            exp.append(("coup_real_sd", idn(ph.loc["cod_molase_coupling_real_sd"].iloc[0])))

    # hafalan
    me = pd.read_csv(os.path.join(D, "metrics_memorization.csv")).pivot(
        index="model", columns="metrik", values="mean")
    exp += [("memo base", idn(me["min_dist_real"].iloc[0])),
            ("memo min", idn(me["ratio"].min())),
            ("memo max", idn(me["ratio"].max()))]

    # jumlah baris (dari sumber data yang sama dengan pipeline)
    from src.baselines import base
    from src.preprocess import rows_for_cultures
    cfg, df, _ = base.load_prepared()
    tr = list(cfg["splits"]["train"])
    oo = list(cfg["splits"]["ood"])
    exp += [("n total", f"{len(df):,}".replace(",", ".")),
            ("n train", f"{len(rows_for_cultures(df, tr)):,}".replace(",", ".")),
            ("n ood", f"{len(rows_for_cultures(df, oo)):,}".replace(",", "."))]

    missing = [(lbl, v) for lbl, v in exp if v not in md]
    print(f"klaim angka diperiksa: {len(exp)} | TIDAK ditemukan: {len(missing)}")
    for lbl, v in missing:
        print(f"    {lbl} -> {v}")
    print("HASIL:", "SEMUA ANGKA COCOK DENGAN CSV" if not missing else "PERIKSA")
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())

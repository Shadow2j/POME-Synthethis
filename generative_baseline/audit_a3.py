"""Audit A3 — uji perusakan-holdout: bukti bahwa fitting tidak mengintip kultur uji.

Cara kerja: rusak **hanya** baris kultivasi holdout (atau K3/K15), lalu
bangkitkan ulang sintetis untuk kultur latih. Nilai sintetis harus **identik**.
Disertai **kontrol** (merusak satu kultur latih) yang harus **berubah**, supaya
terbukti ujinya sensitif dan bukan sekadar lulus karena kebetulan.

Ini bukti yang bisa dijalankan pihak ketiga, bukan klaim naratif.

Jalankan dari ``generative_baseline/``::

    python audit_a3.py
"""
from __future__ import annotations

import sys

import numpy as np

from src import features as F
from src.baselines import base, copula as copula_mod, var as var_mod
from src.preprocess import Preprocessor, rows_for_cultures

MODELS = {"var": var_mod.generate, "copula": copula_mod.generate}


def synth(cfg, frame, tr, kind, gen, seed=0):
    pre = Preprocessor(gen).fit(rows_for_cultures(frame, tr))
    return MODELS[kind](cfg, frame, pre, tr, seed=seed)[gen].to_numpy()


def corrupt(frame, cultures, gen, factor=1.5, add=7.0):
    d = frame.copy()
    m = d["kultivasi"].isin(cultures)
    for c in gen:
        d.loc[m, c] = d.loc[m, c] * factor + add
    return d


def main() -> int:
    cfg, df, _ = base.load_prepared()
    train = list(cfg["splits"]["train"])
    ood = list(cfg["splits"]["ood"])
    gen = F.generated_columns(cfg)

    if not set(ood).isdisjoint(train):
        print("A2 GAGAL: kultivasi OOD ada di himpunan latih")
        return 1
    print(f"A2 OK: OOD {ood} disjoint dari {len(train)} kultivasi latih")

    ok = True
    for kind in MODELS:
        # --- jalur LOCO: rusak tiap holdout bergantian -------------------- #
        d_hold, d_ctrl = [], []
        for hold in train:
            tr = [k for k in train if k != hold]
            a = synth(cfg, df, tr, kind, gen)
            d_hold.append(float(np.abs(a - synth(cfg, corrupt(df, [hold], gen), tr, kind, gen)).max()))
            d_ctrl.append(float(np.abs(a - synth(cfg, corrupt(df, [tr[0]], gen), tr, kind, gen)).max()))
        # --- jalur OOD: rusak K3 & K15 ------------------------------------ #
        a = synth(cfg, df, train, kind, gen)
        d_ood = float(np.abs(a - synth(cfg, corrupt(df, ood, gen), train, kind, gen)).max())
        d_ctrl_ood = float(np.abs(a - synth(cfg, corrupt(df, [train[0]], gen), train, kind, gen)).max())

        leak_ok = max(d_hold) == 0.0 and d_ood == 0.0
        sens_ok = max(d_ctrl) > 0.0 and d_ctrl_ood > 0.0
        ok &= leak_ok and sens_ok
        print(f"\n[{kind}]")
        print(f"  LOCO   : max|delta| holdout-dirusak = {max(d_hold):.3e}  (harus 0)")
        print(f"           kontrol train-dirusak      = {max(d_ctrl):.3e}  (harus > 0)")
        print(f"  OOD    : max|delta| K3/K15-dirusak  = {d_ood:.3e}  (harus 0)")
        print(f"           kontrol train-dirusak      = {d_ctrl_ood:.3e}  (harus > 0)")
        print(f"  -> kebocoran: {'TIDAK ADA' if leak_ok else 'ADA'} | "
              f"uji sensitif: {'ya' if sens_ok else 'TIDAK'}")

    print("\nKESIMPULAN A3:", "LULUS" if ok else "GAGAL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

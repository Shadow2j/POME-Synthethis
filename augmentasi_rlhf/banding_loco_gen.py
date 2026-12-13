"""Banding langsung dua generator di LOCO ML 5 seed (6 Des 2026; langkah 4 Monod-TimeVAE vs v8).

Per (model, fold, fitur): rmse_aug generator A vs rmse_aug generator B (keduanya gabungan geometrik 5 seed dari
loco_gabung_seed.py). Diringkas dgn ml_loco._summarise (Wilcoxon log-rasio + Holm per model), di mana
"base" = generator B dan "aug" = generator A -> selisih_persen < 0 berarti A lebih baik dari B.
    python banding_loco_gen.py --a monod --b v8
Keluaran (menolak menimpa): outputs/ml_loco_banding_gen_<a>_vs_<b>_5seed_{per_fold,ringkasan}.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from ml_loco import _summarise

O = "outputs"
KUNCI = ["model", "rasio", "fold_uji", "fitur"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    a = ap.parse_args(argv)
    pre = os.path.join(O, f"ml_loco_banding_gen_{a.a}_vs_{a.b}_5seed")
    for s in ["per_fold", "ringkasan"]:
        if os.path.exists(f"{pre}_{s}.csv"):
            raise SystemExit(f"Menolak menimpa {pre}_{s}.csv")
    A = pd.read_csv(os.path.join(O, f"ml_loco_per_fold_gen_{a.a}_5seed.csv"))
    B = pd.read_csv(os.path.join(O, f"ml_loco_per_fold_gen_{a.b}_5seed.csv"))
    m = A[KUNCI + ["rmse_aug"]].merge(B[KUNCI + ["rmse_aug"]], on=KUNCI, suffixes=("_a", "_b"), validate="1:1")
    assert len(m) == len(A) == len(B), (len(m), len(A), len(B))
    m = m.rename(columns={"rmse_aug_b": "rmse_base", "rmse_aug_a": "rmse_aug"})
    m["selisih_persen"] = (m.rmse_aug - m.rmse_base) / m.rmse_base * 100
    m.to_csv(f"{pre}_per_fold.csv", index=False)
    r = _summarise(m)
    r.to_csv(f"{pre}_ringkasan.csv", index=False)
    print(f"=== {a.a} vs {a.b} (selisih < 0: {a.a} lebih baik) ===")
    print(r[["model", "fitur", "n_fold", "n_membaik", "median_selisih_persen", "p_holm"]].round(3).to_string(index=False))
    sig = r.p_holm < 0.05
    print(f"\nsel bermakna: {a.a} lebih baik {int((sig & (r.median_selisih_persen < 0)).sum())}, "
          f"lebih buruk {int((sig & (r.median_selisih_persen > 0)).sum())}, dari {len(r)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

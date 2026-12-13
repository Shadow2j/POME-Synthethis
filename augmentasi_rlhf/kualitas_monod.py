"""Kualitas data Monod-TimeVAE vs v5k5 vs v8 (7 Des 2026; langkah 1 sesudah langkah 4 Monod).

(a) Distribusi: KS 2 sampel sintetis vs kultur uji per (fold, fitur), rata2 5 seed (loco_distribusi_gen_<g>_5seed_per_fold.csv).
    Banding berpasangan antar generator per fitur atas 14 fold: Wilcoxon + Holm (per banding, atas 12 fitur).
(b) Fisika COD: tiap run sintetis per fold dipasang COD orde-1 (filter_monod.pasang_orde1); lolos = di dalam pita
    kultur NYATA LATIH fold itu (k dalam [min, max], f <= maks, nRMSE <= maks; filter_monod.pita).
    + "COD turun": rata2 harian hari terakhir < hari 0.
    Dibanding per (fold, seed) antar generator: Wilcoxon + Holm atas 70 pasangan (14 fold x 5 seed).
Keluaran (menolak menimpa): outputs/kualitas_monod_2026-12-07_{ks,fisika_per_run,fisika_ringkasan}.csv
    python kualitas_monod.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from filter_monod import pasang_orde1, pita  # noqa: E402
from ml_loco import FOLDS, _holm  # noqa: E402

O = "outputs"
PRE = os.path.join(O, "kualitas_monod_2026-12-07")
GEN = ["monod", "v8", "v5k5"]
BANDING = [("monod", "v8"), ("monod", "v5k5"), ("v8", "v5k5")]
SEEDS = [0, 1, 2, 3, 4]


def _p(x):
    x = np.asarray(x, float)
    return wilcoxon(x).pvalue if np.any(x != 0) and len(x) > 1 else 1.0


def banding_ks() -> pd.DataFrame:
    D = {g: pd.read_csv(os.path.join(O, f"loco_distribusi_gen_{g}_5seed_per_fold.csv")).set_index(["fold_uji", "fitur"])
         for g in GEN}
    rows = []
    for a, b in BANDING:
        for c, d in (D[a].sintetis_ks - D[b].sintetis_ks).groupby(level="fitur", sort=False):
            rows.append({"banding": f"{a} vs {b}", "fitur": c, "n_fold": len(d),
                         f"median_ks_a": D[a].sintetis_ks.xs(c, level="fitur").median(),
                         f"median_ks_b": D[b].sintetis_ks.xs(c, level="fitur").median(),
                         "n_a_lebih_dekat": int((d < 0).sum()), "median_selisih": d.median(), "p_wilcoxon": _p(d)})
    r = pd.DataFrame(rows)
    for _, i in r.groupby("banding").groups.items():
        r.loc[i, "p_holm"] = _holm(r.loc[i, "p_wilcoxon"].to_numpy())
    return r


def fisika_per_run() -> pd.DataFrame:
    rows = []
    for g in GEN:
        for s in SEEDS:
            d = os.path.join(O, f"loco_gen_gen_{g}" + ("" if s == 0 else f"_s{s}"))
            for k in FOLDS:
                t = pd.read_csv(os.path.join(d, f"synth_transitions_fold{k}.csv"), usecols=["run_id", "kultur_asli", "s_cod", "s_tss"])
                assert k not in set(t.kultur_asli), (g, s, k)
                b = pita(tuple(sorted(j for j in FOLDS if j != k)))
                for rid, h in t.groupby("run_id", sort=False):
                    hh = pd.DataFrame({"hari": np.arange(len(h)) // 96, "cod": h.s_cod.to_numpy(float),
                                       "tss": h.s_tss.to_numpy(float)}).groupby("hari").mean()
                    kk, f, nr = pasang_orde1(hh)
                    rows.append({"generator": g, "seed": s, "fold_uji": k, "run_id": rid, "kultur_asli": h.kultur_asli.iloc[0],
                                 "k": kk, "f_inert": f, "nrmse": nr,
                                 "lolos": bool(b["k_min"] <= kk <= b["k_max"] and f <= b["f_max"] and nr <= b["nrmse_max"]),
                                 "cod_turun": bool(hh.cod.iloc[-1] < hh.cod.iloc[0])})
    return pd.DataFrame(rows)


def fisika_ringkasan(fr: pd.DataFrame) -> pd.DataFrame:
    p = fr.groupby(["generator", "seed", "fold_uji"])[["lolos", "cod_turun"]].mean()
    rows = []
    for g in GEN:
        rows.append({"banding": g, "metrik": "pct_lolos_pita", "nilai_a": 100 * fr[fr.generator == g].lolos.mean(),
                     "n_run": int((fr.generator == g).sum())})
        rows.append({"banding": g, "metrik": "pct_cod_turun", "nilai_a": 100 * fr[fr.generator == g].cod_turun.mean(),
                     "n_run": int((fr.generator == g).sum())})
    for a, b in BANDING:
        for m in ["lolos", "cod_turun"]:
            d = (p.loc[a, m] - p.loc[b, m]).dropna()
            rows.append({"banding": f"{a} vs {b}", "metrik": f"selisih_pct_{m}", "nilai_a": 100 * d.mean(),
                         "n_pasangan": len(d), "n_a_lebih_baik": int((d > 0).sum()), "n_a_lebih_buruk": int((d < 0).sum()),
                         "p_wilcoxon": _p(d)})
    r = pd.DataFrame(rows)
    i = r.p_wilcoxon.notna()
    r.loc[i, "p_holm"] = _holm(r.loc[i, "p_wilcoxon"].to_numpy())
    return r


def main() -> int:
    for s in ["ks", "fisika_per_run", "fisika_ringkasan"]:
        if os.path.exists(f"{PRE}_{s}.csv"):
            raise SystemExit(f"Menolak menimpa {PRE}_{s}.csv")
    ks = banding_ks()
    ks.to_csv(f"{PRE}_ks.csv", index=False)
    print("=== KS (selisih < 0: a lebih dekat ke kultur uji) ===")
    print(ks.round(3).to_string(index=False))
    fr = fisika_per_run()
    fr.to_csv(f"{PRE}_fisika_per_run.csv", index=False)
    fs = fisika_ringkasan(fr)
    fs.to_csv(f"{PRE}_fisika_ringkasan.csv", index=False)
    print("\n=== fisika COD ===")
    print(fs.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

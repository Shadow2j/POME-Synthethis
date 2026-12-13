"""Kualitas data 5 generator pembanding vs Monod-TimeVAE, SEED 0 (7 Des 2026; uji yg sama dgn kualitas_monod.py).

Generator: acuan (bawaan monodk = Monod-TimeVAE dgn k dipotong) + monod, v8, v5k5 + 5 pembanding (generator_pembanding.py).
(a) Distribusi: KS 2 sampel sintetis vs kultur uji per (fold, fitur), seed 0 (loco_distribusi_gen_<g>_per_fold.csv).
    Banding tiap generator vs acuan per fitur atas 14 fold: Wilcoxon + Holm (per banding, atas 12 fitur).
(b) Fisika COD: tiap run dipasang COD orde-1 (filter_monod.pasang_orde1); lolos = di dalam pita kultur NYATA LATIH fold
    itu (filter_monod.pita) + "COD turun" (rata2 harian hari terakhir < hari 0). Banding per fold vs acuan: Wilcoxon +
    Holm atas semua banding x 2 metrik (14 pasangan fold).
(c) Keragaman: sd log k & sd f_inert antar run per fold (median 14 fold) vs sd antar 14 kultur nyata. Generator yg
    hanya mengulang tren rata2 lolos pita lebih sering tapi keragamannya hilang (dicek 7 Des: difusi sd log k 0,04).
Keluaran (menolak menimpa): outputs/kualitas_pembanding_2026-12-07[_tag]_{ks,fisika_per_run,fisika_ringkasan,keragaman}.csv
    python kualitas_pembanding.py [--acuan monodk] [--tag ...]
    python kualitas_pembanding.py --acuan monod --tag acuan_monod --keragaman   # hanya (c), dari fisika_per_run yg ada
(d) Keragaman 12 sensor (7 Des, `--keragaman-sensor`): per run rata2 tiap sensor; per fold sd antar run / sd antar 14
    kultur nyata (rata2 per kultur), median 14 fold -> outputs/kualitas_pembanding_2026-12-07[_tag]_keragaman_sensor.csv
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import argparse  # noqa: E402

import pandas as pd  # noqa: E402

from kualitas_monod import _p  # noqa: E402
import numpy as np  # noqa: E402

from filter_monod import pasang_orde1, pita  # noqa: E402
from kualitas_monod import O  # noqa: E402
from ml_loco import FOLDS, _holm  # noqa: E402

LAIN = ["monod", "v8", "v5k5", "var", "copula", "timevae_polos", "timegan", "difusi"]


def banding_ks(gen, acuan) -> pd.DataFrame:
    D = {g: pd.read_csv(os.path.join(O, f"loco_distribusi_gen_{g}_per_fold.csv")).set_index(["fold_uji", "fitur"])
         for g in gen}
    rows = []
    for b in gen:
        if b == acuan:
            continue
        for c, d in (D[acuan].sintetis_ks - D[b].sintetis_ks).groupby(level="fitur", sort=False):
            rows.append({"banding": f"{acuan} vs {b}", "fitur": c, "n_fold": len(d),
                         "median_ks_a": D[acuan].sintetis_ks.xs(c, level="fitur").median(),
                         "median_ks_b": D[b].sintetis_ks.xs(c, level="fitur").median(),
                         "n_a_lebih_dekat": int((d < 0).sum()), "median_selisih": d.median(), "p_wilcoxon": _p(d)})
    r = pd.DataFrame(rows)
    for _, i in r.groupby("banding").groups.items():
        r.loc[i, "p_holm"] = _holm(r.loc[i, "p_wilcoxon"].to_numpy())
    return r


def fisika_per_run(gen) -> pd.DataFrame:
    rows = []
    for g in gen:
        d = os.path.join(O, f"loco_gen_gen_{g}")
        for k in FOLDS:
            t = pd.read_csv(os.path.join(d, f"synth_transitions_fold{k}.csv"), usecols=["run_id", "kultur_asli", "s_cod", "s_tss"])
            assert k not in set(t.kultur_asli), (g, k)
            b = pita(tuple(sorted(j for j in FOLDS if j != k)))
            for rid, h in t.groupby("run_id", sort=False):
                hh = pd.DataFrame({"hari": np.arange(len(h)) // 96, "cod": h.s_cod.to_numpy(float),
                                   "tss": h.s_tss.to_numpy(float)}).groupby("hari").mean()
                kk, f, nr = pasang_orde1(hh)
                rows.append({"generator": g, "seed": 0, "fold_uji": k, "run_id": rid, "kultur_asli": h.kultur_asli.iloc[0],
                             "k": kk, "f_inert": f, "nrmse": nr,
                             "lolos": bool(b["k_min"] <= kk <= b["k_max"] and f <= b["f_max"] and nr <= b["nrmse_max"]),
                             "bentuk_salah": bool(nr > b["nrmse_max"]),
                             "cod_turun": bool(hh.cod.iloc[-1] < hh.cod.iloc[0])})
    return pd.DataFrame(rows)


def fisika_ringkasan(fr: pd.DataFrame, gen, acuan) -> pd.DataFrame:
    p = fr.groupby(["generator", "fold_uji"])[["lolos", "cod_turun", "bentuk_salah"]].mean()
    rows = []
    for g in gen:
        d = fr[fr.generator == g]
        for m in ["lolos", "cod_turun", "bentuk_salah"]:
            rows.append({"banding": g, "metrik": f"pct_{m}", "nilai_a": 100 * d[m].mean(), "n_run": len(d)})
    for b in gen:
        if b == acuan:
            continue
        for m in ["lolos", "cod_turun"]:
            d = (p.loc[acuan, m] - p.loc[b, m]).dropna()
            rows.append({"banding": f"{acuan} vs {b}", "metrik": f"selisih_pct_{m}", "nilai_a": 100 * d.mean(),
                         "n_pasangan": len(d), "n_a_lebih_baik": int((d > 0).sum()), "n_a_lebih_buruk": int((d < 0).sum()),
                         "p_wilcoxon": _p(d)})
    r = pd.DataFrame(rows)
    i = r.p_wilcoxon.notna()
    r.loc[i, "p_holm"] = _holm(r.loc[i, "p_wilcoxon"].to_numpy())
    return r


def keragaman(fr: pd.DataFrame) -> pd.DataFrame:
    from timevae_similar import DATASET_PATH, load_cultures
    cu = load_cultures(DATASET_PATH)
    nyata = []
    for j in FOLDS:
        d = cu[j].sort_values("timestamp", kind="stable")
        h = ((d.timestamp - d.timestamp.iloc[0]).dt.total_seconds() // 86400).astype(int).to_numpy()
        nyata.append(pasang_orde1(pd.DataFrame({"hari": h, "cod": d.cod.to_numpy(float), "tss": d.tss.to_numpy(float)})
                                  .groupby("hari").mean())[:2])
    nk, nf = np.log([x[0] for x in nyata]), np.array([x[1] for x in nyata])
    rows = [{"generator": "nyata", "sd_log_k": nk.std(ddof=1), "sd_f_inert": nf.std(ddof=1), "n": len(nk),
             "rasio_sd_log_k_ke_nyata": 1.0}]
    for g, d in fr.groupby("generator", sort=False):
        sk = d.groupby("fold_uji").k.apply(lambda x: np.log(x).std(ddof=1)).median()
        rows.append({"generator": g, "sd_log_k": sk, "sd_f_inert": d.groupby("fold_uji").f_inert.std(ddof=1).median(),
                     "n": int(d.groupby("fold_uji").size().median()), "rasio_sd_log_k_ke_nyata": sk / rows[0]["sd_log_k"]})
    return pd.DataFrame(rows)


def keragaman_sensor(gen, seed: int = 0) -> pd.DataFrame:
    from ml_loco import S_COLS
    from timevae_similar import DATASET_PATH, STATE_FEATURES, load_cultures
    cu = load_cultures(DATASET_PATH)
    sd_ny = pd.DataFrame([cu[j][STATE_FEATURES].mean() for j in FOLDS]).std(ddof=1)
    rows = []
    for g in gen:
        per = []
        for k in FOLDS:
            t = pd.read_csv(os.path.join(O, f"loco_gen_gen_{g}" + (f"_s{seed}" if seed else ""), f"synth_transitions_fold{k}.csv"),
                            usecols=["run_id"] + S_COLS)
            per.append(t.groupby("run_id")[S_COLS].mean().std(ddof=1).to_numpy())
        med = np.median(np.array(per), axis=0)
        for f, m in zip(STATE_FEATURES, med):
            rows.append({"generator": g, "fitur": f, "sd_antar_run": m, "sd_antar_kultur_nyata": sd_ny[f],
                         "rasio_ke_nyata": m / sd_ny[f]})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acuan", default="monodk")
    ap.add_argument("--tag", default="")
    ap.add_argument("--keragaman", action="store_true", help="hanya (c), dari fisika_per_run yg sudah ada")
    ap.add_argument("--keragaman-sensor", action="store_true", help="hanya (d), keragaman 12 sensor")
    ap.add_argument("--seed", type=int, default=0, help="9 Des: seed cache generator utk --keragaman-sensor (bawaan 0)")
    a = ap.parse_args(argv)
    gen = [a.acuan] + [g for g in LAIN if g != a.acuan]
    pre = os.path.join(O, "kualitas_pembanding_2026-12-07" + (f"_{a.tag}" if a.tag else ""))
    if a.keragaman_sensor:
        f = f"{pre}_keragaman_sensor.csv"
        if os.path.exists(f):
            raise SystemExit(f"Menolak menimpa {f}")
        ks = keragaman_sensor(gen, a.seed)
        ks.to_csv(f, index=False)
        print(ks.pivot(index="fitur", columns="generator", values="rasio_ke_nyata").round(2).to_string())
        return 0
    if os.path.exists(f"{pre}_keragaman.csv"):
        raise SystemExit(f"Menolak menimpa {pre}_keragaman.csv")
    if a.keragaman:
        kg = keragaman(pd.read_csv(f"{pre}_fisika_per_run.csv"))
        kg.to_csv(f"{pre}_keragaman.csv", index=False)
        print(kg.round(3).to_string(index=False))
        return 0
    for s in ["ks", "fisika_per_run", "fisika_ringkasan"]:
        if os.path.exists(f"{pre}_{s}.csv"):
            raise SystemExit(f"Menolak menimpa {pre}_{s}.csv")
    ks = banding_ks(gen, a.acuan)
    ks.to_csv(f"{pre}_ks.csv", index=False)
    print(ks.groupby("banding", sort=False).agg(n_sig=("p_holm", lambda x: int((x < 0.05).sum())),
                                                 ks_a=("median_ks_a", "median"), ks_b=("median_ks_b", "median")).round(3))
    fr = fisika_per_run(gen)
    fr.to_csv(f"{pre}_fisika_per_run.csv", index=False)
    fs = fisika_ringkasan(fr, gen, a.acuan)
    fs.to_csv(f"{pre}_fisika_ringkasan.csv", index=False)
    print(fs.round(3).to_string(index=False))
    kg = keragaman(fr)
    kg.to_csv(f"{pre}_keragaman.csv", index=False)
    print(kg.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

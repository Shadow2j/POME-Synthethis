"""Uji treatment langkah 3: apakah menambah sintetis v5 membantu world model? (15 Nov 2026)

Pembanding langsung latih ``nyata+v5`` vs latih ``nyata`` utk model yg sama, dari output yg sudah ada (tanpa melatih):
* RMSE satu langkah (delta 15 menit) per fold LOCO, jendela sekitar dosis vs di luarnya
  (``uji_treatment_l3_rmse_per_fold.csv`` utk LR/RF/HGB, ``uji_treatment_l3_pets5_rmse_per_fold.csv`` utk PETS).
  RMSE per fold dirata-rata geometrik lintas seed dulu (sama dgn ``uji_treatment_l3.ringkas_rmse``).
  selisih % = (RMSE nyata+v5 - RMSE nyata) / RMSE nyata x 100, negatif = v5 membantu. Wilcoxon bertanda atas
  log(RMSE nyata+v5 / RMSE nyata) di 13 fold, Holm per model x jendela.
* Efek dosis (skenario ``nol``, pasangan fisika molase->COD, NaHCO3->pH, alga->TSS, horizon 1 & 4 jam): galat
  |efek model - efek nyata langkah 1| per kejadian (efek model dirata-rata lintas seed), median per kultur, lalu
  Wilcoxon atas selisih galat (nyata+v5 - nyata) antar kultur, Holm per model. Negatif = v5 membuat efek dosis
  prediksi lebih dekat ke efek nyata.

Jalankan dari augmentasi_rlhf/:  python banding_treatment_v5.py [--tag k5]
-> outputs/uji_treatment_l3_banding_v5[_<tag>]_{rmse,efek}.csv (menolak menimpa). --tag k5 (16 Nov) membaca
uji_treatment_l3_k5_* + uji_treatment_l3_pets5_k5_* (14 kultur, sintetis v5k5).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ml_loco import _holm

O = "outputs"
PASANGAN = {("molase", "cod"), ("NaHCO3", "ph"), ("alga", "tss")}
GEN = {"K1-9": ["K1-9"], "K10-16": ["K10-16"], "K1-16": ["K1-9", "K10-16"]}


def _wil(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return wilcoxon(x).pvalue if len(x) > 1 and np.any(x != 0) else np.nan


def _holm_per(s, by, col="p_wilcoxon"):
    s["p_holm"] = np.nan
    for _, idx in s.groupby(by).groups.items():
        sub = s.loc[idx, col]
        ok = sub.notna()
        s.loc[sub[ok].index, "p_holm"] = _holm(sub[ok].to_numpy())
    return s


def _kesimpulan(s, kol_selisih):
    sig = s.p_holm < 0.05
    return np.where(sig & (s[kol_selisih] < 0), "v5 membantu",
                    np.where(sig & (s[kol_selisih] > 0), "v5 memperburuk", "tidak berbeda nyata"))


def banding_rmse(r):
    g = (r.groupby(["model", "latih", "jendela", "fitur", "fold_uji"]).rmse_model
          .apply(lambda v: float(np.exp(np.log(v).mean()))).unstack("latih").dropna())
    rows = []
    for (m, j, f), d in g.groupby(level=["model", "jendela", "fitur"]):
        sel = (d["nyata+v5"] - d["nyata"]) / d["nyata"] * 100
        rows.append({"model": m, "jendela": j, "fitur": f, "n_fold": len(d),
                     "median_selisih_persen": sel.median(), "n_fold_v5_membaik": int((sel < 0).sum()),
                     "max_selisih_persen": sel.max(), "min_selisih_persen": sel.min(),
                     "p_wilcoxon": _wil(np.log(d["nyata+v5"] / d["nyata"]))})
    s = _holm_per(pd.DataFrame(rows), ["model", "jendela"])
    s["kesimpulan"] = _kesimpulan(s, "median_selisih_persen")
    return s


def banding_efek(k):
    k = k[(k.skenario == "nol") & [(a, f) in PASANGAN for a, f in zip(k.aksi, k.fitur)]]
    ev = (k.groupby(["model", "latih", "aksi", "fitur", "horizon_jam", "kultur", "generasi", "t_mulai"], as_index=False)
           .agg(efek_model=("efek_model", "mean"), efek_nyata=("efek", "first")))
    ev["galat"] = (ev.efek_model - ev.efek_nyata).abs()
    keys = ["model", "aksi", "fitur", "horizon_jam"]
    rows = []
    for gen, gl in GEN.items():
        e = ev[ev.generasi.isin(gl)]
        for key, d in e.groupby(keys):
            pk = d.groupby(["kultur", "latih"]).agg(galat=("galat", "median"), abs_efek=("efek_model", lambda v: v.abs().median())
                                                    ).unstack("latih").dropna()
            if pk.empty:
                continue
            sel = pk[("galat", "nyata+v5")] - pk[("galat", "nyata")]
            rows.append({**dict(zip(keys, key)), "generasi": gen, "n_kejadian": int((d.latih == "nyata").sum()),
                         "n_kultur": len(pk),
                         "median_galat_nyata": pk[("galat", "nyata")].median(),
                         "median_galat_nyata_v5": pk[("galat", "nyata+v5")].median(),
                         "median_selisih_galat": sel.median(), "n_kultur_v5_lebih_dekat": int((sel < 0).sum()),
                         "median_abs_efek_model_nyata": pk[("abs_efek", "nyata")].median(),
                         "median_abs_efek_model_nyata_v5": pk[("abs_efek", "nyata+v5")].median(),
                         "p_wilcoxon": _wil(sel)})
    s = _holm_per(pd.DataFrame(rows), ["model", "generasi"])
    s["kesimpulan"] = _kesimpulan(s, "median_selisih_galat")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    t = ap.parse_args().tag
    a = f"_{t}" if t else ""
    out = {x: os.path.join(O, f"uji_treatment_l3_banding_v5{a}_{x}.csv") for x in ("rmse", "efek")}
    ada = [p for p in out.values() if os.path.exists(p)]
    if ada:
        raise SystemExit(f"Menolak menimpa: {ada}")
    r = pd.concat([pd.read_csv(os.path.join(O, f"uji_treatment_l3{a}_rmse_per_fold.csv")),
                   pd.read_csv(os.path.join(O, f"uji_treatment_l3_pets5{a}_rmse_per_fold.csv"))], ignore_index=True)
    cols = ["model", "latih", "seed", "kultur", "aksi", "t_mulai", "horizon_jam", "skenario", "fitur", "efek_model",
            "generasi", "efek"]
    k = pd.concat([pd.read_csv(os.path.join(O, f"uji_treatment_l3{a}_kejadian.csv"), usecols=cols),
                   pd.read_csv(os.path.join(O, f"uji_treatment_l3_pets5{a}_kejadian.csv"), usecols=cols)], ignore_index=True)
    sr, se = banding_rmse(r), banding_efek(k)
    sr.to_csv(out["rmse"], index=False)
    se.to_csv(out["efek"], index=False)
    pd.set_option("display.width", 250)
    print("seed per model x latih:", r.groupby(["model", "latih"]).seed.nunique().to_dict())
    print("\n=== RMSE: v5 membantu / memperburuk / tidak berbeda (Holm < 0,05) ===")
    print(sr.groupby(["model", "jendela"]).kesimpulan.value_counts().unstack(fill_value=0).to_string())
    print(sr[sr.kesimpulan != "tidak berbeda nyata"][["model", "jendela", "fitur", "median_selisih_persen",
                                                    "n_fold_v5_membaik", "p_holm"]].round(4).to_string(index=False))
    print("\n=== Efek dosis (K1-16) ===")
    print(se[se.generasi == "K1-16"][["model", "aksi", "fitur", "horizon_jam", "n_kultur", "median_galat_nyata",
                                      "median_galat_nyata_v5", "n_kultur_v5_lebih_dekat", "p_holm", "kesimpulan"]]
          .round(4).to_string(index=False))
    print("\ntersimpan:", out)


if __name__ == "__main__":
    main()

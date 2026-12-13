"""Tabel ringkas 8 generator (7 Des 2026): satu baris per generator, angka hanya disalin/diringkas dari CSV lain.

Semua kolom seed 0 / replikat m0 (sama utk 8 generator) kecuali kolom ``*_5seed`` (kosong bila belum ada 5 seed).
  keragaman_12_sensor  median rasio sd antar run / sd antar 14 kultur nyata   kualitas_pembanding_2026-12-07_keragaman_sensor.csv
  ks_median            median (12 fitur) median-KS sintetis vs kultur uji     loco_distribusi_gen_<g>_ringkasan.csv
  ks_nyata_lain        idem utk kultur nyata lain (patokan)
  auc_pembeda          AUC pembeda nyata vs sintetis, 15 mnt, state+delta+jam kualitas_sintetis_pembanding_<g>_m0_discriminator.csv
                       (0,5 = tak terbedakan)
  dcr_rasio            jarak sintetis->nyata / nyata->nyata terdekat           hafalan_pembanding_<g>_m0/evaluasi_hafalan_dcr.csv
  jarak_acf, temporal_beda_bermakna (dari 60)                                uji_temporal_pembanding_2026-12-07_m0_generator.csv
  wm_{baik,buruk,sama}[_5seed]  world model augmentasi rasio 1 vs nyata (36 sel, Holm)  ml_loco_ringkasan_gen_<g>[_5seed].csv
  tstr_{baik,buruk,sama}        latih sintetis saja vs nyata                   ml_loco_ringkasan_tstr_<g>.csv
  kepatuhan_dosis_pct  akurasi pola dosis, 1 replikat (berfluktuasi)          kepatuhan_pola_dosis_2026-11-29_v2_pembanding_m0_Ringkasan.csv
  pets_{baik,buruk,sama}[_dosis]  (8 Des) PETS 5 seed vs nyata, 12 sensor, semua / jendela dosis 0-6 j
                       (hanya var & monodk)                                 pets_loco_campur_2026-12-08_ringkasan.csv
Keluaran (menolak menimpa): outputs/ringkasan_8_generator_<--tanggal, bawaan 2026-12-07>.csv
    python ringkasan_8_generator.py [--tanggal 2026-12-08]
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

O = "outputs"
GENS = ["monodk", "v5k5", "v8", "var", "copula", "timevae_polos", "timegan", "difusi"]


def baca(n):
    p = os.path.join(O, n)
    return pd.read_csv(p) if os.path.exists(p) else None


def bbs(n):
    t = baca(n)
    if t is None:
        return {}
    sig = t.p_holm < 0.05
    b, w = int((sig & (t.median_selisih_persen < 0)).sum()), int((sig & (t.median_selisih_persen > 0)).sum())
    return {"baik": b, "buruk": w, "sama": len(t) - b - w}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tanggal", default="2026-12-07")
    OUT = os.path.join(O, f"ringkasan_8_generator_{ap.parse_args(argv).tanggal}.csv")
    pets = baca("pets_loco_campur_2026-12-08_ringkasan.csv")
    if os.path.exists(OUT):
        raise SystemExit(f"Menolak menimpa {OUT}")
    ker = baca("kualitas_pembanding_2026-12-07_keragaman_sensor.csv").groupby("generator").rasio_ke_nyata.median()
    tem = baca("uji_temporal_pembanding_2026-12-07_m0_generator.csv").set_index("generator")
    kp = baca("kepatuhan_pola_dosis_2026-11-29_v2_pembanding_m0_Ringkasan.csv").set_index("versi")
    rows = []
    for g in GENS:
        r = {"generator": g, "keragaman_12_sensor": ker.get(g, np.nan)}
        d = baca(f"loco_distribusi_gen_{g}_ringkasan.csv")
        r["ks_median"] = d.median_ks_sintetis.median() if d is not None else np.nan
        r["ks_nyata_lain"] = d.median_ks_nyata_lain.median() if d is not None else np.nan
        a = baca(f"kualitas_sintetis_pembanding_{g}_m0_discriminator.csv")
        r["auc_pembeda"] = (a[(a.skala == "15 menit") & (a.fitur_input == "state+delta+jam")].auc.iloc[0]
                            if a is not None else np.nan)
        h = baca(f"hafalan_pembanding_{g}_m0/evaluasi_hafalan_dcr.csv")
        r["dcr_rasio"] = h.ratio.iloc[0] if h is not None else np.nan
        r["jarak_acf"] = tem.median_jarak_acf_semua.get(g, np.nan)
        r["temporal_beda_bermakna"] = tem.n_sel_beda_bermakna.get(g, np.nan)
        for pre, n in [("wm", f"ml_loco_ringkasan_gen_{g}.csv"), ("wm_5seed", f"ml_loco_ringkasan_gen_{g}_5seed.csv"),
                       ("tstr", f"ml_loco_ringkasan_tstr_{g}.csv")]:
            for k, v in bbs(n).items():
                r[f"{pre}_{k}" if pre != "wm_5seed" else f"wm_{k}_5seed"] = v
        r["kepatuhan_dosis_pct"] = kp.akurasi_total_pct.get(g, np.nan)
        if pets is not None and (pets.banding == f"{g} vs nyata").any():
            for jd, suf in [("semua", ""), ("dosis_0_6j", "_dosis")]:
                t = pets[(pets.banding == f"{g} vs nyata") & (pets.jendela == jd)]
                sig = t.p_holm < 0.05
                b, w = int((sig & (t.median_selisih_persen < 0)).sum()), int((sig & (t.median_selisih_persen > 0)).sum())
                r.update({f"pets_baik{suf}": b, f"pets_buruk{suf}": w, f"pets_sama{suf}": len(t) - b - w})
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT, index=False)
    print(T.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Tabel ringkas 8 generator, SEMUA seed (9 Des 2026): versi 5 seed dari ringkasan_8_generator.py.

Per generator, angka per seed/replikat s = 0..4 disalin dari CSV uji masing2, lalu dilaporkan rata2 + min + maks antar seed:
  keragaman_12_sensor  median 12 sensor rasio sd antar run / sd antar kultur nyata
                       kualitas_pembanding_2026-12-07[_s<s>]_keragaman_sensor.csv
  auc_pembeda          AUC pembeda nyata vs sintetis, 15 mnt, state+delta+jam  kualitas_sintetis_pembanding_<g>_m<s>_discriminator.csv
  dcr_rasio            jarak sintetis->nyata / nyata->nyata terdekat         hafalan_pembanding_<g>_m<s>/evaluasi_hafalan_dcr.csv
  jarak_acf, temporal_beda_bermakna (dari 60)                              uji_temporal_pembanding_2026-12-07_m<s>_generator.csv
Hasil yg sudah digabung 5 seed (rata2 geometrik RMSE per fold, lalu Wilcoxon 14 fold + Holm), baik/buruk/sama:
  wm_*_5seed    world model nyata+sintetis vs nyata (36 sel)               ml_loco_ringkasan_gen_<g>_5seed.csv
  tstr_*_5seed  latih sintetis saja vs nyata (36 sel)                       ml_loco_ringkasan_tstr_<g>_5seed.csv
  pets_*        PETS 5 seed vs nyata (12 sensor; var & monodk)              pets_loco_campur_2026-12-08_ringkasan.csv
  kepatuhan_dosis_pct (+ min/maks replikat)  5 replikat                    kepatuhan_pola_dosis_2026-11-29_v2_pembanding_5rep_Ringkasan.csv
Catatan: replikat v5k5/v8 utk kepatuhan = replikat lama (model 14 kultur; v8 melingkar), utk uji lain = replikat LOCO.
Keluaran (menolak menimpa): outputs/ringkasan_8_generator_5seed_2026-12-09.csv
    python ringkasan_8_generator_5seed.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

O = "outputs"
GENS = ["monodk", "v5k5", "v8", "var", "copula", "timevae_polos", "timegan", "difusi"]
SEEDS = [0, 1, 2, 3, 4]
OUT = os.path.join(O, "ringkasan_8_generator_5seed_2026-12-09.csv")


def baca(n):
    p = os.path.join(O, n)
    return pd.read_csv(p) if os.path.exists(p) else None


def bbs(t, pre):
    if t is None:
        return {}
    sig = t.p_holm < 0.05
    b, w = int((sig & (t.median_selisih_persen < 0)).sum()), int((sig & (t.median_selisih_persen > 0)).sum())
    return {f"{pre}_baik": b, f"{pre}_buruk": w, f"{pre}_sama": len(t) - b - w}


def per_seed(g: str, s: int) -> dict:
    r = {}
    k = baca("kualitas_pembanding_2026-12-07_keragaman_sensor.csv" if s == 0
             else f"kualitas_pembanding_2026-12-07_s{s}_keragaman_sensor.csv")
    r["keragaman_12_sensor"] = k[k.generator == g].rasio_ke_nyata.median()
    a = baca(f"kualitas_sintetis_pembanding_{g}_m{s}_discriminator.csv")
    r["auc_pembeda"] = a[(a.skala == "15 menit") & (a.fitur_input == "state+delta+jam")].auc.iloc[0]
    r["dcr_rasio"] = baca(f"hafalan_pembanding_{g}_m{s}/evaluasi_hafalan_dcr.csv").ratio.iloc[0]
    t = baca(f"uji_temporal_pembanding_2026-12-07_m{s}_generator.csv").set_index("generator")
    r["jarak_acf"] = t.median_jarak_acf_semua[g]
    r["temporal_beda_bermakna"] = t.n_sel_beda_bermakna[g]
    return r


def main() -> int:
    if os.path.exists(OUT):
        raise SystemExit(f"Menolak menimpa {OUT}")
    kp = baca("kepatuhan_pola_dosis_2026-11-29_v2_pembanding_5rep_Ringkasan.csv").set_index("versi")
    pets = baca("pets_loco_campur_2026-12-08_ringkasan.csv")
    rows = []
    for g in GENS:
        S = pd.DataFrame([per_seed(g, s) for s in SEEDS])
        r = {"generator": g, "n_seed": len(S)}
        for c in S.columns:
            r[c], r[f"{c}_min"], r[f"{c}_maks"] = S[c].mean(), S[c].min(), S[c].max()
        r.update(bbs(baca(f"ml_loco_ringkasan_gen_{g}_5seed.csv"), "wm_5seed"))
        r.update(bbs(baca(f"ml_loco_ringkasan_tstr_{g}_5seed.csv"), "tstr_5seed"))
        for jd, suf in [("semua", ""), ("dosis_0_6j", "_dosis")]:
            t = pets[(pets.banding == f"{g} vs nyata") & (pets.jendela == jd)]
            if len(t):
                r.update(bbs(t, f"pets{suf}"))
        r["kepatuhan_dosis_pct"] = kp.akurasi_total_pct.get(g, np.nan)
        r["kepatuhan_min_pct"] = kp.akurasi_replikat_min_pct.get(g, np.nan)
        r["kepatuhan_maks_pct"] = kp.akurasi_replikat_maks_pct.get(g, np.nan)
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(T.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

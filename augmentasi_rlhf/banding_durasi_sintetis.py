"""Langkah 1 modul dosis (27 Nov 2026): apakah sintetis v5k5 sudah membawa efek dosis yg terukur di data nyata?

Membandingkan keluaran durasi_tss_do_ph.py (cara 1, versi koreksi cuaca, placebo fase +-2 hari, ambang z 0,25) pada
data NYATA (tag <grup>_satuan_nyata) vs 5 replikat SINTETIS (tag <grup>_satuan_<versi>_m0..m4; 1 replikat = 1 model x
ronde v0 x 14 kultur, jadwal dosis & masker valid sama dgn nyata). Grup: tss_do_ph (24 j) & nh3_tds_cod (72 j).

Lembar:
- Ringkasan: per pasangan utama (fitur x kejadian) durasi & akhir_efek nyata vs sintetis (median & rentang 5 replikat,
  jumlah replikat dgn nol P <= 0,05) + luas efek dlm satuan fitur = jumlah median_efek_satuan jam 1..H_LUAS
  (H_LUAS = durasi temuan nyata, lihat prompt 27 Nov) nyata vs sintetis, rasio sintetis / nyata.
- Durasi: semua baris Durasi (ambang 0,25, cara 1, koreksi cuaca) nyata & per replikat.
- Kurva: per jam median_z & median_efek_satuan nyata vs sintetis (median, min, maks antar replikat).

Keluaran (menolak menimpa): outputs/banding_durasi_nyata_vs_<versi>_2026-11-27.xlsx + _<lembar>.csv
    python banding_durasi_sintetis.py [--versi v5k5]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from jalur_excel import jalur_excel

OUT = "outputs"
GRUP = ["tss_do_ph", "nh3_tds_cod"]
MODEL = range(5)
AMBANG = 0.25
# pasangan utama -> jam 1..H_LUAS utk luas efek (durasi temuan nyata 27 Nov; TDS/COD tanpa efek -> jam 1..24)
PASANGAN = [("ph", "NaHCO3", 6), ("ph", "sesi dosis", 6), ("nh3", "molase", 10), ("nh3", "sesi dosis", 10),
            ("tss", "sesi dosis", 3), ("do", "sesi dosis", 4), ("tds", "NaHCO3", 24), ("tds", "sesi dosis", 24),
            ("cod", "molase", 24), ("cod", "sesi dosis", 24)]


def baca(tag, lembar):
    p = os.path.join(OUT, f"durasi_{tag}_2026-11-27_{lembar}.csv")
    if not os.path.exists(p):
        raise SystemExit(f"tidak ada {p}")
    return pd.read_csv(p)


def pilih(df):
    return df[(df.versi == "koreksi cuaca") & (df.metode == "cara1") & (df.fase_hari == 2)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--versi", default="v5k5")
    args = ap.parse_args(argv)
    pre = os.path.join(OUT, f"banding_durasi_nyata_vs_{args.versi}_2026-11-27")
    if os.path.exists(jalur_excel(f"{pre}.xlsx")):
        raise SystemExit(f"Menolak menimpa {jalur_excel(pre + '.xlsx')}")

    dur, kur = [], []
    for g in GRUP:
        for sumber, tag in [("nyata", f"{g}_satuan_nyata")] + [(f"m{m}", f"{g}_satuan_{args.versi}_m{m}") for m in MODEL]:
            d = pilih(baca(tag, "Durasi"))
            dur.append(d[d.ambang_z == AMBANG].assign(sumber=sumber))
            kur.append(pilih(baca(tag, "Kurva")).assign(sumber=sumber))
    dur = pd.concat(dur, ignore_index=True)
    kur = pd.concat(kur, ignore_index=True)
    kunci = ["fitur", "kejadian"]

    # Durasi lebar: nyata + m0..m4
    dw = dur.pivot_table(index=kunci + ["ukuran"], columns="sumber", values="nilai_jam").reset_index()
    nolp = dur.pivot_table(index=kunci + ["ukuran"], columns="sumber", values="nol_P_ge_teramati").reset_index()
    sint = [f"m{m}" for m in MODEL]
    dw["sint_median"] = dw[sint].median(axis=1)
    dw["sint_min"], dw["sint_maks"] = dw[sint].min(axis=1), dw[sint].max(axis=1)
    dw["sint_n_replikat_efek"] = (dw[sint] > 0).sum(axis=1)
    dw["nyata_nol_P"] = nolp["nyata"]
    dw["sint_n_replikat_nol_P_le_0_05"] = (nolp[sint] <= 0.05).sum(axis=1)

    # Kurva lebar
    kv = []
    for (f, kej, h), x in kur.groupby(kunci + ["H"]):
        ny = x[x.sumber == "nyata"]
        sx = x[x.sumber != "nyata"]
        kv.append({"fitur": f, "kejadian": kej, "H": h,
                   "nyata_median_z": ny.median_z.mean(), "nyata_n_kultur": ny.n_kultur.mean(),
                   "nyata_n_kultur_searah": ny.n_kultur_searah.mean(),
                   "nyata_median_efek_satuan": ny.median_efek_satuan.mean(),
                   "sint_median_z": sx.median_z.median(), "sint_min_z": sx.median_z.min(), "sint_maks_z": sx.median_z.max(),
                   "sint_median_efek_satuan": sx.median_efek_satuan.median(),
                   "sint_min_efek_satuan": sx.median_efek_satuan.min(), "sint_maks_efek_satuan": sx.median_efek_satuan.max(),
                   "n_replikat": sx.sumber.nunique()})
    kv = pd.DataFrame(kv)

    rows = []
    for f, kej, hl in PASANGAN:
        x = kv[(kv.fitur == f) & (kv.kejadian == kej)]
        if x.empty:
            continue
        r = {"fitur": f, "kejadian": kej}
        for u in ("durasi", "akhir_efek"):
            y = dw[(dw.fitur == f) & (dw.kejadian == kej) & (dw.ukuran == u)]
            if len(y):
                y = y.iloc[0]
                r.update({f"{u}_nyata_jam": y.nyata, f"{u}_sint_median_jam": y.sint_median,
                          f"{u}_sint_rentang": f"{y.sint_min:.0f}-{y.sint_maks:.0f}",
                          f"{u}_nyata_nol_P": y.nyata_nol_P,
                          f"{u}_sint_replikat_nol_P_le_0_05": int(y.sint_n_replikat_nol_P_le_0_05)})
        xs = x[x.H <= hl]
        ln = xs.nyata_median_efek_satuan.sum()
        # luas per replikat lalu median (bukan jumlah median per jam)
        lr = [kur[(kur.sumber == m) & (kur.fitur == f) & (kur.kejadian == kej) & (kur.H <= hl)].median_efek_satuan.sum()
              for m in sint]
        r.update({"H_luas": hl, "luas_efek_nyata_satuan_jam": ln, "luas_efek_sint_median_satuan_jam": float(np.median(lr)),
                  "luas_efek_sint_rentang": f"{min(lr):.4g} .. {max(lr):.4g}",
                  "rasio_luas_sint_per_nyata": float(np.median(lr)) / ln if ln else np.nan,
                  "median_z_nyata_jam1_Hluas": xs.nyata_median_z.mean(), "median_z_sint_jam1_Hluas": xs.sint_median_z.mean()})
        rows.append(r)
    ring = pd.DataFrame(rows)

    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:3]]})
    lembar = {"Ringkasan": ring, "Penjelasan": penj, "Durasi": dw, "Kurva": kv}
    for nm, df in lembar.items():
        df.to_csv(f"{pre}_{nm}.csv", index=False)
    with pd.ExcelWriter(jalur_excel(f"{pre}.xlsx"), engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(4).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                w = 130 if nm == "Penjelasan" else min(max(10, len(str(col)) + 2), 26)
                ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(ring.round(3).to_string(index=False))
    print("tersimpan", jalur_excel(f"{pre}.xlsx"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

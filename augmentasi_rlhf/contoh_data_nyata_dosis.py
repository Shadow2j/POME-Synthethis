"""Contoh data NYATA di sekitar dosis besar, semua fitur (29 Nov 2026).

Tujuan: melihat langsung apa yg terjadi pada COD/BOD/TOC/TSS/pH/DO/TDS/NH3 & cuaca sesudah dosis, terutama dosis besar
yg menurut fisika seharusnya memberi efek jelas (molase -> COD naik & DO turun; NaHCO3 -> TDS & pH naik; alga -> TSS naik).
Contoh dipilih otomatis (bukan dipilih yg paling 'bagus'): sesi dgn volume log pompa TERBESAR utk
  1. molase di K1-K9 (sensor ESP32; COD/DO/TDS di sini mengikuti interpolasi titik lab, temuan 5 Nov)
  2. molase di K10-K16
  3. NaHCO3 (semua kultur)
  4. alga (semua kultur)
Sesi = bin dosis berjarak <= 1 jam digabung (= analisis pola dosis). Syarat: >= 24 j data sebelum dosis (resep awal
kultur tidak ikut) & satu sesi gabungan (semua aksi) hanya dipakai sekali (molase & alga sering satu sesi). Jendela -24..+48 jam per 15 mnt dari data pipeline
(load_cultures). valid = False: bin tanpa cukup data menit asli / K4 sesudah 7 Nov 12:00. dekat_sampel_lab = +-30 mnt
dari pengambilan sampel lab (dari data bersih v4). Volume = log pompa (diragukan: K1 log 280 mL vs catatan lab 3,5 mL).

Keluaran (menolak menimpa): outputs/excels/contoh_data_nyata_dosis_2026-11-29.xlsx + outputs/contoh_data_nyata_dosis_2026-11-29_<lembar>.csv
    python contoh_data_nyata_dosis.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill

from analisis_pola_treatment import siapkan_data
from config import STATE_FEATURES
from jalur_excel import jalur_excel
from timevae_similar import sesi_dosis

PRE = os.path.join("outputs", "contoh_data_nyata_dosis_2026-11-29")
BERSIH = os.path.join("outputs", "data_bersih_per_fitur_2026-11-27_v4.csv")
DOSIS = {"NaHCO3": "nahco3_dose", "molase": "molasses_dose", "alga": "algae_dose"}
PILIH = [("molase", range(1, 10), "molase terbesar K1-K9"), ("molase", range(10, 17), "molase terbesar K10-K16"),
         ("NaHCO3", range(1, 17), "NaHCO3 terbesar"), ("alga", range(1, 17), "alga terbesar")]
SEBELUM, SESUDAH = 24, 48
SATUAN = {"cod": "mg/L", "bod": "mg/L", "toc": "mg/L", "tss": "mg/L", "ph": "", "do": "mg/L", "tds": "mg/L", "nh3": "mg/L",
          "water_temp": "C", "air_temp": "C", "humidity": "%", "solar_radiation": "W/m2"}


def main():
    xlsx = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xlsx):
        raise SystemExit(f"Menolak menimpa {xlsx}")
    data = siapkan_data()
    lab = pd.read_csv(BERSIH, usecols=["kultur", "timestamp", "dekat_sampel_lab"], parse_dates=["timestamp"])
    daftar, tabel, dipakai = [], {}, []
    for aksi, kultur, label in PILIH:
        best = None
        for k in kultur:
            if k not in data:
                continue
            d = data[k]
            semua = sesi_dosis(d[list(DOSIS.values())].to_numpy(float))
            for a, b, v in sesi_dosis(d[[DOSIS[aksi]]].to_numpy(float)):
                sesi = next((x, y) for x, y, _ in semua if x <= a <= y)
                if a < 4 * SEBELUM or (k, sesi) in dipakai:   # perlu 24 j data sebelum; 1 sesi hanya sekali
                    continue
                if best is None or v > best[3]:
                    best = (k, a, b, v, sesi)
        k, a, b, v, sesi = best
        dipakai.append((k, sesi))
        d = data[k]
        idx = np.arange(max(0, a - 4 * SEBELUM), min(len(d), a + 4 * SESUDAH + 1))
        tab = d.iloc[idx][["timestamp", "hari", "valid", *DOSIS.values(), "aeration_level", "light_pwm", *STATE_FEATURES]].copy()
        tab.insert(0, "jam_relatif", (idx - a) / 4)
        tab = tab.merge(lab[lab.kultur == k].drop(columns="kultur"), on="timestamp", how="left")
        tab["dekat_sampel_lab"] = tab.dekat_sampel_lab.fillna(False).astype(bool)
        lain = d.iloc[max(0, a - 4):b + 5][[c for c in DOSIS.values() if c != DOSIS[aksi]]].sum()
        nm = f"{len(daftar) + 1}_{aksi}_K{k}"
        tabel[nm] = tab
        sebelum = tab[(tab.jam_relatif > -1) & (tab.jam_relatif <= 0) & tab.valid]
        sesudah = tab[(tab.jam_relatif >= 1) & (tab.jam_relatif <= 6) & tab.valid]
        r = {"lembar": nm, "contoh": label, "kultur": f"K{k}", "waktu_dosis": d.timestamp.iloc[a],
             "hari_kultivasi": round(float(d.hari.iloc[a]), 2), f"volume_{aksi}_mL (log pompa)": v,
             "dosis_lain_dlm_sesi_mL": ", ".join(f"{c.split('_')[0]} {x:g}" for c, x in lain.items() if x > 0) or "-",
             "n_bin_dosis_di_luar_sesi_ini": int(((tab[list(DOSIS.values())].sum(axis=1) > 0)
                                                  & ~tab.jam_relatif.between((sesi[0] - a) / 4, (sesi[1] - a) / 4)).sum()),
             "pct_bin_valid": round(100 * tab.valid.mean(), 1)}
        for f in STATE_FEATURES:
            r[f"{f}_rata2_1j_sebelum"] = sebelum[f].mean()
            r[f"{f}_rata2_jam_1_6_sesudah"] = sesudah[f].mean()
        daftar.append(r)
    daftar = pd.DataFrame(daftar)

    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:3]] + [
        "Tiap lembar contoh: kolom jam_relatif (0 = awal dosis), dosis per 15 mnt (mL), aerasi & lampu, 12 fitur. Kuning = bin "
        "dosis; abu-abu = tidak valid; biru muda = dekat sampel lab. Grafik di kanan: 1 per fitur, data per 15 mnt.",
        "Lembar Daftar: rata2 1 jam sebelum dosis vs rata2 jam 1-6 sesudah (bin valid saja). Ini perubahan MENTAH (memuat tren "
        "alami, mis. COD turun ~280 mg/L per hari), bukan efek dosis terkoreksi."]})
    daftar.to_csv(f"{PRE}_Daftar.csv", index=False)
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        penj.to_excel(xw, sheet_name="Penjelasan", index=False)
        ws = xw.sheets["Penjelasan"]
        ws.column_dimensions["A"].width = 140
        for c in ws["A"]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        daftar.round(3).to_excel(xw, sheet_name="Daftar", index=False)
        ws = xw.sheets["Daftar"]
        ws.freeze_panes = "C2"
        for i, col in enumerate(daftar.columns, 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = min(max(11, len(col) + 2), 30)
        for nm, tab in tabel.items():
            tab.to_csv(f"{PRE}_{nm}.csv", index=False)
            tab.round(4).to_excel(xw, sheet_name=nm, index=False, startrow=2)
            ws = xw.sheets[nm]
            r0 = daftar[daftar.lembar == nm].iloc[0]
            vol = [c for c in daftar.columns if c.startswith("volume_") and pd.notna(r0[c])][0]
            ws.cell(1, 1, f"{r0.contoh}: {r0.kultur}, {pd.Timestamp(r0.waktu_dosis):%d %b %Y %H:%M} (hari ke-{r0.hari_kultivasi}), "
                          f"{r0[vol]:g} mL; dosis lain dlm sesi: {r0.dosis_lain_dlm_sesi_mL}; jam 0 = awal dosis").font = Font(bold=True, size=12, color="1F4E78")
            ws.cell(2, 1, "Kuning = bin dosis, abu-abu = tidak valid, biru muda = dekat sampel lab. Grafik per fitur di kanan.").font = Font(italic=True, color="444444")
            ws.freeze_panes = "C4"
            cols = list(tab.columns)
            for i, col in enumerate(cols, 1):
                ws.column_dimensions[ws.cell(3, i).column_letter].width = 19 if col == "timestamp" else min(max(9, len(col) + 1), 15)
            jd = [cols.index(c) for c in DOSIS.values()]
            jv, jl = cols.index("valid"), cols.index("dekat_sampel_lab")
            for i, row in enumerate(tab.itertuples(index=False), start=4):
                isi = ("FFF2CC" if any(row[j] > 0 for j in jd) else "D9D9D9" if not row[jv] else
                       "DDEBF7" if row[jl] else None)
                if isi:
                    for j in range(1, len(cols) + 1):
                        ws.cell(i, j).fill = PatternFill("solid", fgColor=isi)
            n = len(tab)
            x0 = len(cols) + 2
            for g, f in enumerate(STATE_FEATURES):
                ch = LineChart()
                ch.title = f"{f} {SATUAN[f]}".strip()
                ch.legend = None
                ch.height, ch.width = 6, 11
                j = cols.index(f) + 1
                ch.add_data(Reference(ws, min_col=j, min_row=3, max_row=3 + n), titles_from_data=True)
                ch.set_categories(Reference(ws, min_col=1, min_row=4, max_row=3 + n))
                ch.x_axis.tickLblSkip = 24
                ch.x_axis.title = "jam sesudah dosis"
                kol = ws.cell(3, x0 + (g % 3) * 7).column_letter
                ws.add_chart(ch, f"{kol}{3 + (g // 3) * 13}")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(daftar.iloc[:, :9].to_string(index=False))
    print("tersimpan", xlsx)
    return 0


if __name__ == "__main__":
    sys.exit(main())

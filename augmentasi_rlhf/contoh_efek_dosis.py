"""Contoh data di sekitar kejadian dosis: data nyata vs sintetis v5k5 vs v8 (29 Nov 2026).

Untuk 3 pola utama (pH <- NaHCO3, NH3 <- molase, TSS <- semua dosis) dipilih SATU kejadian dosis contoh di data nyata.
Pemilihan (otomatis, bukan dipilih yg paling bagus): efek per kejadian dihitung dgn prosedur analisis pola dosis (cara 1,
koreksi cuaca, placebo fase +-2 hari; kepatuhan_pola_dosis.efek_nyata); di antara kejadian yg efeknya terukur di semua jam
1..durasi, dipilih yg rata2 z jam 1..durasi PALING DEKAT MEDIAN = contoh tipikal.
Jendela -12..+24 jam dari awal dosis, per 15 mnt (+ rata2 1 jam). Sintetis: run model m0 ronde v0 utk kultur yg sama
(timestamp & jadwal dosis sama dgn nyata). v5k5 = outputs/scale2000_v5k5_dimuat (pasangan persis v8, model sama), jadi
kolom v8 - v5k5 = kernel dosis yg ditempel modul v8 persis.
Pembanding tanpa dosis (v2): utk tiap sumber, nilai rata2 1 jam saat awal dosis + median perubahan di waktu pembanding
cara 1 (jam kalender +-1 jam dlm 7 hari SEBELUM dosis, jendela [-45 mnt, +k] bebas dosis, selesai sebelum dosis; >= 2
pembanding per langkah). Tanpa koreksi cuaca & tanpa standarisasi placebo (hanya ilustrasi). Efek dosis = garis data - garis pembanding. v1 (tanpa pembanding): contoh_efek_dosis_2026-11-29.*
Catatan baca: satu kejadian selalu memuat tren alami & derau; analisis pola dosis menilai efek dgn pembanding waktu tanpa
dosis di fase yg sama, bukan dari satu contoh. Bin nyata yg tidak valid kosong.

Keluaran (menolak menimpa): outputs/excels/contoh_efek_dosis_2026-11-29.xlsx + outputs/contoh_efek_dosis_2026-11-29_<lembar>.csv
    python contoh_efek_dosis.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill

import kepatuhan_pola_dosis as K
from analisis_pola_treatment import siapkan_data
from config import ACTION_FEATURES
from jalur_excel import jalur_excel
from timevae_similar import sesi_dosis

PRE = os.path.join("outputs", "contoh_efek_dosis_2026-11-29_v2")
HARI_MUNDUR = 7   # pembanding: hari sebelum dosis (= cara 1)
CONTOH = [("ph", "NaHCO3"), ("nh3", "molase"), ("tss", "sesi dosis")]
SINT = {"v5k5": os.path.join("outputs", "scale2000_v5k5_dimuat"), "v8": os.path.join("outputs", "scale2000_v8")}
MODEL, RONDE = 0, "v0"
AKSI_POLA = {"NaHCO3": ["nahco3_dose"], "molase": ["molasses_dose"],
             "sesi dosis": ["nahco3_dose", "molasses_dose", "algae_dose"]}   # volume sesi = jumlah aksi ini
SEBELUM, SESUDAH = 12, 24      # jam


def pembanding(r1, ada, mj, t0, s0, kk):
    """Seperti cara 1 (analisis_sebelum_sesudah_dosis.Kultur.efek): pembanding c = bin dgn jam kalender +-1 jam dlm 7 hari
    SEBELUM dosis; utk langkah k >= 0, c dipakai bila [c-3, c+k] bebas dosis & c+k <= s0-5; perlu >= 2 pembanding.
    -> nilai bila tanpa dosis = r1[t0] + median(r1[c+k] - r1[c]) per langkah (NaN utk k < 0), jumlah pembanding maks."""
    cs = np.concatenate([[0], np.cumsum(ada)])
    c = np.arange(max(4, t0 - HARI_MUNDUR * 96), t0)
    dm = np.abs(mj[c] - mj[t0])
    c = c[np.minimum(dm, 1440 - dm) <= 60]
    out, n_maks = np.full(len(kk), np.nan), 0
    for i, k in enumerate(kk):
        if k < 0 or not len(c):
            continue
        ak = c + k
        ok = (ak <= s0 - 5) & (cs[np.minimum(ak, len(ada) - 1) + 1] - cs[np.maximum(c - 3, 0)] == 0)
        dlt = r1[ak[ok]] - r1[c[ok]]
        dlt = dlt[~np.isnan(dlt)]
        if len(dlt) >= 2:
            out[i] = r1[t0] + np.median(dlt)
            n_maks = max(n_maks, len(dlt))
    return out, n_maks


def pilih_kejadian(g: pd.DataFrame, dur: int) -> pd.Series:
    x = g[(g.H >= 1) & (g.H <= dur)]
    lengkap = x.groupby(["kultur", "s"]).H.nunique() == dur
    m = x.set_index(["kultur", "s"]).loc[lengkap[lengkap].index].groupby(level=[0, 1]).z.mean()
    key = (m - m.median()).abs().idxmin()
    info = g[(g.kultur == key[0]) & (g.s == key[1])].iloc[0]
    return pd.Series({"kultur": key[0], "s": int(key[1]), "z_rata2": m.loc[key], "z_median_semua": m.median(),
                      "n_kejadian_lengkap": len(m), "bersama": info.bersama})


def main():
    xlsx = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xlsx):
        raise SystemExit(f"Menolak menimpa {xlsx}")
    ny = K.ukuran("{g}_satuan_nyata")
    efek = K.efek_nyata()
    data = siapkan_data()
    sint = {}
    for nm, d in SINT.items():
        s = pd.read_csv(os.path.join(d, f"synth_scale2000_m{MODEL}_filtered.csv"), parse_dates=["timestamp"])
        sint[nm] = s[s.run_id.str.endswith(f"_m{MODEL}_{RONDE}")]

    ring, deret = [], {}
    for f, kej in CONTOH:
        dur = int(ny.loc[(f, kej), "durasi_jam"])
        ev = pilih_kejadian(efek[(f, kej)][0], dur)
        k, s0 = int(ev.kultur), int(ev.s)
        d = data[k]
        kol = AKSI_POLA[kej]
        vol = next(v for a, b, v in sesi_dosis(d[kol].to_numpy(float)) if a <= s0 <= b)   # sesi yg memuat awal kejadian
        waktu = d.timestamp.iloc[s0]
        idx = np.arange(max(0, s0 - 4 * SEBELUM), min(len(d), s0 + 4 * SESUDAH + 1))
        t = d.timestamp.iloc[idx].to_numpy()
        tab = pd.DataFrame({"jam_relatif": (idx - s0) / 4, "timestamp": t})
        x = d[f].to_numpy(float)[idx].copy()
        x[~d.valid.to_numpy()[idx]] = np.nan
        tab["nyata"] = x
        for nm, s in sint.items():
            g = s[s.kultur_asli == k].set_index("timestamp")
            tab[nm] = g[f].reindex(t).to_numpy()
        tab["v8_minus_v5k5"] = tab.v8 - tab.v5k5
        ada = d[["nahco3_dose", "molasses_dose", "algae_dose"]].to_numpy(float).sum(axis=1) > 0
        n_pemb = 0
        for c in ("nyata", "v5k5", "v8"):
            full = d[f].to_numpy(float).copy() if c == "nyata" else (
                sint[c][sint[c].kultur_asli == k].set_index("timestamp")[f].reindex(d.timestamp).to_numpy())
            if c == "nyata":
                full[~d.valid.to_numpy()] = np.nan
            r1 = pd.Series(full).rolling(4, min_periods=3).mean().to_numpy()
            tab[f"{c}_rata2_1jam"] = r1[idx]
            t0 = s0 - 1
            kk = np.arange(len(idx)) - (t0 - idx[0])          # langkah relatif thd t0 per baris tabel
            pb, n_pemb = pembanding(r1, ada, d.menit_jam.to_numpy(), t0, s0, kk)
            tab[f"{c}_pembanding_tanpa_dosis"] = pb
            tab[f"{c}_efek_vs_pembanding"] = tab[f"{c}_rata2_1jam"] - tab[f"{c}_pembanding_tanpa_dosis"]
        dosis = d[ACTION_FEATURES].iloc[idx]
        tab["dosis_NaHCO3_mL"], tab["dosis_molase_mL"], tab["dosis_alga_mL"] = (
            dosis.nahco3_dose.to_numpy(), dosis.molasses_dose.to_numpy(), dosis.algae_dose.to_numpy())
        deret[(f, kej)] = tab

        sebelum = tab[(tab.jam_relatif > -1) & (tab.jam_relatif <= 0)]
        sesudah = tab[(tab.jam_relatif >= 1) & (tab.jam_relatif <= dur)]
        r = {"pola": f"{K.NAMA_FITUR[f]} <- {K.NAMA_DOSIS[kej]}", "satuan": K.SATUAN[f], "kultur": f"K{k}",
             "waktu_dosis": waktu, "hari_kultivasi": round(float(d.hari.iloc[s0]), 2), "volume_dosis_mL (log pompa)": vol,
             "dosis_lain_bersamaan": ev.bersama, "durasi_efek_acuan_jam": dur,
             "z_rata2_kejadian_ini": ev.z_rata2, "z_median_semua_kejadian": ev.z_median_semua,
             "n_kejadian_kandidat": int(ev.n_kejadian_lengkap), "n_pembanding_maks": n_pemb}
        for c in ("nyata", "v5k5", "v8"):
            r[f"{c}_perubahan_mentah"] = sesudah[c].mean() - sebelum[c].mean()
            r[f"{c}_efek_vs_pembanding_rata2_jam_1_sd_durasi"] = sesudah[f"{c}_efek_vs_pembanding"].mean()
        r["kernel_v8_maks"] = tab.v8_minus_v5k5.abs().max() * np.sign(K.D.ARAH[f])
        ring.append(r)
    ring = pd.DataFrame(ring)

    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:4]] + [
        "Kolom: nyata / v5k5 / v8 = nilai per 15 mnt; *_rata2_1jam = rata2 bergerak 1 jam (dipakai grafik); "
        "v8_minus_v5k5 = efek dosis yg ditempel v8; dosis_* = volume dosis per 15 mnt (jam_relatif 0 = awal dosis).",
        "Kolom *_pembanding_tanpa_dosis = perkiraan nilai bila tidak ada dosis; *_efek_vs_pembanding = data - pembanding.",
        "Ringkasan: perubahan_mentah = rata2 jam 1..durasi - rata2 1 jam sebelum dosis (memuat tren alami, bisa berlawanan "
        "arah dgn pola); efek_vs_pembanding = rata2 jam 1..durasi dari (data - pembanding) = yg dibandingkan dgn pola acuan.",
        "Grafik: atas = data & pembanding nyata; bawah = efek vs pembanding nyata, v5k5, v8 (garis 0 = tidak ada efek)."]})
    ring.to_csv(f"{PRE}_Ringkasan.csv", index=False)
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        penj.to_excel(xw, sheet_name="Penjelasan", index=False)
        xw.sheets["Penjelasan"].column_dimensions["A"].width = 140
        for c in xw.sheets["Penjelasan"]["A"]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ring.round(4).to_excel(xw, sheet_name="Ringkasan", index=False)
        ws = xw.sheets["Ringkasan"]
        for i, col in enumerate(ring.columns, 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = min(max(12, len(col) + 2), 30)
        for (f, kej), tab in deret.items():
            nm = f"{f}_{kej.replace(' ', '_')}"[:31]
            tab.to_csv(f"{PRE}_{nm}.csv", index=False)
            tab.round(4).to_excel(xw, sheet_name=nm, index=False, startrow=2)
            ws = xw.sheets[nm]
            r0 = ring[ring.pola == f"{K.NAMA_FITUR[f]} <- {K.NAMA_DOSIS[kej]}"].iloc[0]
            ws.cell(1, 1, f"{r0.pola}: kultur {r0.kultur}, dosis {pd.Timestamp(r0.waktu_dosis):%d %b %Y %H:%M} "
                          f"(hari ke-{r0.hari_kultivasi}), {r0['volume_dosis_mL (log pompa)']:g} mL; jam 0 = awal dosis").font = Font(bold=True, size=12, color="1F4E78")
            ws.cell(2, 1, f"Satuan {K.SATUAN[f]}. Durasi efek acuan +- {r0.durasi_efek_acuan_jam} jam. Kuning = baris dgn dosis.").font = Font(italic=True, color="444444")
            ws.freeze_panes = "C4"
            for i, col in enumerate(tab.columns, 1):
                ws.column_dimensions[ws.cell(3, i).column_letter].width = 19 if col == "timestamp" else min(max(10, len(col) + 1), 18)
            kol_dosis = [list(tab.columns).index(c) for c in ("dosis_NaHCO3_mL", "dosis_molase_mL", "dosis_alga_mL")]
            for i, row in enumerate(tab.itertuples(index=False), start=4):
                if any(row[j] > 0 for j in kol_dosis):
                    for j in range(1, tab.shape[1] + 1):
                        ws.cell(i, j).fill = PatternFill("solid", fgColor="FFF2CC")
            n = len(tab)
            kolom_grafik = tab.shape[1] + 2
            for g_i, (judul, seri) in enumerate([
                    (f"{r0.pola} ({r0.kultur}): data nyata vs pembanding tanpa dosis (rata2 1 jam)",
                     ("nyata_rata2_1jam", "nyata_pembanding_tanpa_dosis")),
                    ("Efek vs pembanding: nyata, v5k5, v8 (0 = tidak ada efek)",
                     ("nyata_efek_vs_pembanding", "v5k5_efek_vs_pembanding", "v8_efek_vs_pembanding"))]):
                ch = LineChart()
                ch.title = judul
                ch.y_axis.title = K.SATUAN[f]
                ch.x_axis.title = "jam sesudah dosis"
                ch.height, ch.width = 9, 22
                for c in seri:
                    j = list(tab.columns).index(c) + 1
                    ch.add_data(Reference(ws, min_col=j, min_row=3, max_row=3 + n), titles_from_data=True)
                ch.set_categories(Reference(ws, min_col=1, min_row=4, max_row=3 + n))
                ch.x_axis.tickLblSkip = 8
                ws.add_chart(ch, f"{ws.cell(3, kolom_grafik).column_letter}{3 + g_i * 19}")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(ring.round(3).T.to_string())
    print("tersimpan", xlsx)
    return 0


if __name__ == "__main__":
    sys.exit(main())

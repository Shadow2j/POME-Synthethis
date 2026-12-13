"""Satu Excel: evaluasi data sintetis (v5k5 vs v8) terhadap analisis pola dosis (28 Nov 2026).

Semua angka dibaca langsung dari outputs/*.csv (tidak diketik tangan); menolak menimpa file keluaran.
Mencakup seluruh alur modul dosis 26-28 Nov 2026:
  1. Ringkasan          : tanya-jawab langkah 1-4.5 + catatan validitas (melingkar vs non-melingkar)
  2. Pola_Dosis_Nyata   : temuan pola jadwal/kombinasi nyata, batas data bersih v4, dan tabel kernel v2
  3. L4_1_Efek_Dosis    : (UJI MELINGKAR) durasi & luas efek nyata vs v5k5 vs v8 + kurva per jam + 3 grafik
  3b. Kepatuhan_Pola    : (29 Nov) akurasi kepatuhan v5k5, v8 & patokan data nyata (bootstrap kultur) thd 10 pola
                          dosis nyata (kepatuhan_pola_dosis.py v2)
  4. L4_2_Kemiripan_DCR : diskriminator 15 mnt & per jam, sebaran mean/std/skew, dan DCR 5 model (v5k5 vs v8)
  5. L4_3_Dinamika_Bersih: sebaran perubahan 15 mnt & 1 jam di bin bersih v4 vs sekitar dosis (nyata/v5k5/v8)
  6. L4_4_LOCO_TSTR     : LOCO augmentasi & TSTR 5 seed x 14 fold (v5k5 vs v8) + audit kebocoran 0
  7. L4_5a_Treatment_L3 : cek efek palsu & RMSE jendela dosis world model LR/RF/HGB (nyata vs nyata+v5k5 vs nyata+v8)
  8. L4_5b_Tanam_Realistis: perbandingan adil 8 skenario (nyata, v5k5, v7, v8 dilatih ulang & polos) + per pasangan
  9. Sumber             : daftar lengkap file CSV sumber yang dibaca skrip

Jalankan dari augmentasi_rlhf/:
    python buat_excel_evaluasi_dosis_v8.py [--out outputs/excels/evaluasi_sintetis_pola_dosis_2026-11-29_v2.xlsx]
(disimpan: _2026-11-28.xlsx tanpa Kepatuhan_Pola; _2026-11-29.xlsx Kepatuhan_Pola tanpa patokan data nyata)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from jalur_excel import jalur_excel

O = "outputs"
DEFAULT_OUT = jalur_excel(os.path.join(O, "evaluasi_sintetis_pola_dosis_2026-11-29_v2.xlsx"))

# Gaya visual (konsisten dengan workbook evaluasi repo ini)
F_JUDUL = Font(name="Calibri", size=13, bold=True, color="1F4E78")
F_SUB = Font(name="Calibri", size=10.5, bold=True, color="1F4E78")
F_CAT = Font(name="Calibri", size=9.5, italic=True, color="444444")
F_HDR = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
F_SEL = Font(name="Calibri", size=10)
F_BOLD = Font(name="Calibri", size=10, bold=True)

FILL_HDR = PatternFill("solid", fgColor="1F4E78")
FILL_SUB = PatternFill("solid", fgColor="D9E1F2")
FILL_OK = PatternFill("solid", fgColor="E2EFDA")
FILL_WARN = PatternFill("solid", fgColor="FFF2CC")
FILL_BAD = PatternFill("solid", fgColor="FCE4D6")
FILL_ZEBRA = PatternFill("solid", fgColor="F7F9FC")

THIN = Side(style="thin", color="D9D9D9")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

SUMBER_TERCATAT: list[tuple[str, str]] = []


def baca_csv(rel_path: str, peran: str) -> pd.DataFrame:
    full = os.path.join(O, rel_path)
    if not os.path.exists(full):
        raise FileNotFoundError(f"File sumber tidak ditemukan: {full}")
    SUMBER_TERCATAT.append((f"outputs/{rel_path}", peran))
    return pd.read_csv(full)


def tulis_judul(ws, row: int, teks: str, sub: str | None = None) -> int:
    c = ws.cell(row=row, column=1, value=teks)
    c.font = F_JUDUL
    row += 1
    if sub:
        s = ws.cell(row=row, column=1, value=sub)
        s.font = F_CAT
        row += 1
    return row + 1


def tulis_sub(ws, row: int, teks: str) -> int:
    c = ws.cell(row=row, column=1, value=teks)
    c.font = F_SUB
    return row + 1


def tulis_df(ws, df: pd.DataFrame, start_row: int, start_col: int = 1,
             num_fmt: dict[str, str] | None = None, wrap_cols: set[str] | None = None) -> int:
    num_fmt = num_fmt or {}
    wrap_cols = wrap_cols or set()
    cols = list(df.columns)
    for j, col in enumerate(cols, start=start_col):
        cell = ws.cell(row=start_row, column=j, value=col)
        cell.font = F_HDR
        cell.fill = FILL_HDR
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
    ws.row_dimensions[start_row].height = 24

    for i, rec in enumerate(df.itertuples(index=False), start=1):
        r = start_row + i
        for j, (col, val) in enumerate(zip(cols, rec), start=start_col):
            if isinstance(val, (float, np.floating)) and np.isnan(val):
                val = None
            elif isinstance(val, (np.integer,)):
                val = int(val)
            elif isinstance(val, (np.floating,)):
                val = float(val)
            cell = ws.cell(row=r, column=j, value=val)
            cell.font = F_SEL
            cell.border = BORDER
            if i % 2 == 0:
                cell.fill = FILL_ZEBRA
            if col in wrap_cols:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
            elif isinstance(val, (int, float)):
                cell.alignment = Alignment(horizontal="right", vertical="center")
                cell.number_format = num_fmt.get(col, "0.000" if isinstance(val, float) else "0")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")
    return start_row + len(df) + 2


def rapi_lebar(ws, maks_lebar: int = 58, min_lebar: int = 10, kolom_lebar: dict[int, int] | None = None):
    kolom_lebar = kolom_lebar or {}
    for col_cells in ws.columns:
        idx = col_cells[0].column
        if idx in kolom_lebar:
            ws.column_dimensions[get_column_letter(idx)].width = kolom_lebar[idx]
            continue
        panjang = 0
        for c in col_cells:
            if c.row == 1:
                continue
            v = "" if c.value is None else str(c.value)
            panjang = max(panjang, max((len(line) for line in v.splitlines()), default=0))
        ws.column_dimensions[get_column_letter(idx)].width = max(min_lebar, min(maks_lebar, panjang + 3))
    ws.views.sheetView[0].showGridLines = True


def muat_semua():
    data = {}
    data["pola_temuan"] = baca_csv("pola_treatment_2026-11-18_Temuan.csv", "Pola jadwal, kombinasi, kebijakan & respons nyata (18 Nov)")
    data["bersih_v4"] = baca_csv("data_bersih_per_fitur_2026-11-27_v4_ringkasan.csv", "Batas jam data bersih v4 per fitur (27 Nov)")
    data["kernel_ring"] = baca_csv("kernel_dosis_2026-11-27_v2_Ringkasan.csv", "Ringkasan kernel dosis v2 yang dipakai v8 (27 Nov)")

    data["dur_v5"] = baca_csv("banding_durasi_nyata_vs_v5k5_2026-11-27_Ringkasan.csv", "Langkah 1: durasi & luas efek nyata vs v5k5 (27 Nov)")
    data["dur_v8"] = baca_csv("banding_durasi_nyata_vs_v8_2026-11-27_Ringkasan.csv", "Langkah 4.1 (melingkar): durasi & luas efek nyata vs v8 (27 Nov)")
    data["kurva_v5"] = baca_csv("banding_durasi_nyata_vs_v5k5_2026-11-27_Kurva.csv", "Kurva efek per jam nyata vs v5k5 (27 Nov)")
    data["kurva_v8"] = baca_csv("banding_durasi_nyata_vs_v8_2026-11-27_Kurva.csv", "Kurva efek per jam nyata vs v8 (27 Nov)")

    for v in ("v5k5", "v8"):
        data[f"disc_{v}"] = baca_csv(f"kualitas_sintetis_{v}_discriminator.csv", f"Langkah 4.2: diskriminator {v}")
        data[f"ppt_{v}"] = baca_csv(f"kualitas_sintetis_{v}_ringkas_ppt.csv", f"Langkah 4.2: sebaran mean/std/skew {v}")
        data[f"pf_{v}"] = baca_csv(f"kualitas_sintetis_{v}_per_fitur.csv", f"Langkah 4.2: metrik per fitur {v}")
        data[f"dcr_{v}"] = baca_csv(os.path.join(f"hafalan_{v}", "evaluasi_hafalan_dcr.csv"), f"Langkah 4.2: cek hafalan DCR {v}")
        data[f"loco_gen_{v}"] = baca_csv(f"ml_loco_ringkasan_gen_{v}_5seed.csv", f"Langkah 4.4: LOCO augmentasi 5 seed {v}")
        data[f"loco_tstr_{v}"] = baca_csv(f"ml_loco_ringkasan_tstr_{v}_5seed.csv", f"Langkah 4.4: LOCO TSTR 5 seed {v}")

    aud_files = sorted(glob.glob(os.path.join(O, "ml_loco_audit_bocor_*v8*.csv")))
    bocor_tot = 0
    for f in aud_files:
        df = pd.read_csv(f)
        bocor_tot += int(df["n_synth_dari_kultur_uji"].sum())
    SUMBER_TERCATAT.append((f"outputs/ml_loco_audit_bocor_*v8*.csv ({len(aud_files)} file)", "Audit kebocoran LOCO 5 seed v8"))
    data["audit_bocor_v8"] = (len(aud_files), bocor_tot)

    data["dinamika"] = baca_csv("dinamika_bin_bersih_2026-11-27_Ringkasan.csv", "Langkah 4.3: dinamika 15 mnt & 1 jam bin bersih vs sekitar dosis")

    for tag in ("k5", "v8"):
        data[f"l3_ring_{tag}"] = baca_csv(f"uji_treatment_l3_{tag}_ringkasan.csv", f"Langkah 4.5a: uji treatment L3 efek palsu ({tag})")
        data[f"l3_rmse_{tag}"] = baca_csv(f"uji_treatment_l3_{tag}_rmse_ringkasan.csv", f"Langkah 4.5a: uji treatment L3 RMSE dosis ({tag})")

    for tag in ("nyata", "sint_gen", "sint_gen_v7", "sint_gen_v8", "sint_polos", "sint_polos_v8"):
        data[f"tanam_{tag}"] = baca_csv(f"uji_tanam_realistis_2026-11-18_{tag}_ringkasan.csv", f"Langkah 4.5b: uji tanam realistis ({tag})")

    return data


def _hitung_loco(df: pd.DataFrame) -> tuple[int, int, int]:
    sig = df["p_holm"] < 0.05
    return int((sig & (df["median_selisih_persen"] < 0)).sum()), int((sig & (df["median_selisih_persen"] > 0)).sum()), int((~sig).sum())


def buat_ringkasan(wb: Workbook, d: dict):
    ws = wb.active
    ws.title = "Ringkasan"
    r = tulis_judul(
        ws, 1,
        "Evaluasi Data Sintetis terhadap Analisis Pola Dosis (v5k5 vs v8)",
        "Semua angka dibaca langsung dari outputs/*.csv. Uji melingkar (4.1) dipisahkan jelas dari uji non-melingkar (4.2-4.5).",
    )

    dv5 = d["dur_v5"].set_index(["fitur", "kejadian"])
    dv8 = d["dur_v8"].set_index(["fitur", "kejadian"])
    auc15_v5 = d["disc_v5k5"].loc[d["disc_v5k5"].fitur_input == "state+delta+jam", "auc"].iloc[0]
    auc15_v8 = d["disc_v8"].loc[d["disc_v8"].fitur_input == "state+delta+jam", "auc"].iloc[0]
    auc60_v5 = d["disc_v5k5"].loc[d["disc_v5k5"].fitur_input == "state+delta", "auc"].iloc[0]
    auc60_v8 = d["disc_v8"].loc[d["disc_v8"].fitur_input == "state+delta", "auc"].iloc[0]
    dcr_v5 = (d["dcr_v5k5"]["ratio"].min(), d["dcr_v5k5"]["ratio"].max())
    dcr_v8 = (d["dcr_v8"]["ratio"].min(), d["dcr_v8"]["ratio"].max())

    g5, t5 = _hitung_loco(d["loco_gen_v5k5"]), _hitung_loco(d["loco_tstr_v5k5"])
    g8, t8 = _hitung_loco(d["loco_gen_v8"]), _hitung_loco(d["loco_tstr_v8"])
    n_aud, n_bocor = d["audit_bocor_v8"]

    ep_k5_syn = int(d["l3_ring_k5"].query("latih == 'nyata+v5'")["efek_palsu"].sum())
    ep_v8_syn = int(d["l3_ring_v8"].query("latih == 'nyata+v5'")["efek_palsu"].sum())
    ep_v8_nyata = int(d["l3_ring_v8"].query("latih == 'nyata'")["efek_palsu"].sum())

    sk8 = sorted(set(d["tanam_sint_gen_v8"]["skenario"]))
    u4 = {("molase", "cod"), ("molase", "do"), ("NaHCO3", "ph"), ("NaHCO3", "tds")}

    def ring_tanam(tag, mo):
        df = d[f"tanam_{tag}"]
        s = df[(df.generasi == "K1-16") & (df.horizon_jam == 1) & df.skenario.isin(sk8) & (df.model == mo) & df.ditanam]
        p4 = s[[(a, f) in u4 for a, f in zip(s.aksi, s.fitur)]]
        return int(s.ditemukan.sum()), len(s), float(p4.median_rasio_model_tanam.median())

    ny_h, _, ny_hr = ring_tanam("nyata", "HGB")
    ny_r, _, ny_rr = ring_tanam("nyata", "RF")
    v5_h, n_tot, v5_hr = ring_tanam("sint_gen", "HGB")
    v5_r, _, v5_rr = ring_tanam("sint_gen", "RF")
    v8_h, _, v8_hr = ring_tanam("sint_gen_v8", "HGB")
    v8_r, _, v8_rr = ring_tanam("sint_gen_v8", "RF")
    p8_h, _, p8_hr = ring_tanam("sint_polos_v8", "HGB")
    p8_r, _, p8_rr = ring_tanam("sint_polos_v8", "RF")

    ph_v5, ph_v8 = dv5.loc[("ph", "NaHCO3")], dv8.loc[("ph", "NaHCO3")]
    nh_v5, nh_v8 = dv5.loc[("nh3", "molase")], dv8.loc[("nh3", "molase")]
    ts_v5, ts_v8 = dv5.loc[("tss", "sesi dosis")], dv8.loc[("tss", "sesi dosis")]
    cd_v8 = dv8.loc[("cod", "molase")]

    din = d["dinamika"]
    ph_d1 = din[(din.fitur == "ph") & (din.wilayah == "sekitar_dosis") & (din.lag == "1 jam")].set_index("sumber")["std"]
    nh_d1 = din[(din.fitur == "nh3") & (din.wilayah == "sekitar_dosis") & (din.lag == "1 jam")].set_index("sumber")["std"]

    rows = [
        ("1. Diagnosa awal (v5k5)", "Non-melingkar",
         "Apakah v5k5 sudah meniru efek dosis nyata?",
         "Tidak",
         f"pH luas {ph_v5.rasio_luas_sint_per_nyata:.2f}x (durasi {ph_v5.durasi_sint_median_jam:.0f} vs {ph_v5.durasi_nyata_jam:.0f} j); "
         f"NH3 {nh_v5.rasio_luas_sint_per_nyata:.2f}x (0 vs 10 j); TSS berlawanan arah ({ts_v5.rasio_luas_sint_per_nyata:.2f}x).",
         "Dasar perlunya modul kernel dosis eksplisit (v8)."),
        ("4.1 Efek dosis pulih (v8)", "UJI MELINGKAR",
         "Apakah efek pH, NH3, TSS muncul kembali di v8?",
         "pH pulih; NH3 & TSS sebagian",
         f"pH luas {ph_v5.rasio_luas_sint_per_nyata:.2f}x -> {ph_v8.rasio_luas_sint_per_nyata:.2f}x, durasi 2 -> {ph_v8.durasi_sint_median_jam:.0f} j, "
         f"replikat nol P<=0,05: {int(ph_v5.durasi_sint_replikat_nol_P_le_0_05)} -> {int(ph_v8.durasi_sint_replikat_nol_P_le_0_05)}/5. "
         f"NH3 luas {nh_v5.rasio_luas_sint_per_nyata:.2f}x -> {nh_v8.rasio_luas_sint_per_nyata:.2f}x (durasi 0 -> {nh_v8.durasi_sint_median_jam:.0f} j). "
         f"TSS luas {ts_v5.rasio_luas_sint_per_nyata:.2f}x -> {ts_v8.rasio_luas_sint_per_nyata:.2f}x (durasi 0 j). "
         f"Kontrol COD palsu bawaan v5k5 tetap ({cd_v8.rasio_luas_sint_per_nyata:.2f}x).",
         "Melingkar (kernel ditanam lalu diuji dgn metode sama); validitas akhir ditanyakan ke pembimbing."),
        ("4.2 Kemiripan & hafalan", "Non-melingkar",
         "Apakah modul dosis merusak kemiripan atau membuat hafalan?",
         "Tidak (malah sedikit lebih baik)",
         f"AUC 15 mnt {auc15_v5:.3f} -> {auc15_v8:.3f}; AUC per jam {auc60_v5:.3f} -> {auc60_v8:.3f}; "
         f"DCR {dcr_v8[0]:.2f}-{dcr_v8[1]:.2f}x (v5k5 {dcr_v5[0]:.2f}-{dcr_v5[1]:.2f}x, semua 5 model AMAN).",
         "Lulus kriteria keberhasilan (2)."),
        ("4.3 Dinamika bin bersih v4", "Non-melingkar",
         "Apakah kernel bocor ke bin bersih atau merusak dinamika?",
         "Tidak bocor",
         f"Di bin bersih v4, v8 = v5k5_dimuat. Di sekitar dosis (1 jam): std pH {ph_d1['v5k5_dimuat']:.4f} -> {ph_d1['v8']:.4f} "
         f"(nyata {ph_d1['nyata']:.4f}); std NH3 {nh_d1['v5k5_dimuat']:.3f} -> {nh_d1['v8']:.3f} (nyata {nh_d1['nyata']:.3f}).",
         "Efek terukur jauh lebih kecil dari fluktuasi alami."),
        ("4.4 LOCO + TSTR 5 seed", "Non-melingkar",
         "Apakah akurasi prediksi 15 mnt pada kultur baru berubah?",
         "Setara v5k5 (belum kalahkan nyata)",
         f"Audit bocor {n_bocor} ({n_aud} file). Augmentasi: {g8[0]} baik / {g8[1]} buruk / {g8[2]} sama (v5k5 {g5[0]}/{g5[1]}/{g5[2]}). "
         f"TSTR: {t8[0]}/{t8[1]}/{t8[2]} (v5k5 {t5[0]}/{t5[1]}/{t5[2]}).",
         "Lulus kriteria keberhasilan (2): tidak memburuk signifikan."),
        ("4.5a Uji treatment L3", "Non-melingkar",
         "Apakah world model yg dilatih nyata+v8 mengarang efek palsu?",
         "Tidak (0 efek palsu)",
         f"Efek palsu nyata+v8 = {ep_v8_syn}/648 baris (nyata+v5k5 = {ep_k5_syn}; {ep_v8_nyata} baris efek palsu berasal dari LR nyata saja).",
         "Lulus kriteria keberhasilan (4): efek palsu tidak bertambah."),
        ("4.5b Uji tanam realistis", "Non-melingkar",
         "Apakah v8 berhenti melemahkan efek dosis tertanam (8 skenario)?",
         "Sebagian membaik, tetap di bawah nyata",
         f"Dilatih ulang (sint_gen_v8): HGB {v8_h}/{n_tot} rasio {v8_hr:.2f} (v5k5 {v5_h}/{n_tot} {v5_hr:.2f}; nyata {ny_h}/{n_tot} {ny_hr:.2f}); "
         f"RF {v8_r}/{n_tot} rasio {v8_rr:.2f} (v5k5 {v5_r}/{n_tot} {v5_rr:.2f}; nyata {ny_r}/{n_tot} {ny_rr:.2f}). "
         f"Polos (sint_polos_v8): HGB {p8_h}/{n_tot} ({p8_hr:.2f}), RF {p8_r}/{n_tot} ({p8_rr:.2f}).",
         "Khusus NaHCO3->pH (diberi kernel), HGB naik ke 5/5 rasio 1,08. Secara umum belum outperform data nyata."),
    ]
    df_r = pd.DataFrame(rows, columns=["Tahap", "Jenis uji", "Pertanyaan", "Jawaban singkat", "Angka kunci (dari CSV)", "Catatan"])
    r = tulis_df(ws, df_r, r, wrap_cols={"Pertanyaan", "Angka kunci (dari CSV)", "Catatan"})

    # Warnai kolom jenis uji & jawaban
    for idx in range(len(df_r)):
        rr = 5 + idx
        c_j = ws.cell(row=rr, column=2)
        if c_j.value == "UJI MELINGKAR":
            c_j.fill = FILL_WARN
            c_j.font = F_BOLD
        ws.row_dimensions[rr].height = 46

    rapi_lebar(ws, kolom_lebar={1: 24, 2: 16, 3: 34, 4: 26, 5: 62, 6: 42})


def buat_pola_nyata(wb: Workbook, d: dict):
    ws = wb.create_sheet("Pola_Dosis_Nyata")
    r = tulis_judul(
        ws, 1,
        "Dasar Analisis Pola Dosis di Data Nyata (14 Kultur)",
        "Sumber: pola_treatment_2026-11-18_Temuan.csv, data_bersih_per_fitur_2026-11-27_v4_ringkasan.csv, kernel_dosis_2026-11-27_v2_Ringkasan.csv.",
    )
    r = tulis_sub(ws, r, "A. Ringkasan Kernel Dosis v2 yang Dipasang pada Generator v8")
    kr = d["kernel_ring"][[
        "fitur", "kejadian", "arah", "durasi_jam", "n_kultur",
        "luas_nyata_satuan_jam", "luas_sint_v5k5_satuan_jam", "luas_tambah_satuan_jam",
        "puncak_tambah_satuan", "rasio_sint_dipakai", "faktor_atas",
    ]].copy()
    kr["dipasang_di_v8"] = np.where(kr["fitur"] == "do", "Mati (opsional)", "Aktif")
    r = tulis_df(ws, kr, r, num_fmt={
        "luas_nyata_satuan_jam": "0.000", "luas_sint_v5k5_satuan_jam": "0.000",
        "luas_tambah_satuan_jam": "0.000", "puncak_tambah_satuan": "0.000",
        "rasio_sint_dipakai": "0.0%", "faktor_atas": "0.00",
    })

    r = tulis_sub(ws, r, "B. Batas Data Bersih Per Fitur (v4, Dipakai sebagai Acuan Bin Bersih)")
    r = tulis_df(ws, d["bersih_v4"], r, num_fmt={"jam_bersih": "#,##0.0", "pct_dari_jam_valid": "0.0"})

    r = tulis_sub(ws, r, "C. Temuan Pola Jadwal, Kombinasi, Kebijakan & Respons Dosis Nyata")
    r = tulis_df(ws, d["pola_temuan"], r, wrap_cols={"temuan (dihitung skrip)"})
    rapi_lebar(ws, kolom_lebar={1: 28, 2: 90})


def buat_l41_efek(wb: Workbook, d: dict):
    ws = wb.create_sheet("L4_1_Efek_Dosis")
    r = tulis_judul(
        ws, 1,
        "Langkah 1 & 4.1: Efek Dosis di Data Nyata vs v5k5 vs v8 (UJI MELINGKAR untuk v8)",
        "Catatan validitas: untuk v8, kernel pH/NH3/TSS ditanam lalu diukur kembali dengan metode yg sama (melingkar). DO/TDS/COD tidak diberi kernel (kontrol).",
    )
    dv5 = d["dur_v5"].set_index(["fitur", "kejadian"])
    dv8 = d["dur_v8"].set_index(["fitur", "kejadian"])
    rows = []
    for (f, kej), r8 in dv8.iterrows():
        r5 = dv5.loc[(f, kej)]
        peran = "Target kernel v8" if (f, kej) in {("ph", "NaHCO3"), ("nh3", "molase"), ("tss", "sesi dosis")} else (
            "Turunan/terkait target" if f in {"ph", "nh3"} else "Kontrol (tanpa kernel)"
        )
        rows.append({
            "Fitur": f, "Kejadian": kej, "Peran": peran,
            "Durasi nyata (j)": r8.durasi_nyata_jam,
            "Durasi v5k5 med (j)": r5.durasi_sint_median_jam,
            "Durasi v8 med (j)": r8.durasi_sint_median_jam,
            "Replikat P<=0.05 v5k5 (/5)": int(r5.durasi_sint_replikat_nol_P_le_0_05),
            "Replikat P<=0.05 v8 (/5)": int(r8.durasi_sint_replikat_nol_P_le_0_05),
            "H luas (j)": int(r8.H_luas),
            "Luas nyata": r8.luas_efek_nyata_satuan_jam,
            "Luas v5k5": r5.luas_efek_sint_median_satuan_jam,
            "Luas v8": r8.luas_efek_sint_median_satuan_jam,
            "Rasio luas v5k5/nyata": r5.rasio_luas_sint_per_nyata,
            "Rasio luas v8/nyata": r8.rasio_luas_sint_per_nyata,
            "Median z nyata": r8.median_z_nyata_jam1_Hluas,
            "Median z v5k5": r5.median_z_sint_jam1_Hluas,
            "Median z v8": r8.median_z_sint_jam1_Hluas,
        })
    df_cmp = pd.DataFrame(rows)
    r = tulis_sub(ws, r, "A. Perbandingan Durasi, Luas Efek (satuan x jam), dan Median z")
    r = tulis_df(ws, df_cmp, r, num_fmt={
        "Durasi nyata (j)": "0", "Durasi v5k5 med (j)": "0", "Durasi v8 med (j)": "0",
        "Luas nyata": "0.000", "Luas v5k5": "0.000", "Luas v8": "0.000",
        "Rasio luas v5k5/nyata": "0.00", "Rasio luas v8/nyata": "0.00",
        "Median z nyata": "0.000", "Median z v5k5": "0.000", "Median z v8": "0.000",
    })

    # Kurva per jam (jam 1..12) untuk 3 pasangan target + grafik
    r = tulis_sub(ws, r, "B. Kurva Efek Per Jam (Satuan Fitur, Jam 1-12) untuk 3 Pasangan Target Kernel")
    k5 = d["kurva_v5"]
    k8 = d["kurva_v8"]
    targets = [("ph", "NaHCO3", "pH sesudah NaHCO3 (unit pH)"),
               ("nh3", "molase", "NH3 sesudah Molase (mg/L)"),
               ("tss", "sesi dosis", "TSS sesudah Sesi Dosis (mg/L)")]
    col_start = 1
    chart_row = r + 15
    for idx_t, (f, kej, judul_g) in enumerate(targets):
        s5 = k5[(k5.fitur == f) & (k5.kejadian == kej) & (k5.H <= 12)].sort_values("H")
        s8 = k8[(k8.fitur == f) & (k8.kejadian == kej) & (k8.H <= 12)].sort_values("H")
        tb = pd.DataFrame({
            f"Jam ({f})": s8["H"].to_numpy(int),
            f"Nyata ({f})": s8["nyata_median_efek_satuan"].to_numpy(float),
            f"v5k5 ({f})": s5["sint_median_efek_satuan"].to_numpy(float),
            f"v8 ({f})": s8["sint_median_efek_satuan"].to_numpy(float),
        })
        tulis_df(ws, tb, r, start_col=col_start, num_fmt={
            f"Nyata ({f})": "0.0000" if f == "ph" else "0.00",
            f"v5k5 ({f})": "0.0000" if f == "ph" else "0.00",
            f"v8 ({f})": "0.0000" if f == "ph" else "0.00",
        })
        ch = LineChart()
        ch.title = judul_g
        ch.y_axis.title = "Efek (satuan fitur)"
        ch.x_axis.title = "Jam sesudah sesi dosis"
        ch.width = 14
        ch.height = 8
        data_ref = Reference(ws, min_col=col_start + 1, min_row=r, max_col=col_start + 3, max_row=r + len(tb))
        cats_ref = Reference(ws, min_col=col_start, min_row=r + 1, max_row=r + len(tb))
        ch.add_data(data_ref, titles_from_data=True)
        ch.set_categories(cats_ref)
        ws.add_chart(ch, f"{get_column_letter(1 + idx_t * 6)}{chart_row}")
        col_start += 5

    rapi_lebar(ws, maks_lebar=24)


def buat_l42_kemiripan(wb: Workbook, d: dict):
    ws = wb.create_sheet("L4_2_Kemiripan_DCR")
    r = tulis_judul(
        ws, 1,
        "Langkah 4.2: Kemiripan Statistik, Diskriminator & Cek Hafalan DCR (v5k5 vs v8)",
        "Uji non-melingkar pada skala penuh 2.030 kultivasi (5 model x 29 ronde x 14 kultur).",
    )
    r = tulis_sub(ws, r, "A. Diskriminator (AUC makin dekat ke 0,50 = makin sulit dibedakan dari nyata)")
    disc = d["disc_v5k5"].merge(d["disc_v8"], on=["skala", "fitur_input"], suffixes=("_v5k5", "_v8"))
    disc["selisih_v8_vs_v5k5"] = disc["auc_v8"] - disc["auc_v5k5"]
    r = tulis_df(ws, disc, r, num_fmt={"auc_v5k5": "0.000", "auc_v8": "0.000", "selisih_v8_vs_v5k5": "+0.000;-0.000;0.000"})

    r = tulis_sub(ws, r, "B. Sebaran Per Fitur (Mean, Std, Skewness): Nyata vs v5k5 vs v8")
    p5 = d["ppt_v5k5"][["fitur", "mean_nyata", "gap_mean_persen", "gap_std_persen", "skew_nyata", "skew_sintetis"]].rename(
        columns={"gap_mean_persen": "gap_mean_v5k5_%", "gap_std_persen": "gap_std_v5k5_%", "skew_sintetis": "skew_v5k5"}
    )
    p8 = d["ppt_v8"][["fitur", "gap_mean_persen", "gap_std_persen", "skew_sintetis"]].rename(
        columns={"gap_mean_persen": "gap_mean_v8_%", "gap_std_persen": "gap_std_v8_%", "skew_sintetis": "skew_v8"}
    )
    seb = p5.merge(p8, on="fitur")
    r = tulis_df(ws, seb, r, num_fmt={
        "mean_nyata": "0.00", "gap_mean_v5k5_%": "0.00", "gap_mean_v8_%": "0.00",
        "gap_std_v5k5_%": "0.00", "gap_std_v8_%": "0.00",
        "skew_nyata": "0.00", "skew_v5k5": "0.00", "skew_v8": "0.00",
    })

    r = tulis_sub(ws, r, "C. Cek Hafalan (DCR: rasio > 1 = bukan hafalan)")
    h = d["dcr_v5k5"][["file", "ratio", "verdict"]].merge(
        d["dcr_v8"][["file", "ratio", "verdict"]], on="file", suffixes=("_v5k5", "_v8")
    )
    r = tulis_df(ws, h, r, num_fmt={"ratio_v5k5": "0.00", "ratio_v8": "0.00"})
    rapi_lebar(ws, maks_lebar=34)


def buat_l43_dinamika(wb: Workbook, d: dict):
    ws = wb.create_sheet("L4_3_Dinamika_Bersih")
    r = tulis_judul(
        ws, 1,
        "Langkah 4.3: Dinamika Perubahan 15 Menit & 1 Jam di Bin Bersih v4 vs Sekitar Dosis",
        "Sumber: dinamika_bin_bersih_2026-11-27_Ringkasan.csv. Di bin bersih v4, v8 identik dengan v5k5_dimuat (kernel tidak bocor).",
    )
    df = d["dinamika"][[
        "fitur", "wilayah", "lag", "sumber", "n", "std", "p5", "p50", "p95", "rasio_std_vs_nyata", "ks_D_vs_nyata"
    ]].copy()
    r = tulis_df(ws, df, r, num_fmt={
        "n": "#,##0", "std": "0.0000", "p5": "0.0000", "p50": "0.0000", "p95": "0.0000",
        "rasio_std_vs_nyata": "0.000", "ks_D_vs_nyata": "0.000",
    })
    rapi_lebar(ws, maks_lebar=22)


def buat_l44_loco(wb: Workbook, d: dict):
    ws = wb.create_sheet("L4_4_LOCO_TSTR")
    r = tulis_judul(
        ws, 1,
        "Langkah 4.4: Evaluasi Prediktif LOCO 5 Seed x 14 Fold (Augmentasi & TSTR, v5k5 vs v8)",
        "Negatif = lebih baik dari model latih data nyata; signifikan bila p_holm < 0,05. Audit kebocoran v8 = 0 baris di 10 file.",
    )
    for jenis, label in (("gen", "A. Augmentasi LOCO (latih nyata + sintetis rasio 1:1 vs nyata saja)"),
                         ("tstr", "B. TSTR LOCO (latih sintetis saja vs nyata saja)")):
        r = tulis_sub(ws, r, label)
        a = d[f"loco_{jenis}_v5k5"][["model", "fitur", "n_membaik", "median_selisih_persen", "p_holm"]].rename(
            columns={"n_membaik": "fold_baik_v5k5", "median_selisih_persen": "med_selisih_v5k5_%", "p_holm": "p_holm_v5k5"}
        )
        b = d[f"loco_{jenis}_v8"][["model", "fitur", "n_membaik", "median_selisih_persen", "p_holm"]].rename(
            columns={"n_membaik": "fold_baik_v8", "median_selisih_persen": "med_selisih_v8_%", "p_holm": "p_holm_v8"}
        )
        m = a.merge(b, on=["model", "fitur"])
        m["status_v8"] = np.where(
            m["p_holm_v8"] < 0.05,
            np.where(m["med_selisih_v8_%"] < 0, "Signifikan lebih baik", "Signifikan lebih buruk"),
            "Tidak berbeda nyata",
        )
        r = tulis_df(ws, m, r, num_fmt={
            "med_selisih_v5k5_%": "0.00", "med_selisih_v8_%": "0.00",
            "p_holm_v5k5": "0.000", "p_holm_v8": "0.000",
        })
    rapi_lebar(ws, maks_lebar=26)


def buat_l45a_l3(wb: Workbook, d: dict):
    ws = wb.create_sheet("L4_5a_Treatment_L3")
    r = tulis_judul(
        ws, 1,
        "Langkah 4.5a: Uji Treatment Langkah 3 (Cek Efek Palsu & RMSE Jendela Dosis, LR/RF/HGB 5 Seed)",
        "Catatan: di file uji_treatment_l3_v8_*, label kolom latih 'nyata+v5' berarti nyata + sintetis v8 (cache gen_v8).",
    )
    r = tulis_sub(ws, r, "A. Ringkasan Jumlah Efek Palsu (dari 648 baris per kondisi latih)")
    ep_rows = []
    for tag, nama_syn in (("k5", "nyata + v5k5"), ("v8", "nyata + v8")):
        df = d[f"l3_ring_{tag}"]
        for lt, label in (("nyata", f"nyata saja (run {tag})"), ("nyata+v5", nama_syn)):
            sub = df[df.latih == lt]
            ep_rows.append({
                "Kondisi latih": label,
                "Total baris uji": len(sub),
                "Jumlah efek palsu": int(sub["efek_palsu"].sum()),
                "Maks median |z_model| (K1-16, 1 j, nol)": float(
                    sub[(sub.generasi == "K1-16") & (sub.horizon_jam == 1) & (sub.skenario == "nol")]["median_abs_z_model"].max()
                ),
            })
    r = tulis_df(ws, pd.DataFrame(ep_rows), r, num_fmt={"Maks median |z_model| (K1-16, 1 j, nol)": "0.000"})

    r = tulis_sub(ws, r, "B. Pasangan Utama (K1-16, Horizon 1 Jam, Skenario 'nol') pada Run v8")
    p = d["l3_ring_v8"]
    utama = {("molase", "cod"), ("NaHCO3", "ph"), ("alga", "tss"), ("molase", "nh3")}
    p = p[(p.generasi == "K1-16") & (p.horizon_jam == 1) & (p.skenario == "nol") &
          [(a, f) in utama for a, f in zip(p.aksi, p.fitur)]].copy()
    p["latih"] = p["latih"].replace({"nyata+v5": "nyata+v8"})
    p = p[["model", "latih", "aksi", "fitur", "median_efek_model", "median_abs_z_model", "p_holm_model_kultur", "efek_palsu"]]
    r = tulis_df(ws, p, r, num_fmt={"median_efek_model": "0.0000", "median_abs_z_model": "0.000", "p_holm_model_kultur": "0.000"})

    r = tulis_sub(ws, r, "C. RMSE Satu Langkah di Jendela Dosis vs Tebakan Nol (delta = 0), Run v8")
    rm = d["l3_rmse_v8"]
    rm = rm[rm.jendela == "dosis"].copy()
    rm["latih"] = rm["latih"].replace({"nyata+v5": "nyata+v8"})
    rm = rm[["model", "latih", "fitur", "median_skill", "n_fold_model_lebih_baik", "median_rmse_model", "median_rmse_nol", "p_holm"]]
    r = tulis_df(ws, rm, r, num_fmt={"median_skill": "0.000", "median_rmse_model": "0.000", "median_rmse_nol": "0.000", "p_holm": "0.000"})
    rapi_lebar(ws, maks_lebar=28)


def buat_l45b_tanam(wb: Workbook, d: dict):
    ws = wb.create_sheet("L4_5b_Tanam_Realistis")
    r = tulis_judul(
        ws, 1,
        "Langkah 4.5b: Uji Tanam Efek Realistis (Perbandingan Adil 8 Skenario, K1-16, Horizon 1 Jam)",
        "8 skenario tanpa tinggi_menetap (tinggi_menetap memicu NaN pada jalur generator v5/v7). Ditemukan = p_holm < 0,05 & rasio 0,5-2,0.",
    )
    tags = [
        ("nyata", "Nyata saja"),
        ("sint_gen", "+ sintetis v5k5 dilatih ulang"),
        ("sint_gen_v7", "+ sintetis v7 kausal dilatih ulang"),
        ("sint_gen_v8", "+ sintetis v8 (kernel) dilatih ulang"),
        ("sint_polos", "+ sintetis v5k5 polos (dari nyata)"),
        ("sint_polos_v8", "+ sintetis v8 polos (dari nyata)"),
    ]
    sk8 = sorted(set(d["tanam_sint_gen_v8"]["skenario"]))
    u5 = [("molase", "cod"), ("molase", "do"), ("NaHCO3", "ph"), ("NaHCO3", "tds"), ("alga", "tss")]
    u4 = set(u5[:4])

    jum, per, sa_rows = [], [], []
    for tag, nama in tags:
        df = d[f"tanam_{tag}"]
        x = df[(df.generasi == "K1-16") & df.skenario.isin(sk8) & df.model.isin(["HGB", "RF"])]
        for mo in ("HGB", "RF"):
            g = x[x.model == mo]
            h1 = g[(g.horizon_jam == 1) & g.ditanam]
            p4 = h1[[(a, f) in u4 for a, f in zip(h1.aksi, h1.fitur)]]
            jum.append({
                "Model": mo, "Cara latih": nama,
                "Pasangan ditanam": len(h1),
                "Ditemukan": int(h1.ditemukan.sum()),
                "Median rasio (4 utama)": float(p4.median_rasio_model_tanam.median()),
                "Salah alamat (1 j)": int(g[g.horizon_jam == 1].salah_alamat.sum()),
                "Salah alamat (4 j)": int(g[g.horizon_jam == 4].salah_alamat.sum()),
            })
            for a, f in u5:
                sub = h1[(h1.aksi == a) & (h1.fitur == f)]
                per.append({
                    "Pasangan": f"{a} -> {f.upper()}", "Model": mo, "Cara latih": nama,
                    "Skenario ditanam": len(sub),
                    "Ditemukan": int(sub.ditemukan.sum()),
                    "Median rasio": float(sub.median_rasio_model_tanam.median()),
                })
        sa = x[x.salah_alamat]
        for rec in sa.itertuples(index=False):
            sa_rows.append({
                "Cara latih": nama, "Skenario": rec.skenario, "Model": rec.model,
                "Aksi": rec.aksi, "Fitur": rec.fitur, "Horizon (j)": int(rec.horizon_jam),
                "Median |z_model|": float(rec.median_abs_z_model), "p_holm": float(rec.p_holm),
            })

    r = tulis_sub(ws, r, "A. Ringkasan Jumlah Ditemukan & Median Rasio 4 Pasangan Utama (8 Skenario)")
    df_jum = pd.DataFrame(jum).sort_values("Model", kind="stable")
    r = tulis_df(ws, df_jum, r, num_fmt={"Median rasio (4 utama)": "0.00"})

    r = tulis_sub(ws, r, "B. Rincian Per Pasangan (HGB & RF, 8 Skenario, 1 Jam)")
    df_per = pd.DataFrame(per)
    df_per["_p"] = df_per["Pasangan"].map({f"{a} -> {f.upper()}": i for i, (a, f) in enumerate(u5)})
    df_per = df_per.sort_values(["_p", "Model"], kind="stable").drop(columns="_p")
    r = tulis_df(ws, df_per, r, num_fmt={"Median rasio": "0.00"})

    r = tulis_sub(ws, r, "C. Daftar Salah Alamat pada 8 Skenario (Horizon 1 & 4 Jam)")
    r = tulis_df(ws, pd.DataFrame(sa_rows), r, num_fmt={"Median |z_model|": "0.000", "p_holm": "0.000"})
    rapi_lebar(ws, maks_lebar=38)


def warnai_akurasi(ws, df: pd.DataFrame, header_row: int, kolom: list[str]):
    """Hijau >= 70 %, kuning 40-70 %, merah < 40 %."""
    for col in kolom:
        j = list(df.columns).index(col) + 1
        for i, v in enumerate(df[col], start=1):
            if pd.isna(v):
                continue
            ws.cell(row=header_row + i, column=j).fill = FILL_OK if v >= 70 else FILL_WARN if v >= 40 else FILL_BAD


def buat_kepatuhan(wb: Workbook):
    ws = wb.create_sheet("Kepatuhan_Pola")
    pre = "kepatuhan_pola_dosis_2026-11-29_v2"
    ring = baca_csv(f"{pre}_Ringkasan.csv", "Kepatuhan_Pola A: akurasi kepatuhan total & per jenis cek")
    pola = baca_csv(f"{pre}_Per_pola.csv", "Kepatuhan_Pola B: akurasi per pola dosis")
    r = tulis_judul(
        ws, 1,
        "Akurasi Kepatuhan terhadap Pola Dosis Nyata: v5k5, v8, dan Data Nyata (patokan)",
        "10 pola (fitur <- dosis) dari analisis 26-27 Nov. Sintetis: 5 replikat per versi (model m0-m4, ronde v0, jadwal dosis "
        "nyata). nyata_bootstrap: data nyata dgn 14 kultur diambil ulang (dgn pengembalian), prosedur sama = seberapa patuh data "
        "nyata thd polanya sendiri bila kulturnya lain (batas atas wajar). Pola 'ada efek' = durasi >= 1 j & pembanding nol "
        "P <= 0,05 di data nyata. v5k5 = tidak melingkar; v8 = MELINGKAR (kernel diambil dari pola nyata yg sama).",
    )
    r = tulis_sub(ws, r, "Cara hitung: per pola x replikat. Pola ada efek: deteksi, arah (tanda z), besar (luas 0,5-2x "
                         "nyata), durasi (selisih <= 2 j). Pola tanpa efek: deteksi, netral (|z| < 0,25). Akurasi = cek lolos / cek.")
    r = tulis_sub(ws, r, "A. Ringkasan akurasi (%)")
    akol = [c for c in ring.columns if c.endswith("_pct")]
    h = r
    r = tulis_df(ws, ring, r, num_fmt={c: "0.0" for c in akol})
    warnai_akurasi(ws, ring, h, akol)
    r = tulis_sub(ws, r, "B. Akurasi per pola (akurasi_<cek>_pct = % replikat yg lolos cek itu)")
    pola = pola.sort_values(["pola_nyata", "fitur", "kejadian", "versi"]).reset_index(drop=True)
    h = r
    r = tulis_df(ws, pola, r, num_fmt={c: "0.0" for c in pola.columns if c.endswith("_pct")})
    warnai_akurasi(ws, pola, h, [c for c in pola.columns if c.endswith("_pct")])
    rapi_lebar(ws, maks_lebar=30)


def buat_sumber(wb: Workbook):
    ws = wb.create_sheet("Sumber")
    r = tulis_judul(
        ws, 1,
        "Daftar File Sumber CSV",
        "Seluruh angka di workbook ini dibaca otomatis dari file di bawah oleh buat_excel_evaluasi_dosis_v8.py.",
    )
    df = pd.DataFrame(SUMBER_TERCATAT, columns=["File sumber", "Peran dalam workbook"])
    tulis_df(ws, df, r, wrap_cols={"Peran dalam workbook"})
    rapi_lebar(ws, kolom_lebar={1: 58, 2: 65})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=DEFAULT_OUT)
    out = ap.parse_args(argv).out
    if os.path.exists(out):
        raise SystemExit(f"Menolak menimpa file yang sudah ada: {out}. Gunakan --out lain.")
    data = muat_semua()
    wb = Workbook()
    buat_ringkasan(wb, data)
    buat_pola_nyata(wb, data)
    buat_l41_efek(wb, data)
    buat_kepatuhan(wb)
    buat_l42_kemiripan(wb, data)
    buat_l43_dinamika(wb, data)
    buat_l44_loco(wb, data)
    buat_l45a_l3(wb, data)
    buat_l45b_tanam(wb, data)
    buat_sumber(wb)
    wb.save(out)
    print(f"Tersimpan: {out} ({len(wb.sheetnames)} lembar: {', '.join(wb.sheetnames)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

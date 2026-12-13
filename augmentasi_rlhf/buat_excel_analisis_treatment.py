"""Excel analisis treatment (21 Nov 2026): contoh data 5 detik di sekitar 3 dosis besar, dikutip langsung dari
`Data Kultivasi Mikroalga K1-16/per_kultivasi/Kxx/Kxx_sensor_5detik.csv`, dibandingkan dengan harapan neraca massa.

Harapan (hanya pencampuran, tanpa reaksi):
  NH3  : sebelum x V / (V + v_total)                 (cairan dosis dianggap bebas NH3; hanya butuh volume)
  COD  : (sebelum x V + v_molase x C_MOL) / (V + v_total)
  V = 3000 mL (jawaban tim 28 Okt) dan 2500 mL (isi awal, jawaban tim 5 Nov); C_MOL = 5000 mg/L (jawaban tim 28 Okt).
Sebelum = median -10 mnt .. -5 dtk dari baris pompa pertama; sesudah = median +5 .. +30 mnt dari baris pompa terakhir.
Rentang normal = maks - min sensor dalam 1 jam sebelum dosis (naik-turun tanpa dosis).
Lembar Semua_dosis_besar disalin dari outputs/cek_5detik_2026-11-19_Respons_ringkasan.csv (analisis_5detik.py).

Jalankan dari augmentasi_rlhf/:  python buat_excel_analisis_treatment.py
"""
import os
import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analisis_5detik import POMPA, SENSOR, baca  # noqa: E402
from uji_treatment import C_MOL  # noqa: E402
from jalur_excel import jalur_excel

OUT = jalur_excel(os.path.join("outputs", "analisis_treatment_2026-11-21.xlsx"))
RINGKAS_5S = os.path.join("outputs", "cek_5detik_2026-11-19_Respons_ringkasan.csv")
CONTOH = [(1, "2025-08-26 16:20:00"), (10, "2026-04-16 11:34:40"), (9, "2026-03-09 09:38:45")]
VOLUME = {"V3000": 3000.0, "V2500": 2500.0}
CEK = ["nh3", "cod", "tds", "ph", "do"]
JENDELA_POMPA = pd.Timedelta("25min")   # baris pompa sejak t0 yang dihitung satu kejadian
KIRI, KANAN = pd.Timedelta("60min"), pd.Timedelta("4h")
HARI_BANDING = 7                        # pembanding: jam yg sama, hari -7..+7
TEBAL = Font(bold=True)
ISI = PatternFill("solid", fgColor="DDEBF7")


def kejadian(k, t0):
    d = baca(k).set_index("timestamp")
    t0 = pd.Timestamp(t0)
    p = d.loc[t0: t0 + JENDELA_POMPA, list(POMPA.values())]
    p = p[(p > 0).any(axis=1)]
    return d, p


def harapan_seri(w, p, v0, col_nh3, col_cod, pre_nh3, pre_cod):
    """harapan NH3/COD per baris: tetap 'sebelum' sampai pompa, lalu dicampur bertahap tiap baris pompa."""
    v, nh3, cod = v0, pre_nh3, pre_cod
    out_n, out_c = [], []
    pom = p.reindex(w.index).fillna(0.0)
    for _, r in pom.iterrows():
        tot = r.sum()
        if tot > 0:
            mol = r[POMPA["molase"]]
            nh3 = nh3 * v / (v + tot)
            cod = (cod * v + mol * C_MOL) / (v + tot)
            v += tot
        out_n.append(nh3)
        out_c.append(cod)
    return np.array(out_n), np.array(out_c)


def perubahan(d, t_a, t_b):
    """median +5..+30 mnt sesudah t_b dikurangi median -10 mnt..-5 dtk sebelum t_a (sama dgn Ringkasan)."""
    pre = d.loc[t_a - pd.Timedelta("10min"): t_a - pd.Timedelta("5s")]
    post = d.loc[t_b + pd.Timedelta("5min"): t_b + pd.Timedelta("30min")]
    if len(pre) < 20 or len(post) < 50:     # data bolong
        return None
    return {f: post[SENSOR[f]].median() - pre[SENSOR[f]].median() for f in CEK}


def banding_hari_lain(k, d, t_a, t_b):
    """perubahan saat dosis vs jam yg sama di hari -7..+7 tanpa pompa +-1 jam (data vs data, tanpa harapan)."""
    pom = d[list(POMPA.values())].sum(axis=1)
    tp = pom[pom > 0].index
    dosis = perubahan(d, t_a, t_b)
    hari = []
    for h in [*range(-HARI_BANDING, 0), *range(1, HARI_BANDING + 1)]:
        a, b = t_a + pd.Timedelta(days=h), t_b + pd.Timedelta(days=h)
        if ((tp > a - pd.Timedelta("1h")) & (tp < b + pd.Timedelta("1h"))).any():
            continue
        u = perubahan(d, a, b)
        if u:
            hari.append({"kultur": f"K{k}", "hari_relatif": h, "waktu": a, **u})
    c = pd.DataFrame(hari)
    ring = []
    for f in CEK:
        x, v = c[f], dosis[f]
        ring.append({"kultur": f"K{k}", "waktu_dosis": t_a, "sensor": f, "perubahan_saat_dosis": v,
                     "n_hari_pembanding": len(c), "pembanding_min": x.min(), "pembanding_median": x.median(),
                     "pembanding_maks": x.max(), "n_hari_abs_lebih_besar_atau_sama": int((x.abs() >= abs(v)).sum()),
                     "dosis_di_luar_rentang_pembanding": bool(v < x.min() or v > x.max())})
    return pd.DataFrame(ring), c


def tulis_df(ws, df, r0=1):
    for i, row in enumerate(dataframe_to_rows(df, index=False, header=True)):
        for j, x in enumerate(row):
            c = ws.cell(r0 + i, j + 1, None if (isinstance(x, float) and np.isnan(x)) else x)
            if i == 0:
                c.font, c.fill = TEBAL, ISI
    for j, col in enumerate(df.columns):
        ws.column_dimensions[ws.cell(1, j + 1).column_letter].width = max(10, min(40, len(str(col)) + 2))


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} sudah ada; tidak ditimpa.")
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Penjelasan"
    ringkas, lembar, bd_ring, bd_hari = [], [], [], []
    for k, t0 in CONTOH:
        d, p = kejadian(k, t0)
        t_awal, t_akhir = p.index.min(), p.index.max()
        r_, h_ = banding_hari_lain(k, d, t_awal, t_akhir)
        bd_ring.append(r_)
        bd_hari.append(h_)
        pre = d.loc[t_awal - pd.Timedelta("10min"): t_awal - pd.Timedelta("5s")]
        post = d.loc[t_akhir + pd.Timedelta("5min"): t_akhir + pd.Timedelta("30min")]
        jam = d.loc[t_awal - KIRI: t_awal - pd.Timedelta("5s")]
        v = {n: p[c].sum() for n, c in POMPA.items()}
        vt = sum(v.values())
        for f in CEK:
            col = SENSOR[f]
            a, b = pre[col].median(), post[col].median()
            row = {"kultur": f"K{k}", "waktu_dosis_pertama": t_awal, "waktu_dosis_terakhir": t_akhir,
                   "n_baris_pompa": len(p), "v_NaHCO3_mL": v["NaHCO3"], "v_molase_mL": v["molase"],
                   "v_alga_mL": v["alga"], "v_total_mL": vt, "sensor": f, "sebelum_median": a,
                   "sesudah_median": b, "perubahan": b - a,
                   "rentang_normal_1jam_sebelum": jam[col].max() - jam[col].min()}
            for nama, V in VOLUME.items():
                if f == "nh3":
                    h = a * V / (V + vt)
                elif f == "cod":
                    h = (a * V + v["molase"] * C_MOL) / (V + vt)
                else:
                    h = np.nan
                row[f"harapan_{nama}"] = h
                row[f"perubahan_harapan_{nama}"] = h - a
            row["teramati_per_harapan_V3000"] = (b - a) / (row["harapan_V3000"] - a) if f in ("nh3", "cod") else np.nan
            ringkas.append(row)

        w = d.loc[t_awal - KIRI: t_akhir + KANAN].copy()
        hn, hc = harapan_seri(w, p, VOLUME["V3000"], SENSOR["nh3"], SENSOR["cod"],
                              pre[SENSOR["nh3"]].median(), pre[SENSOR["cod"]].median())
        w["nh3_harapan_V3000"], w["cod_harapan_V3000"] = hn, hc
        w["menit_dari_dosis"] = (w.index - t_awal) / pd.Timedelta("1min")
        kol = ["menit_dari_dosis", *POMPA.values(), SENSOR["nh3"], "nh3_harapan_V3000", SENSOR["cod"],
               "cod_harapan_V3000", SENSOR["tds"], SENSOR["ph"], SENSOR["do"], SENSOR["kekeruhan"], SENSOR["tss"]]
        w = w[kol].reset_index()
        lembar.append((f"K{k}_{t_awal:%Y-%m-%d}", w))

    rk = pd.DataFrame(ringkas)
    ws = wb.create_sheet("Ringkasan_3_contoh")
    tulis_df(ws, rk.round(3))
    br, bh = pd.concat(bd_ring, ignore_index=True), pd.concat(bd_hari, ignore_index=True)
    ws = wb.create_sheet("Banding_hari_lain")
    tulis_df(ws, br.round(3))
    r0 = len(br) + 4
    ws.cell(r0 - 1, 1, "Perubahan per hari pembanding (jam yg sama, tanpa pompa +-1 jam):").font = TEBAL
    tulis_df(ws, bh.round(3), r0)
    for nama, w in lembar:
        ws = wb.create_sheet(nama)
        tulis_df(ws, w.round(3))
        ws.freeze_panes = "B2"
        n = len(w) + 1
        cols = list(w.columns)
        for judul, a, b, pos in [("NH3 (mg/L): data vs harapan pengenceran", SENSOR["nh3"], "nh3_harapan_V3000", "P2"),
                                 ("COD (mg/L): data vs harapan neraca massa", SENSOR["cod"], "cod_harapan_V3000", "P22")]:
            ch = LineChart()
            ch.title, ch.height, ch.width = judul, 9, 22
            ch.x_axis.title, ch.y_axis.title = "menit dari dosis pertama", judul.split(":")[0]
            for c in (a, b):
                j = cols.index(c) + 1
                ch.add_data(Reference(ws, min_col=j, min_row=1, max_row=n), titles_from_data=True)
            ch.set_categories(Reference(ws, min_col=cols.index("menit_dari_dosis") + 1, min_row=2, max_row=n))
            ch.x_axis.tickLblSkip = 120
            for s in ch.series:
                s.smooth = False
                s.graphicalProperties.line.width = 15000
            ws.add_chart(ch, pos)

    semua = pd.read_csv(RINGKAS_5S)
    ws = wb.create_sheet("Semua_dosis_kultur")
    tulis_df(ws, semua.round(4))

    # Penjelasan: angka diambil dari tabel di atas
    def g(k, f, c):
        return rk[(rk.kultur == k) & (rk.sensor == f)][c].iloc[0]
    n_uji, n_nyata = len(semua), int(semua.nyata.sum())
    teks = [
        ("Analisis treatment: apakah dosis terlihat di data sensor 5 detik?", True),
        ("", False),
        ("Sumber: Data Kultivasi Mikroalga K1-16/per_kultivasi/Kxx/Kxx_sensor_5detik.csv (nilai dikutip apa adanya).", False),
        (f"Asumsi harapan: volume reaktor 3000 mL (tim, 28 Okt) atau 2500 mL (isi awal, tim 5 Nov); COD molase {C_MOL:.0f} mg/L (tim, 28 Okt).", False),
        ("Harapan hanya pencampuran (tanpa reaksi). NH3: cairan dosis dianggap bebas NH3, jadi hanya butuh volume.", False),
        ("", False),
        ("Temuan dari 3 contoh dosis besar:", True),
    ]
    for k in ("K1", "K10", "K9"):
        vt = g(k, "nh3", "v_total_mL")
        teks.append((f"- {k} {g(k, 'nh3', 'waktu_dosis_pertama'):%d %b %Y %H:%M}, total {vt:.0f} mL "
                     f"({g(k, 'nh3', 'n_baris_pompa')} baris pompa): NH3 {g(k, 'nh3', 'sebelum_median'):.1f} -> "
                     f"{g(k, 'nh3', 'sesudah_median'):.1f} (harapan {g(k, 'nh3', 'harapan_V3000'):.1f}); COD "
                     f"{g(k, 'cod', 'sebelum_median'):.1f} -> {g(k, 'cod', 'sesudah_median'):.1f} (harapan "
                     f"{g(k, 'cod', 'harapan_V3000'):.1f}); rentang NH3 normal 1 jam sebelum dosis "
                     f"{g(k, 'nh3', 'rentang_normal_1jam_sebelum'):.1f}.", False))
    teks += [
        ("", False),
        ("Perbandingan data vs data, tanpa harapan (lembar Banding_hari_lain):", True),
        ("Perubahan saat dosis (median +5..+30 mnt sesudah - median 10 mnt sebelum) dibandingkan dgn perubahan yg sama "
         f"di jam yg sama pada hari -{HARI_BANDING}..+{HARI_BANDING} tanpa pompa menyala +-1 jam.", False),
        (f"- {int(br.dosis_di_luar_rentang_pembanding.sum())} dari {len(br)} pasangan contoh x sensor berada di luar "
         "rentang hari pembanding: " + ", ".join(f"{r.kultur} {r.sensor} ({r.perubahan_saat_dosis:+.2f}; "
                                                 f"{r.n_hari_pembanding} hari pembanding)"
                                                 for r in br[br.dosis_di_luar_rentang_pembanding].itertuples()) + ".",
         False),
        ("- K9 NH3: turun mendadak SEBELUM pompa (lihat lembar K9: -30 mnt vs -10 mnt), lalu kembali; bukan efek dosis.",
         False),
        ("- K10: pompa menyala tiap 2-3 jam, jadi hari pembanding sedikit; bukti lemah.", False),
        ("", False),
        ("Tiga bentuk 'tidak terlihat':", True),
        ("1. Datar total (K1): nilai di -5 dtk, 0, +5 dtk, +10 dtk identik; tanda data dihaluskan/diinterpolasi.", False),
        ("2. Bergerak tapi sama seperti biasa (K10): naik-turun sesudah dosis sebesar naik-turun sebelum dosis.", False),
        ("3. Tenggelam di noise (K9, NH3): lompatan sensor tanpa dosis jauh lebih besar dari efek pengenceran.", False),
        ("", False),
        (f"Semua dosis di 14 kultur (lembar Semua_dosis_kultur): {n_nyata} dari {n_uji} uji (aksi x sensor x jendela) "
         "nyata setelah koreksi Holm.", False),
        ("", False),
        ("Cara membaca lembar per contoh (K1_..., K10_..., K9_...):", True),
        ("- Baris = data 5 detik dari 60 menit sebelum dosis pertama sampai 4 jam sesudah dosis terakhir.", False),
        ("- Kolom Pump* = mL yang tercatat log pompa pada baris itu.", False),
        ("- nh3_harapan_V3000 / cod_harapan_V3000 = nilai yang seharusnya bila volume pompa benar (dicampur tiap baris pompa).", False),
        ("- Grafik: garis data vs garis harapan. Bila dosis tercatat benar, garis data seharusnya ikut turun/naik seperti garis harapan.", False),
        ("", False),
        ("Dibuat oleh augmentasi_rlhf/buat_excel_analisis_treatment.py (21 Nov 2026).", False),
    ]
    for i, (t, b) in enumerate(teks, 1):
        c = ws0.cell(i, 1, t)
        c.font = Font(bold=b, size=13 if i == 1 else 11)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws0.column_dimensions["A"].width = 140
    wb.save(OUT)
    print("tersimpan", OUT)
    print(rk[["kultur", "sensor", "v_total_mL", "sebelum_median", "sesudah_median", "harapan_V3000", "harapan_V2500",
              "rentang_normal_1jam_sebelum", "teramati_per_harapan_V3000"]].round(3).to_string(index=False))
    print(f"semua dosis: {n_nyata}/{n_uji} nyata")


if __name__ == "__main__":
    main()

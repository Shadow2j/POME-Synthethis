"""Excel evaluasi uji tanam efek REALISTIS + uji kepekaan (18 Nov 2026).

Semua angka dibaca dari outputs/uji_tanam_realistis_2026-11-18_<tag>_ringkasan.csv (keluaran uji_tanam_realistis.py),
tidak diketik tangan. Tag yg filenya tidak ada dilewati (dicatat di lembar Penjelasan). Menolak menimpa.
    python buat_excel_tanam_realistis.py [--tag nyata pets_nyata sint_polos sint_gen] [--out ...xlsx]
"""
import argparse
import os
import sys

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from uji_tanam_realistis import PRE0, SKENARIO
from jalur_excel import jalur_excel

CARA = {"nyata": "Nyata saja", "pets_nyata": "Nyata saja", "sint_polos": "+ sintetis v5k5 lama (tanpa efek)",
        "sint_gen": "+ sintetis generator v5k5 dilatih ulang dari data tertanam",
        "sint_gen_v7": "+ sintetis generator v7 kausal dilatih ulang dari data tertanam"}
UTAMA = [("molase", "cod"), ("molase", "do"), ("NaHCO3", "ph"), ("NaHCO3", "tds"), ("alga", "tss")]
URUT_MODEL = ["HGB", "RF", "PETS"]

PENJELASAN = [
    ("Tujuan", "Efek dosis yg meniru kimia (neraca massa, memudar, efek samping, pengenceran) DITANAM ke data nyata "
               "15 menit, lalu dicek apakah world model menemukannya kembali; jawaban benar diketahui (uji alat). "
               "Tahap 2: apakah sintetis dari generator yg dilatih ulang dari data tertanam ikut membawa efek."),
    ("Skenario", "tingkat_waktu-paruh. Tingkat (C_MOL mg/L, BETA pH, C_ALGA mg/L): rendah 5000/0,01/500, "
                 "sedang 15000/0,05/2000, tinggi 50000/0,2/8000. Waktu paruh: menetap / 12j / 2j. "
                 "Rumus lengkap: docstring uji_tanam_realistis.py."),
    ("z", "Efek / sd robust perubahan 15 menit fitur itu (data asli). median_z_tanam = besar efek yg ditanam."),
    ("Rasio", "Median (efek model / efek tanam) atas kejadian dgn |z_tanam| >= 0,1. 1 = tepat; < 1 = diremehkan."),
    ("Ditanam", "median |z_tanam| >= 0,25 (efek cukup besar utk dinilai)."),
    ("Ditemukan", "Ditanam, p_holm < 0,05 (Wilcoxon, unit = kultur, Holm per skenario x model x latih) DAN "
                  "0,5 <= rasio <= 2."),
    ("Salah alamat", "Pasangan tidak ditanami (median |z_tanam| < 0,1) tetapi p_holm < 0,05 dan median |z_model| >= 0,5."),
    ("Uji", "LOCO 14 kultur (K1,2,4-14,16). Rollout dari state nyata; fakta vs dosis dinolkan. Horizon 1 jam (utama) "
            "dan 4 jam. RF/HGB (sklearn), PETS (35 epoch, seed 0)."),
    ("Catatan tinggi_menetap", "DO tertanam tertahan 0 (K5 91 % waktu), jadi efek tanam molase -> DO tercatat 0 "
                               "(salah alamat HGB di sel itu = artefak skrip tanam). Generator v5k5 menghasilkan NaN "
                               "utk K5 di skenario ini, jadi sint_gen hanya 8 skenario."),
    ("Catatan alga", "Kebanyakan dosis alga kecil (median 4 mL) -> tambahan TSS di bawah noise, RF/HGB meramal 0, "
                     "rasio median ~0 walau dosis besar tertangkap."),
    ("Catatan volume", "Pengenceran memakai volume log pompa (K10 4,7 L -> faktor 0,21), padahal volume itu diragukan."),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", nargs="+", default=["nyata", "pets_nyata", "sint_polos", "sint_gen"])
    ap.add_argument("--out", default=jalur_excel(f"{PRE0}_evaluasi.xlsx"))
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"Menolak menimpa {a.out}")
    ada, hilang = [], []
    for t in a.tag:
        f = f"{PRE0}_{t}_ringkasan.csv"
        (ada if os.path.exists(f) else hilang).append(t)
    if not ada:
        raise SystemExit("Tidak ada ringkasan; jalankan uji_tanam_realistis.py dulu.")
    s = pd.concat([pd.read_csv(f"{PRE0}_{t}_ringkasan.csv").assign(tag=t) for t in ada], ignore_index=True)
    s["cara_latih"] = s.tag.map(CARA).fillna(s.tag)
    k1 = s[(s.generasi == "K1-16") & (s.horizon_jam == 1)]
    sk_urut = [x for x in SKENARIO if x in set(s.skenario)]

    # 1. Besar efek yg ditanam (median z_tanam) per skenario x pasangan
    u = k1[[(x, y) in UTAMA for x, y in zip(k1.aksi, k1.fitur)]].copy()
    u["Pasangan"] = u.aksi + " -> " + u.fitur.str.upper()
    z = (u[u.tag == ada[0]].pivot_table(index="Pasangan", columns="skenario", values="median_z_tanam", aggfunc="first")
         [sk_urut].reset_index())

    # 2. Rasio per pasangan x model x cara latih x skenario (+ penanda ditemukan di lembar terpisah)
    def pivot(val):
        p = u.pivot_table(index=["Pasangan", "model", "cara_latih"], columns="skenario", values=val, aggfunc="first")
        p = p.reindex(columns=sk_urut).reset_index()
        p["_m"] = p.model.map(lambda m: URUT_MODEL.index(m) if m in URUT_MODEL else 9)
        return p.sort_values(["Pasangan", "_m", "cara_latih"]).drop(columns="_m").rename(
            columns={"model": "Model", "cara_latih": "Cara latih"})
    rasio = pivot("median_rasio_model_tanam")
    u["status"] = u.ditemukan.map({True: "DITEMUKAN", False: "tidak"}).where(u.ditanam, "efek terlalu kecil")
    status = pivot("status")

    # 3. Jumlah ditemukan, pada skenario yg dimiliki SEMUA cara latih RF/HGB (adil)
    rh = k1[k1.model.isin(["RF", "HGB"])]
    sama = set.intersection(*[set(g.skenario) for _, g in rh.groupby("tag")]) if len(rh) else set()
    j = []
    for (mo, t), g in k1[k1.ditanam].groupby(["model", "tag"]):
        for nama, gg in (("semua skenario milik run ini", g), ("skenario yg sama (" + str(len(sama)) + ")",
                                                                g[g.skenario.isin(sama)])):
            ut = gg[[(x, y) in UTAMA[:4] for x, y in zip(gg.aksi, gg.fitur)]]
            j.append({"Model": mo, "Cara latih": CARA.get(t, t), "Cakupan": nama, "n skenario": gg.skenario.nunique(),
                      "Pasangan ditanam": len(gg), "Ditemukan": int(gg.ditemukan.sum()),
                      "Median rasio 4 pasangan utama": ut.median_rasio_model_tanam.median() if len(ut) else None,
                      "Salah alamat (1 jam)": int(k1[(k1.model == mo) & (k1.tag == t) & k1.skenario.isin(gg.skenario.unique())]
                                         .salah_alamat.sum())})
    jumlah = pd.DataFrame(j)

    # 4. Salah alamat (semua horizon, K1-16) + efek palsu terbesar
    sa = s[s.salah_alamat & (s.generasi == "K1-16")][["model", "cara_latih", "skenario", "aksi", "fitur", "horizon_jam",
                                                      "median_z_model", "median_abs_z_tanam", "p_holm"]]
    palsu = (k1[k1.median_abs_z_tanam < 0.1].groupby(["model", "cara_latih"])
             .agg(maks_median_abs_z_model=("median_abs_z_model", "max")).reset_index())

    pen = PENJELASAN + [("Sumber", "uji_tanam_realistis.py -> " + ", ".join(f"{PRE0}_{t}_ringkasan.csv" for t in ada)
                         + (f". Tidak ada (dilewati): {', '.join(hilang)}" if hilang else ""))]
    lembar = {"Penjelasan": pd.DataFrame(pen, columns=["Istilah", "Arti"]), "Jumlah_ditemukan": jumlah,
              "Besar_efek_tanam_z": z, "Rasio_1jam": rasio, "Status_1jam": status,
              "Salah_alamat": sa if len(sa) else pd.DataFrame({"Keterangan": ["tidak ada"]}),
              "Efek_palsu_tdk_ditanam": palsu, "Ringkasan_semua": s.drop(columns="tag")}
    tebal, isi = Font(bold=True), PatternFill("solid", fgColor="DDEBF7")
    hijau, merah = PatternFill("solid", fgColor="C6EFCE"), PatternFill("solid", fgColor="FFC7CE")
    with pd.ExcelWriter(a.out, engine="openpyxl") as xw:
        for nama, df in lembar.items():
            df.to_excel(xw, sheet_name=nama, index=False)
            ws = xw.sheets[nama]
            ws.freeze_panes = "A2"
            for c in ws[1]:
                c.font, c.fill = tebal, isi
                c.alignment = Alignment(wrap_text=True, vertical="top")
            for i, col in enumerate(df.columns, 1):
                lebar = max([len(str(col))] + [len(f"{v:.3f}" if isinstance(v, float) else str(v)) for v in df[col]])
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, lebar + 2), 110 if nama == "Penjelasan" else 40)
                if df[col].dtype.kind == "f":
                    for c in ws[get_column_letter(i)][1:]:
                        c.number_format = "0.00"
            if nama == "Penjelasan":
                for row in ws.iter_rows(min_row=2):
                    for c in row:
                        c.alignment = Alignment(wrap_text=True, vertical="top")
            if nama in ("Rasio_1jam", "Status_1jam"):
                for i, col in enumerate(df.columns, 1):
                    if col not in sk_urut:
                        continue
                    for r, c in enumerate(ws[get_column_letter(i)][1:]):
                        st = status.iloc[r][col]
                        if st == "DITEMUKAN":
                            c.fill = hijau
                        elif st == "tidak":
                            c.fill = merah
    print(f"Tersimpan {a.out}: " + ", ".join(f"{k} ({len(v)} baris)" for k, v in lembar.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Excel evaluasi uji tanam efek (17 Nov 2026): LR/RF/HGB + PETS, tiga cara latih.

Semua angka dibaca dari outputs/uji_tanam_efek_2026-11-17[_<tag>]_{ringkasan,kurva}.csv (keluaran uji_tanam_efek.py),
tidak diketik tangan. Menolak menimpa file yg sudah ada.
    python buat_excel_tanam_efek.py [--out outputs/uji_tanam_efek_2026-11-17_evaluasi.xlsx]
"""
import argparse
import os
import sys

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "uji_tanam_efek_2026-11-17")
# (tag file, kelompok model, cara latih)
SUMBER = [("", "ML", "nyata"), ("_sint_tanam", "ML", "sint_tanam"), ("_sint_polos", "ML", "sint_polos"),
          ("_pets", "PETS", "nyata"), ("_pets_sint_tanam", "PETS", "sint_tanam"), ("_pets_sint_polos", "PETS", "sint_polos")]
CARA = {"nyata": "Nyata saja", "sint_tanam": "+ sintetis ikut ditanami", "sint_polos": "+ sintetis tanpa efek"}
EFEK = {"NaHCO3": "NaHCO3 -> pH", "molase": "Molase -> COD", "alga": "Alga -> TSS"}
URUT_MODEL = ["RF", "HGB", "PETS", "LR"]

PENJELASAN = [
    ("Tujuan", "Efek dosis sengaja DITANAM ke data nyata 15 menit (semi-sintetis), lalu dicek apakah world model "
               "(LR/RF/HGB/PETS) menemukannya kembali. Jawaban benar diketahui, jadi ini menguji ALAT, bukan data."),
    ("Efek yang ditanam", "molase -> COD, NaHCO3 -> pH, alga -> TSS; lompatan menetap mulai 15 menit sesudah dosis. "
                          "Pasangan lain (mis. molase -> pH) tidak diberi efek."),
    ("m", "Besar efek = m x naik-turun normal 15 menit fitur itu x min(volume / volume median, 3). "
          "m = 0: tanpa efek (cek efek palsu). Nilai sd & volume median tercetak di _log.txt tiap run."),
    ("Rasio", "Efek yang ditemukan model / efek yang ditanam (median kejadian). 1 = tepat; < 1 = diremehkan."),
    ("Ditemukan", "Pasangan yang ditanami, p_holm < 0,05 (Wilcoxon, unit = kultur) DAN 0,5 <= rasio <= 2."),
    ("m terkecil ditemukan", "m paling kecil yang lolos 'ditemukan' (kosong = tidak pernah). Makin kecil makin peka."),
    ("Salah alamat", "Pasangan yang TIDAK ditanami tetapi model meramal efek: p_holm < 0,05 dan median |z| >= 0,5."),
    ("Efek palsu (m = 0)", "Median |z| terbesar saat tidak ada efek ditanam; < 0,5 berarti tidak ada efek karangan."),
    ("Cara latih", "Nyata saja = transisi nyata 13 kultur lain. + sintetis = ditambah sintetis v5k5 sebanyak data nyata "
                   "(random_state = fold); 'ikut ditanami' = sintetis diberi efek yang sama, 'tanpa efek' = sintetis apa adanya."),
    ("Uji", "LOCO 14 kultur (K1,2,4-14,16; K5 ikut). Rollout dari state nyata; fakta vs aksi dosis dinolkan. "
            "Horizon 1 jam (utama) dan 4 jam. LR/RF/HGB: m = 0-10. PETS: m = 0-5, 35 epoch, seed 0."),
    ("Generasi", "K1-9 / K10-16 = hanya 7 kultur masing-masing; tidak ada yang signifikan (n kecil)."),
    ("Sumber", "uji_tanam_efek.py -> outputs/uji_tanam_efek_2026-11-17[_tag]_{kejadian,ringkasan,kurva}.csv; "
               "tag ML: '', _sint_tanam, _sint_polos; PETS: _pets, _pets_sint_tanam, _pets_sint_polos."),
]


def baca(jenis):
    out = []
    for tag, grup, cara in SUMBER:
        f = f"{PRE}{tag}_{jenis}.csv"
        if not os.path.exists(f):
            raise SystemExit(f"Tidak ada {f}; jalankan uji_tanam_efek.py dulu.")
        out.append(pd.read_csv(f).assign(cara_latih=cara))
    return pd.concat(out, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=jalur_excel(f"{PRE}_evaluasi.xlsx"))
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"Menolak menimpa {a.out}")
    s, kv = baca("ringkasan"), baca("kurva")

    # 1. Banding: per efek x model x cara latih (K1-16, horizon 1 jam)
    d = s[s.diagonal & (s.generasi == "K1-16") & (s.m > 0)]
    rows = []
    for (mo, ak, cara), g in d.groupby(["model", "aksi", "cara_latih"]):
        r = {"Efek": EFEK[ak], "Model": mo, "Cara latih": CARA[cara]}
        for h in (1, 4):
            gh = g[g.horizon_jam == h].sort_values("m")
            ok = gh[gh.ditemukan]
            r[f"m terkecil ditemukan ({h} jam)"] = ok.m.min() if len(ok) else None
            if h == 1:
                for m, x in zip(gh.m, gh.median_rasio_model_tanam):
                    r[f"Rasio m={m:g}"] = x
                r["Arah benar (kultur, min di semua m)"] = f"{int(gh.n_kultur_naik.min())}/{int(gh.n_kultur.max())}"
        sa = s[~s.diagonal & (s.aksi == ak) & (s.model == mo) & (s.cara_latih == cara) & (s.generasi == "K1-16")]
        r["Salah alamat dari aksi ini (1 & 4 jam)"] = int(sa.salah_alamat.sum())
        rows.append(r)
    banding = pd.DataFrame(rows)
    banding["_m"] = banding.Model.map(URUT_MODEL.index)
    banding["_e"] = banding.Efek.map(list(EFEK.values()).index)
    banding["_c"] = banding["Cara latih"].map(list(CARA.values()).index)
    kol_r = sorted([c for c in banding if c.startswith("Rasio")], key=lambda c: float(c.split("=")[1]))
    banding = banding.sort_values(["_e", "_m", "_c"]).drop(columns=["_m", "_e", "_c"])
    banding = banding[["Efek", "Model", "Cara latih", "m terkecil ditemukan (1 jam)", "m terkecil ditemukan (4 jam)"]
                      + kol_r + ["Arah benar (kultur, min di semua m)", "Salah alamat dari aksi ini (1 & 4 jam)"]]

    # 2. Efek palsu m = 0
    z0 = s[(s.m == 0) & (s.generasi == "K1-16")]
    palsu = (z0.groupby(["model", "cara_latih"]).agg(maks_median_abs_z=("median_abs_z_model", "max"),
                                                    n_sel_p_holm_lt_005=("p_holm", lambda p: int((p < 0.05).sum())))
             .reset_index())
    palsu["Efek palsu?"] = (palsu.maks_median_abs_z >= 0.5).map({True: "YA", False: "tidak"})
    palsu["Cara latih"] = palsu.cara_latih.map(CARA)
    palsu = palsu.rename(columns={"model": "Model", "maks_median_abs_z": "Median |z| terbesar",
                                  "n_sel_p_holm_lt_005": "Sel p_holm < 0,05"})
    palsu = palsu[["Model", "Cara latih", "Median |z| terbesar", "Sel p_holm < 0,05", "Efek palsu?"]]

    # 3. Salah alamat
    sa = s[s.salah_alamat & (s.generasi == "K1-16")].copy()
    sa["Cara latih"] = sa.cara_latih.map(CARA)
    sa = sa[["model", "Cara latih", "m", "aksi", "fitur", "horizon_jam", "median_efek_model", "median_abs_z_model",
             "p_holm"]].rename(columns={"model": "Model", "aksi": "Aksi", "fitur": "Fitur yang (salah) berubah"})

    ring = s.assign(cara_latih=s.cara_latih.map(CARA))
    kv = kv.assign(cara_latih=kv.cara_latih.map(CARA))

    lembar = {"Penjelasan": pd.DataFrame(PENJELASAN, columns=["Istilah", "Arti"]), "Banding": banding,
              "Efek_palsu_m0": palsu, "Salah_alamat": sa if len(sa) else pd.DataFrame({"Keterangan": ["tidak ada"]}),
              "Kurva_semua": kv, "Ringkasan_semua": ring}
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
                        c.number_format = "0.000"
            if nama == "Penjelasan":
                for row in ws.iter_rows(min_row=2):
                    for c in row:
                        c.alignment = Alignment(wrap_text=True, vertical="top")
            if nama == "Banding":   # rasio 0,5-2 hijau, < 0,5 merah
                for i, col in enumerate(df.columns, 1):
                    if col.startswith("Rasio"):
                        for c in ws[get_column_letter(i)][1:]:
                            if isinstance(c.value, (int, float)):
                                c.fill = hijau if 0.5 <= c.value <= 2 else merah
    print(f"Tersimpan {a.out}: " + ", ".join(f"{k} ({len(v)} baris)" for k, v in lembar.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

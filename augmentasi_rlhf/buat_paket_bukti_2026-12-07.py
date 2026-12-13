"""Paket BUKTI untuk deck final UTAMA_2026-12-07.pptx (7 Des 2026, permintaan pengguna: zip yang mendukung temuan di ppt
supaya bila ditanya "angka ini dari mana" mudah ditunjukkan) -> ../Bukti_Progres_2026-12-07.zip

Isi zip:
  00_BACA_DULU.md                 cara pakai + tabel slide -> folder bukti
  00_Indeks_bukti.xlsx            per slide: angka di slide, file & lokasi (lembar/kolom/baris), NILAI DIHITUNG ULANG dari
                                  CSV di zip ini, skrip pembuat. Kolom "Cocok" = angka slide sama dgn hasil hitung ulang.
  Slide_<nn>_<topik>/             file sumber yg dipakai slide itu (disalin apa adanya dari augmentasi_rlhf/outputs/)
  Data/nyata, Data/sintetis       14 kultur nyata; 5 replikat (m0-m4, ronde v0, 14 kultur) v5k5 / v8 / Monod-TimeVAE
  Skrip/                          skrip Python yg menghasilkan file sumber (utk menunjukkan cara hitung)
  Deck/UTAMA_2026-12-07.pptx
Menolak menimpa.  python buat_paket_bukti_2026-12-07.py
"""
from __future__ import annotations

import io
import os
import sys
import zipfile

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import pandas as pd  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from timevae_similar import DATASET_PATH, load_cultures  # noqa: E402

O, X = "outputs", os.path.join("outputs", "excels")
AKAR = os.path.abspath("..")
ZIP = os.path.join(AKAR, "Bukti_Progres_2026-12-07.zip")
DECK = os.path.join(AKAR, "UTAMA_2026-12-07.pptx")
XL_INDEKS = os.path.join(X, "indeks_bukti_progres_2026-12-07.xlsx")
XL_MONOD = os.path.join(X, "evaluasi_monod_timevae_2026-12-07.xlsx")   # dibuat buat_paket_progres_2026-12-07.py

# folder di zip -> (slide, topik, file sumber)
SLIDE = {
    "Slide_02_latar_belakang": [f"{O}/prediksi_treatment_b_2026-12-06_ringkasan.csv"],
    "Slide_05-06_evaluasi_v5k5": [
        f"{X}/evaluasi_sintetis_2026-11-16_v5k5.xlsx", f"{O}/kualitas_sintetis_v5k5_discriminator.csv",
        f"{O}/kualitas_sintetis_v5k5_ringkas_ppt.csv", f"{O}/hafalan_v5k5/evaluasi_hafalan_dcr.csv",
        f"{O}/ml_loco_ringkasan_gen_v5k5_5seed.csv", f"{O}/ml_loco_ringkasan_tstr_v5k5_5seed.csv",
        f"{O}/ml_loco_per_fold_gen_v5k5_5seed.csv", f"{O}/ml_loco_per_fold_tstr_v5k5_5seed.csv",
        f"{O}/ml_loco_audit_bocor_gen_v5k5.csv", f"{O}/loco_distribusi_gen_v5k5_5seed_ringkasan.csv"],
    "Slide_08_jadwal_dosis_nyata": [f"{X}/pola_treatment_2026-11-18.xlsx", f"{O}/pola_treatment_2026-11-18_Temuan.csv",
                                    f"{O}/pola_treatment_2026-11-18_Jadwal_per_kultur.csv", f"{O}/pola_treatment_2026-11-18_Kombinasi.csv"],
    "Slide_09-10_efek_dosis_nyata": [f"{X}/kepatuhan_pola_dosis_2026-11-29_v2_sederhana_v2.xlsx",
                                     f"{X}/durasi_tss_do_ph_satuan_nyata_2026-11-27.xlsx", f"{X}/durasi_nh3_tds_cod_satuan_nyata_2026-11-27.xlsx",
                                     f"{O}/durasi_tss_do_ph_satuan_nyata_2026-11-27_Durasi.csv", f"{O}/durasi_nh3_tds_cod_satuan_nyata_2026-11-27_Durasi.csv"],
    "Slide_11_per_kultivasi": [f"{X}/rincian_kultur_pola_dosis_2026-11-29_v2.xlsx", f"{O}/rincian_kultur_pola_dosis_2026-11-29_Ringkasan.csv",
                               f"{O}/rincian_kultur_pola_dosis_2026-11-29_Kultur.csv"],
    "Slide_12_fitur_belum_dipakai": [f"{X}/contoh_data_nyata_dosis_2026-11-29.xlsx", f"{O}/contoh_data_nyata_dosis_2026-11-29_Daftar.csv"],
    "Slide_14-17_22_kepatuhan_pola_dosis": [f"{X}/kepatuhan_pola_dosis_2026-11-29_v2.xlsx", f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_Ringkasan.csv",
                                            f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_Per_pola.csv", f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_Per_cek.csv",
                                            f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_Per_replikat.csv"],
    "Slide_15_lama_efek_v5k5_uji_treatment": [f"{X}/banding_durasi_nyata_vs_v5k5_2026-11-27.xlsx", f"{O}/banding_durasi_nyata_vs_v5k5_2026-11-27_Ringkasan.csv",
                                              f"{O}/uji_treatment_l3_k5_ringkasan.csv", f"{O}/uji_treatment_l3_k5_rmse_ringkasan.csv"],
    "Slide_19_kernel_v8": [f"{X}/kernel_dosis_2026-11-27_v2.xlsx", f"{O}/kernel_dosis_2026-11-27_v2_Ringkasan.csv"],
    "Slide_20_efek_v8": [f"{X}/banding_durasi_nyata_vs_v8_2026-11-27.xlsx", f"{O}/banding_durasi_nyata_vs_v8_2026-11-27_Ringkasan.csv"],
    "Slide_21_uji_v8": [f"{X}/evaluasi_sintetis_pola_dosis_2026-11-29_v2.xlsx", f"{O}/kualitas_sintetis_v8_discriminator.csv",
                        f"{O}/hafalan_v8/evaluasi_hafalan_dcr.csv", f"{O}/ml_loco_ringkasan_gen_v8_5seed.csv", f"{O}/ml_loco_ringkasan_tstr_v8_5seed.csv",
                        f"{O}/uji_treatment_l3_v8_ringkasan.csv", f"{O}/uji_treatment_l3_v8_rmse_ringkasan.csv",
                        f"{O}/uji_tanam_realistis_2026-11-18_nyata_ringkasan.csv", f"{O}/uji_tanam_realistis_2026-11-18_sint_gen_ringkasan.csv",
                        f"{O}/uji_tanam_realistis_2026-11-18_sint_gen_v8_ringkasan.csv"],
    "Slide_24_model_Monod": [f"{X}/monod_tren_v2_2026-12-06.xlsx", f"{O}/monod_tren_v2_2026-12-06_ringkasan.csv",
                             f"{O}/monod_tren_v2_2026-12-06_identifikasi.csv"],
    "Slide_25_hasil_Monod": [XL_MONOD, f"{O}/kualitas_pembanding_2026-12-07_ks.csv", f"{O}/kualitas_pembanding_2026-12-07_fisika_ringkasan.csv",
                             f"{O}/kualitas_pembanding_2026-12-07_keragaman_sensor.csv", f"{O}/hafalan_monodk/evaluasi_hafalan_dcr.csv",
                             f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_monodk_Ringkasan.csv", f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_monodk_Per_pola.csv",
                             f"{O}/banding_durasi_nyata_vs_monodk_2026-11-27_Ringkasan.csv", f"{O}/ml_loco_ringkasan_gen_monodk_5seed.csv",
                             f"{O}/kualitas_sintetis_monodk_discriminator.csv",
                             f"{O}/loco_distribusi_gen_monodk_5seed_ringkasan.csv", f"{O}/loco_distribusi_gen_monodk_5seed_per_fold.csv",
                             f"{O}/loco_distribusi_gen_v8_5seed_ringkasan.csv"],
}
SKRIP = ["timevae_similar.py", "physics_filter.py", "evaluate_kualitas_sintetis.py", "evaluate_hafalan.py", "ml_loco.py", "loco_distribusi.py",
         "analisis_pola_treatment.py", "durasi_tss_do_ph.py", "kepatuhan_pola_dosis.py", "rincian_kultur_pola_dosis.py", "contoh_data_nyata_dosis.py",
         "banding_durasi_sintetis.py", "kernel_dosis.py", "uji_treatment_l3.py", "uji_tanam_realistis.py", "monod_tren.py", "monod_tren_v2.py",
         "kualitas_pembanding.py", "rakit_replikat_loco.py", "prediksi_treatment_b.py", "buat_paket_progres_2026-12-07.py"]
SINT = {"v5k5": f"{O}/scale2000_v5k5_dimuat", "v8": f"{O}/scale2000_v8", "monod-timevae": f"{O}/replikat_loco_monodk"}


def nama_zip(folder, p):
    b = os.path.basename(p)
    return f"{folder}/{p.split('/')[-2]}_{b}" if "/hafalan_" in p else f"{folder}/{b}"


def c(p):
    return pd.read_csv(p)


def tiga(p):
    d = c(p)
    s = d.p_holm < 0.05
    return f"{int((s & (d.median_selisih_persen < 0)).sum())} / {int((s & (d.median_selisih_persen > 0)).sum())} / {int((~s).sum())}"


def kp(p, versi, kol="akurasi_total_pct"):
    d = c(p).set_index("versi")
    return round(float(d.loc[versi, kol]), 1)


def bd(p, f, k, kol):
    d = c(p)
    return float(d[(d.fitur == f) & (d.kejadian == k)][kol].iloc[0])


def disc(p, fi):
    return round(float(c(p).set_index("fitur_input").auc[fi]), 3)


def dcr(p):
    d = c(p)
    return f"{d.ratio.min():.2f}-{d.ratio.max():.2f}"


def dist(g):
    d = c(f"{O}/loco_distribusi_gen_{g}_5seed_ringkasan.csv")
    m = lambda k: d[k].median()
    return (f"gap mean {m('median_abs_gap_mean_sintetis'):.1f} vs {m('median_abs_gap_mean_nyata_lain'):.1f}; KS {m('median_ks_sintetis'):.3f} vs "
            f"{m('median_ks_nyata_lain'):.3f}; skew {m('median_abs_selisih_skew_sintetis'):.3f} vs {m('median_abs_selisih_skew_nyata_lain'):.3f}")


def baris():
    K2 = f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_Ringkasan.csv"
    KM = f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_monodk_Ringkasan.csv"
    B5, B8, BM = (f"{O}/banding_durasi_nyata_vs_{v}_2026-11-27_Ringkasan.csv" for v in ("v5k5", "v8", "monodk"))
    pr = c(f"{O}/prediksi_treatment_b_2026-12-06_ringkasan.csv")
    prev = round(100 * pr[(pr.target == "sesi") & (pr.generator == "nyata")].median_prevalensi_uji.median(), 1)
    fis = c(f"{O}/kualitas_pembanding_2026-12-07_fisika_ringkasan.csv")
    lolos = lambda g: round(float(fis[(fis.banding == g) & (fis.metrik == "pct_lolos")].nilai_a.iloc[0]), 1)
    kg = c(f"{O}/kualitas_pembanding_2026-12-07_keragaman_sensor.csv").groupby("generator").rasio_ke_nyata.median()
    ks = c(f"{O}/kualitas_pembanding_2026-12-07_ks.csv")
    ksb = lambda g: int(((ks.banding == f"monodk vs {g}") & (ks.p_holm < 0.05)).sum())
    R = [
        # slide, angka di slide, nilai hitung ulang, file (di folder slide), lokasi, skrip
        (2, "2,2 % waktu berisi dosis", prev, "Slide_02_latar_belakang/prediksi_treatment_b_2026-12-06_ringkasan.csv",
         "target = sesi, generator = nyata; median kolom median_prevalensi_uji (x100)", "prediksi_treatment_b.py"),
        (5, "AUC pembeda 0,593", disc(f"{O}/kualitas_sintetis_v5k5_discriminator.csv", "state+delta+jam"),
         "Slide_05-06_evaluasi_v5k5/kualitas_sintetis_v5k5_discriminator.csv", "fitur_input = state+delta+jam, kolom auc", "evaluate_kualitas_sintetis.py"),
        (5, "DCR 7,35-8,99x", dcr(f"{O}/hafalan_v5k5/evaluasi_hafalan_dcr.csv"), "Slide_05-06_evaluasi_v5k5/hafalan_v5k5_evaluasi_hafalan_dcr.csv",
         "kolom ratio, min-maks 5 replikat", "evaluate_hafalan.py"),
        (5, "Augmentasi 1 / 0 / 35", tiga(f"{O}/ml_loco_ringkasan_gen_v5k5_5seed.csv"), "Slide_05-06_evaluasi_v5k5/ml_loco_ringkasan_gen_v5k5_5seed.csv",
         "baik = p_holm<0,05 & median_selisih_persen<0; buruk = >0; sama = sisanya (36 baris)", "ml_loco.py"),
        (5, "TSTR 1 / 2 / 33", tiga(f"{O}/ml_loco_ringkasan_tstr_v5k5_5seed.csv"), "Slide_05-06_evaluasi_v5k5/ml_loco_ringkasan_tstr_v5k5_5seed.csv",
         "sama seperti di atas", "ml_loco.py --latih sintetis"),
        (15, "Lama efek pH<-NaHCO3: nyata 6 j, v5k5 2 j", f"{bd(B5, 'ph', 'NaHCO3', 'durasi_nyata_jam'):.0f} / {bd(B5, 'ph', 'NaHCO3', 'durasi_sint_median_jam'):.0f}",
         "Slide_15_lama_efek_v5k5_uji_treatment/banding_durasi_nyata_vs_v5k5_2026-11-27_Ringkasan.csv", "fitur=ph, kejadian=NaHCO3; durasi_nyata_jam / durasi_sint_median_jam", "banding_durasi_sintetis.py"),
        (15, "Lama efek NH3<-molase: nyata 10 j, v5k5 0 j", f"{bd(B5, 'nh3', 'molase', 'durasi_nyata_jam'):.0f} / {bd(B5, 'nh3', 'molase', 'durasi_sint_median_jam'):.0f}",
         "Slide_15_lama_efek_v5k5_uji_treatment/banding_durasi_nyata_vs_v5k5_2026-11-27_Ringkasan.csv", "fitur=nh3, kejadian=molase", "banding_durasi_sintetis.py"),
        (16, "Kepatuhan nyata 68%, v5k5 42%", f"{kp(K2, 'nyata_bootstrap')} / {kp(K2, 'v5k5')}",
         "Slide_14-17_22_kepatuhan_pola_dosis/kepatuhan_pola_dosis_2026-11-29_v2_Ringkasan.csv", "versi nyata_bootstrap / v5k5, kolom akurasi_total_pct", "kepatuhan_pola_dosis.py"),
        (16, "Lama efek (cek durasi) 16% vs 58%", f"{kp(K2, 'v5k5', 'akurasi_durasi_pct')} / {kp(K2, 'nyata_bootstrap', 'akurasi_durasi_pct')}",
         "Slide_14-17_22_kepatuhan_pola_dosis/kepatuhan_pola_dosis_2026-11-29_v2_Ringkasan.csv", "kolom akurasi_durasi_pct", "kepatuhan_pola_dosis.py"),
        (19, "Puncak tambahan NH3 -0,616 mg/L", round(bd(f"{O}/kernel_dosis_2026-11-27_v2_Ringkasan.csv", "nh3", "molase", "puncak_tambah_satuan"), 3),
         "Slide_19_kernel_v8/kernel_dosis_2026-11-27_v2_Ringkasan.csv", "fitur=nh3, kejadian=molase, kolom puncak_tambah_satuan", "kernel_dosis.py"),
        (20, "Luas efek v5k5 / v8: pH 30/75, NH3 18/65, TSS -53/60 (%)",
         " | ".join(f"{100 * bd(B5, f, k, 'rasio_luas_sint_per_nyata'):.0f}/{100 * bd(B8, f, k, 'rasio_luas_sint_per_nyata'):.0f}"
                    for f, k in (("ph", "NaHCO3"), ("nh3", "molase"), ("tss", "sesi dosis"))),
         "Slide_20_efek_v8/banding_durasi_nyata_vs_v8_2026-11-27_Ringkasan.csv (+ Slide_15 utk v5k5)", "kolom rasio_luas_sint_per_nyata x100", "banding_durasi_sintetis.py"),
        (21, "AUC pembeda v8 0,567 / 0,653", f"{disc(f'{O}/kualitas_sintetis_v8_discriminator.csv', 'state+delta+jam')} / {disc(f'{O}/kualitas_sintetis_v8_discriminator.csv', 'state+delta')}",
         "Slide_21_uji_v8/kualitas_sintetis_v8_discriminator.csv", "state+delta+jam (15 mnt) / state+delta (per jam)", "evaluate_kualitas_sintetis.py"),
        (21, "DCR v8 7,23-8,59x", dcr(f"{O}/hafalan_v8/evaluasi_hafalan_dcr.csv"), "Slide_21_uji_v8/hafalan_v8_evaluasi_hafalan_dcr.csv", "kolom ratio", "evaluate_hafalan.py"),
        (21, "Augmentasi v8 1 / 0 / 35; TSTR 0 / 1 / 35", f"{tiga(f'{O}/ml_loco_ringkasan_gen_v8_5seed.csv')}; {tiga(f'{O}/ml_loco_ringkasan_tstr_v8_5seed.csv')}",
         "Slide_21_uji_v8/ml_loco_ringkasan_{gen,tstr}_v8_5seed.csv", "p_holm < 0,05", "ml_loco.py"),
        (22, "Kepatuhan v8 48%", kp(K2, "v8"), "Slide_14-17_22_kepatuhan_pola_dosis/kepatuhan_pola_dosis_2026-11-29_v2_Ringkasan.csv", "versi v8", "kepatuhan_pola_dosis.py"),
        (25, "Sensor beda distribusi: v5k5 0/12, v8 0/12", f"{ksb('v5k5')} / {ksb('v8')}", "Slide_25_hasil_Monod/kualitas_pembanding_2026-12-07_ks.csv",
         "banding 'monodk vs v5k5' / 'monodk vs v8', hitung baris p_holm < 0,05", "kualitas_pembanding.py"),
        (25, "Keragaman 12 sensor 87 / 87 / 88 %", " / ".join(f"{100 * kg[g]:.0f}" for g in ("v5k5", "v8", "monodk")),
         "Slide_25_hasil_Monod/kualitas_pembanding_2026-12-07_keragaman_sensor.csv", "median kolom rasio_ke_nyata per generator (x100)", "kualitas_pembanding.py --keragaman-sensor"),
        (25, "Lolos pita fisika COD 87,4 / 87,4 / 91,0 %", " / ".join(str(lolos(g)) for g in ("v5k5", "v8", "monodk")),
         "Slide_25_hasil_Monod/kualitas_pembanding_2026-12-07_fisika_ringkasan.csv", "metrik pct_lolos, kolom nilai_a", "kualitas_pembanding.py"),
        (25, "DCR Monod 9,4-10,6x", dcr(f"{O}/hafalan_monodk/evaluasi_hafalan_dcr.csv"), "Slide_25_hasil_Monod/hafalan_monodk_evaluasi_hafalan_dcr.csv", "kolom ratio", "evaluate_hafalan.py"),
        (25, "Kepatuhan pola dosis 42 / 48 / 52,7 %", f"{kp(KM, 'v5k5')} / {kp(KM, 'v8')} / {kp(KM, 'monodk')}",
         "Slide_25_hasil_Monod/kepatuhan_pola_dosis_2026-11-29_v2_monodk_Ringkasan.csv", "kolom akurasi_total_pct", "kepatuhan_pola_dosis.py --tag monodk"),
        (25, "Efek COD<-molase 318 / 318 / 88 %", " / ".join(f"{100 * bd(p, 'cod', 'molase', 'rasio_luas_sint_per_nyata'):.0f}" for p in (B5, B8, BM)),
         "Slide_25_hasil_Monod/banding_durasi_nyata_vs_monodk_2026-11-27_Ringkasan.csv (+ Slide_15, Slide_20)", "fitur=cod, kejadian=molase, rasio_luas_sint_per_nyata", "banding_durasi_sintetis.py"),
        (25, "Efek pH<-NaHCO3 30 / 76 / 43 %", " / ".join(f"{100 * bd(p, 'ph', 'NaHCO3', 'rasio_luas_sint_per_nyata'):.0f}" for p in (B5, B8, BM)),
         "idem", "fitur=ph, kejadian=NaHCO3", "banding_durasi_sintetis.py"),
        (25, "World model + sintetis Monod 1 / 0 / 35", tiga(f"{O}/ml_loco_ringkasan_gen_monodk_5seed.csv"),
         "Slide_25_hasil_Monod/ml_loco_ringkasan_gen_monodk_5seed.csv", "p_holm < 0,05", "ml_loco.py (cache loco_gen_gen_monodk)"),
        *[(5 if g == "v5k5" else 25, f"(distribusi, {g}) median 12 sensor: |gap mean| %, KS, |selisih skew| sintetis vs kultur nyata lain", dist(g),
           f"{'Slide_05-06_evaluasi_v5k5' if g == 'v5k5' else 'Slide_25_hasil_Monod'}/loco_distribusi_gen_{g}_5seed_ringkasan.csv",
           "median lintas 12 baris kolom median_abs_gap_mean_*, median_ks_*, median_abs_selisih_skew_* (sintetis / nyata_lain)", "loco_distribusi.py")
          for g in ("v5k5", "v8", "monodk")],
        (25, "(baru selesai, belum di slide) AUC pembeda Monod 15 mnt / per jam",
         f"{disc(f'{O}/kualitas_sintetis_monodk_discriminator.csv', 'state+delta+jam')} / {disc(f'{O}/kualitas_sintetis_monodk_discriminator.csv', 'state+delta')}",
         "Slide_25_hasil_Monod/kualitas_sintetis_monodk_discriminator.csv", "v5k5 0,593/0,664; v8 0,567/0,653", "evaluate_kualitas_sintetis.py --tag monodk"),
    ]
    return pd.DataFrame(R, columns=["Slide", "Angka di slide", "Hitung ulang dari file", "File di zip", "Lokasi di file", "Skrip pembuat"])


def tulis_indeks(df, path):
    peta = pd.DataFrame([{"Folder di zip": k, "Isi": ", ".join(os.path.basename(p) for p in v)} for k, v in SLIDE.items()])
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for nama, d, ket in (("Angka_kunci", df, "Angka kunci di deck UTAMA_2026-12-07.pptx, dihitung ulang dari CSV di zip ini"),
                             ("Folder_per_slide", peta, "Folder bukti per slide (Excel = penjelasan & tabel; CSV = angka mentah)")):
            d.to_excel(xw, sheet_name=nama, index=False, startrow=2)
            ws = xw.sheets[nama]
            ws["A1"] = ket
            ws["A1"].font = Font(bold=True, size=12, color="12343B")
            for cel in ws[3]:
                cel.font, cel.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="12343B")
            for i, col in enumerate(d.columns, 1):
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, max(len(str(x)) for x in [col] + list(d[col])) + 2), 80)
                for cel in ws[get_column_letter(i)][3:]:
                    cel.alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = "A4"


BACA = """# Bukti progres untuk deck UTAMA_2026-12-07.pptx

Tujuan: kalau ditanya "angka ini dari mana", buka folder slide-nya atau `00_Indeks_bukti.xlsx`.

## Cara pakai
1. Buka `00_Indeks_bukti.xlsx` lembar **Angka_kunci**: tiap baris = satu angka di slide, file sumbernya, baris/kolom yang
   dibaca, dan nilainya **dihitung ulang** dari file itu (bukan diketik tangan).
2. Buka folder `Slide_<nomor>_...`: Excel di sana punya lembar Penjelasan; CSV = angka mentah yang dibaca skrip deck.
3. Cara hitungnya ada di `Skrip/` (nama skrip tertulis di kolom "Skrip pembuat").
4. Data yang dianalisis ada di `Data/`.

## Slide -> folder
| Slide | Topik | Folder |
|---|---|---|
| 2 | Latar belakang (2,2 % waktu berisi dosis) | Slide_02_latar_belakang |
| 5-6 | v5k5 mirip & aman, uji ML LOCO per fitur | Slide_05-06_evaluasi_v5k5 |
| 8 | Jadwal dosis K1-9 vs K10-16 | Slide_08_jadwal_dosis_nyata |
| 9-10 | Cara ukur efek, lima pola dosis nyata | Slide_09-10_efek_dosis_nyata (Excel sederhana_v2, lembar Efek_Dosis) |
| 11 | Per kultivasi | Slide_11_per_kultivasi |
| 12 | Fitur belum dipakai (contoh dosis terbesar) | Slide_12_fitur_belum_dipakai |
| 14, 16, 17, 22 | Kepatuhan pola dosis nyata / v5k5 / v8 | Slide_14-17_22_kepatuhan_pola_dosis |
| 15 | Lama efek v5k5, uji treatment | Slide_15_lama_efek_v5k5_uji_treatment |
| 19 | Kernel v8 | Slide_19_kernel_v8 |
| 20 | Luas & lama efek v8 | Slide_20_efek_v8 |
| 21 | Uji non-melingkar v8 | Slide_21_uji_v8 (Excel evaluasi_sintetis_pola_dosis, lembar Ringkasan) |
| 24 | Model Monod-TimeVAE (pemilihan orde-1) | Slide_24_model_Monod |
| 25 | Hasil awal Monod-TimeVAE | Slide_25_hasil_Monod (Excel evaluasi_monod_timevae, lembar Ringkasan) |

## Data
- `Data/nyata/`: 14 kultur (K1, K2, K4-K14, K16), per 15 menit, loader sama dgn semua analisis.
  Kolom dosis = mL log pompa (diragukan: K1 280 mL di log vs 3,5 mL di lembar lab); COD/DO/TDS K1-K9 = interpolasi titik lab.
- `Data/sintetis/`: 5 replikat (m0-m4, ronde v0) x 14 kultur per generator = set "median 5 replikat" di slide 15-22, 25.
  Monod-TimeVAE dirakit dari sintetis LOCO (tiap kultur dari model yang tidak melihat kultur itu; `rakit_replikat_loco.py`).

## Catatan jujur untuk deck
- Slide 11: alasan K16 yang benar = 25 dosis semua di hari 0,1-2,1 (tiap 2 jam), bukan "jam tetap"; K11 = placebo hanya
  16 (< 20). Lihat Excel rincian_kultur lembar Kultur_dipakai.
- Slide 24: Ks Monod tidak teridentifikasi (kelompok pulih ke batas bawah 1, tidak pulih ke batas atas 20.000 mg/L =
  batas pencarian, bukan nilai terukur). Orde-1 dipilih karena akurasinya setara dan k, f_inert teridentifikasi.
- Slide 25: AUC pembeda Monod sudah selesai (0,579 / 0,673; v5k5 0,593 / 0,664) tetapi belum masuk slide; sintetis Monod
  5 replikat x 14 kultur vs v5k5/v8 2.030 kultivasi, jadi tidak persis sebanding.
- Slide 25 "Keragaman v5k5 87%" dan "pH v8 76%": hitung ulang 86 / 75 karena beda pembulatan setengah (86,5 / 75,5; deck
  membulatkan ke atas, Python ke genap). Bukan beda data.
- Distribusi (mean, std, KS, skew): ketiga generator setara dan sedikit lebih jauh dari kultur nyata lain (lembar Angka_kunci).
- Angka kepatuhan v8 melingkar (kernel dibuat dari pola yang sama dgn penilaiannya).
"""


def tambah_csv(zf, nama, df):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    zf.writestr(nama, buf.getvalue())


def main() -> int:
    for p in (ZIP, XL_INDEKS):
        if os.path.exists(p):
            raise SystemExit(f"Menolak menimpa {p}")
    semua = [p for v in SLIDE.values() for p in v] + SKRIP + [DECK]
    hilang = [p for p in semua if not os.path.exists(p)]
    if hilang:
        raise SystemExit("File sumber tidak ada:\n" + "\n".join(hilang))
    idx = baris()
    print(idx[["Slide", "Angka di slide", "Hitung ulang dari file"]].to_string(index=False))
    tulis_indeks(idx, XL_INDEKS)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("00_BACA_DULU.md", BACA)
        zf.write(XL_INDEKS, "00_Indeks_bukti.xlsx")
        zf.write(DECK, "Deck/UTAMA_2026-12-07.pptx")
        for folder, fs in SLIDE.items():
            for p in fs:
                zf.write(p, nama_zip(folder, p))
        for s in SKRIP:
            zf.write(s, f"Skrip/{s}")
        kultur = load_cultures(DATASET_PATH)
        assert len(kultur) == 14
        for k, d in sorted(kultur.items()):
            tambah_csv(zf, f"Data/nyata/data_nyata_15mnt_K{k}.csv", d)
        for versi, folder in SINT.items():
            for m in range(5):
                bag = [x[x.run_id.str.endswith("_v0")] for x in pd.read_csv(f"{folder}/synth_scale2000_m{m}_filtered.csv", chunksize=200_000)]
                df = pd.concat(bag, ignore_index=True)
                assert df.run_id.nunique() == 14, (versi, m, df.run_id.nunique())
                tambah_csv(zf, f"Data/sintetis/{versi}_replikat_m{m}.csv", df)
    with zipfile.ZipFile(ZIP) as zf:
        print(len(zf.namelist()), "file")
    print("tersimpan", ZIP, f"{os.path.getsize(ZIP) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

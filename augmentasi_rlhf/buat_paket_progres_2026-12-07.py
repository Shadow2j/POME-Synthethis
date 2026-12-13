"""Paket progres 7 Des 2026 (permintaan pengguna: lebih rapi, Excel sedikit & relevan) -> ../Data_Progres_2026-12-07.zip

Isi:
  README.md                       peta isi + cara baca + status uji yang masih berjalan
  1_Deck/                         deck dosen (v5k5 -> pola dosis -> v8 -> lanjutan Monod) & deck pembimbing (alur b3)
  2_Excel/01..04                  3 Excel lama yang dipakai slide + 1 Excel BARU Evaluasi Monod-TimeVAE (dibuat di sini dari CSV)
  3_Data/nyata, 3_Data/sintetis   14 kultur nyata 15 menit; 1 replikat (model m0, ronde v0, 14 kultur) v5k5 / v8 / Monod-TimeVAE
Angka Excel baru dibaca dari outputs/*.csv (lewat deck_build/data_progres_alur_2026-12-07b3.json utk lembar Ringkasan,
yg juga dibuat dari CSV oleh deck_build/mk_data_progres_alur.py). Menolak menimpa.
    python buat_paket_progres_2026-12-07.py
"""
from __future__ import annotations

import io
import json
import os
import sys
import zipfile

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from timevae_similar import DATASET_PATH, load_cultures

O = "outputs"
AKAR = os.path.abspath("..")
ZIP = os.path.join(AKAR, "Data_Progres_2026-12-07.zip")
XL_BARU = os.path.join(O, "excels", "evaluasi_monod_timevae_2026-12-07.xlsx")
JSON = os.path.join(AKAR, "deck_build", "data_progres_alur_2026-12-07b3.json")
DECK = {"1_Deck/Deck_Dosen_2026-12-07.pptx": os.path.join(AKAR, "UTAMA_Dosen_2026-12-07.pptx"),
        "1_Deck/Deck_Pembimbing_Monod-TimeVAE_2026-12-07.pptx": os.path.join(AKAR, "UTAMA_Progres_2026-12-07_alur_b3.pptx")}
XL_LAMA = {"2_Excel/01_Pola_dosis_data_nyata.xlsx": os.path.join(O, "excels", "pola_treatment_2026-11-18.xlsx"),
           "2_Excel/02_Efek_dosis_dan_kepatuhan_v5k5_v8.xlsx": os.path.join(O, "excels", "kepatuhan_pola_dosis_2026-11-29_v2_sederhana_v2.xlsx"),
           "2_Excel/03_Evaluasi_v5k5_vs_v8.xlsx": os.path.join(O, "excels", "evaluasi_sintetis_pola_dosis_2026-11-29_v2.xlsx")}
SINT = {"v5k5": os.path.join(O, "scale2000_v5k5_dimuat"), "v8": os.path.join(O, "scale2000_v8"),
        "monod-timevae": os.path.join(O, "replikat_loco_monodk")}
NAMA_F = {"cod": "COD", "bod": "BOD", "toc": "TOC", "tss": "TSS", "ph": "pH", "do": "DO", "tds": "TDS", "nh3": "NH3",
          "water_temp": "Suhu air", "air_temp": "Suhu udara", "humidity": "Kelembapan", "solar_radiation": "Radiasi matahari"}
NAMA_G = {"monodk": "Monod-TimeVAE", "monod": "Monod-TimeVAE (k tidak dipotong)", "v8": "v8", "v5k5": "v5k5", "var": "VAR",
          "copula": "Copula", "timevae_polos": "TimeVAE polos", "timegan": "TimeGAN", "difusi": "Difusi (DDPM)"}
NAMA_M = {"LinearRegression": "Linear", "RandomForest": "Random Forest", "HistGradientBoosting": "HistGradientBoosting"}


def c(nama):
    return pd.read_csv(os.path.join(O, nama))


def lembar_excel() -> dict[str, tuple[pd.DataFrame, str]]:
    D = json.load(open(JSON, encoding="utf-8"))
    E = D["eval_nyata"]["ev"]
    KR = D["eval_nyata"]["kepatuhan_rinci"]
    PB = {r["generator"]: r for r in D["pembanding"]["baris"]}
    KG = D["keragaman_sensor"]
    dur = lambda v, f, k: next(r for r in E[v]["durasi"] if r["fitur"] == f and r["kejadian"] == k)
    L = {}

    # --- Ringkasan (sama dgn slide "Hasil awal" deck dosen)
    G = ["v5k5", "v8", "monodk"]
    rows = [
        ("Sensor beda distribusi bermakna dari Monod (KS, dari 12)", [PB[g]["n_fitur_ks_beda"] if g != "monodk" else "acuan" for g in G], "distribusi setara"),
        ("Keragaman 12 sensor (% dari keragaman antar kultur nyata)", [round(100 * KG[g]["median"]) for g in G], "makin dekat 100 makin mirip"),
        ("Lolos pita fisika COD (% run)", [round(PB[g]["pct_lolos"], 1) for g in G], "lebih tinggi = lebih sesuai fisika"),
        ("Jarak ke data asli DCR (min-maks, x)", [f"{E[g]['dcr_min']:.1f}-{E[g]['dcr_max']:.1f}" for g in G], "> 1 = bukan salinan"),
        ("Kepatuhan pola dosis (%; data nyata 68)", [round(KR[g][0], 1) for g in G], "v8 melingkar (kernel dari pola yang sama)"),
        ("Luas efek COD <- molase (% dari nyata)", [round(100 * dur(g, "cod", "molase")["rasio_luas"]) for g in G], "dekat 100 = tidak mengarang efek"),
        ("Luas efek pH <- NaHCO3 (% dari nyata)", [round(100 * dur(g, "ph", "NaHCO3")["rasio_luas"]) for g in G], "dekat 100 = efek terbawa"),
        ("World model + sintetis: baik / buruk / sama (dari 36)", [" / ".join(map(str, E[g]["aug"])) for g in G], "bermakna Holm, 5 seed"),
        ("AUC pembeda 15 mnt (0,5 = tak terbedakan)", [E[g].get("auc15", "sedang berjalan") for g in G], ""),
        ("TSTR: baik / buruk / sama (dari 36)", [" / ".join(map(str, E[g]["tstr"])) if "tstr" in E[g] else "sedang berjalan" for g in G], ""),
    ]
    L["Ringkasan"] = (pd.DataFrame([{"Uji": u, "v5k5": a, "v8": b, "Monod-TimeVAE": m, "Arti": t} for u, (a, b, m), t in rows]),
                      "Ringkasan Monod-TimeVAE vs v5k5 vs v8 (sama dengan slide 'Hasil awal' deck dosen)")

    # --- 5 pembanding (seed 0)
    pr = []
    for g, r in PB.items():
        lv = r.get("loco_vs_nyata") or {}
        pr.append({"Generator": NAMA_G[g], "KS median 12 sensor": r.get("ks_median_12"), "Sensor beda bermakna vs Monod": r["n_fitur_ks_beda"],
                   "Keragaman 12 sensor (%)": round(100 * KG[g]["median"]), "Keragaman laju COD (%)": round(100 * r["keragaman_k"]),
                   "Lolos pita COD (%)": round(r["pct_lolos"], 1), "Bentuk COD salah (%)": round(r["pct_bentuk_salah"], 1),
                   "World model: bermakna lebih baik": lv.get("n_sig_baik"), "World model: bermakna lebih buruk": lv.get("n_sig_buruk")})
    L["Pembanding_5_generator"] = (pd.DataFrame(pr), "Seed 0, 14 fold LOCO. 5 pembanding = algoritma generative_baseline + adaptor 15 menit")

    # --- kemiripan & keragaman per sensor
    L["Kemiripan_12_sensor"] = (pd.DataFrame([{"Sensor": NAMA_F[r["fitur"]], "KS Monod-TimeVAE": r["ks_monodk"], "KS v8": r["ks_v8"],
                                                "KS kultur nyata lain (patokan)": r["ks_nyata_lain"], "Fold Monod lebih dekat (dari 14)": r["n_fold_lebih_dekat"]}
                                               for r in D["ks_sensor"]]),
                                 "KS = beda distribusi sintetis vs kultur uji (0 = sama); median 14 fold x 5 seed")
    k = c("kualitas_pembanding_2026-12-07_keragaman_sensor.csv")
    k = k.pivot(index="fitur", columns="generator", values="rasio_ke_nyata").mul(100).round(0)
    k = k[[g for g in NAMA_G if g in k]].rename(columns=NAMA_G, index=NAMA_F).reset_index().rename(columns={"fitur": "Sensor"})
    L["Keragaman_12_sensor"] = (k, "sd rata-rata sensor antar run / sd antar 14 kultur nyata (%), median 14 fold, seed 0; 100 = seberagam kultur nyata")

    # --- pola dosis per pola
    pp = pd.concat([c("kepatuhan_pola_dosis_2026-11-29_v2_Per_pola.csv"), c("kepatuhan_pola_dosis_2026-11-29_v2_monodk_Per_pola.csv")])
    pp = pp.drop_duplicates(["versi", "fitur", "kejadian"])
    pv = pp.pivot_table(index=["fitur", "kejadian", "pola_nyata"], columns="versi", values="akurasi_pct").round(0).reset_index()
    pv["fitur"] = pv.fitur.map(NAMA_F)
    pv = pv.rename(columns={"fitur": "Sensor", "kejadian": "Dosis", "pola_nyata": "Status di data nyata", "nyata_bootstrap": "Data nyata (bootstrap)",
                            "monodk": "Monod-TimeVAE", "v8": "v8 (melingkar)"})
    L["Pola_dosis_per_pola"] = (pv[["Sensor", "Dosis", "Status di data nyata", "Data nyata (bootstrap)", "v5k5", "v8 (melingkar)", "Monod-TimeVAE"]],
                                "Akurasi kepatuhan (%) per pola, 5 replikat; rincian cek di 02_Efek_dosis_dan_kepatuhan_v5k5_v8.xlsx")
    L["Pola_dosis_per_cek"] = (pd.DataFrame({"Cek": KR["kategori"], "Data nyata": KR["nyata"], "v5k5": KR["v5k5"], "v8 (melingkar)": KR["v8"],
                                             "Monod-TimeVAE": KR["monodk"]}).round(1), "Akurasi (%) per jenis cek, 30 cek per replikat")

    # --- efek dosis (lama & luas)
    ed = []
    for g in G:
        for r in E[g]["durasi"]:
            ed.append({"Pola": f"{NAMA_F[r['fitur']]} <- {r['kejadian']}", "Generator": NAMA_G[g], "Lama efek nyata (jam)": r["nyata"],
                       "Lama efek sintetis (jam, median)": r["sint"], "Luas efek sintetis (% dari nyata)": round(100 * r["rasio_luas"])})
    L["Efek_dosis_lama_luas"] = (pd.DataFrame(ed), "Median 5 replikat; luas negatif = arah berlawanan dgn nyata")

    # --- world model per sensor
    w = c("ml_loco_ringkasan_gen_monodk_5seed.csv")
    w = pd.DataFrame({"Model": w.model.map(NAMA_M), "Sensor": w.fitur.map(NAMA_F), "Kultur membaik (dari 14)": w.n_membaik,
                      "Median selisih RMSE (%)": w.median_selisih_persen.round(2), "p Holm": w.p_holm.round(4),
                      "Bermakna": w.p_holm.lt(0.05).map({True: "ya", False: ""})})
    L["World_model_per_sensor"] = (w, "Latih nyata + Monod-TimeVAE vs nyata saja; target perubahan sensor 15 menit; 14 fold LOCO, 5 seed; negatif = lebih baik")

    # --- prediksi treatment (detektor dosis, lampiran)
    b = c("prediksi_treatment_b_2026-12-06_dengan_monod_banding.csv")
    b = b[(b.varian == "lengkap") & b.banding.str.endswith("vs nyata") & b.metrik.isin(["auc", "pr_auc"])]
    pt = []
    for (bd, me), d in b.groupby(["banding", "metrik"]):
        pt.append({"Banding": bd.replace("monod ", "Monod-TimeVAE (sebelum k dipotong) "), "Metrik": me.upper().replace("_", "-"), "Sel": len(d),
                   "Sel naik": int((d.n_lebih_baik > d.n_fold / 2).sum()), "Bermakna lebih baik": int(((d.p_holm < 0.05) & (d.median_selisih > 0)).sum()),
                   "Bermakna lebih buruk": int(((d.p_holm < 0.05) & (d.median_selisih < 0)).sum()), "Median selisih": round(d.median_selisih.median(), 4)})
    L["Lampiran_detektor_dosis"] = (pd.DataFrame(pt), "Menebak ada dosis atau tidak dari sensor (bukan world model); 6 target x 5 model = 30 sel; setara untuk semua generator")

    # --- tren COD
    t = c("monod_tren_v2_2026-12-06_ringkasan.csv")
    t = t[t.fitur == "cod"][["kelompok", "metode", "n_kultur", "median_nrmse", "n_kultur_lebih_baik_dari_median"]].round(3)
    L["Tren_COD_bentuk"] = (t.rename(columns={"kelompok": "Kelompok", "metode": "Bentuk", "n_kultur": "Kultur", "median_nrmse": "nRMSE median",
                                              "n_kultur_lebih_baik_dari_median": "Kultur lebih baik dari tren median"}),
                            "Pemilihan bentuk tren COD (LOCO); orde-1 dipilih karena parameternya teridentifikasi")

    L["Status_uji"] = (pd.DataFrame([
        ("AUC pembeda nyata vs sintetis", "sedang berjalan", "evaluate_kualitas_sintetis.py --tag monodk"),
        ("TSTR (latih sintetis saja)", "sedang berjalan", "ml_loco.py --latih sintetis --tag tstr_monodk"),
        ("World model di jendela 0-6 jam sesudah dosis", "sedang berjalan", "ml_loco_jendela.py (Monod, v8, VAR, tebakan nol)"),
        ("Kurva belajar (kultur nyata 3 / 6 / 13)", "sedang berjalan", "kurva_belajar.py"),
        ("5 pembanding seed 1-4, pola dosis pembanding 5 replikat", "belum dimulai", ""),
    ], columns=["Uji", "Status (7 Des)", "Skrip"]), "Uji yang hasilnya belum masuk paket ini")
    return L


def tulis_excel(L: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pen = pd.DataFrame([{"Lembar": k, "Isi": v[1]} for k, v in L.items()])
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for nama, (df, ket) in [("Penjelasan", (pen, "Evaluasi Monod-TimeVAE, 7 Des 2026. Semua angka dari augmentasi_rlhf/outputs/*.csv"))] + list(L.items()):
            df.to_excel(xw, sheet_name=nama[:31], index=False, startrow=2)
            ws = xw.sheets[nama[:31]]
            ws["A1"] = ket
            ws["A1"].font = Font(bold=True, size=12, color="12343B")
            for cel in ws[3]:
                cel.font = Font(bold=True, color="FFFFFF")
                cel.fill = PatternFill("solid", fgColor="12343B")
                cel.alignment = Alignment(wrap_text=True, vertical="center")
            for i, col in enumerate(df.columns, 1):
                lebar = max([len(str(col))] + [len(str(x)) for x in df[col].head(200)])
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, lebar + 2), 70)
            ws.freeze_panes = "A4"


README = """# Data Progres 7 Desember 2026

Paket ini berisi deck, 4 Excel, dan data untuk progres data sintetis (v5k5 -> pola dosis -> v8 -> Monod-TimeVAE).

## Isi
| Folder / file | Isi |
|---|---|
| `1_Deck/Deck_Dosen_2026-12-07.pptx` | Untuk dosen: latar belakang, v5k5, analisis pola dosis, v8, lanjutan Monod-TimeVAE (hasil yang sudah selesai) |
| `1_Deck/Deck_Pembimbing_Monod-TimeVAE_2026-12-07.pptx` | Untuk pembimbing: Monod-TimeVAE lengkap (model, kemiripan, pola dosis, 5 pembanding, uji kegunaan) |
| `2_Excel/01_Pola_dosis_data_nyata.xlsx` | Jadwal, kombinasi, dan kebijakan dosis per kultur (data nyata) |
| `2_Excel/02_Efek_dosis_dan_kepatuhan_v5k5_v8.xlsx` | Efek dosis di data nyata (lembar Efek_Dosis) dan kepatuhan v5k5/v8 terhadap pola itu |
| `2_Excel/03_Evaluasi_v5k5_vs_v8.xlsx` | Uji v5k5 vs v8: kemiripan, DCR, LOCO, TSTR, uji treatment |
| `2_Excel/04_Evaluasi_Monod-TimeVAE.xlsx` | **Baru.** Monod-TimeVAE vs v5k5 vs v8 dan 5 pembanding; mulai dari lembar `Ringkasan` |
| `3_Data/nyata/` | 14 kultur nyata (K1, K2, K4-K14, K16), per 15 menit |
| `3_Data/sintetis/` | 1 replikat tiap generator (model m0, 14 kultur, jadwal dosis nyata): v5k5, v8, Monod-TimeVAE |

## Cara baca singkat
- LOCO = 1 kultur nyata utuh disisihkan untuk uji, diulang 14 kali; generator tidak pernah melihat kultur uji.
- "Bermakna" = uji Wilcoxon berpasangan antar kultur, dikoreksi Holm (p < 0,05).
- World model = model yang menebak sensor 15 menit ke depan dari sensor sekarang + treatment (yang dipakai RLHF/PETS).
- v8 = v5k5 + kernel dosis; angka kepatuhan pola dosisnya melingkar (kernel dibuat dari pola yang sama).
- Monod-TimeVAE = TimeVAE 12 sensor + arah COD orde-1 (k dipotong ke k terkecil-terbesar kultur latih), tanpa info dosis.
  Replikatnya dirakit dari sintetis LOCO (tiap kultur dari model 13 kultur).

## Hasil utama
- Monod-TimeVAE setara v5k5/v8 dalam kemiripan dan world model (tidak merusak, belum menaikkan), lebih patuh pola dosis
  tanpa kernel, dan efek COD palsu hilang. Efek dosis pH/NH3/TSS/DO belum terbawa.
- Untuk prediksi treatment (detektor dosis) semua generator setara data nyata saja (lembar `Lampiran_detektor_dosis`).

## Belum ada di paket ini (sedang berjalan)
AUC pembeda Monod, TSTR, world model di jendela dosis, kurva belajar (lihat lembar `Status_uji`).
"""


def tambah_csv(zf, nama, df):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    zf.writestr(nama, buf.getvalue())


def main() -> int:
    for p in (ZIP, XL_BARU):
        if os.path.exists(p):
            raise SystemExit(f"Menolak menimpa {p}")
    hilang = [p for p in list(DECK.values()) + list(XL_LAMA.values()) + [JSON] if not os.path.exists(p)]
    if hilang:
        raise SystemExit("File sumber tidak ada:\n" + "\n".join(hilang))
    tulis_excel(lembar_excel(), XL_BARU)
    print("excel baru:", XL_BARU)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("README.md", README)
        for nama, p in {**DECK, **XL_LAMA, "2_Excel/04_Evaluasi_Monod-TimeVAE.xlsx": XL_BARU}.items():
            zf.write(p, nama)
        kultur = load_cultures(DATASET_PATH)
        assert len(kultur) == 14, sorted(kultur)
        for k, d in sorted(kultur.items()):
            tambah_csv(zf, f"3_Data/nyata/data_nyata_15mnt_K{k}.csv", d)
        for versi, folder in SINT.items():
            bag = [x[x.run_id.str.endswith("_v0")] for x in pd.read_csv(f"{folder}/synth_scale2000_m0_filtered.csv", chunksize=200_000)]
            df = pd.concat(bag, ignore_index=True)
            assert df.run_id.nunique() == 14, (versi, df.run_id.nunique())
            tambah_csv(zf, f"3_Data/sintetis/{versi}_replikat_m0.csv", df)
            print(versi, len(df), "baris")
    with zipfile.ZipFile(ZIP) as zf:
        print(len(zf.namelist()), "file")
    print("tersimpan", ZIP, f"{os.path.getsize(ZIP) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

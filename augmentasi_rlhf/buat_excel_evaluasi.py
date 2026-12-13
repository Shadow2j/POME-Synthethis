"""Excel ringkasan evaluasi data sintetis + contoh data sintetis vs nyata (14 Nov 2026; + uji treatment 15 Nov;
+ v7 aksi kausal & uji treatment langkah 2 v5/v7, 15 Nov).

Semua angka dibaca dari outputs/*.csv (tidak diketik tangan). Tidak menimpa file yg sudah ada.
Jalankan dari augmentasi_rlhf/:  python buat_excel_evaluasi.py [--out outputs/evaluasi_sintetis_2026-11-15d.xlsx] [--pets-l3 pets5]
--k5 (16 Nov): K5 ikut dipakai -> kolom v5k5 (14 kultur, generator utama) + uji treatment bertag k5 / pets5_k5;
default keluaran outputs/evaluasi_sintetis_2026-11-16_k5.xlsx. Juga sheet LOCO_Skew & kolom fold lebih dekat.
--hanya-terbaru (16 Nov): HANYA generator terbaru v5k5 (14 kultur) + uji treatment k5, tanpa kolom pembanding
v5/v7/biasa dan tanpa uji PETS LOCO augmentasi (itu hanya ada utk v5 13 kultur) -> evaluasi_sintetis_2026-11-16_v5k5.xlsx.
"""
import argparse
import os

import pandas as pd
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from timevae_similar import DATASET_PATH, load_cultures
from jalur_excel import jalur_excel

O = "outputs"
NAMA = {"cod": "COD", "bod": "BOD", "toc": "TOC", "tss": "TSS", "ph": "pH", "do": "DO", "tds": "TDS", "nh3": "NH3",
        "water_temp": "Suhu air", "air_temp": "Suhu udara", "humidity": "Kelembapan", "solar_radiation": "Radiasi"}
MODEL = {"LinearRegression": "LR", "RandomForest": "RF", "HistGradientBoosting": "HGB", "PETS": "PETS"}
PRIORITAS = ["cod", "ph", "do", "nh3", "tss"]
VERSI = {"v5": "Mode serupa v5", "v7": "Aksi kausal v7", "biasa": "TimeVAE biasa"}
# diisi main(): utama = generator utama, t = akhiran file uji treatment, pets = tag PETS langkah 3,
# l2 = versi -> akhiran file uji_treatment_l2
CFG = {"utama": "v5", "t": "", "pets": "pets5", "l2": {"v5": "", "v7": "_v7"}}


def rd(f):
    return pd.read_csv(os.path.join(O, f))


def ringkas_uji(f):
    """File ringkasan LOCO (ml_loco/pets) -> tabel rapi + hitungan signifikan."""
    s = rd(f)
    s["sig"] = s.p_holm < 0.05
    t = pd.DataFrame({"Model": s.model.map(MODEL), "Fitur": s.fitur.map(NAMA),
                      "Median selisih RMSE (%)": s.median_selisih_persen.round(2),
                      f"Fold membaik (/{int(s.n_fold.max())})": s.n_membaik, "Fold terburuk (%)": s.max_selisih_persen.round(1),
                      "p Holm": s.p_holm.round(4),
                      "Kesimpulan": s.apply(lambda r: ("lebih baik" if r.median_selisih_persen < 0 else "lebih buruk")
                                            if r.sig else "tidak berbeda nyata", axis=1)})
    n_baik = int((s.sig & (s.median_selisih_persen < 0)).sum())
    n_buruk = int((s.sig & (s.median_selisih_persen > 0)).sum())
    pri = s[s.fitur.isin(PRIORITAS)].median_selisih_persen
    return t, n_baik, n_buruk, len(s), (round(pri.min(), 1), round(pri.max(), 1))


def kualitas(v):
    d = rd(f"kualitas_sintetis_{v}_discriminator.csv")
    pp = rd(f"kualitas_sintetis_{v}_ringkas_ppt.csv").set_index("fitur")
    pf = rd(f"kualitas_sintetis_{v}_per_fitur.csv").set_index("fitur")
    h = rd(os.path.join(f"hafalan_{v}", "evaluasi_hafalan_dcr.csv"))
    return {"auc": round(d.loc[d.fitur_input == "state+delta+jam", "auc"].iloc[0], 3),
            "auc_jam": round(d.loc[d.fitur_input == "state+delta", "auc"].iloc[0], 3),
            "gap_mean": round(pp.gap_mean_persen.abs().max(), 1),
            "gap_std": f"{pp.gap_std_persen.max():.1f} s.d. {pp.gap_std_persen.min():.1f}",
            "d15": " / ".join(f"{pf.loc[f, 'rasio_std_delta15']:.2f}" for f in ("tss", "nh3", "solar_radiation")),
            "skew_do": round(pp.loc["do", "skew_sintetis"], 2),
            "dcr": f"{h.ratio.min():.1f} s.d. {h.ratio.max():.1f}", "pp": pp, "pf": pf, "d": d, "h": h}


PASANGAN = {("molase", "cod"), ("NaHCO3", "ph"), ("alga", "tss")}  # aksi -> fitur yg diharapkan bergerak (fisika)


def langkah2():
    """Uji treatment langkah 2 (generator dibangkitkan ulang dgn dosis dinolkan/digandakan) utk v5 & v7, bagian keluaran.
    Kolom model diisi dari nama file (file v7 berlabel lama TimeVAE_v5)."""
    out = {}
    for v, tag in CFG["l2"].items():
        out[v] = {j: rd(f"uji_treatment_l2{tag}_{j}.csv").query("latih == 'keluaran'").assign(model=VERSI[v])
                  for j in ("ringkasan", "sebelum_sesudah", "dosis_besar")}
    return out


def _sig_skill(r):
    """Ringkasan RMSE vs tebakan nol -> 'lebih baik / lebih buruk / total' (Holm < 0,05)."""
    s = r.p_holm < 0.05
    return f"{int((s & (r.median_skill > 0)).sum())} / {int((s & (r.median_skill < 0)).sum())} / {len(r)}"


def treatment():
    """Sheet uji treatment (uji_treatment.py langkah 1, uji_treatment_l3.py) -> dict nama sheet -> DataFrame.
    PETS dibaca dari uji_treatment_l3_<pets_tag>_* (pets5 = 5 seed, 15 Nov; pets = seed 0 saja)."""
    t, pets_tag, U = CFG["t"], CFG["pets"], CFG["utama"]
    g = rd(f"uji_treatment_l1{t}_gerbang.csv")
    b1 = rd(f"uji_treatment_l1{t}_dosis_besar.csv")
    sk = rd(f"uji_treatment_l1{t}_saklar_jumlah.csv")
    l3 = pd.concat([rd(f"uji_treatment_l3{t}_ringkasan.csv"), rd(f"uji_treatment_l3_{pets_tag}_ringkasan.csv")])
    rm = pd.concat([rd(f"uji_treatment_l3{t}_rmse_ringkasan.csv"), rd(f"uji_treatment_l3_{pets_tag}_rmse_ringkasan.csv")])
    b3 = pd.concat([rd(f"uji_treatment_l3{t}_dosis_besar.csv"), rd(f"uji_treatment_l3_{pets_tag}_dosis_besar.csv")])
    n_fold = int(rm.n_fold.max())
    utama = l3[[(a, f) in PASANGAN for a, f in zip(l3.aksi, l3.fitur)]]

    rows = [("LANGKAH 1: DATA NYATA (event study, tanpa model)", "", "", ""),
            ("Gerbang lulus (searah fisika & Holm per kultur < 0,05)", f"{int(g.lulus_kultur.sum())} / {len(g)}", "-",
             "baris aksi x fitur x horizon x generasi x subset; 0 = tidak ada efek dosis terukur")]
    for _, r in g[g.indikatif_kejadian].iterrows():
        rows.append((f"Indikatif (hanya unit kejadian): {r.aksi} -> {NAMA[r.fitur]} {r.horizon_jam} jam {r.generasi} ({r.subset})",
                     f"median {r.median_efek:.2f}; Holm kejadian {r.p_holm_kejadian_primer:.3f}, Holm kultur {r.p_holm_kultur_primer:.3f}",
                     "-", "kejadian dalam satu kultur tidak independen, jadi tidak dihitung lulus"))
    for _, r in b1[b1.horizon_jam.isin([1, 4])].iterrows():
        rows.append((f"Molase dosis besar (harapan >= {r.batas_harapan_mgL:.0f} mg/L), {r.generasi}, {r.horizon_jam} jam",
                     f"COD +{r.median_efek:.2f} dari harapan +{r.median_harapan:.1f} mg/L (rasio {r.median_rasio_efek_harapan:.3f}); "
                     f"{int(r.n_efek_min_separuh_harapan)}/{int(r.n_kejadian)} kejadian >= separuh", "-",
                     "harapan = neraca massa dari log pompa; rasio 1 = sesuai harapan"))
    for a, s in sk.groupby("aksi"):
        rows.append((f"Saklar {a} nyala/mati (semua kultur)", f"{int(s.n_saklar.sum())} saklar, "
                     f"{int(s.n_bersamaan_saklar_lain.sum())} bersamaan saklar lain", "-", "jarang dan hampir selalu bersamaan"))
    rows += [("", "", "", ""), ("LANGKAH 3: WORLD MODEL (LOCO, ubah 1 aksi, tahan aksi lain)", "", "", "")]

    def per_latih(fn):
        return tuple(fn(lat) for lat in ("nyata", "nyata+v5"))

    for m in ("LR", "RF", "HGB", "PETS"):
        d, du = l3[l3.model == m], utama[(utama.model == m) & (utama.skenario == "nol") & (utama.generasi == "K1-16")]
        seed = per_latih(lambda lat: int(d[d.latih == lat].n_seed.max()))
        rows.append((f"{m}: efek palsu (baris), seed {seed[0]} / {seed[1]}",
                     *per_latih(lambda lat: f"{int(d[d.latih == lat].efek_palsu.sum())} / {int((d.latih == lat).sum())}"),
                     "efek palsu = model memberi efek dosis Holm per kultur < 0,05 dan median |z| >= 0,5"))
        rows.append((f"{m}: |z| efek terbesar, pasangan utama, dosis dinolkan, K1-16",
                     *per_latih(lambda lat: f"{du[du.latih == lat].median_abs_z_model.max():.3f}"),
                     "z = efek prediksi / sebaran perubahan nyata; < 0,5 = kecil"))
        bb = b3[(b3.model == m) & (b3.generasi == "K1-16") & (b3.horizon_jam == 1)]
        rows.append((f"{m}: molase besar K1-16 1 jam, rasio prediksi/harapan (dinolkan / digandakan)",
                     *per_latih(lambda lat: " / ".join(f"{bb[(bb.latih == lat) & (bb.skenario == sc)].median_rasio_model_harapan.iloc[0]:.3f}"
                                                       for sc in ("nol", "ganda"))), "rasio 1 = model mengikuti neraca massa"))
        for jd, ket in (("dosis", "jendela sekitar dosis"), ("luar", "di luar jendela dosis")):
            rr = rm[(rm.model == m) & (rm.jendela == jd)]
            rows.append((f"{m}: RMSE vs tebakan nol, {ket}: lebih baik / lebih buruk / fitur",
                         *per_latih(lambda lat: _sig_skill(rr[rr.latih == lat])), f"signifikan = Wilcoxon {n_fold} fold + Holm < 0,05"))
    rinci = pd.DataFrame(rows, columns=["Ukuran", "Latih data nyata saja", f"Latih nyata + sintetis {U}", "Cara membaca"])

    # --- ringkasan sederhana: 1 pertanyaan = 1 baris, jawaban diturunkan dari angka CSV
    bv_r, bv_e = rd(f"uji_treatment_l3_banding_v5{t}_rmse.csv"), rd(f"uji_treatment_l3_banding_v5{t}_efek.csv")
    lulus = int(g.lulus_kultur.sum())
    mb = b1[(b1.generasi == "K1-16") & (b1.horizon_jam == 1)].iloc[0]
    n_sk = sk.groupby("aksi").n_saklar.sum()
    pct_bersama = sk.n_bersamaan_saklar_lain.sum() / sk.n_saklar.sum() * 100
    palsu = int(l3.efek_palsu.sum())
    pr = l3[l3.efek_palsu.astype(bool)].groupby(["model", "latih", "aksi", "fitur", "horizon_jam"], sort=False)
    palsu_rinci = "; ".join(f"{m} latih {lt}: {a} -> {f.upper()} {h} jam, efek {g.median_efek_model.iloc[0]:+.3g} "
                            f"(nyata {g.median_efek_nyata.iloc[0]:.3g}; skenario {', '.join(g.skenario)})"
                            for (m, lt, a, f, h), g in pr)
    bm = b3[(b3.generasi == "K1-16") & (b3.horizon_jam == 1)]
    rd_ = rm[rm.jendela == "dosis"]
    sig = rd_.p_holm < 0.05
    n_baik, n_buruk = int((sig & (rd_.median_skill > 0)).sum()), int((sig & (rd_.median_skill < 0)).sum())
    kv = bv_r.kesimpulan.value_counts()
    n_ev_beda = int((bv_e.kesimpulan != "tidak berbeda nyata").sum())
    # langkah 2: generator v5 / v7 dibangkitkan ulang dgn dosis dinolkan
    L2 = langkah2()
    gen = {}
    for v, d in L2.items():
        ss = d["sebelum_sesudah"]
        ss = ss[(ss.skenario == "nol") & [(a, f) in PASANGAN for a, f in zip(ss.aksi, ss.fitur)]]
        sm = d["ringkasan"]
        sm = sm[(sm.skenario == "nol") & (sm.generasi == "K1-16") & (sm.horizon_jam == 1)].set_index(["aksi", "fitur"])
        db = d["dosis_besar"]
        db = db[(db.skenario == "nol") & (db.generasi == "K1-16") & (db.horizon_jam == 1)].iloc[0]
        gen[v] = {"sebelum": ss["median_abs_efek_jam_-1"].max(), "sesudah": ss["median_abs_efek_jam_+1"].max(),
                  "cod": f"{int(sm.loc[('molase', 'cod'), 'n_kultur_model_naik'])}/{int(sm.loc[('molase', 'cod'), 'n_kultur_model_turun'])}",
                  "besar": db.median_efek_model, "harapan": db.median_harapan, "rasio": db.median_rasio_model_harapan,
                  "palsu": int(d["ringkasan"].efek_palsu.sum())}
    kausal = {v: g_["sebelum"] < 1e-9 for v, g_ in gen.items()}
    banding_v7 = "v5" in VERSI and "v7" in VERSI
    uv = {v: {nama: ringkas_uji(f"ml_loco_ringkasan_{j}_{v}_5seed.csv") for j, nama in (("tstr", "TSTR"), ("gen", "Augmentasi"))}
          for v in ("v5", "v7") if banding_v7}
    auc = {v: kualitas(v)["auc"] for v in ("v5", "v7") if banding_v7}
    tanya = [
        ("DATA NYATA", "Apakah dosis (molase, NaHCO3, alga) punya efek yang terukur?",
         "Tidak" if lulus == 0 else "Ya, sebagian",
         f"{lulus} dari {len(g)} uji lulus (arah sesuai fisika dan signifikan antar kultur)", "Treatment_L1_Gerbang"),
        ("DATA NYATA", "Molase dosis besar: seberapa naik COD dibanding harapan neraca massa?",
         "Hampir tidak naik" if mb.median_rasio_efek_harapan < 0.5 else "Naik sesuai harapan",
         f"1 jam sesudah dosis: naik {mb.median_efek:.1f} mg/L dari harapan {mb.median_harapan:.1f} mg/L "
         f"(≈{mb.median_rasio_efek_harapan * 100:.0f}% dari harapan; {int(mb.n_kejadian)} kejadian)", "Treatment_DosisBesar"),
        ("DATA NYATA", "Cukup datakah untuk menilai aerasi dan lampu?", "Tidak",
         f"aerasi {int(n_sk.get('aerasi', 0))} kali nyala/mati, lampu {int(n_sk.get('lampu', 0))} kali; "
         f"{pct_bersama:.0f}% terjadi bersamaan dengan saklar lain", "Treatment_L1_Saklar"),
        ("WORLD MODEL", "Apakah model mengarang efek dosis yang tidak ada di data?", "Tidak" if palsu == 0 else "Ya",
         f"{palsu} efek palsu dari {len(l3)} uji (LR, RF, HGB, PETS; latih nyata saja dan nyata + {U})"
         + (f"; rincian: {palsu_rinci}" if palsu else ""), "Treatment_L3_Utama"),
        ("WORLD MODEL", "Apakah model merespons dosis molase besar sesuai neraca massa?",
         "Tidak, responsnya hampir nol" if bm.median_rasio_model_harapan.abs().max() < 0.5 else "Ya",
         f"prediksi hanya {bm.median_rasio_model_harapan.min() * 100:.0f}% s.d. {bm.median_rasio_model_harapan.max() * 100:.0f}% "
         f"dari harapan; {int(bm.n_model_min_separuh_harapan.sum())} kejadian mencapai separuh harapan", "Treatment_DosisBesar"),
        ("WORLD MODEL", "Di sekitar dosis, apakah model lebih akurat dari tebakan 'tidak berubah'?",
         "Tidak" if n_baik == 0 else "Jarang",
         f"lebih baik di {n_baik}, lebih buruk di {n_buruk}, tidak berbeda nyata di {len(rd_) - n_baik - n_buruk} "
         f"dari {len(rd_)} uji (4 model x 2 cara latih x 12 fitur)", "Treatment_L3_RMSE"),
        ("SINTETIS v5", f"Apakah menambah data sintetis {U} membantu model?",
         "Tidak" if kv.get("v5 membantu", 0) <= kv.get("v5 memperburuk", 0) else "Sebagian",
         f"akurasi: membantu {kv.get('v5 membantu', 0)}, memperburuk {kv.get('v5 memperburuk', 0)}, tidak berbeda nyata "
         f"{kv.get('tidak berbeda nyata', 0)} dari {len(bv_r)} uji; efek dosis: {n_ev_beda} dari {len(bv_e)} uji berbeda nyata",
         "Treatment_v5_Akurasi, Treatment_v5_EfekDosis"),
        ("GENERATOR", "Apakah generator bereaksi terhadap dosis secara sebab-akibat (tidak berubah sebelum dosis)?",
         " ; ".join(f"{v}: {'ya' if kausal[v] else 'tidak'}" for v in gen),
         " ; ".join(f"{v}: |efek| 1 jam SEBELUM dosis maks {gen[v]['sebelum']:.3g}, 1 jam sesudah maks {gen[v]['sesudah']:.3g}"
                    for v in gen) + " (molase->COD, NaHCO3->pH, alga->TSS; dosis dinolkan)", "Treatment_L2_SebelumSesudah"),
        ("GENERATOR", "Apakah respons dosis generator sebesar neraca massa dan tanpa efek palsu?",
         "Tidak" if all(abs(g_["rasio"]) < 0.5 for g_ in gen.values()) else "Sebagian",
         " ; ".join(f"{v}: molase besar 1 jam {gen[v]['besar']:+.1f} dari harapan {gen[v]['harapan']:+.1f} mg/L, "
                    f"molase->COD kultur naik/turun {gen[v]['cod']}, efek palsu {gen[v]['palsu']} baris" for v in gen),
         "Treatment_L2_Generator, Treatment_DosisBesar"),
    ] + ([
        ("GENERATOR", "Apakah v7 (aksi sebab-akibat) lebih baik dari v5 sebagai data sintetis?",
         "Mirip; lebih mirip data nyata, TSTR lebih buruk" if uv["v7"]["TSTR"][2] > uv["v5"]["TSTR"][2] and auc["v7"] < auc["v5"]
         else "Lihat sheet Ringkasan",
         f"AUC pembeda v5 {auc['v5']} vs v7 {auc['v7']} (0,5 = tak terbedakan); TSTR lebih buruk di "
         f"{uv['v5']['TSTR'][2]} vs {uv['v7']['TSTR'][2]} dari {uv['v5']['TSTR'][3]} uji; augmentasi lebih baik/buruk "
         f"v5 {uv['v5']['Augmentasi'][1]}/{uv['v5']['Augmentasi'][2]}, v7 {uv['v7']['Augmentasi'][1]}/{uv['v7']['Augmentasi'][2]}",
         "Ringkasan, LOCO_TSTR"),
    ] if banding_v7 else []) + [
        ("KESIMPULAN", "Bisakah data ini mengajarkan efek dosis ke RLHF?", "Belum",
         "Perlu percobaan baru: kultur kontrol tanpa dosis, dosis tunggal yang tercatat, uji lab sebelum dan 1–4 jam sesudah dosis",
         ""),
    ]
    ring = pd.DataFrame(tanya, columns=["Bagian", "Pertanyaan", "Jawaban", "Angka kunci", "Lihat sheet"])
    ring.insert(0, "No", range(1, len(ring) + 1))
    ring.loc[len(ring)] = ["", "", "Catatan", "", "signifikan = uji Wilcoxon antar kultur/fold + koreksi Holm, p < 0,05; "
                           "semua angka dibaca dari outputs/uji_treatment_*.csv", ""]

    def v5_tabel(s, cols):
        s = s.copy()
        s["fitur"] = s.fitur.map(NAMA)
        return s[cols].round(4)
    v5_rmse = v5_tabel(bv_r, ["model", "jendela", "fitur", "median_selisih_persen", "n_fold_v5_membaik", "n_fold",
                              "p_holm", "kesimpulan"]).rename(columns={
        "median_selisih_persen": "Selisih RMSE v5 vs nyata (%), negatif = v5 lebih baik", "n_fold_v5_membaik": "Fold v5 membaik",
        "n_fold": "Jumlah fold", "jendela": "jendela (dosis = sekitar dosis)"})
    v5_efek = v5_tabel(bv_e, ["model", "aksi", "fitur", "horizon_jam", "generasi", "n_kultur", "median_galat_nyata",
                              "median_galat_nyata_v5", "n_kultur_v5_lebih_dekat", "p_holm", "kesimpulan"]).rename(columns={
        "median_galat_nyata": "Galat efek dosis, latih nyata", "median_galat_nyata_v5": "Galat efek dosis, latih nyata + v5",
        "n_kultur_v5_lebih_dekat": "Kultur v5 lebih dekat ke efek nyata"})

    gg = g[["aksi", "fitur", "horizon_jam", "generasi", "subset", "arah_fisika", "bukan_sinyal_logger", "n_kejadian", "n_kultur",
            "median_efek", "median_harapan_neraca_massa", "n_kultur_efek_naik", "n_kultur_efek_turun", "p_wilcoxon_kultur",
            "p_min_tercapai_kultur", "p_holm_kultur_primer", "p_holm_kejadian_primer", "searah_fisika", "lulus_kultur",
            "indikatif_kejadian"]].copy()
    gg["fitur"] = gg.fitur.map(NAMA)
    utama = utama.copy()
    utama["fitur"] = utama.fitur.map(NAMA)
    rm = rm.copy()
    rm["fitur"] = rm.fitur.map(NAMA)
    b1 = b1.assign(model="data nyata", latih="-", skenario="-").rename(
        columns={"median_efek": "median_efek_nyata", "median_rasio_efek_harapan": "median_rasio_nyata_harapan",
                 "n_efek_min_separuh_harapan": "n_nyata_min_separuh_harapan"})
    besar = pd.concat([b1, b3] + [d["dosis_besar"] for d in L2.values()])
    besar = besar[["model", "latih", "skenario"] + [c for c in besar.columns if c not in ("model", "latih", "skenario")]]
    l2 = pd.concat([d["ringkasan"] for d in L2.values()])
    l2 = l2[[(a, f) in PASANGAN for a, f in zip(l2.aksi, l2.fitur)]].drop(columns="latih")
    l2["fitur"] = l2.fitur.map(NAMA)
    l2ss = pd.concat([d["sebelum_sesudah"] for d in L2.values()]).drop(columns="latih")
    l2ss["fitur"] = l2ss.fitur.map(NAMA)
    l2ss = l2ss[["model"] + [c for c in l2ss.columns if c != "model"]]
    return {"Treatment_Ringkasan": ring, "Treatment_Rinci": rinci, "Treatment_L1_Gerbang": gg.round(4),
            "Treatment_L1_Saklar": sk.round(1), "Treatment_L3_Utama": utama.round(4), "Treatment_L3_RMSE": rm.round(4),
            "Treatment_DosisBesar": besar.round(3), "Treatment_v5_Akurasi": v5_rmse, "Treatment_v5_EfekDosis": v5_efek,
            "Treatment_L2_Generator": l2.round(4), "Treatment_L2_SebelumSesudah": l2ss.round(5)}


def loco_skew():
    """Per versi x fitur: dari mana selisih skew LOCO datang (dibaca dari *_5seed_per_fold.csv)."""
    out = []
    for vv in VERSI:
        d = rd(f"loco_distribusi_gen_{vv}_5seed_per_fold.csv")
        d = d.assign(ds=(d.sintetis_skew - d.nyata_k_skew).abs(), dn=(d.nyata_lain_skew - d.nyata_k_skew).abs())
        for f, x in d.groupby("fitur", sort=False):
            out.append({"Versi": VERSI[vv], "Fitur": NAMA[f], "Jumlah fold": len(x),
                        "Skew kultur uji: min": x.nyata_k_skew.min(), "Skew kultur uji: maks": x.nyata_k_skew.max(),
                        "Median skew kultur uji": x.nyata_k_skew.median(), "Median skew sintetis": x.sintetis_skew.median(),
                        "Median skew nyata lain": x.nyata_lain_skew.median(),
                        "Median |selisih| sintetis": x.ds.median(), "Median |selisih| nyata lain": x.dn.median(),
                        "Fold sintetis lebih dekat dari nyata lain": int((x.ds < x.dn).sum()),
                        "Fold meleset searah nyata lain": int(((x.sintetis_skew - x.nyata_k_skew) * (x.nyata_lain_skew - x.nyata_k_skew) > 0).sum()),
                        "Fold sintetis lebih landai (|skew| lebih kecil)": int((x.sintetis_skew.abs() < x.nyata_k_skew.abs()).sum())})
    return pd.DataFrame(out).round(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="bawaan evaluasi_sintetis_2026-11-15d.xlsx, atau _2026-11-16_k5 dgn --k5")
    ap.add_argument("--k5", action="store_true", help="tambah v5k5 (K5 ikut dipakai) sbg generator utama")
    ap.add_argument("--pets-l3", default="pets5", help="tag PETS langkah 3: pets5 (5 seed) atau pets (seed 0)")
    ap.add_argument("--hanya-terbaru", action="store_true", help="hanya v5k5 (14 kultur), tanpa versi pembanding")
    args = ap.parse_args()
    if args.hanya_terbaru:
        args.k5 = True
        VERSI.clear()
    CFG["pets"] = args.pets_l3
    if args.k5:
        VERSI["v5k5"] = "v5 + K5 (14 kultur)"
        CFG.update(utama="v5k5", t="_k5", pets=f"{args.pets_l3}_k5",
                   l2={"v5k5": "_k5"} if args.hanya_terbaru else {"v5": "", "v7": "_v7", "v5k5": "_k5"})
    args.out = args.out or jalur_excel(os.path.join(O, "evaluasi_sintetis_2026-11-16_v5k5.xlsx" if args.hanya_terbaru else
                                        "evaluasi_sintetis_2026-11-16_k5.xlsx" if args.k5 else "evaluasi_sintetis_2026-11-15d.xlsx"))
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} sudah ada, tidak ditimpa (pakai --out lain)")

    K = {v: kualitas(v) for v in VERSI}
    U = {}
    for v in VERSI:
        for j, nama in (("tstr", "TSTR"), ("gen", "Augmentasi")):
            U[(v, nama)] = ringkas_uji(f"ml_loco_ringkasan_{j}_{v}_5seed.csv")
    P = {"PETS LOCO, sintetis acak 1x": ringkas_uji("pets_loco_ringkasan_pets_v5_5seed.csv"),
         "PETS LOCO, seleksi low-confidence (ADLC)": ringkas_uji("pets_loco_ringkasan_pets_v5_lowconf_5seed.csv")} if "v5" in VERSI else {}
    w = rd("pets_waktu_ringkasan_pets_waktu_v5_5seed.csv")
    for kond, label in (("acak1", "PETS split waktu, sintetis acak 1x"), ("lowconf0.05", "PETS split waktu, low-confidence")) if P else ():
        tmp = os.path.join(O, f"_tmp_{kond}.csv")
        w[w.rasio == kond].to_csv(tmp, index=False)
        P[label] = ringkas_uji(os.path.basename(tmp))
        os.remove(tmp)

    # --- Ringkasan
    UR = tuple(v for v in ("biasa", "v5", "v7", "v5k5") if v in VERSI)  # urutan kolom Ringkasan
    kos = ("",) * (len(UR) + 2)

    def baris(label, key, ket):
        return (label, *(K[vv][key] for vv in UR), ket)
    v = K["v5"] if "v5" in K else K[CFG["utama"]]  # kolom "nyata": 13 kultur bila ada v5, 14 kultur bila hanya v5k5
    rows = [("KEMIRIPAN DENGAN DATA NYATA (set skala 2000)",) + kos[1:],
            baris("AUC pembeda 15 menit, state+perubahan+jam", "auc", "0,5 = tidak bisa dibedakan dari nyata; 1 = langsung ketahuan"),
            baris("AUC pembeda per jam, state+perubahan", "auc_jam", "sama"),
            baris("Gap mean terbesar (%)", "gap_mean", "selisih rata-rata sintetis vs nyata"),
            baris("Gap std (%), terbaik s.d. terburuk", "gap_std", "negatif = sebaran sintetis lebih sempit"),
            baris("Rasio std perubahan 15 menit TSS / NH3 / Radiasi", "d15", "1 = loncatan sama dengan sensor nyata"),
            baris(f"Skew DO (nyata {v['pp'].loc['do', 'skew_nyata']:.2f})", "skew_do", "bentuk ekor sebaran DO"),
            baris("Cek hafalan DCR (rasio, 5 model)", "dcr", ">= 1 = aman, bukan salinan data nyata"),
            kos, ("UJI MODEL ML, LOCO 14 kultur x 5 seed (36 fitur x model)" if args.hanya_terbaru else
                  "UJI MODEL ML, LOCO 13 kultur (v5k5: 14) x 5 seed (36 fitur x model)" if args.k5 else "UJI MODEL ML, LOCO 13 kultur x 5 seed (36 fitur x model)",) + kos[1:]]
    for nama in ("TSTR", "Augmentasi"):
        ket = "latih sintetis saja, uji kultur baru" if nama == "TSTR" else "latih nyata + sintetis, uji kultur baru"
        rows.append((f"{nama}: signifikan lebih baik / lebih buruk / tidak berbeda",
                     *(f"{r[1]} / {r[2]} / {r[3] - r[1] - r[2]}" for r in (U[(vv, nama)] for vv in UR)), ket))
    n = rd(f"pembanding_nol_ringkasan_tstr_{UR[0]}_5seed.csv")
    n = n[n.model == "RandomForest"].set_index("fitur")
    rows.append(("Tebakan nol vs RF data nyata: NH3 / Radiasi / TSS (%)",
                 " / ".join(f"{n.loc[f, 'median_nol_vs_base']:.1f}" for f in ("nh3", "solar_radiation", "tss")), *(["(sama)"] * (len(UR) - 1)),
                 "negatif = tebakan 'tidak berubah' lebih akurat dari model data nyata"))
    if P:
        rows += [kos, ("PETS WORLD MODEL (paket_rlhf), generator v5",) + kos[1:]]
    for label, r in P.items():
        rows.append((label, "", f"{r[1]} / {r[2]} / {r[3] - r[1] - r[2]}", *([""] * (len(UR) - 2)),
                     f"lebih baik / lebih buruk / tidak berbeda; median fitur prioritas {r[4][0]} s.d. {r[4][1]}%"))
    ringkasan = pd.DataFrame(rows, columns=["Ukuran", *(VERSI[vv] for vv in UR), "Cara membaca"])

    # --- per fitur
    pf = []
    for f in NAMA:
        r = {"Fitur": NAMA[f], "Mean nyata": v["pp"].loc[f, "mean_nyata"], "Std nyata": v["pp"].loc[f, "std_nyata"],
             "Skew nyata": v["pp"].loc[f, "skew_nyata"]}
        for vv in VERSI:
            k = K[vv]
            r.update({f"Mean {vv}": k["pp"].loc[f, "mean_sintetis"], f"Gap mean % {vv}": k["pp"].loc[f, "gap_mean_persen"],
                      f"Gap std % {vv}": k["pp"].loc[f, "gap_std_persen"], f"Skew {vv}": k["pp"].loc[f, "skew_sintetis"],
                      f"KS {vv}": k["pf"].loc[f, "ks"], f"Rasio std perubahan 15 mnt {vv}": k["pf"].loc[f, "rasio_std_delta15"],
                      f"Amplitudo harian {vv}": k["pf"].loc[f, "amp_harian_sintetis"]})
        r["Amplitudo harian nyata"] = v["pf"].loc[f, "amp_harian_nyata"]
        pf.append(r)
    per_fitur = pd.DataFrame(pf).round(3)

    disk = pd.concat([K[vv]["d"].set_index(["skala", "fitur_input"]).auc.rename(f"AUC {VERSI[vv]}") for vv in VERSI],
                     axis=1).round(3).reset_index().rename(columns={"skala": "Skala", "fitur_input": "Fitur input"})
    dcr = pd.concat([K[vv]["h"].assign(Versi=VERSI[vv]) for vv in VERSI])[["Versi", "file", "min_dist_synth", "min_dist_real", "ratio", "verdict"]]
    dcr.columns = ["Versi", "File", "Jarak sintetis->nyata", "Jarak nyata->nyata", "Rasio", "Putusan"]

    def gabung_uji(nama):
        return pd.concat([U[(vv, nama)][0].set_index(["Model", "Fitur"]).add_suffix(f" | {vv}") for vv in VERSI],
                         axis=1).reset_index()

    LD = {vv: rd(f"loco_distribusi_gen_{vv}_5seed_ringkasan.csv").set_index("fitur") for vv in VERSI}
    L = next(iter(LD.values()))
    NF = {vv: len(rd(f"loco_distribusi_gen_{vv}_5seed_per_fold.csv").fold_uji.unique()) for vv in LD}
    # patokan "nyata lain" bergantung pada set kultur LOCO -> satu kolom per jumlah fold (13 = v5/v7/biasa, 14 = v5k5)
    PAT = {n: next(vv for vv in LD if NF[vv] == n) for n in sorted(set(NF.values()))}
    dist = {"Fitur": [NAMA[f] for f in L.index]}
    for label, kol, lain in (("Gap mean %", "median_abs_gap_mean_sintetis", "median_abs_gap_mean_nyata_lain"),
                             ("KS", "median_ks_sintetis", "median_ks_nyata_lain"),
                             ("Selisih skew", "median_abs_selisih_skew_sintetis", "median_abs_selisih_skew_nyata_lain")):
        for vv, t in LD.items():
            dist[f"{label} {vv}"] = t.loc[L.index, kol].values
        for n, vv in PAT.items():
            dist[f"{label} nyata lain" + (f" ({n} kultur)" if len(PAT) > 1 else "")] = LD[vv].loc[L.index, lain].values
    for label, kol in (("KS", "n_fold_ks_sintetis_lebih_dekat"), ("skew", "n_fold_skew_sintetis_lebih_dekat")):
        for vv, t in LD.items():
            dist[f"Fold {label} sintetis lebih dekat dari nyata lain {vv} (/{NF[vv]})"] = t.loc[L.index, kol].values
    dist = pd.DataFrame(dist).round(3)
    skew = loco_skew()
    nol = pd.concat([rd(f"pembanding_nol_ringkasan_tstr_{vv}_5seed.csv").assign(Versi=VERSI[vv]) for vv in VERSI])
    nol = pd.DataFrame({"Versi": nol.Versi, "Model": nol.model.map(MODEL), "Fitur": nol.fitur.map(NAMA),
                        "TSTR vs model nyata (%)": nol.median_selisih_aug_vs_base.round(1),
                        "Tebakan nol vs model nyata (%)": nol.median_nol_vs_base.round(1),
                        "TSTR vs tebakan nol (%)": nol.median_aug_vs_nol.round(1)})
    pets = pd.concat([r[0].assign(Uji=label) for label, r in P.items()]) if P else None
    if P:
        pets = pets[["Uji"] + [c for c in pets.columns if c != "Uji"]]

    # --- contoh data: 1 kultivasi sintetis (1 hari pertama) vs kultur nyata asalnya pada jam yg sama
    syn = pd.read_csv(os.path.join(O, f"scale2000_{CFG['utama']}", "synth_scale2000_m0_filtered.csv"), nrows=400)
    rid = syn.run_id.iloc[0]
    syn = syn[syn.run_id == rid].head(96)
    k = int(syn.kultur_asli.iloc[0])
    real = load_cultures(DATASET_PATH)[k]
    real["timestamp"] = pd.to_datetime(real.timestamp)
    syn["timestamp"] = pd.to_datetime(syn.timestamp)
    real = real[real.timestamp.isin(syn.timestamp)]
    banding = syn[["timestamp"]].reset_index(drop=True)
    for f in ["cod", "ph", "do", "nh3", "tss", "water_temp"]:
        m = syn[["timestamp", f]].merge(real[["timestamp", f]], on="timestamp", how="left", suffixes=("_s", "_n"))
        banding[f"{NAMA[f]} nyata"] = m[f + "_n"].round(3)
        banding[f"{NAMA[f]} sintetis"] = m[f + "_s"].round(3)
    contoh_s = syn.round(3)
    contoh_n = real.head(96).round(3)

    kolom = pd.DataFrame([
        ("timestamp", "waktu, interval 15 menit"), ("run_id", "nama kultivasi sintetis: kultivasi_<asal>_sintetis_m<model>_v<varian>"),
        ("kultur_asli", "kultur nyata yg jendelanya dipakai sbg pijakan"), ("kelompok_pola", "pulih / tidak (pola OD680 kultur asal)"),
        ("is_treatment", "selalu 1 (tidak ada kultur kontrol)"),
        ("cod, bod, toc, tss, tds, nh3", "mg/L; BOD/TOC diturunkan dari COD"), ("ph", "-"), ("do", "mg/L"),
        ("water_temp, air_temp", "derajat C"), ("humidity", "%"), ("solar_radiation", "satuan sensor"),
        ("aeration_level, light_pwm, nahco3_dose, algae_dose, molasses_dose",
         "AKSI: disalin dari kultur nyata asal, tidak dibangkitkan"),
    ], columns=["Kolom", "Arti"])
    sumber = pd.DataFrame([
        ("Ringkasan", "gabungan semua sheet di bawah"),
        ("Kualitas_per_fitur", "kualitas_sintetis_{" + ",".join(VERSI) + "}_{ringkas_ppt,per_fitur}.csv"),
        ("Diskriminator", "kualitas_sintetis_{" + ",".join(VERSI) + "}_discriminator.csv"),
        ("Hafalan_DCR", "hafalan_{" + ",".join(VERSI) + "}/evaluasi_hafalan_dcr.csv"),
        ("LOCO_TSTR / LOCO_Augmentasi", "ml_loco_ringkasan_{tstr,gen}_{" + ",".join(VERSI) + "}_5seed.csv; selisih RMSE vs model data nyata, negatif = lebih baik; signifikan = Wilcoxon + Holm p < 0,05"),
        ("LOCO_Distribusi", "loco_distribusi_gen_<versi>_5seed_ringkasan.csv; median 13 fold (v5k5: 14); "
                            "Fold ... lebih dekat = fold di mana sintetis lebih dekat ke kultur uji daripada data nyata kultur lain"),
        ("LOCO_Skew", "loco_distribusi_gen_<versi>_5seed_per_fold.csv: rentang skew kultur nyata, arah & kelandaian sintetis per fold"),
        ("Versi", "; ".join(f"{k} = {v}" for k, v in VERSI.items()) + "; uji treatment memakai " + CFG["utama"]
                  + (" (file uji_treatment_*_k5, 14 kultur)" if CFG["t"] else "")),
        ("Tebakan_Nol", "pembanding_nol_ringkasan_tstr_{" + ",".join(VERSI) + "}_5seed.csv"),
        ("PETS", "pets_loco_ringkasan_pets_v5[_lowconf]_5seed.csv, pets_waktu_ringkasan_pets_waktu_v5_5seed.csv"),
        ("Contoh_*", f"scale2000_{CFG['utama']}/synth_scale2000_m0_filtered.csv ({rid}, 96 baris = 1 hari) dan data nyata K{k} jam yg sama"),
        ("Treatment_Ringkasan", "pertanyaan utama uji treatment + jawaban; angka dari sheet Treatment_* di bawah"),
        ("Treatment_Rinci", "ringkasan lama per model x cara latih (lebih rinci)"),
        ("Treatment_L1_Gerbang", "uji_treatment_l1_gerbang.csv (uji_treatment.py --langkah 1); efek = dosis - pembanding tanpa dosis"),
        ("Treatment_L1_Saklar", "uji_treatment_l1_saklar_jumlah.csv"),
        ("Treatment_L3_Utama", f"uji_treatment_l3[_{args.pets_l3}]_ringkasan.csv, hanya molase->COD, NaHCO3->pH, alga->TSS (semua baris ada di CSV)"),
        ("Treatment_L3_RMSE", f"uji_treatment_l3[_{args.pets_l3}]_rmse_ringkasan.csv; skill = 1 - RMSE model / RMSE tebakan nol, positif = model lebih baik"),
        ("Treatment_DosisBesar", f"uji_treatment_l1_dosis_besar.csv + uji_treatment_l3[_{args.pets_l3}]_dosis_besar.csv + "
                                 "uji_treatment_l2[_v7]_dosis_besar.csv (molase, harapan >= 20 mg/L)"),
        ("Treatment_v5_Akurasi / Treatment_v5_EfekDosis", "uji_treatment_l3_banding_v5_{rmse,efek}.csv (banding_treatment_v5.py): latih nyata + v5 vs nyata saja"),
        ("Treatment_L2_Generator", "uji_treatment_l2[_v7]_ringkasan.csv (uji_treatment.py --langkah 2), bagian keluaran, pasangan utama: "
                                   "generator v5/v7 dibangkitkan ulang dgn dosis dinolkan/digandakan; efek = asli - skenario"),
        ("Treatment_L2_SebelumSesudah", "uji_treatment_l2[_v7]_sebelum_sesudah.csv: median |efek| 24 & 1 jam SEBELUM dosis dan 1 & 4 jam "
                                        "sesudah; sebelum dosis harus 0 kalau generator sebab-akibat"),
        ("Aksi kausal v7", "TimeVAE TIMEVAE_AKSI=kausal (alat/run_v7.ps1); ringkasan v5 vs v7 juga di banding_v5_v7_ringkas.csv"),
    ], columns=["Sheet", "Sumber (folder outputs/)"])
    if not P:
        sumber = sumber[~sumber.Sheet.isin(["PETS", "Aksi kausal v7"])].reset_index(drop=True)
        sumber.loc[len(sumber)] = ("Catatan", "Hanya generator terbaru v5k5 (14 kultur). Uji PETS LOCO augmentasi (sintetis acak / "
                                   "low-confidence) hanya pernah dijalankan dgn v5 13 kultur, jadi tidak dimasukkan; PETS tetap ada "
                                   "di uji treatment langkah 3 (Treatment_*). Pembanding v5/v7/biasa: evaluasi_sintetis_2026-11-16_k5.xlsx")

    T = treatment()
    sheets = {"Ringkasan": ringkasan, "Treatment_Ringkasan": T.pop("Treatment_Ringkasan"), "Kualitas_per_fitur": per_fitur, "Diskriminator": disk, "Hafalan_DCR": dcr,
              "LOCO_TSTR": gabung_uji("TSTR"), "LOCO_Augmentasi": gabung_uji("Augmentasi"), "LOCO_Distribusi": dist, "LOCO_Skew": skew,
              "Tebakan_Nol": nol, **({"PETS": pets} if P else {}), **T, "Contoh_Banding": banding, "Contoh_Sintetis": contoh_s,
              "Contoh_Nyata": contoh_n, "Daftar_Kolom": kolom, "Sumber": sumber}
    head = PatternFill("solid", fgColor="1F4E5A")
    seksi = PatternFill("solid", fgColor="DCEBE7")
    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for c in ws[1]:
                c.font, c.fill = Font(bold=True, color="FFFFFF"), head
                c.alignment = Alignment(wrap_text=True, vertical="center")
            ringkas = name in ("Ringkasan", "Treatment_Ringkasan", "Treatment_Rinci", "Sumber", "Daftar_Kolom")
            ws.freeze_panes = "A2" if ringkas else "B2"
            if name.startswith("Treatment_") and not ringkas:
                ws.auto_filter.ref = ws.dimensions
            for i, col in enumerate(df.columns, 1):
                lebar = max([len(str(col))] + [len(str(x)) for x in df[col].head(200)])
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, lebar + 2), 70)
            if any(str(c).startswith("Kesimpulan") for c in df.columns):
                for j, col in enumerate(df.columns, 1):
                    if col.startswith("Kesimpulan"):
                        for r in range(2, len(df) + 2):
                            c = ws.cell(r, j)
                            c.font = Font(bold=c.value != "tidak berbeda nyata",
                                          color={"lebih baik": "1B7F3B", "lebih buruk": "B23B2E"}.get(c.value, "000000"))
            if name.startswith("Treatment_v5_"):
                j = list(df.columns).index("kesimpulan") + 1
                for r in range(2, len(df) + 2):
                    c = ws.cell(r, j)
                    c.font = Font(bold=c.value != "tidak berbeda nyata",
                                  color={"v5 membantu": "1B7F3B", "v5 memperburuk": "B23B2E"}.get(c.value, "000000"))
        ws = xw.sheets["Treatment_Ringkasan"]  # tabel tanya-jawab: lebar tetap, teks dibungkus
        warna = {"DATA NYATA": "EAF2F8", "WORLD MODEL": "FEF5E7", "SINTETIS v5": "EAF7EE", "GENERATOR": "FDEDEC", "KESIMPULAN": "F4ECF7"}
        for j, w in enumerate((5, 14, 48, 24, 75, 30), 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        for r in range(2, len(sheets["Treatment_Ringkasan"]) + 2):
            isi = [ws.cell(r, j).value for j in range(1, 7)]
            baris = max(1, *(-(-len(str(v or "")) // (w - 2)) for v, w in zip(isi, (5, 14, 48, 24, 75, 30))))
            ws.row_dimensions[r].height = 16 * baris + 4
            for j in range(1, 7):
                c = ws.cell(r, j)
                c.alignment = Alignment(wrap_text=True, vertical="top")
                if isi[1] in warna:
                    c.fill = PatternFill("solid", fgColor=warna[isi[1]])
            ws.cell(r, 4).font = Font(bold=True, size=12)
            if isi[2] == "Catatan":
                for j in range(1, 7):
                    ws.cell(r, j).font = Font(italic=True, color="555555")
        for name in ("Ringkasan", "Treatment_Rinci"):
            ws = xw.sheets[name]
            nk = len(sheets[name].columns)
            for r in range(2, len(sheets[name]) + 2):
                if ws.cell(r, 1).value and not any(ws.cell(r, j).value for j in range(2, nk + 1)):
                    for j in range(1, nk + 1):
                        ws.cell(r, j).fill = seksi
                    ws.cell(r, 1).font = Font(bold=True)
        ws = xw.sheets["Contoh_Banding"]
        for i, (f, kol) in enumerate((("COD", 2), ("NH3", 8))):
            ch = LineChart()
            ch.title, ch.height, ch.width = f"{f}: nyata vs sintetis (K{k}, hari pertama)", 7, 16
            ch.add_data(Reference(ws, min_col=kol, max_col=kol + 1, min_row=1, max_row=len(banding) + 1), titles_from_data=True)
            ws.add_chart(ch, f"O{2 + i * 16}")
    print("tersimpan:", args.out, "| contoh:", rid, "vs K", k, "| baris banding", len(banding),
          "| nyata cocok", int(banding.filter(like="nyata").notna().all(axis=1).sum()))


if __name__ == "__main__":
    main()

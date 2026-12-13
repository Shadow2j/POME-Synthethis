"""Daftar kebutuhan data/info dari tim + alasan + bukti & TABEL DATA LENGKAP dari data nyata
-> docs/KEBUTUHAN_DATA_TREATMENT_2026-11-19.md.

Semua angka dari keluaran skrip / data (tidak diketik tangan): buat_excel_treatment_sintetis.keterbatasan() / contoh_k1()
(sebab_treatment_2026-11-17_*.csv, cek_log_dosis_2026-11-16.xlsx, uji_tanam_realistis_*), outputs/pola_treatment_2026-11-18_*.csv,
uji_treatment_l1_k5_gerbang.csv, dan rasio TSS/kekeruhan dihitung langsung dari GABUNGAN_sensor_menit.csv. Menolak menimpa.
    python buat_kebutuhan_tim.py
"""
import os
import sys

import pandas as pd

import buat_excel_treatment_sintetis as bt

OUT = os.path.join("..", "docs", "KEBUTUHAN_DATA_TREATMENT_2026-11-19.md")
POLA = os.path.join("outputs", "pola_treatment_2026-11-18_{}.csv")
O = "outputs"


def md(df, nd=2):
    """DataFrame -> tabel Markdown (angka dibulatkan nd desimal, NaN = '-')."""
    def sel(v):
        if isinstance(v, float):
            if pd.isna(v):
                return "-"
            return f"{v:.{nd}f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else f"{v:.3g}"
        return str(v).replace("|", "/").replace("\n", " ")
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(sel(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def tss_kekeruhan():
    """Per kultur dari data per menit: rasio TSS / kekeruhan (+ korelasi) dan BOD / COD (baris dgn keduanya > 0)."""
    from ml_loco import FOLDS
    from timevae_similar import DATASET_PATH
    d = pd.read_csv(DATASET_PATH, usecols=["kultivasi", "1_turbidity(NTU)", "1_tss(mg/L)", "1_cod(mg/L)", "1_bod(mg/L)"])
    d = d[d.kultivasi.isin(FOLDS)]
    rows = []
    for k, g in d.groupby("kultivasi"):
        t = g[(g["1_turbidity(NTU)"] > 0) & (g["1_tss(mg/L)"] > 0)]
        r = t["1_tss(mg/L)"] / t["1_turbidity(NTU)"]
        c = g[g["1_cod(mg/L)"] > 0]
        rb = c["1_bod(mg/L)"] / c["1_cod(mg/L)"]
        rows.append({"kultur": k, "menit data": len(t), "median TSS/kekeruhan": r.median(), "p1 rasio": r.quantile(0.01),
                     "p99 rasio": r.quantile(0.99), "korelasi Pearson": t["1_tss(mg/L)"].corr(t["1_turbidity(NTU)"]),
                     "median BOD/COD": rb.median(), "p1 BOD/COD": rb.quantile(0.01), "p99 BOD/COD": rb.quantile(0.99)})
    return pd.DataFrame(rows)


def pompa_jadwal(pp):
    """Dari nyala pompa 5 detik: % nyala tepat di detik 0 menit 0 (jam genap / ganjil), volume tersering per kultur x pompa."""
    pp = pp.assign(mulai=pd.to_datetime(pp.mulai))
    m = pp.mulai
    pp["tepat_jam"] = m.dt.minute == 0
    rows = []
    for (k, nama), g in pp.groupby(["kultur", "pompa"]):
        vc = g.mL_nyala.round(2).value_counts()
        rows.append({"kultur": k, "pompa": nama, "nyala": len(g), "% di menit :00": g.tepat_jam.mean() * 100,
                     "% di menit :00 jam genap": (g.tepat_jam & (g.mulai.dt.hour % 2 == 0)).mean() * 100,
                     "volume berbeda": len(vc), "volume tersering (mL)": vc.index[0], "% nyala dgn volume tersering": vc.iloc[0] / len(g) * 100,
                     "mL terbesar dlm 1 baris 5 dtk": g.mL_per_baris_maks.max(),
                     "debit tersirat maks (mL/dtk)": (g.mL_nyala / g.lama_detik).max()})
    return pd.DataFrame(rows)


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"Menolak menimpa {OUT}")
    contoh, ket = bt.contoh_k1()
    kb = bt.keterbatasan(ket).set_index("Keterbatasan")["Bukti dari data nyata"]

    def b(awal):
        x = [v for k, v in kb.items() if k.startswith(awal)]
        assert len(x) == 1, awal
        return x[0]

    tm = pd.read_csv(POLA.format("Temuan"))
    t = lambda topik: [r for r in tm[tm.topik == topik].iloc[:, 1]]
    g = pd.read_csv(os.path.join(O, "uji_treatment_l1_k5_gerbang.csv"))
    nv = pd.read_csv(bt.SEBAB.format("Neraca_Volume"))
    jd = pd.read_csv(POLA.format("Jadwal_per_kultur"))
    lama = jd.drop_duplicates("kultur").set_index("kultur").lama_kultivasi_hari
    lab = nv.set_index("kultur").n_sampel_lab
    per_hari = lab / lama.reindex(lab.index)
    tk = tss_kekeruhan()
    C5 = lambda n: pd.read_csv(os.path.join(O, f"cek_5detik_2026-11-19_{n}.csv"))
    t5 = C5("Temuan")
    f5 = lambda topik: list(t5[t5.topik.str.startswith(topik)].iloc[:, 1])
    pp = C5("Pompa_nyala")
    pj = pompa_jadwal(pp)
    sg5, rs5 = C5("Sinyal_5detik"), C5("Respons_ringkasan")
    besar = pp.loc[pp.mL_nyala.idxmax()]
    t_tss = tk[["kultur", "menit data", "median TSS/kekeruhan", "p1 rasio", "p99 rasio", "korelasi Pearson"]]
    t_bod = tk[["kultur", "median BOD/COD", "p1 BOD/COD", "p99 BOD/COD"]]

    # --- tabel data lengkap
    xl = pd.ExcelFile(bt.LOG_DOSIS)
    rk = xl.parse("Ringkasan_per_Kultur")
    t_rk = rk[["Kultur", "Hari data lab", "molase: lab mL", "molase: pompa mL", "molase: pompa / lab", "NaHCO3: lab mL",
               "NaHCO3: pompa mL", "NaHCO3: pompa / lab", "alga: lab mL", "alga: pompa mL", "alga: pompa / lab", "Kesimpulan"]]
    t_k1 = xl.parse("Contoh_K1")
    t_nv = nv[["kultur", "volume_reaktor_mL", "pompa_NaHCO3_mL", "pompa_molase_mL", "pompa_alga_mL", "pompa_total_mL",
               "pompa_total_per_volume_reaktor", "lab_total_mL", "status"]]
    t_pg = pd.read_csv(bt.SEBAB.format("Pengenceran_NH3"))[["kultur", "t_mulai", "v_NaHCO3", "v_molase", "v_alga", "v_total",
                                                             "nilai_sebelum", "harapan", "efek", "rasio_teramati_per_harapan"]]
    t_pg = t_pg.rename(columns={"nilai_sebelum": "NH3 sebelum (mg/L)", "harapan": "harapan pengenceran (mg/L)",
                                "efek": "teramati (mg/L)", "rasio_teramati_per_harapan": "rasio teramati/harapan"})
    vs = pd.read_csv(bt.SEBAB.format("Validitas_Sensor"))
    t_vs = vs[["kultur", "variabel", "n_titik_lab", "median_sensor", "median_lab", "median_selisih_abs", "sd_sensor_jam",
               "selisih_per_sd", "catatan_TEMUAN_5Nov", "nilai_sama_dgn_lab"]]
    ny = pd.read_csv(f"{bt.PRE0}_nyata_ringkasan.csv")
    ny = ny[(ny.generasi == "K1-16") & (ny.horizon_jam == 1) & (ny.model == "HGB")]
    ut = ny[[(a, f) in bt.UTAMA for a, f in zip(ny.aksi, ny.fitur)]].copy()
    ut["Pasangan"] = ut.aksi + " -> " + ut.fitur.str.upper()
    t_z = ut.pivot_table(index="Pasangan", columns="skenario", values="median_z_tanam", aggfunc="first")
    t_z = t_z[[s for s in ["rendah_menetap", "rendah_12j", "rendah_2j", "sedang_menetap", "sedang_12j", "sedang_2j",
                           "tinggi_menetap", "tinggi_12j", "tinggi_2j"] if s in t_z.columns]].reset_index()
    t_lab = pd.DataFrame({"kultur": lab.index, "titik lab": lab.values, "lama kultivasi (hari)": lama.reindex(lab.index).values,
                          "titik lab per hari": per_hari.values})
    t_g = g[["aksi", "fitur", "horizon_jam", "generasi", "subset", "n_kejadian", "n_kultur", "median_efek", "median_harapan_neraca_massa",
               "n_kultur_efek_naik", "n_kultur_efek_turun", "p_holm_kultur_primer", "lulus_kultur"]]
    t_kb = pd.read_csv(POLA.format("Kombinasi"))
    t_rr = pd.read_csv(POLA.format("Rasio_molase_NaHCO3"))
    t_jd = jd[["kultur", "generasi", "aksi", "n_kejadian", "kejadian_per_hari", "total_mL", "median_mL", "p10_mL", "p90_mL",
               "median_selang_jam", "pct_jam_00_06", "pct_jam_06_12", "pct_jam_12_18", "pct_jam_18_24", "jam_tersering"]]
    kp = pd.read_csv(POLA.format("Kebijakan"))
    t_kp = kp[kp.generasi == "K1-16"][["aksi", "fitur", "ukuran", "n_kejadian", "n_kultur", "median_persentil_per_kultur",
                                       "n_kultur_di_bawah_0_5", "n_kultur_di_atas_0_5", "p_holm", "nyata"]]

    K = [
        ("Volume dosis yg BENAR-BENAR masuk reaktor (per dosis, mL) dan volume cairan reaktor sepanjang kultivasi "
         "(awal, sampling, pembuangan)", "tinggi",
         "Semua uji efek dosis & penanaman efek memakai volume log pompa. Kalau volume itu salah, harapan efek salah "
         "dan model belajar hubungan dosis yg keliru.",
         ["Log pompa vs catatan lab: " + b("Volume di log pompa"), "Neraca volume: " + b("Volume pompa total"),
          "Uji pengenceran NH3 (tidak butuh nilai kimia): " + b("Uji pengenceran NH3"),
          "Contoh dosis besar: " + b("Dosis besar tidak"),
          "README dataset §4: \"K1–K5 berasal dari jadwal harian EDA lama ... dosis pompa manual. K6–K16 berasal dari folder "
          "LOG TREATMENT\" -> volume K1-K5 adalah rekonstruksi jadwal, bukan catatan alat",
          f"Data 5 detik: {(pp.baris == 1).mean() * 100:.0f}% dari {len(pp)} nyala pompa tercatat hanya di 1 baris 5 detik; "
          f"terbesar K{int(besar.kultur)} {besar.pompa} {besar.mL_nyala:g} mL dalam {besar.lama_detik:g} detik "
          f"(= {besar.mL_nyala / besar.lama_detik:.0f} mL/detik, tidak mungkin utk pompa peristaltik 12V) -> angka mL ditulis "
          "sbg total, bukan hasil ukur lama nyala",
          *("Data 5 detik, " + x for x in f5("Dosis besar"))],
         [("Total volume per kultur: log pompa vs catatan lab (cek_log_dosis_2026-11-16.xlsx, Ringkasan_per_Kultur). "
           "K9-K16: file lab tidak mencatat volume (teks ML / PROFILE)", t_rk),
          ("Contoh K1 sekitar 26 Agu 2025: baris file lab vs dataset (Contoh_K1)", t_k1),
          ("Neraca volume per kultur (sebab_treatment_2026-11-17_Neraca_Volume.csv)", t_nv),
          ("Uji pengenceran NH3, semua kejadian >= 50 mL (sebab_treatment_2026-11-17_Pengenceran_NH3.csv). Harapan = "
           "-NH3 x v/(3000+v); rasio 1 = cairan benar-benar masuk", t_pg),
          (f"Data 15 menit K{ket['k']} sekitar dosis {ket['t0']:%d %b %Y %H:%M} + harapan (C_MOL {ket['c_mol']:g} mg/L, "
           f"V {ket['v']:g} mL)", contoh),
          ("Pompa di data 5 detik per kultur x pompa (cek_5detik_2026-11-19_Pompa_nyala.csv): waktu nyala, volume tersering, "
           "volume terbesar dlm 1 baris & debit tersirat", pj),
          ("Respons 5 & 30 menit sesudah dosis di data 5 detik, pembanding fase jam sama (cek_5detik_2026-11-19_Respons_ringkasan.csv)",
           rs5)],
         "Bisa menghitung harapan efek yg benar; uji ulang efek dosis di data nyata tanpa ragu volume."),
        ("Nilai kimia tiap larutan dosis: COD/BOD/TOC stok molase (mg/L), konsentrasi NaHCO3 stok (g/L), kepadatan "
         "stok alga (mg/L biomassa atau OD), dan apakah larutan mengandung NH3", "tinggi",
         "Besar efek yg kami tanam ke data / generator masih asumsi (3 tingkat). Tanpa nilai ini world model RLHF "
         "akan belajar efek dosis versi asumsi kami.",
         ["Uji kepekaan uji tanam (makin kecil efek, makin sedikit yg bisa dinilai): " + b("Besar efek yg ditanam")],
         [("Besar efek yg ditanam (median z = efek / sd perubahan 15 menit; < 0,25 = di bawah noise) per pasangan x "
           "skenario (uji_tanam_realistis_2026-11-18_nyata_ringkasan.csv, K1-16, 1 jam)", t_z)],
         "Efek dosis di generator sintetis & world model memakai angka nyata, bukan uji kepekaan."),
        ("Penjelasan pengolahan data sensor: apakah nilai per menit dijangkarkan / diinterpolasi ke titik lab; bila ya, "
         "data mentah logger sebelum dijangkarkan", "sedang",
         "Kalau deret per menit COD/DO/TDS hasil interpolasi lab, naik-turun di antara titik lab bukan ukuran fisik; "
         "efek dosis jangka pendek mustahil terlihat.",
         ["Nilai sensor di jam sampel lab sama dgn nilai lab (selisih < 5 % sd sensor) di " + b("Nilai sensor di jam sampel")
          + " (pH, DO, TDS, COD, suhu air; termasuk K10-16)",
          "README dataset §2 menyebut file 5 detik = \"pembacaan asli\", tetapi di data 5 detik COD, TDS, TSS, kekeruhan, BGA "
          "berubah di hampir setiap baris dgn perubahan yg sangat mulus (autokorelasi perubahan +0,85 s.d. +0,99); pembacaan "
          "sensor mentah biasanya bergerigi (autokorelasi ~0 atau negatif), spt pH & NH3 di bawah:",
          *("Data 5 detik, " + x for x in f5("Sinyal 5 detik")),
          f"BOD tidak diukur sendiri: README \"BOD = COD / 2\" (firmware); di data median BOD/COD per kultur "
          f"{t_bod['median BOD/COD'].min():.3f} s.d. {t_bod['median BOD/COD'].max():.3f}"],
         [("Sensor vs lab di jam sampel, semua kultur x variabel (sebab_treatment_2026-11-17_Validitas_Sensor.csv); "
           "selisih_per_sd = median |sensor - lab| / sd sensor per jam", t_vs),
          ("Sifat sinyal data 5 detik per kultur x sensor (cek_5detik_2026-11-19_Sinyal_5detik.csv): ditahan = % langkah tanpa "
           "perubahan; garis lurus = % langkah dgn beda kedua ~0", sg5),
          ("BOD / COD per kultur, data per menit", t_bod)],
         "Tahu fitur mana yg boleh dipakai utk menilai respons dosis cepat."),
        ("Pengukuran TSS sendiri (gravimetri) atau penjelasan rumus TSS", "sedang",
         "TSS di dataset hampir persis kelipatan kekeruhan, jadi alga -> TSS sebenarnya alga -> kekeruhan.",
         [f"TSS / kekeruhan per kultur (median): {tk['median TSS/kekeruhan'].min():.3f} s.d. {tk['median TSS/kekeruhan'].max():.3f}; "
          f"korelasi Pearson {tk['korelasi Pearson'].min():.4f} s.d. {tk['korelasi Pearson'].max():.4f} ({len(tk)} kultur, "
          f"{int(tk['menit data'].sum())} menit)",
          "README dataset §3: K1-K9 TSS dari `u1_tss_est` (estimasi); K10-K16 dari sensor TSS sendiri (CH1, dgn brush). "
          "Tetapi di K10-K16 pun TSS = kelipatan tetap kekeruhan (tabel di bawah) -> sensor TSS CH1 tidak tampak di data"],
         [("TSS vs kekeruhan per kultur, dihitung dari GABUNGAN_sensor_menit.csv (menit dgn keduanya > 0)", t_tss)],
         "Efek alga & pertumbuhan biomassa bisa dinilai dari ukuran yg benar."),
        ("Uji lab rapat di sekitar dosis: sampel sebelum dosis dan 1, 2, 4 jam sesudah dosis (COD, pH, NH3, TDS)", "percobaan baru",
         "Titik lab hanya sekitar sekali sehari, sedangkan efek dosis (dan peluruhannya) terjadi dalam jam.",
         [f"titik lab per kultur {int(lab.min())}-{int(lab.max())} (median {per_hari.median():.2f} titik/hari), padahal efek "
          "dosis yg diharapkan terjadi dlm 1-4 jam",
          f"uji efek dosis di data nyata: {int(g.lulus_kultur.sum())} dari {len(g)} uji lulus"],
         [("Jumlah titik lab per kultur (Neraca_Volume + Jadwal_per_kultur)", t_lab),
          ("Uji efek dosis data nyata, pasangan utama (uji_treatment_l1_k5_gerbang.csv); lulus = searah fisika & Holm < 0,05 "
           "antar kultur", t_g)],
         "Satu-satunya cara memastikan efek dosis langsung dari data, tidak dari asumsi."),
        ("Percobaan dgn kultur KONTROL (tanpa dosis) dan dosis TUNGGAL (satu jenis per kali, tidak bersamaan)", "percobaan baru",
         "Tanpa kontrol & dgn dosis selalu bersamaan, efek tiap dosis tidak bisa dipisahkan.",
         ["Kultur kontrol: " + b("Tidak ada kultur kontrol"), "Log pompa: " + b("Dosis hampir selalu"),
          *("Kombinasi per kejadian dosis, " + x for x in t("Kombinasi")),
          *("Molase & NaHCO3 bersama, rasio volume, " + x for x in t("Rasio molase/NaHCO3")),
          "Jumlah kultur: " + b("Jumlah kultur sedikit")],
         [("Kombinasi aksi per kejadian dosis (pola_treatment_2026-11-18_Kombinasi.csv)", t_kb),
          ("Rasio volume molase / NaHCO3 bila diberi bersama (pola_treatment_2026-11-18_Rasio_molase_NaHCO3.csv)", t_rr)],
         "Efek tiap dosis bisa diukur terpisah; data jadi bisa dipakai melatih efek dosis world model."),
        ("Aturan / SOP pemberian dosis: siapa & kapan (manual vs otomatis), dasar menentukan volume, kenapa molase dan "
         "NaHCO3 bervolume sama, kenapa alga 1,5 mL", "sedang",
         "Pola jadwal sangat beda antar generasi dan tidak bergantung keadaan reaktor; generator sintetis perlu tahu "
         "aturan aslinya utk membuat urutan aksi baru yg realistis (dan RLHF perlu tahu aksi yg mungkin).",
         [*("Jadwal " + x for x in t("Jadwal")),
          *("Keadaan reaktor sebelum dosis vs jam yg sama tanpa dosis (pH, DO, COD, NH3, TSS, TDS; level & tren 4 jam): " + x
            for x in t("Kebijakan (K1-16)"))],
         [("Jadwal dosis per kultur x aksi (pola_treatment_2026-11-18_Jadwal_per_kultur.csv); volume = log pompa", t_jd),
          ("Keadaan sebelum dosis: persentil di antara pembanding jam yg sama tanpa dosis, 0,5 = biasa "
           "(pola_treatment_2026-11-18_Kebijakan.csv, K1-16)", t_kp)],
         "Generator bisa membangkitkan jadwal dosis baru (bukan menyalin), dan batas aksi RLHF sesuai praktik lab."),
        ("Kolom yg dibuang dari dataset dikembalikan: `AI_Source` (sumber keputusan dosis AI / PROFILE) dan `status` "
         "(OK / BRUSH / ERR / IMPUTED per baris), plus waktu siklus sikat & pembersihan sensor", "tinggi",
         "README dataset §5 menyebut kedua kolom ini dibuang. `AI_Source` = kebijakan dosis yg sebenarnya (yg dibutuhkan "
         "RLHF & generator); `status` = baris mana yg hasil imputasi / sedang dibersihkan, jadi tahu nilai sensor mana yg asli.",
         ["Kolom `AI_Source` dan `status` tidak ada di GABUNGAN_sensor_menit.csv maupun file 5 detik",
          f"Dosis K10-K16 mengikuti jam dinding dan volume tetap (data 5 detik): di menit :00 "
          f"{pj[pj.kultur >= 10]['% di menit :00'].median():.0f}% (median per kultur x pompa), volume tersering mengisi "
          f"{pj[pj.kultur >= 10]['% nyala dgn volume tersering'].median():.0f}% nyala -> cocok dgn jadwal PROFILE, bukan "
          "keputusan menurut keadaan reaktor (lihat juga kebutuhan 7, kebijakan: tidak ada yg nyata)",
          "README: sikat TSS/BGA & pembersihan COD tiap 2 jam selama 30 detik. " + " ".join(f5("Dosis vs siklus sikat")),
          "Jejak sikat tidak terlihat di data 5 detik (bisa karena data sudah dihaluskan): " + "; ".join(f5("Sikat"))],
         [("Waktu & volume nyala pompa per kultur x pompa (data 5 detik)", pj)],
         "Kebijakan dosis asli bisa ditiru generator & dijadikan behavior policy RLHF; nilai imputasi / saat sikat bisa dibuang "
         "sebelum menilai respons dosis."),
    ]
    L = ["# Kebutuhan data & informasi dari tim untuk efek dosis (treatment)", "",
         "_Dibuat oleh `augmentasi_rlhf/buat_kebutuhan_tim.py` (19 Nov 2026). Semua angka dan tabel dibaca dari keluaran "
         "skrip di `augmentasi_rlhf/outputs/` atau dihitung dari data, tidak diketik tangan._", "",
         "## Sumber data", "",
         "- **Log pompa**: `Data Kultivasi Mikroalga K1-16/gabungan/GABUNGAN_sensor_menit.csv`, kolom `Pump1_NaHCO3 (mL)`, "
         "`Pump2_Molase (mL)`, `Pump3_Microalgae (mL)`. Volume yg dicatat sistem pompa per menit; dipakai semua analisis "
         "dan `paket_rlhf`.",
         "- **Catatan lab**: `Data Kultivasi Mikroalga K1-16/lab analog/Kultivasi N_Final Data.xlsx`, kolom `... (mL).treatment` "
         "(volume dosis catatan tim) dan hasil ukur lab harian (COD, pH, DO, TDS, ...).",
         "- **Data sensor**: file per menit yg sama (pH, NH3, kekeruhan, TSS, COD, DO, TDS, suhu); diringkas 15 menit utk analisis.",
         "- **Data 5 detik**: `Data Kultivasi Mikroalga K1-16/per_kultivasi/Kxx/Kxx_sensor_5detik.csv` (README: pembacaan asli "
         "logger tiap 5 detik); dianalisis `augmentasi_rlhf/analisis_5detik.py` -> `outputs/cek_5detik_2026-11-19_*.csv`.",
         "- **README dataset**: `Data Kultivasi Mikroalga K1-16/README.md`.",
         "", "## Ringkasnya", "",
         "Data sintetis dipakai untuk melatih world model RLHF yang merekomendasikan dosis. Syaratnya data harus membawa "
         "efek dosis -> keadaan reaktor. Di data nyata efek itu tidak terlihat, dan buktinya menunjuk ke pencatatan dosis "
         "dan cara pengukuran, bukan ke model. Karena itu kami butuh hal-hal di bawah. Nomor 1-2 paling penting: dengan "
         "keduanya, efek dosis bisa langsung dimasukkan ke generator dan world model.", "",
         "| No | Kebutuhan | Prioritas |", "|---|---|---|"]
    for i, (kbt, p, *_x) in enumerate(K, 1):
        L.append(f"| {i} | {kbt.split(':')[0]} | {p} |")
    L.append("")
    for i, (kbt, _p, alasan, bukti, tabel, guna) in enumerate(K, 1):
        L += [f"## {i}. {kbt}", "", f"**Kenapa dibutuhkan.** {alasan}", "", "**Bukti dari data nyata (ringkas):**", ""]
        L += [f"- {x}" for x in bukti]
        L += ["", f"**Kalau tersedia:** {guna}", ""]
        for j, (judul, df) in enumerate(tabel, 1):
            L += [f"**Data {i}.{j}. {judul}**", "", md(df), ""]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("tersimpan", OUT, "|", sum(len(x[4]) for x in K), "tabel")
    return 0


if __name__ == "__main__":
    sys.exit(main())

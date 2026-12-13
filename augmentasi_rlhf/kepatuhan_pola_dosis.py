"""Akurasi kepatuhan data sintetis (dan data nyata sbg patokan) terhadap pola dosis data nyata (29 Nov 2026).

Sumber sintetis: keluaran durasi_tss_do_ph.py (cara 1, versi koreksi cuaca, placebo fase +-2 hari, ambang z 0,25) utk data
nyata (tag *_satuan_nyata) dan tiap replikat sintetis (tag *_satuan_<versi>_m<k>; 1 replikat = model k x ronde v0 x 14
kultur, jadwal dosis nyata).

Pola acuan = 10 pasangan fitur <- kejadian (banding_durasi_sintetis.PASANGAN). Status 'ada efek' = durasi >= 1 j DAN
pembanding nol P(durasi >= teramati) <= 0,05. Data nyata: 5 pola ada efek, 5 tanpa efek (30 cek per replikat).
Cek per pola x replikat (z = rata2 median_z jam 1..H_luas; luas = jumlah median_efek_satuan jam 1..H_luas):
- deteksi : status replikat = status nyata (semua pola)
- arah    : tanda z replikat = arah efek nyata (pola ada efek)
- besar   : luas replikat / luas nyata di [0,5, 2] (pola ada efek)
- durasi  : |durasi replikat - durasi nyata| <= 2 j (pola ada efek)
- netral  : |z replikat| < 0,25 (pola tanpa efek: replikat tidak mengarang efek)
Akurasi = cek lolos / jumlah cek (per pola, per jenis cek, total; plus sebaran akurasi per replikat). v8 membawa kernel dari
pola nyata yg sama -> uji v8 MELINGKAR; v5k5 tidak pernah diberi informasi dosis -> tidak melingkar.

Patokan data nyata (v2, --nyata-boot B): B replikat bootstrap 14 kultur nyata (dgn pengembalian), dianalisis dgn prosedur
yg sama (efek per kejadian dihitung sekali dgn fungsi durasi_tss_do_ph / analisis_sebelum_sesudah_dosis; per replikat:
median per kultur, durasi, pembanding nol N_NOL_BOOT x dgn placebo kultur terpilih). = seberapa patuh data nyata thd
polanya sendiri bila kulturnya lain -> batas atas yg wajar utk akurasi sintetis. Cek: replikat tanpa resampel memberi
durasi, z & luas = CSV run nyata.

Keluaran (menolak menimpa): outputs/kepatuhan_pola_dosis_2026-11-29_v2_{Per_cek,Per_pola,Per_replikat,Ringkasan}.csv +
outputs/excels/...xlsx. v1 (tanpa patokan nyata): outputs/kepatuhan_pola_dosis_2026-11-29_* (disimpan).
Excel diawali lembar Efek_Dosis (tabel sederhana efek dosis -> fitur di data nyata: efek, lama, besar di puncak, kultur
searah, kekuatan bukti; + tabel fitur yg belum dipakai sbg justifikasi & alasannya), lalu Pola_Acuan (rincian analisis pola dosis nyata yg dipakai sbg acuan: cara analisis, 10 pola,
kepekaan fase, temuan pendukung; semua angka dari CSV analisis) & Kurva_Acuan (kurva per jam).
    python kepatuhan_pola_dosis.py [--versi v5k5 v8] [--nyata-boot 100]
    python kepatuhan_pola_dosis.py --excel-saja [--akhiran sederhana]   # Excel ..._v2_<akhiran>.xlsx dari CSV v2
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd

import analisis_sebelum_sesudah_dosis as A
import durasi_tss_do_ph as D
from analisis_pola_treatment import siapkan_data
from banding_durasi_sintetis import GRUP, PASANGAN, baca, pilih
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "kepatuhan_pola_dosis_2026-11-29_v2")
MODEL = range(5)
P_NOL, BESAR_MIN, BESAR_MAKS, TOL_JAM = 0.05, 0.5, 2.0, 2
CEK = ("deteksi", "arah", "besar", "durasi", "netral")
H_MAKS_FITUR = {"tss": 24, "do": 24, "ph": 24, "nh3": 72, "tds": 72, "cod": 72}   # = run durasi nyata per grup
KHUSUS_KEJ = {"NaHCO3": "NaHCO3", "molase": "molase", "sesi dosis": None}
N_NOL_BOOT = 300
RNG = np.random.default_rng(0)


def ukuran(tag_fmt: str) -> pd.DataFrame:
    """Per pola dari CSV durasi: durasi, nol P, z rata2 jam 1..H_luas, luas satuan, status ada efek."""
    rows = []
    for g in GRUP:
        dur = pilih(baca(tag_fmt.format(g=g), "Durasi"))
        dur = dur[(dur.ambang_z == D.AMBANG_UTAMA) & (dur.ukuran == "durasi")]
        kur = pilih(baca(tag_fmt.format(g=g), "Kurva"))
        for f, kej, hl in PASANGAN:
            d = dur[(dur.fitur == f) & (dur.kejadian == kej)]
            k = kur[(kur.fitur == f) & (kur.kejadian == kej) & (kur.H <= hl)]
            if d.empty or k.empty:
                continue
            d = d.iloc[0]
            rows.append(_baris(f, kej, hl, int(d.nilai_jam), d.nol_P_ge_teramati, k.median_z.mean(),
                               k.median_efek_satuan.sum()))
    return pd.DataFrame(rows).set_index(["fitur", "kejadian"])


def _baris(f, kej, hl, dur, nolp, z, luas):
    return {"fitur": f, "kejadian": kej, "H_luas": hl, "durasi_jam": dur, "nol_P": nolp, "z": z, "luas": luas,
            "ada_efek": bool(dur >= 1 and pd.notna(nolp) and nolp <= P_NOL)}


def cek_replikat(ny: pd.DataFrame, si: pd.DataFrame, versi: str, replikat: str) -> list[dict]:
    out = []
    for key, n in ny.iterrows():
        s = si.loc[key]
        arah = D.ARAH[key[0]]
        base = {"versi": versi, "replikat": replikat, "fitur": key[0], "kejadian": key[1],
                "pola_nyata": "ada efek" if n.ada_efek else "tanpa efek",
                "nyata_durasi": n.durasi_jam, "nyata_nol_P": n.nol_P, "nyata_z": n.z, "nyata_luas": n.luas,
                "rep_durasi": s.durasi_jam, "rep_nol_P": s.nol_P, "rep_z": s.z, "rep_luas": s.luas, "rep_ada_efek": s.ada_efek}
        daftar = [("deteksi", s.ada_efek == n.ada_efek)]
        if n.ada_efek:
            rasio = s.luas / n.luas if n.luas else np.nan
            daftar += [("arah", np.sign(s.z) == arah), ("besar", bool(BESAR_MIN <= rasio <= BESAR_MAKS)),
                       ("durasi", abs(s.durasi_jam - n.durasi_jam) <= TOL_JAM)]
        else:
            daftar += [("netral", abs(s.z) < D.AMBANG_UTAMA)]
        out += [{**base, "cek": c, "lolos": bool(ok)} for c, ok in daftar]
    return out


def efek_nyata():
    """Efek per kejadian & placebo (z, efek_koreksi) data nyata, versi koreksi cuaca, fase +-2 h -> {pola: (g, pl_f)}."""
    target = {f: D.ARAH[f] for f in H_MAKS_FITUR}
    A.FITUR = list(target) + D.CUACA
    A.FASE_HARI = 2
    A.SINYAL.update({f: "logger" for f in D.CUACA})
    kj0, pl0 = A.hitung(siapkan_data())
    kj_r, pl_r, _ = D.koreksi_cuaca(kj0, pl0, target)
    kj, pl = A.standarkan_fase(kj_r.drop(columns=D.STAT, errors="ignore"), pl_r.drop(columns=D.STAT, errors="ignore"))
    out = {}
    for f, kej, hl in PASANGAN:
        g = D.sesi(kj, f, KHUSUS_KEJ[kej])
        g = g[(g.metode == "cara1") & (g.H <= H_MAKS_FITUR[f])]
        out[(f, kej)] = (g, pl[(pl.fitur == f) & (pl.metode == "cara1") & (pl.H <= H_MAKS_FITUR[f])], hl)
    return out


def ukur_boot(efek: dict, pilih_kultur: np.ndarray | None, n_nol: int) -> pd.DataFrame:
    """Ukuran per pola utk satu replikat kultur (None = 14 kultur asli tanpa resampel)."""
    rows = []
    for (f, kej), (g, pl_f, hl) in efek.items():
        D.H_MAKS = H_MAKS_FITUR[f]
        Z = D.matriks(g, "cara1")
        E = g.groupby(["kultur", "H"]).efek_koreksi.median().unstack("H").reindex(columns=range(1, D.H_MAKS + 1))
        nk = g.groupby("kultur").s.nunique()
        if pilih_kultur is not None:
            ada = [k for k in pilih_kultur if k in Z.index]
            Z, E, nk = Z.loc[ada], E.loc[[k for k in pilih_kultur if k in E.index]], nk.loc[[k for k in pilih_kultur if k in nk.index]]
        arah = D.ARAH[f]
        d0 = D.durasi(Z.to_numpy(), arah, D.AMBANG_UTAMA)
        nolp = np.nan
        if d0 > 0:
            D.N_NOL, simpan = n_nol, D.N_NOL
            nl = D.nol(pl_f, nk, "cara1", arah)[("durasi", D.AMBANG_UTAMA)]
            D.N_NOL = simpan
            nolp = float(np.mean(nl >= d0))
        hz = [h for h in range(1, hl + 1)]
        z = np.nanmean([Z[h].dropna().median() if Z[h].notna().any() else np.nan for h in hz])
        luas = float(np.nansum([E[h].dropna().median() if E[h].notna().any() else np.nan for h in hz]))
        rows.append(_baris(f, kej, hl, int(d0), nolp, z, luas))
    return pd.DataFrame(rows).set_index(["fitur", "kejadian"])


SATUAN = {"ph": "unit pH", "nh3": "mg/L", "tss": "mg/L", "do": "mg/L", "tds": "mg/L", "cod": "mg/L"}
CARA = [
    ("Data", "Data nyata 15 menit, 14 kultur (K1, K2, K4-K14, K16); bin tidak valid & K4 sesudah 7 Nov 12:00 dibuang. Efek "
             "dihitung dari rata2 1 jam per fitur. Dosis dari log pompa (waktu dosis dipakai; volume diragukan)."),
    ("Kejadian", "Bin dosis berjarak <= 1 jam digabung jadi satu kejadian. 'sesi dosis' = semua aksi (molase/NaHCO3/alga, "
                 "hampir selalu bersamaan); 'NaHCO3' / 'molase' = sesi yg memuat aksi itu."),
    ("Cara 1", "Efek(H) = perubahan sesudah dosis (jam 0 -> H) - median perubahan pembanding di jam kalender sama (+-1 jam) "
               "dalam 7 hari SEBELUM dosis, jendela pembanding bebas dosis."),
    ("Placebo fase", "z = (efek - median placebo) / sebaran robust placebo; placebo = rumus sama di waktu tanpa dosis dalam "
                     "+-2 hari sekitar kejadian (dosis menumpuk di awal kultivasi; tanpa ini COD tampak naik = artefak fase)."),
    ("Koreksi cuaca", "Per kultur x fitur x jam: efek fitur diregresikan pada efek radiasi & suhu air di placebo; komponen "
                      "cuaca dikeluarkan (kontrol negatif: cuaca ikut 'merespons' dosis, lihat temuan A di bagian D)."),
    ("Unit uji", "Median z per kultur, lalu median antar kultur per jam (min 6 kultur)."),
    ("Durasi", "Efek mulai bila median z searah >= 0,25 di salah satu jam 1-3; durasi = jam terakhir sebelum 2 jam berturut di "
               "bawah 0,25. Rentang: bootstrap kultur 2000x. Pembanding nol: prosedur sama pada kejadian placebo acak 1000x "
               "-> P(durasi >= teramati | tanpa dosis)."),
    ("Status acuan", "'ada efek' = durasi >= 1 jam DAN pembanding nol P <= 0,05. Tidak ada efek yg lolos koreksi Holm per jam "
                     "(bagian D) -> acuan = pola terbaik yg didukung data, bukan bukti sebab-akibat."),
]
TEMUAN = [  # (file Temuan, pilih topik): temuan pendukung, kalimat & angka dihitung skrip asal
    ("sebelum_sesudah_dosis_2026-11-26_fase_Temuan.csv", lambda t: t.startswith("Cara") and "->" not in t),
    ("cek_asumsi_2026-11-27_Temuan.csv", lambda t: True),
    ("lab_harian_2026-11-26_Temuan.csv", lambda t: t.startswith(("Data", "Uji"))),
    ("durasi_tss_do_ph_satuan_nyata_2026-11-27_Temuan.csv", lambda t: t.startswith(("Besar vs kecil", "Koreksi cuaca"))),
    ("durasi_nh3_tds_cod_satuan_nyata_2026-11-27_Temuan.csv", lambda t: t.startswith(("Besar vs kecil", "Koreksi cuaca"))),
]


def acuan():
    """-> (cara, pola, kepekaan, temuan, kurva): rincian analisis pola dosis nyata yg dipakai sbg acuan."""
    ny = ukuran("{g}_satuan_nyata")
    pola, kurva = [], []
    for g in GRUP:
        dur = pilih(baca(f"{g}_satuan_nyata", "Durasi"))
        dur = dur[(dur.ambang_z == D.AMBANG_UTAMA) & (dur.ukuran == "durasi")]
        kur = pilih(baca(f"{g}_satuan_nyata", "Kurva"))
        for f, kej, hl in PASANGAN:
            d = dur[(dur.fitur == f) & (dur.kejadian == kej)]
            if d.empty:
                continue
            d, n = d.iloc[0], ny.loc[(f, kej)]
            pola.append({"no": len(pola) + 1, "fitur": f, "satuan": SATUAN[f], "dosis": kej,
                         "arah_harapan": "naik" if D.ARAH[f] > 0 else "turun",
                         "status_acuan": "ada efek" if n.ada_efek else "tanpa efek",
                         "durasi_jam": int(d.nilai_jam), "bootstrap_50pct_jam": f"{d.boot_p25:.0f}-{d.boot_p75:.0f}",
                         "bootstrap_90pct_jam": f"{d.boot_p5:.0f}-{d.boot_p95:.0f}", "P_efek_ada": d.boot_P_efek_ada,
                         "nol_P": d.nol_P_ge_teramati, "n_kultur": int(d.n_kultur), "H_luas_jam": hl,
                         "z_rata2_jam_1_H": n.z, "luas_efek_satuan_x_jam": n.luas,
                         "cek_kepatuhan": "deteksi, arah, besar, durasi" if n.ada_efek else "deteksi, netral"})
            k = kur[(kur.fitur == f) & (kur.kejadian == kej) & (kur.H <= 24)]
            kurva.append(k[["fitur", "kejadian", "H", "n_kultur", "n_kultur_searah", "median_z", "p_kultur",
                            "median_efek_satuan", "p25_efek_satuan", "p75_efek_satuan"]].assign(satuan=SATUAN[f]))
    kp = pd.read_csv(os.path.join("outputs", "durasi_tss_do_ph_kepekaan_2026-11-27_Durasi.csv"))
    kp = kp[(kp.versi == "koreksi cuaca") & (kp.metode == "cara1") & (kp.ambang_z == D.AMBANG_UTAMA) & (kp.ukuran == "durasi")]
    kp = (kp.pivot_table(index=["fitur", "kejadian"], columns="fase_hari", values="nilai_jam")
          .rename(columns=lambda c: f"durasi_jam_fase_pm{c}_hari").reset_index())
    tem = []
    for fn, pilih_t in TEMUAN:
        t = pd.read_csv(os.path.join("outputs", fn))
        t = t[t.iloc[:, 0].map(pilih_t)]
        tem += [{"sumber": fn, "topik": a, "temuan (dihitung skrip)": b} for a, b in zip(t.iloc[:, 0], t.iloc[:, 1])]
    return pd.DataFrame(CARA, columns=["langkah", "isi"]), pd.DataFrame(pola), kp, pd.DataFrame(tem), pd.concat(kurva)


NAMA_FITUR = {"ph": "pH", "nh3": "NH3 (amonia)", "tss": "TSS (padatan tersuspensi)", "do": "DO (oksigen terlarut)",
              "tds": "TDS (padatan terlarut)", "cod": "COD (bahan organik)"}
NAMA_DOSIS = {"NaHCO3": "NaHCO3", "molase": "Molase", "sesi dosis": "Semua dosis (sesi)"}
KETERANGAN = {  # satu kalimat per pola, tanpa angka (angka ada di kolom lain, dibaca dari CSV)
    ("ph", "NaHCO3"): "Paling jelas; tetap muncul walau jendela pembanding diubah.",
    ("ph", "sesi dosis"): "Ikut terlihat krn NaHCO3 hampir selalu diberikan bersama dosis lain.",
    ("nh3", "molase"): "Turun tertunda (beberapa jam sesudah dosis); dosis besar cenderung lebih kuat.",
    ("nh3", "sesi dosis"): "Tanpa molase penurunan tidak terlihat jelas.",
    ("tss", "sesi dosis"): "Naik sebentar sesudah dosis; tergantung jendela pembanding.",
    ("do", "sesi dosis"): "Lemah & tidak konsisten; DO sebagian besar mengikuti titik lab, aerator hampir selalu nyala.",
    ("tds", "NaHCO3"): "Tidak terdeteksi.",
    ("tds", "sesi dosis"): "Tidak terdeteksi.",
    ("cod", "molase"): "Tidak terdeteksi; kenaikan COD yg dulu terlihat ternyata efek fase kultivasi.",
    ("cod", "sesi dosis"): "Tidak terdeteksi (sama dgn COD <- molase).",
}


def efek_sederhana():
    """Tabel ringkas efek dosis -> fitur di data nyata (halaman depan)."""
    ny = ukuran("{g}_satuan_nyata")
    kp = pd.read_csv(os.path.join("outputs", "durasi_tss_do_ph_kepekaan_2026-11-27_Durasi.csv"))
    kp = kp[(kp.versi == "koreksi cuaca") & (kp.metode == "cara1") & (kp.ambang_z == D.AMBANG_UTAMA) & (kp.ukuran == "durasi")]
    rows = []
    for g in GRUP:
        kur = pilih(baca(f"{g}_satuan_nyata", "Kurva"))
        for f, kej, hl in PASANGAN:
            if (f, kej) not in ny.index or not ((kur.fitur == f) & (kur.kejadian == kej)).any():
                continue   # pola milik grup lain
            n = ny.loc[(f, kej)]
            r = {"Dosis": NAMA_DOSIS[kej], "Fitur": NAMA_FITUR[f]}
            if n.ada_efek:
                k = kur[(kur.fitur == f) & (kur.kejadian == kej) & (kur.H >= 1) & (kur.H <= n.durasi_jam)]
                pk = k.loc[(k.median_efek_satuan * D.ARAH[f]).idxmax()]
                fase = kp[(kp.fitur == f) & (kp.kejadian == kej)].nilai_jam
                n_fase = int((fase > 0).sum()) if len(fase) else None
                kekuatan = ("sedang" if n_fase is None else
                            "kuat" if n_fase == len(fase) else "sedang" if n_fase >= 2 else "lemah")
                r.update({"Efek": "naik" if D.ARAH[f] > 0 else "turun",
                          "Lama efek": f"± {n.durasi_jam} jam",
                          "Besar efek di puncak": f"{pk.median_efek_satuan:+.3g} {SATUAN[f]} (jam ke-{int(pk.H)})",
                          "Kultur searah (jam puncak)": f"{int(pk.n_kultur_searah)} dari {int(pk.n_kultur)}",
                          "Kekuatan bukti": kekuatan})
            else:
                r.update({"Efek": "tidak ada efek", "Lama efek": "-", "Besar efek di puncak": "-",
                          "Kultur searah (jam puncak)": "-", "Kekuatan bukti": "tidak ada"})
            r["Keterangan"] = KETERANGAN.get((f, kej), "")
            rows.append(r)
    urut = {"kuat": 0, "sedang": 1, "lemah": 2, "tidak ada": 3}
    return pd.DataFrame(rows).sort_values("Kekuatan bukti", key=lambda x: x.map(urut), kind="stable").reset_index(drop=True)


CONTOH_NYATA = os.path.join("outputs", "contoh_data_nyata_dosis_2026-11-29_Daftar.csv")
TEMUAN_CUACA = os.path.join("outputs", "cek_asumsi_2026-11-27_Temuan.csv")


def alasan_tidak_dipakai() -> pd.DataFrame:
    """Fitur yg BELUM dipakai sbg justifikasi validasi + alasannya. Angka bukti dibaca dari CSV (contoh dosis terbesar,
    analisis pola dosis, uji asumsi); teks alasan merangkum temuan yg tercatat di README / docs."""
    c = pd.read_csv(CONTOH_NYATA).set_index("contoh")
    ny = ukuran("{g}_satuan_nyata")
    cu = pd.read_csv(TEMUAN_CUACA)
    cu = cu[cu.iloc[:, 0] == "A. Cuaca vs dosis"].iloc[0, 1]

    def ubah(lbl, f):
        x = c.loc[lbl]
        return x[f"{f}_rata2_jam_1_6_sesudah"] - x[f"{f}_rata2_1j_sebelum"]

    def vol(lbl, aksi):
        return c.loc[lbl, f"volume_{aksi}_mL (log pompa)"]

    m1, m2, nb = "molase terbesar K1-K9", "molase terbesar K10-K16", "NaHCO3 terbesar"
    k1, k2, k3 = c.loc[m1, "kultur"], c.loc[m2, "kultur"], c.loc[nb, "kultur"]
    nh = ny.loc[("nh3", "sesi dosis")]
    rows = [
        {"Fitur": "COD (BOD, TOC)", "Dosis": "Molase", "Peran sekarang": "tidak dipakai",
         "Harapan fisika": "Naik: molase = gula/bahan organik terlarut.",
         "Yang terlihat di data": f"Tidak terdeteksi di analisis. Molase terbesar {k1} ({vol(m1, 'molase'):g} mL): COD "
                                  f"{ubah(m1, 'cod'):+.0f} mg/L dlm 6 j; {k2} ({vol(m2, 'molase'):g} mL): {ubah(m2, 'cod'):+.0f} mg/L.",
         "Alasan belum dipakai": "COD K1-K9 bukan sinyal sensor asli: mengikuti interpolasi titik lab harian (temuan 5 Nov), "
                                 "jadi perubahan per jam sesudah dosis tidak bisa terlihat. Volume log pompa diragukan & COD "
                                 "larutan stok molase belum diketahui -> besar efek yg diharapkan tidak bisa dihitung. BOD & "
                                 "TOC diturunkan dari COD (bukan ukuran terpisah).",
         "Yang dibutuhkan": "Data mentah logger COD, volume dosis yg benar, COD larutan stok molase."},
        {"Fitur": "TDS (padatan terlarut)", "Dosis": "NaHCO3", "Peran sekarang": "tidak dipakai",
         "Harapan fisika": "Naik: NaHCO3 = garam terlarut.",
         "Yang terlihat di data": f"Tidak terdeteksi di analisis. NaHCO3 terbesar {k3} ({vol(nb, 'NaHCO3'):g} mL): TDS "
                                  f"{ubah(nb, 'tds'):+.0f} mg/L dlm 6 j.",
         "Alasan belum dipakai": "TDS K1-K9 juga mengikuti interpolasi titik lab (temuan 5 Nov). Konsentrasi larutan stok "
                                 "NaHCO3 & volume yg benar belum diketahui -> kenaikan TDS yg diharapkan tidak bisa dihitung.",
         "Yang dibutuhkan": "Data mentah logger TDS, volume dosis yg benar, konsentrasi stok NaHCO3 (g/L)."},
        {"Fitur": "DO (oksigen terlarut)", "Dosis": "Semua dosis / molase", "Peran sekarang": "tidak dipakai (lemah)",
         "Harapan fisika": "Turun: bakteri memakai gula molase & oksigen.",
         "Yang terlihat di data": f"Lemah: turun +- {ny.loc[('do', 'sesi dosis'), 'durasi_jam']:.0f} jam, tidak kokoh bila "
                                  f"jendela pembanding diubah. Molase terbesar {k1}: DO {ubah(m1, 'do'):+.2f} mg/L dlm 6 j.",
         "Alasan belum dipakai": "DO K1-K9 mengikuti titik lab; aerator hampir selalu nyala sehingga penurunan DO tertutup. "
                                 "Sebagian besar efek kecil ini sudah terbawa di v5k5 -> modul DO v8 dimatikan.",
         "Yang dibutuhkan": "Data mentah logger DO, periode aerator mati/terkendali."},
        {"Fitur": "NH3 (amonia)", "Dosis": "Semua dosis tanpa molase", "Peran sekarang": "tidak dipakai",
         "Harapan fisika": "Tidak jelas tanpa molase (penurunan NH3 terkait karbon dari molase).",
         "Yang terlihat di data": f"Durasi {nh.durasi_jam:.0f} j (tidak terdeteksi), z rata2 {nh.z:+.2f}.",
         "Alasan belum dipakai": "Efek NH3 hanya terlihat pada sesi yg memuat molase; sesi tanpa molase terlalu sedikit "
                                 "kulturnya utk diuji terpisah. Pola yg dipakai = NH3 <- molase.",
         "Yang dibutuhkan": "Lebih banyak dosis tanpa molase (dosis tidak selalu bersamaan)."},
        {"Fitur": "Cuaca (radiasi, suhu air, suhu udara, kelembapan)", "Dosis": "Semua dosis",
         "Peran sekarang": "kontrol negatif",
         "Harapan fisika": "Tidak berubah: dosis tidak bisa mengubah cuaca.",
         "Yang terlihat di data": cu,
         "Alasan belum dipakai": "Dipakai utk mengecek analisis, bukan sbg pola: bila cuaca ikut tampak 'merespons' dosis, "
                                 "itu tanda perancu jam/hari dosis -> dasar koreksi cuaca di analisis.",
         "Yang dibutuhkan": "-"},
    ]
    return pd.DataFrame(rows)


def tulis_efek_sederhana(xw):
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    df = efek_sederhana()
    df.to_excel(xw, sheet_name="Efek_Dosis", index=False, startrow=3)
    ws = xw.sheets["Efek_Dosis"]
    ws.cell(1, 1, "Efek dosis terhadap fitur di data nyata (14 kultur)").font = Font(bold=True, size=14, color="1F4E78")
    ws.cell(2, 1, "Dibandingkan dgn waktu tanpa dosis di fase kultivasi yg sama, sesudah koreksi cuaca. Pola inilah yg "
                  "dipakai sbg acuan validasi data sintetis. Rincian cara & angka lengkap: lembar Pola_Acuan & "
                  "Kurva_Acuan.").font = Font(italic=True, color="444444")
    warna = {"kuat": "C6EFCE", "sedang": "FFEB9C", "lemah": "FCE4D6", "tidak ada": "EDEDED"}
    tipis = Side(style="thin", color="BFBFBF")
    for j in range(1, df.shape[1] + 1):
        c = ws.cell(4, j)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E78")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    kol_k = list(df.columns).index("Kekuatan bukti") + 1
    for i in range(len(df)):
        for j in range(1, df.shape[1] + 1):
            c = ws.cell(5 + i, j)
            c.border = Border(left=tipis, right=tipis, top=tipis, bottom=tipis)
            c.alignment = Alignment(vertical="center", wrap_text=True)
        ws.cell(5 + i, kol_k).fill = PatternFill("solid", fgColor=warna[df.loc[i, "Kekuatan bukti"]])
    r = 6 + len(df)
    catatan = ["Cara membaca:",
               "- Lama efek = berapa jam sesudah dosis perubahannya masih terlihat.",
               "- Besar efek = perubahan terbesar dibanding tanpa dosis (median antar kultur).",
               "- Kekuatan bukti: kuat = tetap muncul di 3 jendela pembanding; sedang = di 2 dari 3, atau lolos uji pembanding "
               "acak tapi kepekaannya belum dicek; lemah = hanya di 1 jendela; tidak ada = tidak terdeteksi.",
               "- Tidak ada efek yg lolos koreksi uji berganda (Holm), jadi tabel ini pola terbaik yg didukung data, belum "
               "bukti sebab-akibat. Dosis molase, NaHCO3 & alga hampir selalu diberikan bersamaan."]
    for t in catatan:
        ws.cell(r, 1, t).font = Font(bold=t.endswith(":"), color="444444")
        r += 1
    r += 1
    al = alasan_tidak_dipakai()
    ws.cell(r, 1, "Fitur yang untuk saat ini BELUM dipakai sbg justifikasi validasi, dan alasannya").font = Font(
        bold=True, size=13, color="1F4E78")
    r += 1
    ws.cell(r, 1, "Secara fisika efeknya seharusnya ada, tetapi data sekarang belum bisa membuktikannya. Angka bukti: "
                  "contoh dosis terbesar (contoh_data_nyata_dosis_2026-11-29.xlsx, perubahan mentah 6 jam) & analisis pola "
                  "dosis.").font = Font(italic=True, color="444444")
    r += 1
    al.to_excel(xw, sheet_name="Efek_Dosis", index=False, startrow=r - 1)
    for j in range(1, al.shape[1] + 1):
        h = ws.cell(r, j)
        h.font = Font(bold=True, color="FFFFFF")
        h.fill = PatternFill("solid", fgColor="7F6000")
        h.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for i in range(1, len(al) + 1):
            c = ws.cell(r + i, j)
            c.border = Border(left=tipis, right=tipis, top=tipis, bottom=tipis)
            c.alignment = Alignment(vertical="top", wrap_text=True)
    for col, w in zip("ABCDEFGH", (22, 26, 22, 30, 40, 50, 45, 60)):   # tabel 1: 8 kolom, tabel 2: 7 kolom
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A5"


def tulis_excel(xlsx, lembar, penj):
    from openpyxl.styles import Alignment, Font
    cara, pola, kp, tem, kurva = acuan()
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        tulis_efek_sederhana(xw)
        r = 3
        blok = [("A. Cara analisis pola dosis di data nyata", cara),
                ("B. 10 pola acuan (cara 1, koreksi cuaca, placebo fase +-2 hari, ambang z 0,25)", pola),
                ("C. Kepekaan jendela placebo fase: durasi (jam) bila placebo +-1/2/3 hari", kp),
                ("D. Temuan pendukung (kalimat & angka dihitung skrip asal, lihat kolom sumber)", tem)]
        for judul, df in blok:
            df.round(4).to_excel(xw, sheet_name="Pola_Acuan", index=False, startrow=r + 1)
            ws = xw.sheets["Pola_Acuan"]
            ws.cell(r + 1, 1, judul).font = Font(bold=True, color="1F4E78")
            r += len(df) + 4
        ws.cell(1, 1, "Rincian analisis pola dosis data nyata yg dipakai sbg acuan validasi kepatuhan").font = Font(
            bold=True, size=13, color="1F4E78")
        ws.cell(2, 1, "Sumber: analisis_sebelum_sesudah_dosis.py --fase, durasi_tss_do_ph.py (26-27 Nov), cek_asumsi_bersih.py, "
                      "analisis_lab_harian.py. Lembar Kurva_Acuan = kurva per jam.").font = Font(italic=True, color="444444")
        for col, w in zip("ABCDEFGHIJKLMNOP", (16, 60, 34, 12, 12, 12, 11, 12, 12, 10, 9, 9, 10, 12, 14, 26)):
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows():
            for c in row:
                if isinstance(c.value, str) and len(c.value) > 60:
                    c.alignment = Alignment(wrap_text=True, vertical="top")
        kurva.round(4).to_excel(xw, sheet_name="Kurva_Acuan", index=False)
        xw.sheets["Kurva_Acuan"].freeze_panes = "A2"
        for nm, df in {**lembar, "Penjelasan": penj}.items():
            df.round(4).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 130 if nm == "Penjelasan" else min(
                    max(10, len(str(col)) + 2), 28)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--versi", nargs="+", default=["v5k5", "v8"])
    ap.add_argument("--nyata-boot", type=int, default=100)
    ap.add_argument("--excel-saja", action="store_true", help="Excel _<akhiran> dari CSV v2 yg sudah ada")
    ap.add_argument("--akhiran", default="sederhana", help="nama Excel --excel-saja: <PRE>_<akhiran>.xlsx")
    ap.add_argument("--tag", default="", help="7 Des: keluaran <PRE>_<tag>_* (bawaan kosong = v2 lama, tidak berubah)")
    ap.add_argument("--replikat", nargs="+", type=int, default=list(MODEL), help="7 Des: model/seed replikat yg dibaca")
    args = ap.parse_args(argv)
    global PRE
    if args.tag:
        PRE = f"{PRE}_{args.tag}"
    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:6]]})
    if args.excel_saja:
        xlsx = jalur_excel(f"{PRE}_{args.akhiran}.xlsx")
        if os.path.exists(xlsx):
            raise SystemExit(f"Menolak menimpa {xlsx}")
        lembar = {nm: pd.read_csv(f"{PRE}_{nm}.csv") for nm in ("Ringkasan", "Per_pola", "Per_replikat", "Per_cek")}
        tulis_excel(xlsx, lembar, penj)
        print("tersimpan", xlsx)
        return 0
    xlsx = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xlsx) or os.path.exists(f"{PRE}_Ringkasan.csv"):
        raise SystemExit(f"Menolak menimpa {xlsx}")

    ny = ukuran("{g}_satuan_nyata")
    cek = []
    for v in args.versi:
        for m in args.replikat:
            cek += cek_replikat(ny, ukuran(f"{{g}}_satuan_{v}_m{m}"), v, f"m{m}")
    if args.nyata_boot:
        efek = efek_nyata()
        asli = ukur_boot(efek, None, 0)
        for c in ("durasi_jam", "z", "luas"):
            dif = np.nanmax(np.abs(asli[c].to_numpy(float) - ny.loc[asli.index, c].to_numpy(float)))
            assert dif < 1e-9, (c, dif)
        print("cek: replikat tanpa resampel = CSV run nyata (durasi, z, luas): OK", flush=True)
        kultur = np.array(sorted(set().union(*[set(g.kultur) for g, _, _ in efek.values()])))
        for b in range(args.nyata_boot):
            pk = RNG.choice(kultur, len(kultur), replace=True)
            cek += cek_replikat(ny, ukur_boot(efek, pk, N_NOL_BOOT), "nyata_bootstrap", f"b{b}")
            if b % 10 == 9:
                print(f"bootstrap {b + 1}/{args.nyata_boot}", flush=True)
    cek = pd.DataFrame(cek)

    per_rep = cek.groupby(["versi", "replikat"]).lolos.mean().mul(100).rename("akurasi_pct").reset_index()
    per_pola = (cek.groupby(["versi", "fitur", "kejadian", "pola_nyata"])
                .agg(n_replikat=("replikat", "nunique"), n_cek=("lolos", "size"), n_lolos=("lolos", "sum")).reset_index())
    per_pola["akurasi_pct"] = 100 * per_pola.n_lolos / per_pola.n_cek
    for c in CEK:
        x = cek[cek.cek == c].groupby(["versi", "fitur", "kejadian"]).lolos.mean().mul(100).rename(f"akurasi_{c}_pct")
        per_pola = per_pola.merge(x, on=["versi", "fitur", "kejadian"], how="left")
    ket = {"v5k5": "tidak melingkar", "v8": "MELINGKAR (kernel dari pola nyata)",
           "monodk": "tidak melingkar; replikat dirakit dari cache LOCO (rakit_replikat_loco.py)",
           "nyata_bootstrap": f"patokan: data nyata, {args.nyata_boot} bootstrap kultur"}
    ring = []
    for v, g in cek.groupby("versi", sort=False):
        pr = per_rep[per_rep.versi == v].akurasi_pct
        r = {"versi": v, "keterangan": ket.get(v, ""), "n_replikat": g.replikat.nunique(), "n_cek": len(g),
             "akurasi_total_pct": 100 * g.lolos.mean(), "akurasi_replikat_min_pct": pr.min(),
             "akurasi_replikat_median_pct": pr.median(), "akurasi_replikat_maks_pct": pr.max()}
        for p in ("ada efek", "tanpa efek"):
            r[f"akurasi_pola_{p.replace(' ', '_')}_pct"] = 100 * g[g.pola_nyata == p].lolos.mean()
        for c in CEK:
            x = g[g.cek == c]
            r[f"akurasi_{c}_pct"] = 100 * x.lolos.mean() if len(x) else np.nan
        ring.append(r)
    ring = pd.DataFrame(ring)

    lembar = {"Ringkasan": ring, "Per_pola": per_pola, "Per_replikat": per_rep, "Per_cek": cek}
    for nm, df in lembar.items():
        df.to_csv(f"{PRE}_{nm}.csv", index=False)
    tulis_excel(xlsx, lembar, penj)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(ring.round(1).to_string(index=False))
        print(per_pola[["versi", "fitur", "kejadian", "pola_nyata", "akurasi_pct"]].round(1).to_string(index=False))
    print("tersimpan", xlsx)
    return 0


if __name__ == "__main__":
    sys.exit(main())

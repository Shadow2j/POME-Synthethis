"""Tandai data bersih (tidak terpengaruh dosis) PER FITUR (27 Nov 2026).

Masukan: ``outputs/sebelum_sesudah_dosis_2026-11-26_fase_data_bersih_per_bin.csv`` (per bin 15 menit:
jam_sejak_dosis_terakhir = jam sejak dosis apa pun, inf = belum ada dosis).
bersih_<fitur> = valid & jam_sejak_dosis_terakhir >= BATAS[fitur].

Dasar batas (kurva respons terkoreksi fase, lembar Kurva di sebelum_sesudah_dosis_2026-11-26_fase.xlsx, cara 1 = 10-12
kultur; tidak ada yg lolos Holm, jadi batas ini perkiraan):
- tss 4 j : naik 1-3 j sesudah dosis (9-10/12 kultur), hilang di 4 j; cara 2 sama (hilang di 3 j). Fisika: pencampuran.
- do 8 j  : turun 2-4 j (3-4/10-12), kembali di 5-8 j. Fisika: konsumsi O2 oleh bakteri, dipulihkan aerasi.
- ph 12 j : naik 1-7 j sesudah NaHCO3 (8-10/12), kembali di 9-12 j. Fisika: alkalinitas lalu kesetimbangan CO2.
- nh3 24 j: turun tertunda 5-12 j (2-3/10), kembali di 16-20 j; + cadangan. Bukan pola pengenceran (tertunda & pulih).
- tds 48 j: naik mulai ~16 j dan masih bertahan di 36 j (ion konservatif). Penyebab keterlambatan ~16 j BELUM jelas:
  hipotesis interpolasi lab tidak didukung (cek_asumsi_bersih.py C: tidak ada lompatan di sekitar sampel lab berikutnya).
  Batas ini utk DINAMIKA; utk level absolut tidak ada data bersih (semua kultur didosis).
- cod, bod, toc 48 j: COD datar 1-12 j lalu naik kecil mulai ~16 j, tidak kembali sampai 36 j; waktu paruh COD alami
  median 98 j (Laju_COD). BOD & TOC diturunkan dari COD di data.
- water_temp, air_temp, humidity, solar_radiation: bersih = valid. Diuji 27 Nov (cek_asumsi_bersih.py A): 0/124 uji nyata,
  tetapi |median z| s.d. 0,9 muncul (mis. radiasi 6 j sesudah NaHCO3 +0,90) padahal dosis tidak bisa mengubah cuaca =
  besar "efek" yg bisa muncul dari perancu (hari/jam dosis), bukan efek dosis.

Versi 2 (27 Nov, sesudah cek_asumsi_bersih.py):
- Awal kultur dianggap dosis (resep awal POME + molase + alga di hari 0): jam_sejak = min(jam sejak dosis, jam sejak bin
  pertama kultur). Dasar: |perubahan 1 jam| COD di 24 jam pertama 9,5x periode bersih (12/12 kultur, Holm 0,005).
- NH3 & TSS: bin dlm +-30 menit dari sampel lab tidak bersih. Dasar: lompatan 15 mnt di jam sampel lab p90 1,5x jam lain
  (NH3 11/14 kultur, p 0,002; TSS 10/14, p 0,06) = gangguan saat pengambilan sampel. COD/DO/pH/TDS justru lebih kecil.

Versi 3 (27 Nov, sesudah durasi_tss_do_ph.py: koreksi cuaca + bootstrap kultur + pembanding nol, cara 1; dan
cek_data_bersih_v2.py). Aturan: batas = ujung atas rentang bootstrap 50 % terbesar antar jendela fase (+-1/2/3 hari) + 1 j,
kecuali disebut lain.
- tss 4 j (tetap): durasi 3 j (fase 2: 50 % 2-3, P(efek) 0,92, nol P 0,037), 2 j (fase 3), hilang di fase 1 (P 0,48).
  Sedang: tergantung jendela fase.
- do 5 j (dari 8): durasi 4 j di fase 2 (50 % 0-4, P 0,69, nol 0,029) tetapi 0 j di fase 1 & 3 -> efek TIDAK kokoh; batas
  = 50 % atas 4 j + 1. Lemah.
- ph 12 j (tetap): sesudah NaHCO3 6 j (fase 2 & 3, 50 % 4-6), 10 j (fase 1, 50 % 2-11); nol P 0,002-0,021. Kokoh.
- nh3 20 j (dari 24): sesudah sesi dgn molase 10 j (50 % 3-12, 90 % 0-19, P 0,76, nol P 0,004); dosis besar lebih kuat
  (7/10 kultur, p 0,064) & bisa lebih lama -> pakai ujung 90 % (19 j) + 1. Sedang.
- tds 48 j & cod/bod/toc 48 j (tetap, dasar FISIKA saja): durasi dini 0-1 j (P 0,09-0,66, nol tidak signifikan); kenaikan
  tertunda 16-36 j tidak bisa dibedakan dari pembanding nol (P 0,23-0,43, p95 nol 46-62 j). Data TIDAK memperlihatkan efek;
  48 j dipertahankan krn COD awal kultur terbukti terganggu (v2) & waktu paruh COD alami 98 j.
- Jendela sampel lab +-30 mnt NH3/TSS: dengan pembanding jam kalender sama, NH3 1,45x (0-15 mnt) & 1,22x (15-30), 1,02x
  (30-60); TSS 1,38x / 1,26x / 1,06x -> +-30 mnt didukung. TSS 60-120 mnt 1,18x (10/13) belum terjelaskan.

Versi 4 (27 Nov, keputusan pengguna: TDS & COD ikuti DATA, bukan fisika). Aturan sama dgn v3 (koreksi cuaca, cara 1,
ujung atas bootstrap 50 % + 1 j; durasi_nh3_tds_cod_2026-11-27_Durasi.csv):
- tds 1 j : durasi 0 j (sesi & NaHCO3; 50 % 0-0, P(efek) 0,09-0,21) -> tidak ada efek terdeteksi.
- cod, bod, toc 4 j : durasi 1 j (molase: 50 % 0-3, P 0,66, nol P 0,155; sesi: 50 % 0-2) -> efek kecil & tidak beda nol.
  Tambahan: COD/BOD/TOC baru bersih >= 24 j sesudah awal kultur (cek_asumsi_bersih.py D: |perubahan 1 j| COD di 24 j
  pertama 9,5x periode bersih, 12/12 kultur, Holm 0,005). TDS di 24 j pertama tidak terganggu (0,99x).
  Catatan: fisika (COD molase, ion NaHCO3) mengharapkan efek lebih lama; sensor tidak memperlihatkannya.

Keluaran (menolak menimpa): outputs/data_bersih_per_fitur_2026-11-27_v4.csv (+ _ringkasan.csv); v1 tanpa akhiran, v2 _v2, v3 _v3
    python buat_data_bersih_per_fitur.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from analisis_lab_harian import baca_lab

MASUK = os.path.join("outputs", "sebelum_sesudah_dosis_2026-11-26_fase_data_bersih_per_bin.csv")
PRE = os.path.join("outputs", "data_bersih_per_fitur_2026-11-27_v4")
SAMPEL_LAB = ("nh3", "tss")
SAMPEL_LAB_MENIT = 30
BATAS_AWAL = {"cod": 24, "bod": 24, "toc": 24}   # jam minimal sejak awal kultur (v4)
BATAS = {"tss": 4, "do": 5, "ph": 12, "nh3": 20, "tds": 1, "cod": 4, "bod": 4, "toc": 4,
         "water_temp": 0, "air_temp": 0, "humidity": 0, "solar_radiation": 0}


def main():
    if os.path.exists(f"{PRE}.csv"):
        raise SystemExit(f"Menolak menimpa {PRE}.csv")
    d = pd.read_csv(MASUK, parse_dates=["timestamp"])
    awal = d.groupby("kultur").timestamp.transform("min")
    d["jam_sejak_awal_kultur"] = (d.timestamp - awal).dt.total_seconds() / 3600
    js = np.minimum(d["jam_sejak_dosis_terakhir"].astype(float), d["jam_sejak_awal_kultur"])   # 'inf' dibaca sbg inf
    d["jam_sejak_dosis_atau_awal"] = js
    lab, _ = baca_lab(set(d.kultur))
    d["dekat_sampel_lab"] = False
    for k, L in lab.items():
        m = (d.kultur == k).to_numpy()
        ts = d.loc[m, "timestamp"].to_numpy()
        dk = np.zeros(m.sum(), bool)
        for t in L.waktu:
            dk |= np.abs((ts - np.datetime64(t)) / np.timedelta64(1, "m")) <= SAMPEL_LAB_MENIT
        d.loc[m, "dekat_sampel_lab"] = dk
    for f, b in BATAS.items():
        d[f"bersih_{f}"] = d["valid"].astype(bool) & (js >= b)
        if f in SAMPEL_LAB:
            d[f"bersih_{f}"] &= ~d["dekat_sampel_lab"]
        if f in BATAS_AWAL:
            d[f"bersih_{f}"] &= d["jam_sejak_awal_kultur"] >= BATAS_AWAL[f]
    rows = []
    for f, b in BATAS.items():
        c = d[f"bersih_{f}"]
        pk = d[c].groupby("kultur").size() / 4
        rows.append({"fitur": f, "batas_jam_sejak_dosis": b, "jam_bersih": c.sum() / 4,
                     "pct_dari_jam_valid": round(100 * c.sum() / d["valid"].sum(), 1),
                     "n_kultur_ada_data": int((pk > 0).sum()), "n_kultur_>=48_jam": int((pk >= 48).sum())})
    r = pd.DataFrame(rows)
    d.to_csv(f"{PRE}.csv", index=False)
    r.to_csv(f"{PRE}_ringkasan.csv", index=False)
    print(r.to_string(index=False))
    print("tersimpan", f"{PRE}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())

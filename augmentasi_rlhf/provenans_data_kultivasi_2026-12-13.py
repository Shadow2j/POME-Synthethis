"""Asal-usul kanal sensor, dihitung HANYA dari folder data kultivasi nyata (13 Des 2026; menggantikan angka dari
docs/TEMUAN_ITS-POME_2026-11-05.md, yang sebagian memakai logger mentah di luar dataset).

Sumber (hanya dibaca):
  Data Kultivasi Mikroalga K1-16/gabungan/GABUNGAN_sensor_jam.csv
  Data Kultivasi Mikroalga K1-16/lab analog/Kultivasi N_Final Data.xlsx
Keluaran -> outputs/revisi_jwpe_2026-12-13/
  provenans_korelasi_lab.csv   per run x kanal: r (deret per jam vs interpolasi linear titik lab/analog harian),
                               porsi_sisa = var(deret - interpolasi) / var(deret), dan sama_di_titik_lab = bagian titik lab
                               yang nilai menit-nya (menit yg sama) berbeda < 1% dari nilai lab
  provenans_ringkas.csv        median r per kanal (14 run dan K10-K16)
  dosis_pompa_vs_lab.csv       total volume per run: kolom pompa dataset vs kolom ...treatment lembar lab
"""
import glob
import os
import re

import numpy as np
import pandas as pd

from cek_log_dosis import tanggal

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "Data Kultivasi Mikroalga K1-16")
OUT = os.path.join(HERE, "outputs", "revisi_jwpe_2026-12-13")
RUN = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16]   # 14 run yang dipakai paper (K3, K15 dikeluarkan)
KANAL = {  # kanal dataset -> awalan kolom di lembar lab
    "COD": ("1_cod(mg/L)", "cod (mg/l).lab"), "DO": ("1_do(mg/L)", "do (ppm).analog"),
    "TDS": ("1_tds(ppm)", "tds (ppm).analog"), "pH": ("1_ph", "ph.analog"),
    "Suhu air": ("1_temp_air(C)", "suhu air"), "OD680 (estimasi)": ("od680_estimasi(AU)", "optical density"),
}
DOSIS = {"NaHCO3": ("Pump1_NaHCO3 (mL)", "sodium bikarbonat"), "Molase": ("Pump2_Molase (mL)", "molase"),
         "Alga": ("Pump3_Microalgae (mL)", "microalgae")}


def kolom(v, awal):
    return next(c for c in v.columns if str(c).lower().startswith(awal) or awal in str(c).lower())


def waktu_lab(v):
    t = v.iloc[:, 1].map(tanggal)
    jam = pd.to_timedelta(v.iloc[:, 2].astype(str).str.extract(r"(\d{1,2}:\d{2}(?::\d{2})?)")[0]
                          .str.replace(r"^(\d{1,2}:\d{2})$", r"\1:00", regex=True), errors="coerce")
    return t + jam.fillna(pd.Timedelta(0))


g = pd.read_csv(os.path.join(DATA, "gabungan", "GABUNGAN_sensor_jam.csv"), parse_dates=["timestamp"])
mnt = pd.read_csv(os.path.join(DATA, "gabungan", "GABUNGAN_sensor_menit.csv"), parse_dates=["timestamp"],
                  usecols=["timestamp", "kultivasi"] + [c for c, _ in KANAL.values()])
rows, dos = [], []
for k in RUN:
    v = pd.read_excel(os.path.join(DATA, "lab analog", f"Kultivasi {k}_Final Data.xlsx"))
    v.columns = [str(c) for c in v.columns]
    tl = waktu_lab(v)
    d = g[g.kultivasi == k].sort_values("timestamp")
    for nama, (cd, cl) in KANAL.items():
        y = pd.to_numeric(v[kolom(v, cl)], errors="coerce")
        ok = tl.notna() & y.notna()
        if nama == "Suhu air":   # beberapa lembar berisi tanggal, bukan angka
            ok &= y.between(10, 50)
        lab = pd.Series(y[ok].to_numpy(), index=tl[ok]).sort_index()
        lab = lab[~lab.index.duplicated()]
        dd = d[(d.timestamp >= lab.index.min()) & (d.timestamp <= lab.index.max())]
        if len(lab) < 3 or len(dd) < 24:
            continue
        interp = np.interp(dd.timestamp.astype("int64"), lab.index.astype("int64"), lab.to_numpy())
        x = dd[cd].to_numpy(float)
        m = np.isfinite(x)
        mk = mnt[mnt.kultivasi == k].set_index("timestamp")[cd]
        mk = mk[~mk.index.duplicated()]
        dl = mk.reindex(lab.index.floor("min"))
        sama = (np.abs(dl.to_numpy() - lab.to_numpy()) <= 0.01 * np.abs(lab.to_numpy()) + 1e-9)[dl.notna().to_numpy()]
        rows.append({"run": k, "kanal": nama, "n_titik_lab": len(lab), "n_jam": int(m.sum()),
                     "r": np.corrcoef(x[m], interp[m])[0, 1],
                     "porsi_sisa": np.var(x[m] - interp[m]) / np.var(x[m]),
                     "n_titik_cocok_waktu": int(len(sama)), "sama_di_titik_lab": float(np.mean(sama)) if len(sama) else np.nan})
    for nama, (cp, cl) in DOSIS.items():
        lab = pd.to_numeric(v[kolom(v, cl)], errors="coerce")
        dos.append({"run": k, "dosis": nama, "pompa_mL": d[cp].sum(), "lab_mL": lab.sum(min_count=1),
                    "lab_berisi_teks": int((lab.isna() & v[kolom(v, cl)].notna()
                                            & ~v[kolom(v, cl)].astype(str).isin(["0", "nan", "-", ""])).sum())})
r = pd.DataFrame(rows)
r.to_csv(os.path.join(OUT, "provenans_korelasi_lab.csv"), index=False)
ring = r.groupby("kanal").r.agg(n_run="count", median_r="median", min_r="min", max_r="max")
ring["median_porsi_sisa"] = r.groupby("kanal").porsi_sisa.median()
ring["median_sama_di_titik_lab"] = r.groupby("kanal").sama_di_titik_lab.median()
ring["run_sama_ge_80pct"] = r.groupby("kanal").sama_di_titik_lab.apply(lambda x: int((x >= 0.8).sum()))
ring["median_r_K10_K16"] = r[r.run >= 10].groupby("kanal").r.median()
ring.reset_index().to_csv(os.path.join(OUT, "provenans_ringkas.csv"), index=False)
dp = pd.DataFrame(dos)
dp["rasio_pompa_lab"] = dp.pompa_mL / dp.lab_mL.where(dp.lab_mL > 0)
dp.to_csv(os.path.join(OUT, "dosis_pompa_vs_lab.csv"), index=False)
print(ring.round(3).to_string())
print(dp.round(1).to_string())

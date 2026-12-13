"""Ekspor data nyata + sintetis v5k5 di sekitar setiap kejadian dosis (26 Nov 2026).

Aksi sintetis disalin dari kultur nyata (jam dosis sama), jadi jendela sintetis diambil di timestamp yg sama dgn
kejadian dosis nyata. Sumber sintetis: ronde v0 dari 5 model (m0..m4) di ``outputs/scale2000_v5k5/``.

Keluaran (menolak menimpa):
- ``outputs/sintetis_sekitar_dosis_2026-11-26.csv``: baris per (kejadian, sumber, langkah 15 mnt), lag -24..+48 jam.
- ``outputs/sintetis_sekitar_dosis_2026-11-26.xlsx``: Penjelasan, Kejadian, Sebelum_sesudah (rata2 24 jam sebelum vs
  24 jam sesudah per kejadian x sumber), Ringkasan (nyata vs sintetis per aksi x fitur).

    python ekspor_sintetis_sekitar_dosis.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd

from analisis_pola_treatment import AKSI, siapkan_data
from config import ACTION_FEATURES, STATE_FEATURES
from uji_treatment import NAMA, kejadian_dosis
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "sintetis_sekitar_dosis_2026-11-26")
SINT = os.path.join("outputs", "scale2000_v5k5", "synth_scale2000_m{m}_filtered.csv")
MODEL, RONDE = range(5), "v0"
LAG_MIN, LAG_MAKS = -24, 48          # jam
KOLOM = STATE_FEATURES + ACTION_FEATURES


def muat_sintetis() -> pd.DataFrame:
    out = []
    for m in MODEL:
        s = pd.read_csv(SINT.format(m=m), usecols=["timestamp", "run_id", "kultur_asli", *KOLOM])
        s = s[s.run_id.str.endswith(f"_m{m}_{RONDE}")].copy()
        s["sumber"] = f"sintetis_m{m}_{RONDE}"
        out.append(s)
    s = pd.concat(out, ignore_index=True)
    s["timestamp"] = pd.to_datetime(s.timestamp)
    return s


def main():
    if os.path.exists(f"{PRE}.csv") or os.path.exists(jalur_excel(f"{PRE}.xlsx")):
        raise SystemExit(f"Menolak menimpa {PRE}.*")
    data = siapkan_data()
    sint = muat_sintetis()
    print("sintetis:", sint.groupby("sumber").run_id.nunique().to_dict(), flush=True)
    lag = np.arange(LAG_MIN * 4, LAG_MAKS * 4 + 1)
    jendela, kej, cek = [], [], []
    eid = 0
    for k, d in data.items():
        n = len(d)
        sk = {src: g.set_index("timestamp") for src, g in sint[sint.kultur_asli == k].groupby("sumber")}
        for a in AKSI:
            for s, e, vol in kejadian_dosis(d, a):
                eid += 1
                lain = [NAMA[b] for b in AKSI if b != a and d[b].iloc[max(0, s - 4):e + 5].sum() > 0]
                t0 = d.timestamp.iloc[s]
                kej.append({"event_id": eid, "kultur": k, "aksi": NAMA[a], "waktu_dosis": t0,
                            "hari_kultivasi": round(d.hari.iloc[s], 2), "volume_mL": vol, "bersama": "+".join(lain) or "sendiri"})
                idx = s + lag
                ok = (idx >= 0) & (idx < n)
                nyata = d.iloc[idx[ok]][["timestamp", *KOLOM]].copy()
                nyata["valid"] = d["valid"].to_numpy()[idx[ok]]
                nyata.insert(1, "sumber", "nyata")
                nyata.insert(2, "lag_jam", lag[ok] / 4)
                bagian = [nyata]
                for src, g in sk.items():
                    x = g.reindex(nyata.timestamp)[KOLOM].reset_index()
                    x.insert(1, "sumber", src)
                    x.insert(2, "lag_jam", lag[ok] / 4)
                    x["valid"] = np.nan
                    bagian.append(x)
                    cek.append(float(np.nanmax(np.abs(x[a].to_numpy() - nyata[a].to_numpy()))))
                w = pd.concat(bagian, ignore_index=True)
                w.insert(0, "event_id", eid)
                jendela.append(w)
    kej = pd.DataFrame(kej)
    w = pd.concat(jendela, ignore_index=True).merge(kej[["event_id", "kultur", "aksi", "volume_mL"]], on="event_id")
    print(f"kejadian {len(kej)}, baris {len(w)}; selisih dosis nyata vs sintetis maks {max(cek):.3g} mL", flush=True)

    # rata2 24 jam sebelum (lag -24..-0,25) vs 24 jam sesudah (lag 0..+24) per kejadian x sumber
    w["bagian"] = np.where(w.lag_jam < 0, "sebelum", np.where(w.lag_jam <= 24, "sesudah", None))
    m = (w.dropna(subset=["bagian"]).groupby(["event_id", "sumber", "bagian"])[STATE_FEATURES].mean()
         .unstack("bagian"))
    sb = pd.DataFrame({"event_id": m.index.get_level_values(0), "sumber": m.index.get_level_values(1)})
    for f in STATE_FEATURES:
        sb[f"{f}_sebelum"] = m[(f, "sebelum")].to_numpy()
        sb[f"{f}_sesudah"] = m[(f, "sesudah")].to_numpy()
        sb[f"{f}_selisih"] = sb[f"{f}_sesudah"] - sb[f"{f}_sebelum"]
    sb = kej.merge(sb, on="event_id")
    sb["jenis"] = np.where(sb.sumber == "nyata", "nyata", "sintetis")
    # ringkasan: median selisih per kultur dulu, lalu median antar kultur (unit = kultur)
    rows = []
    for (a, jenis), g in sb.groupby(["aksi", "jenis"]):
        for f in STATE_FEATURES:
            pk = g.groupby("kultur")[f"{f}_selisih"].median()
            rows.append({"aksi": a, "sumber": jenis, "fitur": f, "n_kejadian": g.event_id.nunique(),
                         "n_kultur": int(pk.notna().sum()), "median_selisih_sesudah_minus_sebelum": pk.median(),
                         "n_kultur_naik": int((pk > 0).sum()), "n_kultur_turun": int((pk < 0).sum())})
    rg = pd.DataFrame(rows).pivot_table(index=["aksi", "fitur"], columns="sumber",
                                        values=["median_selisih_sesudah_minus_sebelum", "n_kultur_naik", "n_kultur_turun"])
    rg.columns = [f"{a}_{b}" for a, b in rg.columns]
    rg = rg.reset_index()

    penj = pd.DataFrame({"isi": [
        "Data nyata + sintetis v5k5 di sekitar setiap kejadian dosis (molase, NaHCO3, alga), resolusi 15 menit.",
        f"Jendela: {LAG_MIN} s.d. +{LAG_MAKS} jam dari awal dosis (lag_jam 0 = langkah dosis pertama).",
        f"Sintetis: ronde {RONDE} dari 5 model (m0..m4), kultur asli yg sama; timestamp sama dgn nyata.",
        "Aksi sintetis = salinan aksi nyata (dicek: selisih volume dosis nyata vs sintetis di jendela = 0).",
        "Kolom valid (nyata saja): False = bin tanpa cukup data menit asli (diisi pipeline) atau K4 sesudah 7 Nov 12:00.",
        "Kejadian = bin dosis berjarak <= 1 jam digabung (sama dgn uji_treatment). 'bersama' = aksi lain dlm +-1 jam.",
        "Jendela kejadian bisa saling tumpang-tindih (mis. K10/K11 dosis tiap ~2 jam), jadi 'sesudah' bisa memuat dosis lain.",
        "Sebelum_sesudah: rata2 24 jam sebelum vs 24 jam sesudah per kejadian x sumber. Ringkasan: median per kultur, "
        "lalu median antar kultur.",
        f"Data lengkap per baris: {PRE}.csv",
    ]})
    w.drop(columns="bagian").to_csv(f"{PRE}.csv", index=False)
    with pd.ExcelWriter(jalur_excel(f"{PRE}.xlsx"), engine="openpyxl") as xw:
        for nama, df in {"Penjelasan": penj, "Kejadian": kej, "Ringkasan": rg, "Sebelum_sesudah": sb}.items():
            df.round(4).to_excel(xw, sheet_name=nama, index=False)
            ws = xw.sheets[nama]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 110 if nama == "Penjelasan" else min(max(10, len(str(col)) + 2), 28)
    print("tersimpan", f"{PRE}.csv", jalur_excel(f"{PRE}.xlsx"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

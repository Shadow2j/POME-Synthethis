"""Cek log dosis (16 Nov 2026): log POMPA di dataset vs catatan TREATMENT tim di file lab.

Sumber (hanya dibaca):
  * ``Data Kultivasi Mikroalga K1-16/gabungan/GABUNGAN_sensor_menit.csv`` kolom ``Pump1_NaHCO3 (mL)``,
    ``Pump2_Molase (mL)``, ``Pump3_Microalgae (mL)`` (log pompa; dipakai paket_rlhf & semua uji treatment).
  * ``Data Kultivasi Mikroalga K1-16/lab analog/Kultivasi N_Final Data.xlsx`` kolom ``... (mL).treatment``
    (catatan tim per hari uji lab). K9-K16 berisi teks (mis. "ML", "PROFILE_K12"), bukan volume.
  * ``outputs/uji_treatment_l1_k5_kejadian.csv`` (efek molase -> COD 1 jam yg teramati, langkah 1).

Keluaran: ``outputs/cek_log_dosis_2026-11-16.xlsx`` (menolak menimpa).
Jalankan dari augmentasi_rlhf/:  python cek_log_dosis.py [--out ...]
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from uji_treatment import C_MOL, V_ML
from timevae_similar import DATASET_PATH
from jalur_excel import jalur_excel

O = "outputs"
LAB_DIR = os.path.join(os.path.dirname(os.path.dirname(DATASET_PATH)), "lab analog")
POMPA = {"molase": "Pump2_Molase (mL)", "NaHCO3": "Pump1_NaHCO3 (mL)", "alga": "Pump3_Microalgae (mL)"}
LAB_KATA = {"molase": "molase", "NaHCO3": "bikarbonat", "alga": "microalgae"}
BULAN = {"januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6, "juli": 7, "agustus": 8,
         "september": 9, "oktober": 10, "november": 11, "desember": 12}
COCOK_TOL = 0.05   # |pompa/lab - 1| <= 5% = cocok


def tanggal(x):
    """Tanggal lab bisa datetime atau teks Indonesia ("7 Januari 2026")."""
    if isinstance(x, str):
        m = re.match(r"\s*(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", x)
        if m and m.group(2).lower() in BULAN:
            return pd.Timestamp(int(m.group(3)), BULAN[m.group(2).lower()], int(m.group(1)))
    t = pd.to_datetime(x, errors="coerce")
    return t.normalize() if pd.notna(t) else pd.NaT


def baca_lab():
    """{k: DataFrame[hari, tanggal, waktu, cod_lab, molase, NaHCO3, alga (angka), *_teks (isi asli)]}."""
    out = {}
    for f in glob.glob(os.path.join(LAB_DIR, "Kultivasi *_Final Data.xlsx")):
        k = int(re.search(r"Kultivasi (\d+)_", os.path.basename(f)).group(1))
        if k == 0:
            continue
        v = pd.read_excel(f, header=0)
        kol = {c.lower(): c for c in map(str, v.columns)}
        d = pd.DataFrame({"hari": v.iloc[:, 0], "tanggal": v.iloc[:, 1].map(tanggal), "waktu": v.iloc[:, 2].astype(str),
                          "cod_lab": pd.to_numeric(v[next(c for l, c in kol.items() if l.startswith("cod"))], errors="coerce")})
        for a, kata in LAB_KATA.items():
            c = next(c for l, c in kol.items() if kata in l and "treatment" in l)
            d[f"{a}_teks"] = v[c].astype(str)
            d[a] = pd.to_numeric(v[c], errors="coerce")
        out[k] = d.dropna(subset=["tanggal"]).reset_index(drop=True)
    return dict(sorted(out.items()))


def baca_pompa():
    g = pd.read_csv(DATASET_PATH, usecols=["timestamp", "kultivasi", "1_cod(mg/L)", *POMPA.values()])
    g["timestamp"] = pd.to_datetime(g.timestamp)
    g = g.rename(columns={v: k for k, v in POMPA.items()} | {"1_cod(mg/L)": "cod_dataset"})
    g["tanggal"] = g.timestamp.dt.normalize()
    return g


def ringkasan(lab, pompa):
    rows = []
    for k in sorted(set(lab) | set(pompa.kultivasi.unique())):
        p = pompa[pompa.kultivasi == k]
        L = lab.get(k)
        r = {"Kultur": f"K{k}", "Hari data lab": len(L) if L is not None else 0}
        stat = []
        for a in POMPA:
            ps, pn = p[a].sum(), int((p[a] > 0).sum())
            if L is None:
                ls, ln, teks = np.nan, 0, "(tidak ada file lab)"
            else:
                ls, ln = L[a].sum(min_count=1), int((L[a] > 0).sum())
                nonangka = sorted({t for t, x in zip(L[f"{a}_teks"], L[a]) if pd.isna(x) and t not in ("nan", "")})
                teks = ", ".join(nonangka)
            r[f"{a}: lab mL"] = ls
            r[f"{a}: lab hari dosis"] = ln
            r[f"{a}: pompa mL"] = round(ps, 2)
            r[f"{a}: pompa baris dosis"] = pn
            r[f"{a}: pompa / lab"] = round(ps / ls, 1) if ls and ls > 0 else np.nan
            if teks and (pd.isna(ls) or ls == 0):
                s = f"lab tidak mencatat volume ({teks})"
            elif (pd.isna(ls) or ls == 0) and ps == 0:
                s = "keduanya 0"
            elif pd.isna(ls) or ls == 0:
                s = "hanya di pompa"
            elif ps == 0:
                s = "hanya di lab"
            else:
                s = "cocok" if abs(ps / ls - 1) <= COCOK_TOL else ("pompa lebih besar" if ps > ls else "pompa lebih kecil")
            r[f"{a}: status"] = s
            stat.append(s)
        r["Kesimpulan"] = ("lab tidak mencatat volume" if all(s.startswith("lab tidak") for s in stat)
                           else "semua cocok" if all(s in ("cocok", "keduanya 0") for s in stat) else "ada yang beda")
        rows.append(r)
    return pd.DataFrame(rows)


def per_hari(lab, pompa):
    """Per kultur x tanggal yg punya dosis (lab atau pompa): volume lab vs jumlah pompa di tanggal itu."""
    agg = {a: "sum" for a in POMPA}
    pd_ = pompa.groupby(["kultivasi", "tanggal"]).agg(agg | {"timestamp": ["min", "max"]})
    pd_.columns = [f"{a}: pompa mL" for a in POMPA] + ["pompa jam pertama", "pompa jam terakhir"]
    jam = pompa[(pompa[list(POMPA)] > 0).any(axis=1)].groupby(["kultivasi", "tanggal"]).timestamp.agg(
        lambda s: ", ".join(s.dt.strftime("%H:%M").unique()[:12]) + (" ..." if s.dt.strftime("%H:%M").nunique() > 12 else ""))
    pd_["jam dosis pompa"] = jam
    pd_ = pd_.drop(columns=["pompa jam pertama", "pompa jam terakhir"]).reset_index()
    rows = []
    for k, L in lab.items():
        for _, r in L.iterrows():
            rows.append({"kultivasi": k, "tanggal": r.tanggal, "hari lab": r.hari, "jam uji lab": r.waktu,
                         "COD lab": r.cod_lab, **{f"{a}: lab mL": (r[a] if pd.notna(r[a]) else r[f"{a}_teks"]) for a in POMPA}})
    lb = pd.DataFrame(rows)
    m = lb.merge(pd_, on=["kultivasi", "tanggal"], how="outer")
    num = lambda s: pd.to_numeric(s, errors="coerce").fillna(0)
    ada = np.zeros(len(m), bool)
    for a in POMPA:
        ada |= (num(m[f"{a}: lab mL"]) > 0) | (m[f"{a}: pompa mL"].fillna(0) > 0)
    m = m[ada].copy()
    for a in POMPA:
        l, p = num(m[f"{a}: lab mL"]), m[f"{a}: pompa mL"].fillna(0)
        m[f"{a}: pompa / lab"] = np.where(l > 0, (p / l.where(l > 0)).round(1), np.nan)
    m["Kultur"] = "K" + m.kultivasi.astype(str)
    m["tanggal"] = m.tanggal.dt.date
    urut = ["Kultur", "tanggal", "hari lab", "jam uji lab", "COD lab"] + \
           [f"{a}: {s}" for a in POMPA for s in ("lab mL", "pompa mL", "pompa / lab")] + ["jam dosis pompa"]
    return m.sort_values(["kultivasi", "tanggal"])[urut]


def log_pompa(pompa):
    p = pompa[(pompa[list(POMPA)] > 0).any(axis=1)].copy()
    n_aktif = (p[list(POMPA)] > 0).sum(axis=1)
    p["dosis bersamaan (>=2 pompa di menit sama)"] = np.where(n_aktif >= 2, "ya", "")
    p["molase = NaHCO3 (volume sama persis)"] = np.where((p.molase > 0) & (p.molase == p.NaHCO3), "ya", "")
    prev = p.groupby("kultivasi")[list(POMPA)].shift()
    dt = p.groupby("kultivasi").timestamp.diff().dt.total_seconds() / 60
    p["sama dgn baris dosis sebelumnya (<=5 menit)"] = np.where((p[list(POMPA)].values == prev.values).all(axis=1) & (dt <= 5), "ya", "")
    p["Kultur"] = "K" + p.kultivasi.astype(str)
    return p[["Kultur", "timestamp", *POMPA, "cod_dataset", "dosis bersamaan (>=2 pompa di menit sama)",
              "molase = NaHCO3 (volume sama persis)", "sama dgn baris dosis sebelumnya (<=5 menit)"]]


def dampak(lab, pompa):
    """Hari dgn molase di catatan lab (angka > 0): harapan kenaikan COD menurut volume pompa vs volume lab."""
    kj = pd.read_csv(os.path.join(O, "uji_treatment_l1_k5_kejadian.csv"), parse_dates=["t_mulai"])
    kj = kj[(kj.aksi == "molase") & (kj.fitur == "cod") & (kj.horizon_jam == 1)].assign(tanggal=lambda x: x.t_mulai.dt.normalize())
    rows = []
    for k, L in lab.items():
        for _, r in L[L.molase > 0].iterrows():
            p = pompa[(pompa.kultivasi == k) & (pompa.tanggal == r.tanggal)]
            vp = p.molase.sum()
            cod0 = r.cod_lab
            e = kj[(kj.kultur == k) & (kj.tanggal == r.tanggal)]
            rows.append({"Kultur": f"K{k}", "tanggal": r.tanggal.date(), "jam uji lab": r.waktu, "COD lab hari itu": cod0,
                         "molase lab mL": r.molase, "molase pompa mL (tanggal sama)": vp,
                         "harapan +COD dari volume LAB (mg/L)": round((C_MOL - cod0) * r.molase / (V_ML + r.molase), 1),
                         "harapan +COD dari volume POMPA (mg/L)": round((C_MOL - cod0) * vp / (V_ML + vp), 1) if vp > 0 else np.nan,
                         "median efek COD 1 jam per kejadian, teramati (langkah 1, mg/L)": round(e.efek.median(), 1) if len(e) else np.nan,
                         "kejadian langkah 1": len(e),
                         "catatan": "COD K1-K9 di dataset = interpolasi titik lab (TEMUAN 5 Nov), efek jam-an bukan ukuran sensor"
                                    if k <= 9 else ""})
    return pd.DataFrame(rows)


def contoh_k1(lab, pompa):
    p = pompa[(pompa.kultivasi == 1) & (pompa.timestamp >= "2025-08-26 16:10") & (pompa.timestamp <= "2025-08-26 16:30")]
    p = p[["timestamp", "cod_dataset", *POMPA]].rename(columns={"cod_dataset": "COD dataset (mg/L)"})
    p.insert(0, "Sumber", "GABUNGAN_sensor_menit.csv")
    L = lab[1]
    L = L[(L.tanggal >= "2025-08-25") & (L.tanggal <= "2025-08-27")]
    l = pd.DataFrame({"Sumber": "lab analog/Kultivasi 1_Final Data.xlsx",
                      "timestamp": L.tanggal.dt.strftime("%Y-%m-%d") + " " + L.waktu,
                      "COD dataset (mg/L)": L.cod_lab, **{a: L[a] for a in POMPA}})
    return pd.concat([l, p.assign(timestamp=p.timestamp.dt.strftime("%Y-%m-%d %H:%M"))], ignore_index=True).rename(
        columns={"COD dataset (mg/L)": "COD (lab / dataset, mg/L)", **{a: f"{a} (mL)" for a in POMPA}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=jalur_excel(os.path.join(O, "cek_log_dosis_2026-11-16.xlsx")))
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} sudah ada, tidak ditimpa (pakai --out lain)")
    lab, pompa = baca_lab(), baca_pompa()
    R, H, P, D, C = ringkasan(lab, pompa), per_hari(lab, pompa), log_pompa(pompa), dampak(lab, pompa), contoh_k1(lab, pompa)

    n_beda = int((R.Kesimpulan == "ada yang beda").sum())
    n_tak = int((R.Kesimpulan == "lab tidak mencatat volume").sum())
    rasio = sorted({float(x) for a in POMPA for x in R[f"{a}: pompa / lab"].dropna() if abs(x - 1) > COCOK_TOL})
    temuan = pd.DataFrame([
        ("Kultur dgn volume lab vs pompa berbeda", f"{n_beda} dari {len(R)}: " + ", ".join(R.loc[R.Kesimpulan == 'ada yang beda', 'Kultur']), "Ringkasan_per_Kultur"),
        ("Kultur yg semua dosisnya cocok", ", ".join(R.loc[R.Kesimpulan == 'semua cocok', 'Kultur']) or "-", "Ringkasan_per_Kultur"),
        ("Kultur yg file lab-nya tidak mencatat volume (teks ML / PROFILE)", f"{n_tak}: " + ", ".join(R.loc[R.Kesimpulan == 'lab tidak mencatat volume', 'Kultur']), "Ringkasan_per_Kultur"),
        ("Rasio pompa / lab yg tidak cocok (total per kultur)", ", ".join(f"{x:g}x" for x in rasio), "Ringkasan_per_Kultur"),
        ("Baris pompa: molase = NaHCO3 persis", f"{int((P['molase = NaHCO3 (volume sama persis)'] == 'ya').sum())} dari {int((P.molase > 0).sum())} baris molase", "Log_Pompa"),
        ("Baris pompa: >= 2 pompa di menit sama", f"{int((P['dosis bersamaan (>=2 pompa di menit sama)'] == 'ya').sum())} dari {len(P)} baris dosis", "Log_Pompa"),
        ("Baris pompa sama persis dgn baris sebelumnya (<= 5 menit)", f"{int((P['sama dgn baris dosis sebelumnya (<=5 menit)'] == 'ya').sum())} dari {len(P)} baris dosis", "Log_Pompa"),
        ("Contoh K1, 26 Agu 2025 16:20", "lab: molase " + f"{lab[1].loc[lab[1].tanggal == '2025-08-26', 'molase'].iloc[0]:g}" + " mL; pompa: molase "
         + f"{C.loc[C.Sumber.str.startswith('GABUNGAN'), 'molase (mL)'].max():g} mL", "Contoh_K1"),
        ("Arti utk uji treatment", "Semua uji treatment (langkah 1-3, v7) memakai volume POMPA. Bila volume LAB yg benar, harapan kenaikan COD "
         "jauh lebih kecil (lihat Dampak_Harapan_COD) dan 'efek dosis tidak terlihat' bisa karena log pompa, bukan sensor.", "Dampak_Harapan_COD"),
    ], columns=["Temuan", "Angka (dari data)", "Lihat sheet"])
    tanya = pd.DataFrame([
        (1, "Mana yang benar: log pompa (Pump*_ mL di dataset) atau kolom treatment di file lab?"),
        (2, "Apa satuan kolom treatment di file lab (mL? gram?) dan kolom Pump di dataset? Apakah ada faktor konversi (rasio berulang 80x / 160x)?"),
        (3, "Kenapa log pompa mencatat molase & NaHCO3 dgn volume yg sama persis pada menit yg sama?"),
        (4, "K9-K16 di file lab tertulis 'ML' / 'PROFILE_Kxx': apakah volume dosis yg sebenarnya tersimpan di tempat lain (log controller)?"),
        (5, "Apakah pompa benar-benar mengalirkan volume yg tercatat (kalibrasi, selang tersumbat, reservoir kosong)?"),
        (6, "Berapa kadar COD molase yg dipakai (asumsi kita 5.000 mg/L) dan volume reaktor sebenarnya (asumsi 3 L)?"),
    ], columns=["No", "Pertanyaan untuk tim"])
    sumber = pd.DataFrame([
        ("Log pompa", os.path.relpath(DATASET_PATH, start="..") + " kolom " + ", ".join(POMPA.values())),
        ("Catatan treatment lab", os.path.relpath(LAB_DIR, start="..") + "/Kultivasi N_Final Data.xlsx kolom '... (mL).treatment'"),
        ("Per hari", "pompa dijumlah per tanggal kalender; lab = baris hari uji lab dgn tanggal sama"),
        ("Status cocok", f"|pompa/lab - 1| <= {COCOK_TOL:.0%}"),
        ("Harapan +COD", f"neraca massa (C_MOL - COD lab) x v / (V + v), C_MOL = {C_MOL:g} mg/L, V = {V_ML:g} mL "
                         "(ASUMSI dari uji_treatment.py / generative_baseline hybrid_ode; belum diukur)"),
        ("Efek teramati", "outputs/uji_treatment_l1_k5_kejadian.csv, molase -> COD 1 jam, median per kejadian di kultur x tanggal itu (K3/K15 tidak diuji)"),
        ("Skrip", "augmentasi_rlhf/cek_log_dosis.py (16 Nov 2026)"),
    ], columns=["Hal", "Keterangan"])

    sheets = {"Temuan": temuan, "Ringkasan_per_Kultur": R, "Per_Hari": H, "Dampak_Harapan_COD": D, "Contoh_K1": C,
              "Log_Pompa": P, "Pertanyaan_Tim": tanya, "Sumber": sumber}
    head = PatternFill("solid", fgColor="1F4E5A")
    merah, hijau, abu = PatternFill("solid", fgColor="FBE3E0"), PatternFill("solid", fgColor="E3F2E6"), PatternFill("solid", fgColor="EEEEEE")
    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for c in ws[1]:
                c.font, c.fill = Font(bold=True, color="FFFFFF"), head
                c.alignment = Alignment(wrap_text=True, vertical="center")
            ws.freeze_panes = "B2"
            if name in ("Per_Hari", "Log_Pompa", "Ringkasan_per_Kultur"):
                ws.auto_filter.ref = ws.dimensions
            for i, col in enumerate(df.columns, 1):
                lebar = max([len(str(col)) // 2] + [len(str(x)) for x in df[col].head(300)])
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, lebar + 2), 90)
            for j, col in enumerate(df.columns, 1):   # warnai status / rasio
                if col.endswith("status") or col == "Kesimpulan" or col.endswith("pompa / lab"):
                    for r in range(2, len(df) + 2):
                        v = ws.cell(r, j).value
                        if isinstance(v, (int, float)):
                            ws.cell(r, j).fill = hijau if abs(v - 1) <= COCOK_TOL else merah
                        elif isinstance(v, str):
                            ws.cell(r, j).fill = (hijau if v in ("cocok", "semua cocok", "keduanya 0") else
                                                  abu if v.startswith("lab tidak") else merah)
        for name in ("Temuan", "Pertanyaan_Tim", "Sumber"):
            ws = xw.sheets[name]
            for row in ws.iter_rows(min_row=2):
                for c in row:
                    c.alignment = Alignment(wrap_text=True, vertical="top")
    print("tersimpan:", args.out)
    print(temuan.to_string(index=False))


if __name__ == "__main__":
    main()

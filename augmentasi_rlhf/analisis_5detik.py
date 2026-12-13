"""Cek data 5 detik di sekitar dosis (19 Nov 2026). Hanya folder dataset `Data Kultivasi Mikroalga K1-16/per_kultivasi/
Kxx/Kxx_sensor_5detik.csv` (README dataset: pembacaan asli logger tiap 5 detik). 14 kultur ml_loco.FOLDS (tanpa K3, K15).

1. Pompa   : baris pompa > 0 dikelompokkan jadi "nyala" (baris berurutan <= 10 detik); per kultur x pompa: jumlah nyala,
             lama nyala (detik), mL per nyala, mL per baris -> apakah mL = lama nyala x debit tetap.
2. Sinyal  : per kultur x sensor: % langkah 5 detik tanpa perubahan (ditahan), % langkah "garis lurus" (beda kedua ~0 tapi
             berubah = interpolasi linier), jumlah nilai unik per jam, autokorelasi lag-1 perubahan.
3. Sikat   : sikat TSS/BGA & pembersihan COD tiap 2 jam selama 30 detik (README). Rata2 |perubahan 5 detik| di 60 detik
             pertama sesudah jam genap dibagi rata2 di luar itu (1 = tidak terlihat), dan % kejadian dosis yg jatuh di
             60 detik pertama jam genap.
4. Respons : kejadian dosis = baris pompa berjarak <= 10 menit digabung. langkah = median(x[akhir+5 dtk .. +5 mnt]) -
             median(x[mulai-5 mnt .. mulai)); juga +25..+30 mnt. Pembanding = waktu t0 + k x 2 jam (k = +-1..+-36, fase
             siklus sikat sama, +-3 hari) tanpa pompa +-15 menit; z = (langkah - median pembanding) / (1,4826 MAD), >= 5
             pembanding. Harapan (volume pompa, V 3000 mL): NH3 -NH3 x v/(V+v); COD (C_MOL x v_molase - COD x v)/(V+v).
             Unit = kultur (median z), Wilcoxon, Holm per jendela.
Keluaran (menolak menimpa): outputs/cek_5detik_2026-11-19.xlsx + _<lembar>.csv.
    python analisis_5detik.py
"""
from __future__ import annotations

import os

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ml_loco import FOLDS, _holm
from timevae_similar import DATASET_PATH
from uji_treatment import C_MOL, V_ML, generasi
from jalur_excel import jalur_excel

DIR = os.path.join(os.path.dirname(os.path.dirname(DATASET_PATH)), "per_kultivasi")
PRE = os.path.join("outputs", "cek_5detik_2026-11-19")
POMPA = {"NaHCO3": "Pump1_NaHCO3 (mL)", "molase": "Pump2_Molase (mL)", "alga": "Pump3_Microalgae (mL)"}
SENSOR = {"cod": "1_cod(mg/L)", "do": "1_do(mg/L)", "tds": "1_tds(ppm)", "ph": "1_ph", "nh3": "1_nh3(mg/L)",
          "kekeruhan": "1_turbidity(NTU)", "tss": "1_tss(mg/L)", "bga": "1_bga(cells/mL)", "suhu_air": "1_temp_air(C)"}
PASANGAN = {"semua": ["nh3", "tds", "ph", "cod", "do", "kekeruhan"], "molase": ["cod", "do"], "NaHCO3": ["ph", "tds"],
            "alga": ["kekeruhan", "tss", "bga"]}
JENDELA = {"5 menit": (5, 300), "30 menit": (1500, 1800)}     # detik sesudah akhir kejadian
S = pd.Timedelta(seconds=1)


def baca(k):
    f = os.path.join(DIR, f"K{k:02d}", f"K{k:02d}_sensor_5detik.csv")
    d = pd.read_csv(f, usecols=["timestamp", *SENSOR.values(), *POMPA.values()])
    d["timestamp"] = pd.to_datetime(d.timestamp)
    return d.sort_values("timestamp").reset_index(drop=True)


def kelompok(t, gap_s):
    """indeks awal/akhir kelompok baris berurutan (jarak <= gap_s detik)."""
    if len(t) == 0:
        return []
    putus = np.flatnonzero(np.diff(t) / np.timedelta64(1, "s") > gap_s)
    a = np.concatenate([[0], putus + 1])
    b = np.concatenate([putus, [len(t) - 1]])
    return list(zip(a, b))


def pompa(k, d):
    rows = []
    for nama, col in POMPA.items():
        idx = np.flatnonzero(d[col].to_numpy() > 0)
        t = d.timestamp.to_numpy()[idx]
        for a, b in kelompok(t, 10):
            v = d[col].to_numpy()[idx[a:b + 1]]
            rows.append({"kultur": k, "generasi": generasi(k), "pompa": nama, "mulai": pd.Timestamp(t[a]),
                         "baris": b - a + 1, "lama_detik": (t[b] - t[a]) / np.timedelta64(1, "s") + 5,
                         "mL_nyala": v.sum(), "mL_per_baris_min": v.min(), "mL_per_baris_maks": v.max()})
    return rows


def sinyal(k, d):
    rows = []
    jam = d.timestamp.dt.floor("h")
    for f, col in SENSOR.items():
        x = d[col].to_numpy(float)
        dx = np.diff(x)
        d2 = np.diff(x, 2)
        skala = np.nanmedian(np.abs(dx[dx != 0])) if np.any(dx != 0) else np.nan
        lurus = (np.abs(d2) < 1e-3 * skala) & (dx[1:] != 0) if skala == skala else np.zeros(len(d2), bool)
        ok = ~np.isnan(dx[:-1]) & ~np.isnan(dx[1:])
        rows.append({"kultur": k, "generasi": generasi(k), "sensor": f, "baris": len(x),
                     "pct_ditahan": np.mean(dx == 0) * 100, "pct_garis_lurus": np.mean(lurus) * 100,
                     "median_nilai_unik_per_jam": pd.Series(x).groupby(jam).nunique().median(),
                     "autokorelasi_lag1_perubahan": np.corrcoef(dx[:-1][ok], dx[1:][ok])[0, 1] if ok.sum() > 10 else np.nan})
    return rows


def detik_jam_genap(t):
    t = pd.DatetimeIndex(t)
    return ((t.hour % 2) * 3600 + t.minute * 60 + t.second).to_numpy()


def sikat(k, d, kej):
    s = detik_jam_genap(d.timestamp)[1:]
    awal = s < 60
    rows = []
    for f in ("kekeruhan", "tss", "bga", "cod", "nh3", "ph"):
        dx = np.abs(np.diff(d[SENSOR[f]].to_numpy(float)))
        rows.append({"kultur": k, "generasi": generasi(k), "sensor": f,
                     "rasio_perubahan_60dtk_pertama_jam_genap": np.nanmean(dx[awal]) / np.nanmean(dx[~awal]),
                     "pct_kejadian_dosis_di_60dtk_pertama": (np.mean(detik_jam_genap(kej.t0) < 60) * 100) if len(kej) else np.nan})
    return rows


def kejadian(k, d):
    ada = (d[list(POMPA.values())] > 0).any(axis=1).to_numpy()
    idx = np.flatnonzero(ada)
    t = d.timestamp.to_numpy()
    ev = []
    for a, b in kelompok(t[idx], 600):
        sl = slice(idx[a], idx[b] + 1)
        ev.append({"kultur": k, "t0": pd.Timestamp(t[idx[a]]), "t1": pd.Timestamp(t[idx[b]]),
                   **{f"v_{n}": float(d[c].iloc[sl].sum()) for n, c in POMPA.items()}})
    e = pd.DataFrame(ev)
    if len(e):
        e["v_total"] = e[[f"v_{n}" for n in POMPA]].sum(axis=1)
    return e, t[idx]


def respons(k, d, kej, t_pompa):
    t = d.timestamp.to_numpy()
    tp = np.sort(t_pompa)

    def med(x, a, b):
        i, j = np.searchsorted(t, a), np.searchsorted(t, b)
        return np.nanmedian(x[i:j]) if j - i >= 3 else np.nan

    def bebas(t0):
        i = np.searchsorted(tp, t0 - np.timedelta64(15, "m"))
        return i >= len(tp) or tp[i] > t0 + np.timedelta64(15, "m")

    X = {f: d[SENSOR[f]].to_numpy(float) for f in SENSOR}
    rows = []
    for e in kej.itertuples():
        t0, t1 = np.datetime64(e.t0), np.datetime64(e.t1)
        dur = t1 - t0
        cs = [t0 + np.timedelta64(2 * kk, "h") for kk in range(-36, 37) if kk != 0]
        cs = [c for c in cs if t[0] <= c - np.timedelta64(5, "m") and c + dur + np.timedelta64(1800, "s") <= t[-1] and bebas(c)]
        for f, x in X.items():
            pre = med(x, t0 - np.timedelta64(5, "m"), t0)
            for jn, (a, b) in JENDELA.items():
                po = med(x, t1 + np.timedelta64(a, "s"), t1 + np.timedelta64(b, "s"))
                lc = np.array([med(x, c + dur + np.timedelta64(a, "s"), c + dur + np.timedelta64(b, "s"))
                               - med(x, c - np.timedelta64(5, "m"), c) for c in cs])
                lc = lc[~np.isnan(lc)]
                step = po - pre
                mc = np.median(lc) if len(lc) else np.nan
                mad = 1.4826 * np.median(np.abs(lc - mc)) if len(lc) else np.nan
                harap = (-pre * e.v_total / (V_ML + e.v_total) if f == "nh3" else
                         (C_MOL * e.v_molase - pre * e.v_total) / (V_ML + e.v_total) if f == "cod" else np.nan)
                rows.append({"kultur": k, "generasi": generasi(k), "t0": e.t0, "v_NaHCO3": e.v_NaHCO3, "v_molase": e.v_molase,
                             "v_alga": e.v_alga, "v_total": e.v_total, "sensor": f, "jendela": jn, "sebelum": pre,
                             "langkah": step, "n_pembanding": len(lc), "efek": step - mc,
                             "z": (step - mc) / mad if len(lc) >= 5 and mad > 0 else np.nan, "harapan_volume_pompa": harap})
    return rows


def _wil(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(wilcoxon(x).pvalue) if len(x) >= 6 and np.any(x != 0) else np.nan


def ringkas(r):
    out = []
    for aksi, fitur in PASANGAN.items():
        sub = r if aksi == "semua" else r[r[f"v_{aksi}"] > 0]
        for f in fitur:
            for jn in JENDELA:
                g = sub[(sub.sensor == f) & (sub.jendela == jn)]
                pk = g.groupby("kultur").z.median()
                besar = g[g.v_total >= 50]
                rasio = (besar.efek / besar.harapan_volume_pompa).replace([np.inf, -np.inf], np.nan) if f in ("nh3", "cod") else pd.Series(dtype=float)
                out.append({"aksi": aksi, "sensor": f, "jendela": jn, "n_kejadian": int(g.z.notna().sum()),
                            "n_kultur": int(pk.notna().sum()), "median_z_kultur": pk.median(),
                            "n_kultur_naik": int((pk > 0).sum()), "n_kultur_turun": int((pk < 0).sum()),
                            "median_efek": g.efek.median(), "p_kultur": _wil(pk),
                            "n_dosis_besar_ge_50mL": int(besar.efek.notna().sum()),
                            "median_harapan_dosis_besar": besar.harapan_volume_pompa.median() if f in ("nh3", "cod") else np.nan,
                            "median_efek_dosis_besar": besar.efek.median() if len(besar) else np.nan,
                            "median_rasio_teramati_harapan_dosis_besar": rasio.median() if len(rasio) else np.nan})
    s = pd.DataFrame(out)
    s["p_holm"] = np.nan
    for _, idx in s.groupby("jendela").groups.items():
        ok = s.loc[idx, "p_kultur"].notna()
        ii = s.loc[idx][ok].index
        s.loc[ii, "p_holm"] = _holm(s.loc[ii, "p_kultur"].to_numpy())
    s["nyata"] = (s.p_holm < 0.05) & (s.median_z_kultur.abs() >= 0.5)
    return s


def temuan(pp, sg, sk, rs, kej):
    T = []
    for (gen, nama), g in pp.groupby(["generasi", "pompa"]):
        T.append(("Pompa", f"{gen} {nama}: {len(g)} nyala; lama median {g.lama_detik.median():.0f} dtk (maks {g.lama_detik.max():.0f}); "
                  f"baris per nyala median {g.baris.median():.0f}; mL/nyala median {g.mL_nyala.median():.2f}; "
                  f"{(g.baris == 1).mean() * 100:.0f}% nyala hanya 1 baris 5 detik"))
    pr = pp.assign(per_dtk=pp.mL_nyala / pp.lama_detik)
    for gen, g in pr.groupby("generasi"):
        T.append(("Debit tersirat (mL / lama nyala)", f"{gen}: median {g.per_dtk.median():.3f} mL/dtk, p10-p90 "
                  f"{g.per_dtk.quantile(.1):.3f}-{g.per_dtk.quantile(.9):.3f}; nyala > 60 dtk: {(g.lama_detik > 60).sum()} dari {len(g)}"))
    for (gen, f), g in sg.groupby(["generasi", "sensor"]):
        T.append(("Sinyal 5 detik", f"{gen} {f}: ditahan {g.pct_ditahan.median():.0f}%, garis lurus {g.pct_garis_lurus.median():.0f}%, "
                  f"nilai unik/jam {g.median_nilai_unik_per_jam.median():.0f}, autokorelasi perubahan {g.autokorelasi_lag1_perubahan.median():+.2f} "
                  "(median antar kultur)"))
    for (gen, f), g in sk.groupby(["generasi", "sensor"]):
        T.append(("Sikat / pembersihan", f"{gen} {f}: |perubahan| di 60 dtk pertama jam genap = "
                  f"{g.rasio_perubahan_60dtk_pertama_jam_genap.median():.2f}x biasa"))
    kj = kej.assign(gen=kej.kultur.map(generasi))
    for gen, g in kj.groupby("gen"):
        s = detik_jam_genap(g.t0)
        T.append(("Dosis vs siklus sikat", f"{gen}: {len(g)} kejadian; {np.mean(s < 60) * 100:.0f}% mulai di 60 dtk pertama jam genap, "
                  f"{np.mean((s >= 3600) & (s < 3660)) * 100:.0f}% di 60 dtk pertama jam ganjil"))
    for jn in JENDELA:
        u = rs[(rs.jendela == jn) & rs.nyata]
        T.append((f"Respons {jn}", f"{len(u)} dari {int((rs.jendela == jn).sum())} nyata (Holm < 0,05 & |median z| >= 0,5)"
                  + (": " + "; ".join(f"{r.aksi}->{r.sensor} z {r.median_z_kultur:+.2f} ({r.n_kultur_naik} naik/{r.n_kultur_turun} turun)"
                                      for r in u.itertuples()) if len(u) else "")))
        for f in ("nh3", "cod"):
            r = rs[(rs.jendela == jn) & (rs.sensor == f) & (rs.aksi == ("semua" if f == "nh3" else "molase"))].iloc[0]
            T.append((f"Dosis besar (>= 50 mL) {f} {jn}", f"{r.n_dosis_besar_ge_50mL} kejadian; harapan volume pompa median "
                      f"{r.median_harapan_dosis_besar:+.2f}, teramati {r.median_efek_dosis_besar:+.2f}, rasio median "
                      f"{r.median_rasio_teramati_harapan_dosis_besar:+.2f} (1 = sesuai volume)"))
    return pd.DataFrame(T, columns=["topik", "temuan (dihitung skrip)"])


def main():
    xlsx = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xlsx):
        raise SystemExit(f"Menolak menimpa {xlsx}")
    P, SG, SK, R, KJ = [], [], [], [], []
    for k in FOLDS:
        d = baca(k)
        kej, tp = kejadian(k, d)
        P += pompa(k, d)
        SG += sinyal(k, d)
        SK += sikat(k, d, kej)
        R += respons(k, d, kej, tp)
        KJ.append(kej)
        print(f"K{k}: {len(d)} baris, {len(kej)} kejadian dosis", flush=True)
    pp, sg, sk, r = pd.DataFrame(P), pd.DataFrame(SG), pd.DataFrame(SK), pd.DataFrame(R)
    kej = pd.concat(KJ, ignore_index=True)
    rs = ringkas(r)
    T = temuan(pp, sg, sk, rs, kej)
    lembar = {"Temuan": T, "Pompa_nyala": pp, "Sinyal_5detik": sg, "Sikat": sk, "Respons_ringkasan": rs,
              "Respons_kejadian": r, "Kejadian_dosis": kej}
    for n, df in lembar.items():
        df.to_csv(f"{PRE}_{n}.csv", index=False)
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for n, df in lembar.items():
            df.round(4).to_excel(xw, sheet_name=n, index=False)
            ws = xw.sheets[n]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 130 if (n == "Temuan" and i == 2) else min(max(10, len(str(col)) + 2), 30)
    for x in T.itertuples():
        print(f"- [{x.topik}] {x[2]}")
    print("tersimpan", xlsx)
    return 0


if __name__ == "__main__":
    sys.exit(main())

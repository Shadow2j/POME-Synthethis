"""Analisis sebab-akibat treatment pada data NYATA (17 Nov 2026).

Pertanyaan: apakah aksi (NaHCO3, molase, alga, lampu, aerator) terbukti mengubah kondisi reaktor?
Melengkapi uji_treatment.py langkah 1 (studi kejadian 15 menit) dengan:
  1. Neraca volume: total volume pompa vs volume reaktor.
  2. Validitas sensor: sensor per menit vs ukuran analog/lab harian, dan apakah sensor hanya
     mengikuti interpolasi titik lab.
  3. Lompatan per menit di sekitar dosis + uji pengenceran (tak butuh C_MOL).
  4. Uji harian dgn ukuran lab/analog (independen dari logger).
  5. Saklar lampu & aerator: perubahan laju pH/DO, dan apakah keduanya mati bersamaan.
  6. Kebijakan dosis: kapan dosis diberi (jam, keadaan reaktor) -> pengganggu / sebab terbalik.
  7. Lintas kultur: total dosis vs hasil akhir (n = 14).
  8. Daya deteksi: efek terkecil yg bisa terlihat vs efek yg diharapkan.

Sumber (hanya dibaca): GABUNGAN_sensor_menit.csv, lab analog/Kultivasi N_Final Data.xlsx.
Kultur: 14 kultur LOCO [1, 2, 4..14, 16] (K3, K15 tak lengkap).
Keluaran: outputs/sebab_treatment_2026-11-17.xlsx + outputs/sebab_treatment_2026-11-17_<lembar>.csv
(menolak menimpa).  Jalankan dari augmentasi_rlhf/:  python analisis_sebab_treatment.py
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from cek_log_dosis import tanggal
from timevae_similar import DATASET_PATH
from uji_treatment import C_MOL, V_ML
from jalur_excel import jalur_excel

O = "outputs"
TAG = "sebab_treatment_2026-11-17"
LAB_DIR = os.path.join(os.path.dirname(os.path.dirname(DATASET_PATH)), "lab analog")
KULTUR = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16]
POMPA = {"NaHCO3": "Pump1_NaHCO3 (mL)", "molase": "Pump2_Molase (mL)", "alga": "Pump3_Microalgae (mL)"}
SENSOR = {"ph": "1_ph", "nh3": "1_nh3(mg/L)", "tds": "1_tds(ppm)", "cod": "1_cod(mg/L)", "do": "1_do(mg/L)",
          "turbidity": "1_turbidity(NTU)", "tss": "1_tss(mg/L)", "suhu_air": "1_temp_air(C)"}
LAB = {"cod": "cod (mg/l).lab", "od680": "optical density", "ph": "ph.analog", "do": "do (ppm).analog",
       "tds": "tds (ppm).analog", "suhu_air": "suhu air", "ec": "ec (us/cm).analog"}
LAB_DOSIS = {"NaHCO3": "bikarbonat", "molase": "molase", "alga": "microalgae"}
GABUNG_MENIT = 30          # menit pompa berjarak <= 30 menit = satu kejadian
SEBELUM = (-30, -1)        # menit relatif awal kejadian
SESUDAH = (10, 40)         # menit relatif akhir kejadian
GESER_HARI = (-3, -2, -1, 1, 2, 3)
BEBAS_MENIT = 120          # pembanding: tak ada pompa / saklar dalam +-2 jam
SAKLAR_JENDELA = 60        # menit, laju sebelum vs sesudah saklar
GEN = lambda k: "K1-9 (ESP32)" if k <= 9 else "K10-16"


def generasi_catatan(f, k):
    """COD/DO/TDS/suhu K1-9 = interpolasi titik lab (TEMUAN_ITS-POME 5 Nov), bukan sinyal logger."""
    return "interpolasi lab" if (k <= 9 and f in ("cod", "do", "tds", "suhu_air")) else "logger"


# ---------------------------------------------------------------- baca data
def baca_menit():
    kol = ["timestamp", "kultivasi", *SENSOR.values(), *POMPA.values(), "Lampu (PWM%)", "Aerator_RU (L/s)",
           "2_light(Lux)", "od680_estimasi(AU)"]
    g = pd.read_csv(DATASET_PATH, usecols=kol, parse_dates=["timestamp"])
    g = g[g.kultivasi.isin(KULTUR)]
    g = g.rename(columns={v: k for k, v in {**SENSOR, **POMPA}.items()} |
                 {"Lampu (PWM%)": "lampu", "Aerator_RU (L/s)": "aerator", "2_light(Lux)": "lux",
                  "od680_estimasi(AU)": "od680"})
    g["pompa"] = g[list(POMPA)].sum(axis=1)
    return {k: d.sort_values("timestamp").reset_index(drop=True) for k, d in g.groupby("kultivasi")}


def angka_lab(x):
    """Sel lab yg diubah Excel jadi tanggal ("9.2" -> 9 Feb) dikembalikan ke angka hari.bulan."""
    if isinstance(x, (dt.datetime, pd.Timestamp)):
        return float(f"{x.day}.{x.month}"), True
    try:
        return float(x), False
    except (TypeError, ValueError):
        return np.nan, False


def baca_lab():
    """{k: DataFrame[t, <variabel lab>, dosis lab (angka / NaN), n_sel_tanggal]}."""
    out, rusak = {}, []
    for f in glob.glob(os.path.join(LAB_DIR, "Kultivasi *_Final Data.xlsx")):
        k = int(re.search(r"Kultivasi (\d+)_", os.path.basename(f)).group(1))
        if k not in KULTUR:
            continue
        v = pd.read_excel(f, header=0)
        kol = {str(c).lower(): c for c in v.columns}
        tg = v.iloc[:, 1].map(tanggal)
        jam = v.iloc[:, 2].map(lambda x: pd.Timedelta(hours=x.hour, minutes=x.minute) if isinstance(x, dt.time)
                               else pd.to_timedelta(str(x), errors="coerce"))
        d = pd.DataFrame({"t": tg + jam.fillna(pd.Timedelta(hours=10))})
        for n, kata in LAB.items():
            c = next(c for l, c in kol.items() if l.startswith(kata) or kata in l)
            val = v[c].map(angka_lab)
            d[n] = [a for a, _ in val]
            rusak.append({"kultur": k, "variabel": n, "sel_jadi_tanggal": int(sum(b for _, b in val)),
                          "contoh": "; ".join(f"{x:%Y-%m-%d} -> {a:g}" for x, (a, b) in zip(v[c], val) if b)[:200]})
        for a, kata in LAB_DOSIS.items():
            c = next(c for l, c in kol.items() if kata in l and "treatment" in l)
            d[f"lab_{a}"] = pd.to_numeric(v[c], errors="coerce")
        out[k] = d.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    return dict(sorted(out.items())), pd.DataFrame(rusak)


def kejadian_pompa(d):
    """Gabung menit pompa berjarak <= GABUNG_MENIT. -> list dict (i0, i1, volume per pompa)."""
    idx = np.flatnonzero(d.pompa.to_numpy() > 0)
    if len(idx) == 0:
        return []
    t = d.timestamp.to_numpy()
    grup, cur = [], [idx[0]]
    for i in idx[1:]:
        if (t[i] - t[cur[-1]]) <= np.timedelta64(GABUNG_MENIT, "m"):
            cur.append(i)
        else:
            grup.append(cur); cur = [i]
    grup.append(cur)
    return [{"i0": g[0], "i1": g[-1], **{a: float(d[a].iloc[g].sum()) for a in POMPA}} for g in grup]


def _jendela(t, x, t0, a, b):
    """Median x pada menit [t0+a, t0+b] (t terurut); NaN bila data < 60%."""
    i = np.searchsorted(t, t0 + np.timedelta64(a, "m"))
    j = np.searchsorted(t, t0 + np.timedelta64(b, "m"), side="right")
    w = x[i:j]
    w = w[~np.isnan(w)]
    return np.median(w) if len(w) >= 0.6 * (b - a + 1) else np.nan


# ---------------------------------------------------------------- 1. neraca volume
def neraca_volume(M, L):
    rows = []
    for k in KULTUR:
        d = M[k]
        r = {"kultur": k, "generasi": GEN(k), "volume_reaktor_mL": V_ML}
        for a in POMPA:
            r[f"pompa_{a}_mL"] = round(d[a].sum(), 1)
        r["pompa_total_mL"] = round(d.pompa.sum(), 1)
        r["pompa_total_per_volume_reaktor"] = round(d.pompa.sum() / V_ML, 2)
        lab = L.get(k)
        tot = np.nan
        if lab is not None and lab[[f"lab_{a}" for a in POMPA]].notna().any().any():
            tot = float(lab[[f"lab_{a}" for a in POMPA]].sum().sum())
        r["lab_total_mL"] = tot
        r["n_sampel_lab"] = 0 if lab is None else len(lab)
        r["status"] = ("MUSTAHIL tanpa buang cairan (pompa > volume reaktor)" if d.pompa.sum() > V_ML else
                       "> 1/3 volume reaktor" if d.pompa.sum() > V_ML / 3 else "wajar")
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. validitas sensor
def validitas(M, L):
    rows = []
    for k in KULTUR:
        d, lab = M[k], L[k]
        t = d.timestamp.to_numpy()
        for f in ("ph", "do", "tds", "cod", "suhu_air"):
            y = lab[f].to_numpy(float)
            x = np.array([_jendela(t, d[f].to_numpy(float), ti, -10, 10) for ti in lab.t.to_numpy()])
            ok = ~np.isnan(x) & ~np.isnan(y)
            # sensor vs interpolasi linier titik lab (jam), hanya di antara titik lab pertama & terakhir
            dj = d.set_index("timestamp")[f].resample("1h").mean()
            lt = lab.loc[~np.isnan(y), "t"]
            dj = dj[(dj.index >= lt.min()) & (dj.index <= lt.max())]
            interp = np.interp(dj.index.astype("int64"), lt.astype("int64"), y[~np.isnan(y)])
            okj = dj.notna().to_numpy()
            r_int = stats.pearsonr(dj.to_numpy()[okj], interp[okj])[0] if okj.sum() > 10 else np.nan
            rows.append({"kultur": k, "generasi": GEN(k), "variabel": f, "n_titik_lab": int(ok.sum()),
                         "spearman_sensor_vs_lab": stats.spearmanr(x[ok], y[ok])[0] if ok.sum() >= 5 else np.nan,
                         "median_sensor": np.nanmedian(x), "median_lab": np.nanmedian(y),
                         "median_selisih_abs": np.nanmedian(np.abs(x - y)),
                         "sd_sensor_jam": float(dj.std()),
                         "pearson_sensor_vs_interpolasi_lab_jam": r_int,
                         "catatan_TEMUAN_5Nov": generasi_catatan(f, k)})
    v = pd.DataFrame(rows)
    v["selisih_per_sd"] = v.median_selisih_abs / v.sd_sensor_jam
    # sensor independen tak mungkin sama dgn ukuran lab sampai < 5% sd-nya di hampir tiap titik
    v["nilai_sama_dgn_lab"] = v.selisih_per_sd < 0.05
    return v


# ---------------------------------------------------------------- 3. lompatan per menit
def langkah_menit(M):
    rows, kontrol = [], []
    for k in KULTUR:
        d = M[k]
        t = d.timestamp.to_numpy()
        ada = (d.pompa.to_numpy() > 0) | (d.lampu.diff().abs().fillna(0).to_numpy() > 5) | \
              (d.aerator.diff().abs().fillna(0).to_numpy() > 0.01)
        cs = np.concatenate([[0], np.cumsum(ada)])

        def bebas(ts, te):
            a = np.searchsorted(t, ts - np.timedelta64(BEBAS_MENIT, "m"))
            b = np.searchsorted(t, te + np.timedelta64(BEBAS_MENIT, "m"))
            return cs[b] - cs[a] == 0

        X = {f: d[f].to_numpy(float) for f in SENSOR}

        def step(f, ts, te):
            return _jendela(t, X[f], te, *SESUDAH) - _jendela(t, X[f], ts, *SEBELUM)

        # kebisingan budaya: lompatan di waktu acak tanpa aksi (tiap 2 jam)
        for ts in t[::120]:
            if bebas(ts, ts):
                for f in SENSOR:
                    kontrol.append({"kultur": k, "fitur": f, "langkah": step(f, ts, ts)})
        for e in kejadian_pompa(d):
            ts, te = t[e["i0"]], t[e["i1"]]
            vol = sum(e[a] for a in POMPA)
            base = {"kultur": k, "generasi": GEN(k), "t_mulai": pd.Timestamp(ts), "durasi_menit": int((te - ts) / np.timedelta64(1, "m")),
                    "jam": pd.Timestamp(ts).hour, **{f"v_{a}": e[a] for a in POMPA}, "v_total": vol,
                    "pompa_bersamaan": sum(e[a] > 0 for a in POMPA)}
            for f in SENSOR:
                de = step(f, ts, te)
                cs_ = [step(f, ts + np.timedelta64(h, "D"), te + np.timedelta64(h, "D")) for h in GESER_HARI
                       if bebas(ts + np.timedelta64(h, "D"), te + np.timedelta64(h, "D"))]
                cs_ = [c for c in cs_ if not np.isnan(c)]
                x0 = _jendela(t, X[f], ts, *SEBELUM)
                harap = np.nan
                if f == "nh3":
                    harap = -x0 * vol / (V_ML + vol)                       # pengenceran, larutan tanpa NH3
                elif f == "cod":
                    harap = (C_MOL * e["molase"] - x0 * vol) / (V_ML + vol)  # neraca massa (C_MOL asumsi)
                rows.append({**base, "fitur": f, "sinyal": generasi_catatan(f, k), "nilai_sebelum": x0,
                             "langkah": de, "n_pembanding": len(cs_),
                             "efek": de - np.median(cs_) if len(cs_) >= 2 else np.nan, "harapan": harap})
    ev, kn = pd.DataFrame(rows), pd.DataFrame(kontrol)
    sd = kn.groupby(["kultur", "fitur"]).langkah.agg(lambda s: 1.4826 * np.nanmedian(np.abs(s - np.nanmedian(s))))
    ev["sd_bising"] = [sd.get((k, f), np.nan) for k, f in zip(ev.kultur, ev.fitur)]
    ev["z"] = ev.efek / ev.sd_bising
    ev["harapan_per_bising"] = ev.harapan / ev.sd_bising
    return ev, sd.rename("sd_bising").reset_index()


HIPOTESIS = [  # (id, aksi/volume, fitur, arah, teks)
    ("H1", "NaHCO3", "ph", 1, "NaHCO3 menaikkan pH"),
    ("H2", "NaHCO3", "tds", 1, "NaHCO3 menaikkan TDS (ion terlarut)"),
    ("H3", "molase", "cod", 1, "molase menaikkan COD"),
    ("H4", "alga", "turbidity", 1, "alga menaikkan kekeruhan"),
    ("H6", "total", "nh3", -1, "tambahan cairan mengencerkan NH3"),
]


def uji_hipotesis_dosis(ev):
    rows = []
    for hid, aksi, f, arah, teks in HIPOTESIS:
        kol = "v_total" if aksi == "total" else f"v_{aksi}"
        for gen in ("K1-9 (ESP32)", "K10-16", "semua"):
            e = ev[(ev.fitur == f) & (ev[kol] > 0) & ev.efek.notna()]
            if gen != "semua":
                e = e[e.generasi == gen]
            if len(e) < 3:
                continue
            per_k = e.groupby("kultur").z.median()
            p_w = stats.wilcoxon(per_k * arah, alternative="greater").pvalue if len(per_k) >= 5 else np.nan
            rho, p_r = stats.spearmanr(e[kol], e.efek * arah) if e[kol].nunique() > 2 else (np.nan, np.nan)
            besar = e[e[kol] >= 50]
            rows.append({"id": hid, "hipotesis": teks, "generasi": gen, "sinyal": "/".join(sorted(e.sinyal.unique())),
                         "n_kejadian": len(e), "n_kultur": e.kultur.nunique(),
                         "median_volume_mL": e[kol].median(), "median_efek": e.efek.median(),
                         "median_z": e.z.median(), "n_kultur_searah": int((per_k * arah > 0).sum()),
                         "p_wilcoxon_kultur_1sisi": p_w, "spearman_volume_vs_efek": rho, "p_spearman": p_r,
                         "n_kejadian_vol_ge_50mL": len(besar), "median_efek_vol_ge_50mL": besar.efek.median(),
                         "median_harapan_vol_ge_50mL": besar.harapan.median() if f in ("nh3", "cod") else np.nan})
    h = pd.DataFrame(rows)
    m = h.p_wilcoxon_kultur_1sisi.notna()
    h.loc[m, "p_holm"] = np.minimum(1, np.maximum.accumulate(
        np.sort(h.loc[m, "p_wilcoxon_kultur_1sisi"]) * np.arange(m.sum(), 0, -1)))[
        np.argsort(np.argsort(h.loc[m, "p_wilcoxon_kultur_1sisi"]))]
    return h


def pengenceran(ev):
    """Kejadian besar (v_total >= 50 mL): NH3 teramati vs harapan pengenceran."""
    e = ev[(ev.fitur == "nh3") & (ev.v_total >= 50) & ev.efek.notna()].copy()
    e["rasio_teramati_per_harapan"] = e.efek / e.harapan
    return e[["kultur", "generasi", "t_mulai", "v_NaHCO3", "v_molase", "v_alga", "v_total", "nilai_sebelum",
              "harapan", "langkah", "efek", "sd_bising", "z", "rasio_teramati_per_harapan"]]


# ---------------------------------------------------------------- 4. uji harian (lab)
def harian(M, L):
    rows = []
    for k in KULTUR:
        d, lab = M[k], L[k]
        t = d.timestamp.to_numpy()
        cp = {a: np.concatenate([[0], np.cumsum(d[a].to_numpy())]) for a in POMPA}
        for i in range(len(lab) - 1):
            t0, t1 = lab.t.iloc[i], lab.t.iloc[i + 1]
            a, b = np.searchsorted(t, t0.to_datetime64()), np.searchsorted(t, t1.to_datetime64())
            r = {"kultur": k, "generasi": GEN(k), "t0": t0, "t1": t1, "jam_antara": (t1 - t0).total_seconds() / 3600,
                 "hari_ke": (t0 - lab.t.iloc[0]).total_seconds() / 86400}
            for a_ in POMPA:
                r[f"pompa_{a_}"] = cp[a_][b] - cp[a_][a]
                r[f"lab_{a_}"] = lab[f"lab_{a_}"].iloc[i]
            for f in LAB:
                r[f"d_{f}"] = lab[f].iloc[i + 1] - lab[f].iloc[i]
            rows.append(r)
    H = pd.DataFrame(rows)
    uji = []
    for a, f, arah in [("NaHCO3", "ph", 1), ("NaHCO3", "tds", 1), ("NaHCO3", "ec", 1), ("molase", "cod", 1),
                       ("alga", "od680", 1)]:
        for sumber in ("pompa", "lab"):
            x = H[[f"{sumber}_{a}", f"d_{f}", "kultur", "hari_ke"]].dropna()
            if len(x) < 8 or x[f"{sumber}_{a}"].nunique() < 3:
                continue
            # dalam-kultur: kurangi rata-rata per kultur dulu (hapus beda antar-kultur)
            xd = x[f"{sumber}_{a}"] - x.groupby("kultur")[f"{sumber}_{a}"].transform("mean")
            yd = x[f"d_{f}"] - x.groupby("kultur")[f"d_{f}"].transform("mean")
            rho, p = stats.spearmanr(xd, yd * arah)

            def sisa(c):   # sisa setelah tren linier hari_ke per kultur
                return x.groupby("kultur", group_keys=False).apply(
                    lambda g: g[c] - np.polyval(np.polyfit(g.hari_ke, g[c], 1), g.hari_ke) if len(g) >= 3 else g[c] * np.nan)
            rho_t, p_t = stats.spearmanr(sisa(f"{sumber}_{a}"), sisa(f"d_{f}") * arah, nan_policy="omit")
            dos = x[x[f"{sumber}_{a}"] > 0][f"d_{f}"]
            tdk = x[x[f"{sumber}_{a}"] == 0][f"d_{f}"]
            uji.append({"aksi": a, "ukuran_lab": f, "volume_dari": sumber, "n_interval": len(x), "n_kultur": x.kultur.nunique(),
                        "spearman_dalam_kultur": rho, "p": p, "spearman_tanpa_tren_hari": rho_t, "p_tanpa_tren": p_t, "median_delta_saat_dosis": dos.median(),
                        "median_delta_tanpa_dosis": tdk.median() if len(tdk) else np.nan,
                        "n_dosis": len(dos), "n_tanpa": len(tdk)})
    return H, pd.DataFrame(uji)


# ---------------------------------------------------------------- 5. saklar lampu / aerator
def _laju(t, x, t0, a, b):
    i = np.searchsorted(t, t0 + np.timedelta64(a, "m"))
    j = np.searchsorted(t, t0 + np.timedelta64(b, "m"))
    tt, xx = t[i:j], x[i:j]
    m = ~np.isnan(xx)
    if m.sum() < 0.6 * (b - a):
        return np.nan
    jam = (tt[m] - t0) / np.timedelta64(1, "h")
    return np.polyfit(jam, xx[m], 1)[0]


def saklar(M):
    rows = []
    for k in KULTUR:
        d = M[k]
        t = d.timestamp.to_numpy()
        on_l = (d.lampu > 5).astype(int).to_numpy()
        on_a = (d.aerator > 0.01).astype(int).to_numpy()
        for nama, on, lain in (("lampu", on_l, on_a), ("aerator", on_a, on_l)):
            for i in np.flatnonzero(np.diff(on) != 0) + 1:
                w = slice(max(0, i - 5), i + 6)
                bersama = bool(np.any(np.diff(lain[max(0, i - 6):i + 6]) != 0))
                r = {"kultur": k, "generasi": GEN(k), "saklar": nama, "arah": "nyala" if on[i] else "mati",
                     "t": pd.Timestamp(t[i]), "saklar_lain_bersamaan_5menit": bersama,
                     "lama_mati_menit": np.nan}
                if not on[i]:
                    j = np.flatnonzero(on[i:])
                    r["lama_mati_menit"] = int(j[0]) if len(j) else len(on) - i
                for f in ("ph", "do", "nh3", "suhu_air"):
                    x = d[f].to_numpy(float)
                    s0, s1 = _laju(t, x, t[i], -SAKLAR_JENDELA, 0), _laju(t, x, t[i], 1, SAKLAR_JENDELA + 1)
                    r[f"laju_{f}_sebelum_per_jam"], r[f"laju_{f}_sesudah_per_jam"] = s0, s1
                    r[f"beda_laju_{f}"] = s1 - s0
                rows.append(r)
    S = pd.DataFrame(rows)
    ring = []
    harap = {("lampu", "mati", "ph"): -1, ("lampu", "mati", "do"): -1, ("lampu", "nyala", "ph"): 1,
             ("lampu", "nyala", "do"): 1, ("aerator", "mati", "do"): -1, ("aerator", "nyala", "do"): 1}
    for (s, a), g in S.groupby(["saklar", "arah"]):
        for f in ("ph", "do", "nh3", "suhu_air"):
            x = g[f"beda_laju_{f}"].dropna()
            arah = harap.get((s, a, f), 0)
            ring.append({"saklar": s, "arah": a, "fitur": f, "harapan_fisika": {1: "laju naik", -1: "laju turun", 0: "-"}[arah],
                         "n": len(x), "n_kultur": g.loc[x.index, "kultur"].nunique(),
                         "pct_bersamaan_saklar_lain": round(100 * g.saklar_lain_bersamaan_5menit.mean(), 1),
                         "median_beda_laju_per_jam": x.median(), "n_naik": int((x > 0).sum()), "n_turun": int((x < 0).sum()),
                         "p_tanda": stats.binomtest(int((x > 0).sum()), int((x != 0).sum())).pvalue if (x != 0).sum() else np.nan})
    return S, pd.DataFrame(ring)


def variasi_aksi(M):
    rows = []
    for k in KULTUR:
        d = M[k]
        rows.append({"kultur": k, "generasi": GEN(k), "hari": round((d.timestamp.iloc[-1] - d.timestamp.iloc[0]).total_seconds() / 86400, 1),
                     "lampu_pct_waktu_nyala": round(100 * (d.lampu > 5).mean(), 1), "lampu_median_PWM": d.lampu.median(),
                     "lampu_jumlah_level_PWM": d.lampu.round().nunique(), "lux_median": d.lux.median(),
                     "aerator_pct_waktu_nyala": round(100 * (d.aerator > 0.01).mean(), 1),
                     "aerator_jumlah_ganti": int(((d.aerator > 0.01).astype(int).diff().abs() > 0).sum()),
                     "lampu_jumlah_ganti": int(((d.lampu > 5).astype(int).diff().abs() > 0).sum()),
                     "lampu_mati_saat_aerator_mati_pct": round(100 * ((d.lampu <= 5) & (d.aerator <= 0.01)).sum() /
                                                               max(1, (d.lampu <= 5).sum()), 1),
                     "menit_ada_pompa": int((d.pompa > 0).sum()),
                     "pct_menit_pompa_bersamaan_ge2": round(100 * ((d[list(POMPA)] > 0).sum(axis=1) >= 2).sum() /
                                                            max(1, (d.pompa > 0).sum()), 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 6. kebijakan dosis
def kebijakan(M, ev):
    """Keadaan reaktor sebelum dosis: persentil dlm kultur itu (0.5 = biasa)."""
    rows = []
    e1 = ev[ev.fitur == "ph"].drop_duplicates(["kultur", "t_mulai"])
    for k, g in e1.groupby("kultur"):
        d = M[k]
        for f in ("ph", "cod", "nh3", "do"):
            x = d[f].to_numpy(float)
            t = d.timestamp.to_numpy()
            for _, r in g.iterrows():
                i = np.searchsorted(t, r.t_mulai.to_datetime64())
                lo = max(0, i - 3 * 1440); hi = min(len(x), i + 3 * 1440)    # +-3 hari: hapus tren
                x0 = np.nanmedian(x[max(0, i - 30):i]) if i > 0 else np.nan
                rows.append({"kultur": k, "generasi": GEN(k), "t_mulai": r.t_mulai, "fitur": f,
                             "aksi": "+".join(a for a in POMPA if r[f"v_{a}"] > 0),
                             "persentil_sebelum_dosis": np.nanmean(x[lo:hi] < x0) if not np.isnan(x0) else np.nan})
    P = pd.DataFrame(rows)
    ring = (P.groupby(["aksi", "fitur"]).persentil_sebelum_dosis
            .agg(n="count", median="median", pct_di_bawah_0_3=lambda s: round(100 * (s < 0.3).mean(), 1),
                 pct_di_atas_0_7=lambda s: round(100 * (s > 0.7).mean(), 1)).reset_index())
    ring["p_wilcoxon_vs_0_5"] = [stats.wilcoxon(P[(P.aksi == a) & (P.fitur == f)].persentil_sebelum_dosis.dropna() - 0.5).pvalue
                                 if n >= 10 else np.nan for a, f, n in zip(ring.aksi, ring.fitur, ring.n)]
    jam = ev[ev.fitur == "ph"].groupby("jam").size().rename("n_kejadian").reset_index()
    return ring, jam


# ---------------------------------------------------------------- 7. lintas kultur
def lintas(M, L, nv):
    rows = []
    for k in KULTUR:
        lab = L[k]
        c, o = lab.cod.dropna(), lab.od680.dropna()
        d = M[k]
        rows.append({"kultur": k, "generasi": GEN(k), "cod_awal": c.iloc[0], "cod_akhir": c.iloc[-1],
                     "cod_turun_pct": 100 * (1 - c.iloc[-1] / c.iloc[0]), "od680_awal": o.iloc[0], "od680_maks": o.max(),
                     "od680_maks_per_awal": o.max() / o.iloc[0], "hari_od680_maks": int(lab.loc[o.idxmax(), "t"].normalize().__sub__(lab.t.iloc[0].normalize()).days),
                     "nh3_awal": d.nh3.iloc[:60].median(), "nh3_akhir": d.nh3.iloc[-60:].median(),
                     **{f"pompa_{a}_mL": nv.set_index("kultur").loc[k, f"pompa_{a}_mL"] for a in POMPA},
                     "lampu_median_PWM": d.lampu.median(), "aerator_pct_nyala": 100 * (d.aerator > 0.01).mean()})
    X = pd.DataFrame(rows)
    kor = []
    for y in ("cod_turun_pct", "od680_maks_per_awal"):
        for x in [f"pompa_{a}_mL" for a in POMPA] + ["lampu_median_PWM", "aerator_pct_nyala"]:
            r, p = stats.spearmanr(X[x], X[y])
            gen = X.generasi.str.startswith("K1-9").astype(int)
            rg, _ = stats.spearmanr(X[x], gen)
            kor.append({"hasil": y, "aksi_total": x, "n": len(X), "spearman": r, "p": p, "spearman_aksi_vs_generasi_K1_9": rg})
    return X, pd.DataFrame(kor)


# ---------------------------------------------------------------- 8. daya deteksi
def daya(ev, sdb):
    rows = []
    for hid, aksi, f, arah, teks in HIPOTESIS:
        kol = "v_total" if aksi == "total" else f"v_{aksi}"
        for gen in ("K1-9 (ESP32)", "K10-16"):
            e = ev[(ev.fitur == f) & (ev[kol] > 0) & ev.efek.notna() & (ev.generasi == gen)]
            if len(e) < 3:
                continue
            sd = sdb[(sdb.fitur == f) & sdb.kultur.isin(e.kultur.unique())].sd_bising.median()
            rows.append({"id": hid, "hipotesis": teks, "generasi": gen, "n_kejadian": len(e),
                         "sd_bising_median": sd, "efek_terkecil_terdeteksi_80pct": 2.8 * sd / np.sqrt(len(e)),
                         "efek_terkecil_terdeteksi_1_kejadian": 2.8 * sd,
                         "median_harapan": e.harapan.median() if f in ("nh3", "cod") else np.nan,
                         "median_efek_teramati": e.efek.median()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ringkasan
def temuan(nv, va, vs, hy, pg, hu, sr, kb, lk, dy, rusak):
    T = []
    mus = nv[nv.pompa_total_mL > V_ML]
    T.append(("Neraca volume", f"{len(mus)}/{len(nv)} kultur punya total volume pompa > volume reaktor {V_ML} mL: "
              + ", ".join(f"K{r.kultur} {r.pompa_total_mL:.0f} mL" for r in mus.itertuples())
              + ". Tanpa membuang cairan ini mustahil; log pompa tak bisa dianggap volume yg benar-benar masuk."))
    sama = vs[vs.nilai_sama_dgn_lab]
    med = vs.groupby("variabel").median_selisih_abs.median()
    T.append(("Validitas sensor", f"{len(sama)}/{len(vs)} pasangan kultur x variabel: nilai sensor di jam sampel = nilai lab/analog "
              f"(selisih < 5% sd sensor; median selisih " + ", ".join(f"{f} {x:.3g}" for f, x in med.items()) + "). Per variabel: "
              + ", ".join(f"{f} {n}/{(vs.variabel == f).sum()}" for f, n in sama.variabel.value_counts().items())
              + f". Termasuk K10-16 ({sama[sama.kultur >= 10].kultur.nunique()} kultur). Data per menit dijangkarkan ke titik lab, "
              "jadi sensor dan lab bukan dua ukuran independen; naik-turun di antara titik lab belum tentu sinyal fisik."))
    T.append(("TSS", "TSS = 1,5 x kekeruhan (r = 1,000 di semua kultur): TSS turunan kekeruhan, bukan ukuran sendiri; tidak diuji terpisah."))
    for r in hy[hy.generasi == "semua"].itertuples():
        T.append((f"{r.id} {r.hipotesis}", f"{r.n_kejadian} kejadian, {r.n_kultur} kultur; median z {r.median_z:+.2f}; "
                  f"{r.n_kultur_searah}/{r.n_kultur} kultur searah harapan; p Wilcoxon {r.p_wilcoxon_kultur_1sisi:.3f} "
                  f"(Holm {r.p_holm:.3f}); Spearman volume-efek {r.spearman_volume_vs_efek:+.2f}."))
    if len(pg):
        T.append(("Uji pengenceran NH3", f"{len(pg)} kejadian >= 50 mL: harapan pengenceran median {pg.harapan.median():+.2f} mg/L, "
                  f"teramati median {pg.efek.median():+.2f} mg/L (rasio median {pg.rasio_teramati_per_harapan.median():+.2f}; 1 = sesuai volume pompa)."))
    for r in hu.itertuples():
        T.append((f"Harian lab: {r.aksi} -> {r.ukuran_lab} ({r.volume_dari})",
                  f"{r.n_interval} interval, {r.n_kultur} kultur; Spearman dlm-kultur {r.spearman_dalam_kultur:+.2f} (p {r.p:.3f}), "
                  f"setelah buang tren hari {r.spearman_tanpa_tren_hari:+.2f} (p {r.p_tanpa_tren:.3f}); "
                  f"median perubahan saat dosis {r.median_delta_saat_dosis:+.3g} vs tanpa {r.median_delta_tanpa_dosis:+.3g}."))
    for r in sr[sr.fitur.isin(["ph", "do"]) & (sr.harapan_fisika != "-")].itertuples():
        T.append((f"Saklar {r.saklar} {r.arah} -> laju {r.fitur}",
                  f"{r.n} kejadian, {r.n_kultur} kultur ({r.pct_bersamaan_saklar_lain}% bersamaan saklar lain); harapan {r.harapan_fisika}; "
                  f"median beda laju {r.median_beda_laju_per_jam:+.3f}/jam; naik {r.n_naik} / turun {r.n_turun}; p tanda {r.p_tanda:.3f}."))
    adm = va[va.lampu_pct_waktu_nyala < 99.95]
    T.append(("Variasi aksi", f"Lampu menyala median {va.lampu_pct_waktu_nyala.median():.1f}% waktu, aerator {va.aerator_pct_waktu_nyala.median():.1f}%; "
              f"level PWM lampu per kultur {va.lampu_jumlah_level_PWM.min()}-{va.lampu_jumlah_level_PWM.max()}. Di {len(adm)} kultur yg lampunya pernah mati, "
              f"menit lampu-mati yg aerator juga mati: " + ", ".join(f"K{r.kultur} {r.lampu_mati_saat_aerator_mati_pct:.0f}%" for r in adm.itertuples())
              + f". Menit pompa dgn >= 2 pompa bersamaan: median {va.pct_menit_pompa_bersamaan_ge2.median():.0f}%."))
    sig = kb[(kb.p_wilcoxon_vs_0_5 < 0.01) & ((kb["median"] - 0.5).abs() >= 0.1)]
    T.append(("Kebijakan dosis", "Keadaan sebelum dosis menyimpang dari biasa (p < 0,01 dan |persentil median - 0,5| >= 0,1): "
              + ("; ".join(f"{r.aksi} saat {r.fitur} persentil median {r.median:.2f} (n {r.n})" for r in sig.itertuples()) or "tidak ada")
              + ". Persentil jauh dari 0,5 = dosis diberi sebagai reaksi atas keadaan (sebab terbalik)."))
    s = lk[lk.p < 0.05]
    T.append(("Lintas kultur (n=14)", "Korelasi total aksi vs hasil dgn p < 0,05: "
              + ("; ".join(f"{r.aksi_total} vs {r.hasil} {r.spearman:+.2f} (aksi vs generasi K1-9 {r.spearman_aksi_vs_generasi_K1_9:+.2f})" for r in s.itertuples()) or "tidak ada")
              + ". Tanpa kultur kontrol, korelasi ini tak bisa dipisah dari beda generasi sensor / pola kultur."))
    for r in dy.itertuples():
        T.append((f"Daya deteksi {r.id} {r.generasi}", f"{r.n_kejadian} kejadian; efek terkecil yg bisa terdeteksi ~{r.efek_terkecil_terdeteksi_80pct:.3g} "
                  f"(rata-rata) / {r.efek_terkecil_terdeteksi_1_kejadian:.3g} (1 kejadian); harapan median {r.median_harapan:.3g}; teramati {r.median_efek_teramati:+.3g}."))
    rr = rusak[rusak.sel_jadi_tanggal > 0]
    T.append(("Data lab", f"{int(rr.sel_jadi_tanggal.sum())} sel ukuran lab tersimpan sbg TANGGAL oleh Excel (mis. 9.2 -> 9 Feb) di "
              f"{rr.kultur.nunique()} kultur; dibaca ulang sbg hari.bulan (dugaan, perlu konfirmasi)."))
    return pd.DataFrame(T, columns=["topik", "temuan (dihitung skrip)"])


PERTANYAAN = [
    "Log pompa: mengapa total volume pompa beberapa kultur melebihi volume reaktor 3 L? Apakah ada cairan yg dibuang/overflow, "
    "atau angka pompa bukan mL (mis. bug satuan debit ~60x, lihat TEMUAN_ITS-POME 5 Nov)?",
    "Log mana yg benar untuk dosis: kolom Pump* di dataset atau kolom treatment file lab? Untuk K9-K16 (isi 'ML'/'PROFILE_Kxx'), di mana catatan volumenya?",
    "Berapa kadar larutan dosis: COD larutan molase (mg/L), konsentrasi NaHCO3 (g/L), dan kepadatan alga dosis (OD/sel per mL)?",
    "Apakah dosis diberi otomatis terjadwal (jam genap lebih sering) atau manual? Apakah aturannya bergantung pada pH/COD saat itu?",
    "Saat lampu dan aerator mati bersamaan: itu perlakuan sengaja atau listrik/sistem mati?",
    "Apakah volume sampel lab yg diambil tiap hari (mL) dan penggantian cairan dicatat?",
    "Sel lab pH/DO yg tersimpan sbg tanggal (mis. 9 Feb): benar nilainya 9.2 (hari.bulan)?",
    "Bisakah dibuat 1-2 kultur percobaan terkendali: satu aksi saja per waktu, dosis besar, jeda >= 6 jam tanpa aksi lain, plus kultur kontrol tanpa dosis?",
]


def tulis(path, sheets, catatan):
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for nama, df in sheets.items():
            df.to_excel(w, sheet_name=nama, index=False)
            ws = w.sheets[nama]
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="305496")
                c.alignment = Alignment(wrap_text=True, vertical="top")
            for i, col in enumerate(df.columns, 1):
                lebar = max(len(str(col)), *(len(str(v)) for v in df[col].head(200))) if len(df) else len(str(col))
                ws.column_dimensions[get_column_letter(i)].width = min(90 if nama in ("Temuan", "Pertanyaan_Tim", "Sumber") else 28, lebar + 2)
            if nama in ("Temuan", "Pertanyaan_Tim", "Sumber"):
                for row in ws.iter_rows(min_row=2):
                    for c in row:
                        c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = "A2"
            if nama in catatan:
                ws.insert_rows(1)
                ws["A1"] = catatan[nama]; ws["A1"].font = Font(italic=True, color="7F7F7F")
                ws.freeze_panes = "A3"


def main():
    xl = jalur_excel(os.path.join(O, f"{TAG}.xlsx"))
    if os.path.exists(xl):
        raise SystemExit(f"{xl} sudah ada; tidak ditimpa.")
    M = baca_menit()
    L, rusak = baca_lab()
    nv = neraca_volume(M, L)
    va = variasi_aksi(M)
    vs = validitas(M, L)
    ev, sdb = langkah_menit(M)
    hy = uji_hipotesis_dosis(ev)
    pg = pengenceran(ev)
    H, hu = harian(M, L)
    S, sr = saklar(M)
    kb, jam = kebijakan(M, ev)
    X, lk = lintas(M, L, nv)
    dy = daya(ev, sdb)
    tm = temuan(nv, va, vs, hy, pg, hu, sr, kb, lk, dy, rusak)
    sheets = {"Temuan": tm, "Neraca_Volume": nv, "Variasi_Aksi": va, "Validitas_Sensor": vs,
              "Hipotesis_Dosis": hy, "Pengenceran_NH3": pg, "Daya_Deteksi": dy, "Harian_Lab_Uji": hu,
              "Harian_Lab_Interval": H, "Saklar_Ringkasan": sr, "Saklar_Kejadian": S, "Kebijakan_Dosis": kb,
              "Jam_Dosis": jam, "Lintas_Kultur": X, "Lintas_Korelasi": lk, "Sel_Lab_Tanggal": rusak,
              "Kejadian_Menit": ev, "Bising_per_Kultur": sdb,
              "Pertanyaan_Tim": pd.DataFrame({"no": range(1, len(PERTANYAAN) + 1), "pertanyaan": PERTANYAAN}),
              "Sumber": pd.DataFrame([
                  ("Data menit", os.path.relpath(DATASET_PATH, start="..")),
                  ("Data lab", os.path.relpath(LAB_DIR, start="..") + "/Kultivasi N_Final Data.xlsx"),
                  ("Kultur", ", ".join(f"K{k}" for k in KULTUR) + " (K3, K15 tak lengkap)"),
                  ("Kejadian dosis", f"menit pompa > 0 berjarak <= {GABUNG_MENIT} menit digabung"),
                  ("Langkah", f"median {SESUDAH} menit sesudah akhir kejadian - median {SEBELUM} menit sebelum awal"),
                  ("Pembanding", f"jam yg sama digeser {GESER_HARI} hari, tanpa pompa/saklar dlm +-{BEBAS_MENIT} menit; efek = langkah - median pembanding"),
                  ("z", "efek / sd bising (1.4826 x MAD langkah di waktu acak tanpa aksi, per kultur x fitur)"),
                  ("Harapan NH3", f"pengenceran -NH3 x v/({V_ML}+v), larutan dianggap tanpa NH3"),
                  ("Harapan COD", f"({C_MOL:g} x v_molase - COD x v)/({V_ML}+v); C_MOL = jawaban tim 28 Okt, meragukan"),
                  ("Sinyal", "COD/DO/TDS/suhu K1-9 = interpolasi titik lab (docs/TEMUAN_ITS-POME_2026-11-05.md), bukan logger"),
                  ("Daya deteksi", "efek terkecil = 2.8 x sd / sqrt(n) (alfa 0.05 dua sisi, daya 80%)"),
                  ("Skrip", "augmentasi_rlhf/analisis_sebab_treatment.py"),
              ], columns=["item", "keterangan"])}
    catatan = {"Validitas_Sensor": "Sensor = median +-10 menit di jam sampel lab. Korelasi > 0,95 dgn interpolasi lab = sensor hanya mengikuti titik lab.",
               "Hipotesis_Dosis": "Satu sisi ke arah fisika. Dosis sering bersamaan, jadi efek tiap pompa tidak terpisah.",
               "Harian_Lab_Uji": "Perubahan ukuran lab/analog antar sampel vs volume dosis di antaranya (dikurangi rata-rata per kultur).",
               "Kebijakan_Dosis": "Persentil keadaan 30 menit sebelum dosis dlm +-3 hari kultur itu. 0,5 = biasa.",
               "Lintas_Korelasi": "n = 14 kultur, tanpa kultur kontrol; korelasi bukan bukti sebab."}
    os.makedirs(O, exist_ok=True)
    for n, df in sheets.items():
        if n not in ("Temuan", "Pertanyaan_Tim", "Sumber"):
            df.to_csv(os.path.join(O, f"{TAG}_{n}.csv"), index=False)
    tm.to_csv(os.path.join(O, f"{TAG}_Temuan.csv"), index=False)
    tulis(xl, sheets, catatan)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 400)
    print(tm.to_string(index=False))
    print("->", xl)


if __name__ == "__main__":
    main()

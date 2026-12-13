"""Efek dosis di data LAB harian (pengukuran asli, bukan interpolasi sensor) + variabel lab yg belum pernah dipakai
(EC, salinitas, ORP, OD680) (26 Nov 2026).

Unit = selang antar dua sampel lab berurutan di satu kultur: delta = lab[i+1] - lab[i]. Dosis di selang itu diambil dari
log pompa dataset 15 menit (kolom treatment di file lab hanya terisi utk K1-K3). Sampel lab pertama (hari 0, resep awal)
tidak dipakai sbg awal selang.

Uji 1 (dalam kultur): selang DENGAN dosis apa pun vs TANPA dosis. Per kultur: z = (median delta dosis - median delta
tanpa) / (1,4826 MAD delta tanpa dosis); kultur dipakai bila punya >= 2 selang tiap jenis. Wilcoxon antar kultur, Holm
atas variabel.
Uji 2 (regresi gabungan): delta ~ volume molase + NaHCO3 + alga (per 100 mL) + level lab[i] + hari + efek tetap kultur.
Selang kepercayaan 95 % dgn bootstrap kultur (1000x, kultur diambil ulang utuh).

Keluaran (menolak menimpa): outputs/lab_harian_2026-11-26.xlsx + _<lembar>.csv
    python analisis_lab_harian.py
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import re
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from analisis_pola_treatment import AKSI, siapkan_data
from cek_log_dosis import LAB_DIR, tanggal
from ml_loco import _holm
from uji_treatment import NAMA
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "lab_harian_2026-11-26")
VAR = {"cod": "cod", "od680": "optical density", "ph": "ph.", "do": "do (", "tds": "tds", "ec": "ec (",
       "salinitas": "salinity", "orp": "orp", "suhu_air": "suhu air"}
ARAH = {"molase": {"cod": 1, "orp": -1, "do": -1}, "NaHCO3": {"ph": 1, "ec": 1, "salinitas": 1, "tds": 1},
        "alga": {"od680": 1}}
MIN_SELANG, MIN_KULTUR, N_BOOT = 2, 6, 1000
RNG = np.random.default_rng(0)


def angka(x):
    """Sel yg diubah Excel jadi tanggal (mis. 9.2 -> 9 Feb) tidak bisa dipulihkan dgn pasti -> NaN."""
    if isinstance(x, (dt.datetime, dt.date, pd.Timestamp)):
        return np.nan
    return pd.to_numeric(x, errors="coerce")


def baca_lab(kultur):
    out, rusak = {}, []
    for f in glob.glob(os.path.join(LAB_DIR, "Kultivasi *_Final Data.xlsx")):
        k = int(re.search(r"Kultivasi (\d+)_", os.path.basename(f)).group(1))
        if k not in kultur:
            continue
        v = pd.read_excel(f, header=0)
        kol = {str(c).lower(): c for c in v.columns}
        tgl = v.iloc[:, 1].map(tanggal)
        jam = pd.to_timedelta(v.iloc[:, 2].astype(str), errors="coerce")
        d = pd.DataFrame({"hari": pd.to_numeric(v.iloc[:, 0], errors="coerce"), "waktu": tgl + jam.fillna(pd.Timedelta(0))})
        for nm, kata in VAR.items():
            c = next((c for l, c in kol.items() if l.startswith(kata)), None)
            if c is None:
                d[nm] = np.nan
                continue
            d[nm] = v[c].map(angka).astype(float)
            n_tgl = int(v[c].map(lambda x: isinstance(x, (dt.datetime, dt.date, pd.Timestamp))).sum())
            if n_tgl:
                rusak.append({"kultur": k, "variabel": nm, "kolom": c, "n_sel_tanggal_jadi_NaN": n_tgl})
        out[k] = d.dropna(subset=["waktu"]).sort_values("waktu").reset_index(drop=True)
    return dict(sorted(out.items())), pd.DataFrame(rusak)


def selang(lab, data):
    rows = []
    for k, L in lab.items():
        d = data[k]
        ts = d.timestamp.to_numpy()
        for i in range(1, len(L) - 1):
            t0, t1 = L.waktu.iloc[i], L.waktu.iloc[i + 1]
            m = (ts >= np.datetime64(t0)) & (ts < np.datetime64(t1))
            vol = {NAMA[a]: float(d.loc[m, a].sum()) for a in AKSI}
            dos = d.loc[m & (d[AKSI].sum(axis=1) > 0).to_numpy(), "timestamp"]
            r = {"kultur": k, "hari": L.hari.iloc[i], "waktu_awal": t0, "waktu_akhir": t1,
                 "lama_jam": (t1 - t0).total_seconds() / 3600, "ada_dosis": any(v > 0 for v in vol.values()),
                 **{f"{a}_mL": v for a, v in vol.items()},
                 "jam_dosis_terakhir_ke_sampel": (t1 - dos.max()).total_seconds() / 3600 if len(dos) else np.nan}
            for nm in VAR:
                r[f"{nm}_awal"] = L[nm].iloc[i]
                r[f"{nm}_delta"] = L[nm].iloc[i + 1] - L[nm].iloc[i]
            rows.append(r)
    return pd.DataFrame(rows)


def _wil(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < MIN_KULTUR or np.all(x == 0):
        return np.nan
    return float(wilcoxon(x).pvalue)


def uji_dosis_vs_tanpa(S):
    rows, per = [], []
    for nm in VAR:
        zs = []
        for k, g in S.groupby("kultur"):
            dd = g.loc[g.ada_dosis, f"{nm}_delta"].dropna()
            dn = g.loc[~g.ada_dosis, f"{nm}_delta"].dropna()
            if len(dd) < MIN_SELANG or len(dn) < MIN_SELANG:
                continue
            mad = 1.4826 * np.median(np.abs(dn - dn.median()))
            if mad <= 0:
                continue
            z = (dd.median() - dn.median()) / mad
            zs.append(z)
            per.append({"variabel": nm, "kultur": k, "n_dosis": len(dd), "n_tanpa": len(dn), "median_delta_dosis": dd.median(),
                        "median_delta_tanpa": dn.median(), "selisih": dd.median() - dn.median(), "z": z})
        zs = np.array(zs)
        rows.append({"variabel": nm, "n_kultur": len(zs), "median_z": np.median(zs) if len(zs) else np.nan,
                     "n_kultur_lebih_tinggi_saat_dosis": int((zs > 0).sum()), "n_kultur_lebih_rendah": int((zs < 0).sum()),
                     "p_kultur": _wil(zs)})
    t = pd.DataFrame(rows)
    ok = t.p_kultur.notna()
    t["p_holm"] = np.nan
    t.loc[ok, "p_holm"] = _holm(t.loc[ok, "p_kultur"].to_numpy())
    t["nyata"] = (t.p_holm < 0.05) & (t.median_z.abs() >= 0.25)
    return t, pd.DataFrame(per)


def _ols(g, nm):
    X = [g[f"{a}_mL"].to_numpy() / 100 for a in ("molase", "NaHCO3", "alga")]
    X += [g[f"{nm}_awal"].to_numpy(), g.hari.to_numpy(float)]
    ks = sorted(g.kultur.unique())
    X += [(g.kultur == k).to_numpy(float) for k in ks]
    X = np.column_stack(X)
    b, *_ = np.linalg.lstsq(X, g[f"{nm}_delta"].to_numpy(), rcond=None)
    return b[:5]


def regresi(S):
    rows = []
    for nm in VAR:
        g = S.dropna(subset=[f"{nm}_delta", f"{nm}_awal"])
        g = g[g.groupby("kultur").kultur.transform("size") >= 3]
        if g.kultur.nunique() < MIN_KULTUR:
            continue
        b = _ols(g, nm)
        ks = g.kultur.unique()
        boot = []
        for _ in range(N_BOOT):
            pick = RNG.choice(ks, size=len(ks), replace=True)
            gb = pd.concat([g[g.kultur == k].assign(kultur=f"{k}_{j}") for j, k in enumerate(pick)])
            try:
                boot.append(_ols(gb, nm))
            except np.linalg.LinAlgError:
                continue
        boot = np.array(boot)
        sd = g[f"{nm}_delta"].std()
        for j, a in enumerate(("molase", "NaHCO3", "alga")):
            lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
            arah = ARAH.get(a, {}).get(nm, 0)
            rows.append({"variabel": nm, "aksi": a, "n_selang": len(g), "n_kultur": g.kultur.nunique(),
                         "n_selang_ada_aksi": int((g[f"{a}_mL"] > 0).sum()),
                         "koef_per_100mL": b[j], "ci95_bawah": lo, "ci95_atas": hi,
                         "koef_per_100mL_dlm_sd_delta": b[j] / sd if sd > 0 else np.nan,
                         "ci_tidak_memuat_0": bool(lo > 0 or hi < 0),
                         "arah_harapan": {1: "naik", -1: "turun", 0: "-"}[arah],
                         "searah": (np.sign(b[j]) == arah) if arah else np.nan,
                         "koef_level_awal": b[3], "koef_hari": b[4]})
    return pd.DataFrame(rows)


def temuan(S, u, r, rusak):
    T = [("Data", f"{len(S)} selang antar sampel lab di {S.kultur.nunique()} kultur; {int(S.ada_dosis.sum())} dgn dosis "
                  f"(log pompa), {int((~S.ada_dosis).sum())} tanpa; lama selang median {S.lama_jam.median():.1f} jam"),
         ("Sel rusak (angka jadi tanggal di Excel) -> NaN", f"{int(rusak.n_sel_tanggal_jadi_NaN.sum()) if len(rusak) else 0} sel")]
    T.append(("Uji 1: selang dgn vs tanpa dosis (dalam kultur)",
              "; ".join(f"{x.variabel} z {x.median_z:+.2f} ({x.n_kultur_lebih_tinggi_saat_dosis}/{x.n_kultur} lebih tinggi"
                        + (f", p {x.p_kultur:.3f}, Holm {x.p_holm:.3f}" if not np.isnan(x.p_kultur) else ", kultur < 6") + ")"
                        for x in u.itertuples())))
    ny = r[r.ci_tidak_memuat_0]
    T.append(("Uji 2: regresi, koefisien dgn CI 95 % tidak memuat 0",
              "; ".join(f"{x.aksi}->{x.variabel} {x.koef_per_100mL:+.3g} per 100 mL (CI {x.ci95_bawah:+.3g}..{x.ci95_atas:+.3g}; "
                        f"{'searah' if x.searah is True else 'berlawanan' if x.searah is False else 'tanpa harapan'})"
                        for x in ny.itertuples()) or "tidak ada"))
    for a, d in ARAH.items():
        for v in d:
            x = r[(r.aksi == a) & (r.variabel == v)]
            if len(x):
                x = x.iloc[0]
                T.append((f"Uji 2: {a}->{v} (harapan {x.arah_harapan})",
                          f"{x.koef_per_100mL:+.3g} per 100 mL (CI {x.ci95_bawah:+.3g}..{x.ci95_atas:+.3g}), "
                          f"{x.n_selang_ada_aksi} selang berisi {a}, {x.n_kultur} kultur"))
    return pd.DataFrame(T, columns=["topik", "temuan (dihitung skrip)"])


def main():
    xlsx = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xlsx):
        raise SystemExit(f"Menolak menimpa {xlsx}")
    data = siapkan_data()
    lab, rusak = baca_lab(set(data))
    S = selang(lab, data)
    u, per = uji_dosis_vs_tanpa(S)
    r = regresi(S)
    T = temuan(S, u, r, rusak)
    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[1:3]]})
    lembar = {"Temuan": T, "Penjelasan": penj, "Uji_dosis_vs_tanpa": u, "Uji_per_kultur": per, "Regresi": r,
              "Selang": S, "Sel_rusak": rusak}
    for nm, df in lembar.items():
        df.to_csv(f"{PRE}_{nm}.csv", index=False)
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(4).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                w = 130 if (nm in ("Temuan", "Penjelasan") and i == df.shape[1]) else min(max(10, len(str(col)) + 2), 28)
                ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    for x in T.itertuples():
        print(f"- [{x.topik}] {x[2]}")
    print("tersimpan", xlsx)
    return 0


if __name__ == "__main__":
    sys.exit(main())

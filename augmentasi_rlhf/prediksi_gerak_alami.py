"""Langkah 1: bisakah gerak alami (tanpa dosis) ditebak lebih baik dari pembanding cara 1? (30 Nov 2026)

Tujuan: derau 1 kejadian dosis = galat pembanding di waktu tanpa dosis. Kalau gerak alami bisa diprediksi lebih baik,
derau turun dan efek dosis lebih jelas. Hanya memakai jendela PLACEBO (tanpa dosis): efek dosis tidak diintip, jadi
pemilihan pembanding tidak melingkar.

Jendela: placebo cara 1 yg dipakai analisis kernel (koreksi cuaca + fase +-2 h, jam 1..D lengkap; pH 6, NH3 10, TSS 3).
Target luas = sum_H (x[t0 + 4H] - x[t0]), x = rata2 1 jam (sama dgn analisis_sebelum_sesudah_dosis.Kultur).
Pembanding:
- cara1_pipeline (ACUAN): luas efek_koreksi placebo yg sekarang dipakai (cara 1 + koreksi cuaca + fase), = derau di U2,
  sebab_variasi, uji_derau, uji_efek_acak.
- cara2: target - prediksi tren 24 j (cara 2, tanpa koreksi cuaca).
- ridge, hgb: model dilatih LOCO per kultur (kultur uji tidak ikut latih) di jendela placebo kultur lain. Penjelas di t0:
  x[t0]; x[t0] - x[t0 - L jam], L = 1, 3, 6, 12, 24; jam (sin, cos); hari kultivasi; radiasi & suhu air di t0; luas
  perubahan radiasi & suhu air di jendela (cuaca serentak, seperti koreksi cuaca cara 1); luas pembanding cara 1 & tren
  cara 2 (jadi model minimal setara keduanya).
Galat cara2/ridge/hgb dipusatkan fase spt pipeline: dikurangi median bergulir +-2 hari galat placebo kultur sama.
Ukuran per kultur: 1,4826 x MAD (utama) dan SD galat luas. Rasio = ukuran pembanding / ukuran cara1_pipeline.
Kriteria lolos (dikunci sebelum dijalankan): median rasio antar kultur <= 0,70 (derau turun >= 30 %) DAN Wilcoxon
satu sisi log rasio < 0 p <= 0,05 (unit = kultur), dinilai di 11 kultur analisis kernel; Holm atas pasangan x model.

Keluaran (menolak menimpa): outputs/prediksi_gerak_alami_2026-11-30_{ringkasan,per_kultur,Penjelasan}.csv
+ outputs/excels/prediksi_gerak_alami_2026-11-30.xlsx
    python prediksi_gerak_alami.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

import analisis_sebelum_sesudah_dosis as A
import durasi_tss_do_ph as D
import kernel_dosis as K
import sebab_variasi_efek_dosis as SV
from analisis_pola_treatment import siapkan_data
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "prediksi_gerak_alami_2026-11-30")
LAG = [1, 3, 6, 12, 24]
KULTUR_NILAI = None   # diisi dari tabel kejadian sebab_variasi (11 kultur)


def pusatkan(t0, v):
    s = pd.Series(v, index=pd.to_timedelta(np.asarray(t0) * 15, unit="min")).sort_index()
    m = s.rolling(f"{2 * K.FASE}D", center=True, min_periods=A.MIN_PLACEBO).median()
    return (s - m).to_numpy(), s.index


def mad(v):
    v = v[np.isfinite(v)]
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def fitur_jendela(Kk, f, t0, dd, data_k):
    H = np.arange(1, dd + 1)
    x0 = float(Kk.ambil(f, t0))
    ye = Kk.ambil(f, t0 + 4 * H) - x0
    e1, e2 = Kk.efek(f, t0, t0 + 1, t0 + 1, placebo=True)
    e1, e2 = e1[:dd], e2[:dd]
    row = {"target": float(np.sum(ye)), "pemb_cara1": float(np.sum(ye - e1)), "tren_cara2": float(np.sum(ye - e2)),
           "x0": x0}
    for L in LAG:
        row[f"lag_{L}"] = x0 - float(Kk.ambil(f, t0 - 4 * L))
    jam = data_k.timestamp.iloc[t0].hour + data_k.timestamp.iloc[t0].minute / 60
    row.update({"jam_sin": np.sin(2 * np.pi * jam / 24), "jam_cos": np.cos(2 * np.pi * jam / 24),
                "hari": data_k.hari.iloc[t0]})
    for w in D.CUACA:
        w0 = float(Kk.ambil(w, t0))
        row[f"{w}_t0"] = w0
        row[f"{w}_luas_jendela"] = float(np.sum(Kk.ambil(w, t0 + 4 * H) - w0))
    return row


def main():
    xl = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xl) or os.path.exists(f"{PRE}_ringkasan.csv"):
        raise SystemExit(f"Menolak menimpa {PRE}*")
    data = siapkan_data()
    target = {f: D.ARAH[f] for f, *_ in K.PASANGAN}
    A.FITUR = list(target) + D.CUACA
    A.FASE_HARI = K.FASE
    A.SINYAL.update({f: "logger" for f in D.CUACA})
    kj0, pl0 = A.hitung(data)
    kj_r, pl_r, _ = D.koreksi_cuaca(kj0, pl0, target)
    _, pl = A.standarkan_fase(kj_r, pl_r)
    kul_nilai = sorted(pd.read_csv(os.path.join("outputs", "sebab_variasi_efek_dosis_2026-11-30_kejadian.csv")).kultur.unique())
    Ks = {k: A.Kultur(d) for k, d in data.items()}

    per, ring = [], []
    for f, dd in SV.DURASI.items():
        p = pl[(pl.fitur == f) & (pl.metode == "cara1") & (pl.H <= dd)]
        acuan = p.groupby(["kultur", "t0"]).efek_koreksi.agg(["sum", "count"])
        acuan = acuan[acuan["count"] == dd]["sum"].rename("cara1_pipeline").reset_index()
        rows = []
        for r in acuan.itertuples():
            rows.append({"kultur": r.kultur, "t0": r.t0, "cara1_pipeline": r.cara1_pipeline,
                         **fitur_jendela(Ks[r.kultur], f, r.t0, dd, data[r.kultur])})
        W = pd.DataFrame(rows).dropna(subset=["target", "pemb_cara1"])
        X_cols = [c for c in W.columns if c not in ("kultur", "t0", "target", "cara1_pipeline")]
        W["gal_cara2"] = W.target - W.tren_cara2
        W["gal_ridge"] = np.nan
        W["gal_hgb"] = np.nan
        for k in W.kultur.unique():
            tr, te = W[W.kultur != k], W.kultur == k
            mu = tr[X_cols].median()
            Xtr, Xte = tr[X_cols].fillna(mu), W.loc[te, X_cols].fillna(mu)
            sd = Xtr.std().replace(0, 1)
            rg = Ridge(alpha=1.0).fit((Xtr - Xtr.mean()) / sd, tr.target)
            W.loc[te, "gal_ridge"] = W.loc[te, "target"] - rg.predict((Xte - Xtr.mean()) / sd)
            hg = HistGradientBoostingRegressor(random_state=0).fit(tr[X_cols], tr.target)
            W.loc[te, "gal_hgb"] = W.loc[te, "target"] - hg.predict(W.loc[te, X_cols])
        for k, g in W.groupby("kultur"):
            if k not in kul_nilai:
                continue
            res = {"fitur": f, "kultur": k, "n_jendela": len(g), "cara1_pipeline_mad": mad(g.cara1_pipeline.to_numpy()),
                   "cara1_pipeline_sd": float(np.nanstd(g.cara1_pipeline, ddof=1))}
            for m in ("cara2", "ridge", "hgb"):
                v = g[f"gal_{m}"].to_numpy(float)
                ok = np.isfinite(v)
                c, _ = pusatkan(g.t0.to_numpy()[ok], v[ok]) if ok.sum() else (np.array([]), None)
                res[f"{m}_n"] = int(np.isfinite(c).sum())
                res[f"{m}_mad"] = mad(c) if np.isfinite(c).sum() > 5 else np.nan
                res[f"{m}_sd"] = float(np.nanstd(c, ddof=1)) if np.isfinite(c).sum() > 5 else np.nan
                res[f"{m}_rasio_mad"] = res[f"{m}_mad"] / res["cara1_pipeline_mad"]
                res[f"{m}_rasio_sd"] = res[f"{m}_sd"] / res["cara1_pipeline_sd"]
            per.append(res)
    per = pd.DataFrame(per)
    for f, g in per.groupby("fitur", sort=False):
        for m in ("cara2", "ridge", "hgb"):
            for u in ("mad", "sd"):
                r = g[f"{m}_rasio_{u}"].dropna().to_numpy()
                lr = np.log(r)
                p = float(wilcoxon(lr, alternative="less").pvalue) if len(lr) >= 6 and np.any(lr != 0) else np.nan
                ring.append({"fitur": f, "pembanding": m, "ukuran": u, "n_kultur": len(r), "median_rasio": float(np.median(r)),
                             "n_kultur_derau_turun": int((r < 1).sum()), "p_wilcoxon_satu_sisi": p})
    ring = pd.DataFrame(ring)
    utama = ring.ukuran == "mad"
    ring["p_holm"] = np.nan
    ring.loc[utama, "p_holm"] = SV.holm(ring.loc[utama, "p_wilcoxon_satu_sisi"].to_numpy())
    ring["lolos_kriteria"] = utama & (ring.median_rasio <= 0.70) & (ring.p_holm <= 0.05)
    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:4]]})
    lembar = {"ringkasan": ring, "per_kultur": per, "Penjelasan": penj}
    for nm, df in lembar.items():
        df.to_csv(f"{PRE}_{nm}.csv", index=False)
    with pd.ExcelWriter(xl, engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(5).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 130 if nm == "Penjelasan" else min(max(10, len(str(col)) + 2), 26)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(ring.round(4).to_string(index=False))
        print(per.round(4).to_string(index=False))
    print("tersimpan", xl, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

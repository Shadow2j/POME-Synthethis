"""Penyebab variasi besar efek dosis antar kejadian & kultur, data NYATA (30 Nov 2026).

Latar: U2 (validasi_kernel_dosis.py --loco) -> kernel rata-rata tidak menebak besar efek di kultur baru; arah benar di
7-8/11 kultur. Pertanyaan: apakah besar efek bergantung pada kondisi yg tercatat, sehingga bisa ditebak dari kondisi?

Hipotesis & penjelas DITETAPKAN SEBELUM melihat hasil:
- H1 pH <- NaHCO3 lebih besar bila pH sebelum dosis rendah (penyangga bikarbonat).
- H2 NH3 <- molase bergantung pada NH3 sebelum dosis dan fase (hari kultivasi).
- H3 efek beda antara rezim tumbuh (K1, K11-K16) dan menurun (K2, K4-K10) (temuan 5 Nov).
- H4 efek beda antara generasi alat K1-9 dan K10-16.
- Penjelas umum: nilai fitur target 1 jam sebelum dosis, hari kultivasi, log volume sesi (log pompa, DIRAGUKAN),
  dosis bersamaan (ya/tidak), jam kalender (siang 6-18), radiasi & suhu air 1 jam sebelum.

Hasil per kejadian (unit kejadian): luas efek = jumlah efek_koreksi jam 1..D (cara 1, koreksi cuaca, placebo fase +-2 h,
satuan fitur; sama dgn kernel_dosis / U2; D = durasi semua kultur: pH 6, NH3 10, TSS 3). Hanya kejadian dgn semua jam ada.

Analisis:
A. Asosiasi dalam kultur: Spearman tiap penjelas vs luas di tiap kultur (>= 5 kejadian, penjelas tidak konstan) ->
   median rho, Wilcoxon rho != 0 antar kultur (unit = kultur), Holm per fitur atas penjelas.
B. Antar kelompok kultur (H3, H4): median luas per kultur, Mann-Whitney dua sisi.
C. Prediksi LOCO per kejadian: model dilatih di kejadian kultur lain (bobot 1/n kejadian per kultur supaya tiap kultur
   setara), diuji di kejadian kultur k. Model: nol (luas 0), konstan (median antar kultur luas median per kultur, padanan
   kernel U2), Huber linier dgn semua penjelas, dan Huber satu penjelas utk H1/H2. Skor per kultur: RMSE & MAE kejadian.
   Ringkasan: n kultur menang vs konstan & vs nol, Wilcoxon satu sisi (unit = kultur), Holm atas semua model x fitur.
   Kriteria (sama dgn U2): menang vs konstan di >= 8/11 kultur dan p_holm <= 0,05.

Keluaran (menolak menimpa): outputs/sebab_variasi_efek_dosis_2026-11-30_{kejadian,asosiasi,kelompok,loco_per_kultur,
loco_ringkasan,Penjelasan}.csv + outputs/excels/sebab_variasi_efek_dosis_2026-11-30.xlsx
    python sebab_variasi_efek_dosis.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.linear_model import HuberRegressor

import durasi_tss_do_ph as D
import validasi_kernel_dosis as V
from analisis_pola_treatment import siapkan_data
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "sebab_variasi_efek_dosis_2026-11-30")
TUMBUH = {1, 11, 12, 13, 14, 16}
DURASI = {"ph": 6, "nh3": 10, "tss": 3}
KHUSUS = {"ph": "NaHCO3", "nh3": "molase", "tss": None}
UMUM = ["sebelum_target", "hari", "log_volume", "bersama", "siang", "radiasi_sebelum", "suhu_air_sebelum"]
KULTUR_LVL = ["rezim_tumbuh", "generasi_baru"]
SATU = {"ph": ["sebelum_target"], "nh3": ["sebelum_target", "hari"], "tss": ["sebelum_target"]}
MIN_KEJ = 5


def holm(p):
    p = np.asarray(p, float)
    adj = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    run = 0.0
    for i, j in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, min(1.0, (len(ok) - i) * p[j]))
        adj[j] = run
    return adj


def tabel_kejadian(S, kj0, data):
    rows = []
    for f, d_jam in DURASI.items():
        g = S[f][S[f].H <= d_jam]
        luas = g.groupby(["kultur", "s"]).agg(luas=("efek_koreksi", "sum"), n_jam=("efek_koreksi", "count"),
                                              bersama=("bersama", "first")).reset_index()
        luas = luas[luas.n_jam == d_jam]
        v = kj0.drop_duplicates(["kultur", "aksi", "s"])
        if KHUSUS[f]:
            v = v[v.aksi == KHUSUS[f]]
        vol = v.groupby(["kultur", "s"]).volume_mL.sum().rename("volume_mL").reset_index()
        luas = luas.merge(vol, on=["kultur", "s"], how="left")
        for r in luas.itertuples():
            d = data[r.kultur]
            w = d.iloc[max(0, r.s - 4):r.s]
            w = w[w.valid]
            rows.append({"fitur": f, "kultur": r.kultur, "s": r.s, "luas": r.luas, "volume_mL": r.volume_mL,
                         "log_volume": np.log1p(r.volume_mL) if pd.notna(r.volume_mL) else np.nan,
                         "bersama": float(r.bersama != "sendiri"), "hari": d.hari.iloc[r.s],
                         "siang": float(6 <= d.timestamp.iloc[r.s].hour < 18),
                         "sebelum_target": w[f].mean() if len(w) else np.nan,
                         "radiasi_sebelum": w["solar_radiation"].mean() if len(w) else np.nan,
                         "suhu_air_sebelum": w["water_temp"].mean() if len(w) else np.nan,
                         "rezim_tumbuh": float(r.kultur in TUMBUH), "generasi_baru": float(r.kultur >= 10)})
    return pd.DataFrame(rows)


def asosiasi(T):
    rows = []
    for f, g in T.groupby("fitur", sort=False):
        part = []
        for x in UMUM:
            rho = []
            for k, h in g.groupby("kultur"):
                h = h.dropna(subset=[x, "luas"])
                if len(h) >= MIN_KEJ and h[x].nunique() > 1 and h.luas.nunique() > 1:
                    rho.append(float(spearmanr(h[x], h.luas).statistic))
            rho = np.array(rho)
            p = float(wilcoxon(rho).pvalue) if len(rho) >= 6 and np.any(rho != 0) else np.nan
            part.append({"fitur": f, "penjelas": x, "n_kultur": len(rho), "median_rho_dalam_kultur": np.median(rho) if len(rho) else np.nan,
                         "n_rho_positif": int((rho > 0).sum()), "n_rho_negatif": int((rho < 0).sum()), "p_wilcoxon": p,
                         "rho_gabungan_semua_kejadian": float(spearmanr(g[x], g.luas, nan_policy="omit").statistic)})
        part = pd.DataFrame(part)
        part["p_holm"] = holm(part.p_wilcoxon)
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def kelompok(T):
    rows = []
    for f, g in T.groupby("fitur", sort=False):
        m = g.groupby("kultur").agg(luas=("luas", "median"), n=("luas", "size"), **{c: (c, "first") for c in KULTUR_LVL})
        for c, nama in (("rezim_tumbuh", "tumbuh vs menurun"), ("generasi_baru", "K10-16 vs K1-9")):
            a, b = m[m[c] == 1].luas, m[m[c] == 0].luas
            p = float(mannwhitneyu(a, b).pvalue) if len(a) >= 2 and len(b) >= 2 else np.nan
            rows.append({"fitur": f, "pembanding": nama, "kultur_kelompok_1": ",".join(f"K{k}" for k in a.index),
                         "kultur_kelompok_0": ",".join(f"K{k}" for k in b.index), "median_luas_1": a.median(),
                         "median_luas_0": b.median(), "p_mannwhitney": p})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p_mannwhitney)
    return df


def _fit_pred(tr, te, xs):
    tr = tr.dropna(subset=xs + ["luas"])
    te = te.copy()
    mu, sd = tr[xs].mean(), tr[xs].std().replace(0, 1)
    X = ((tr[xs] - mu) / sd).to_numpy()
    w = 1.0 / tr.groupby("kultur").luas.transform("size").to_numpy()
    m = HuberRegressor(max_iter=500).fit(X, tr.luas.to_numpy(), sample_weight=w * len(w) / w.sum())
    Xt = ((te[xs].fillna(mu) - mu) / sd).to_numpy()
    return m.predict(Xt)


def loco(T):
    rows = []
    for f, g in T.groupby("fitur", sort=False):
        model = {"semua_penjelas": [x for x in UMUM + KULTUR_LVL], **{f"satu_{x}": [x] for x in SATU[f]},
                 "rezim": ["rezim_tumbuh"], "generasi": ["generasi_baru"]}
        for k in sorted(g.kultur.unique()):
            tr, te = g[g.kultur != k], g[g.kultur == k]
            y = te.luas.to_numpy()
            pred = {"nol": np.zeros(len(te)), "konstan": np.full(len(te), tr.groupby("kultur").luas.median().median())}
            for nm, xs in model.items():
                xs = [x for x in xs if tr[x].nunique() > 1]
                pred[nm] = _fit_pred(tr, te, xs) if xs else pred["konstan"]
            for nm, p in pred.items():
                rows.append({"fitur": f, "kultur": k, "n_kejadian": len(te), "model": nm,
                             "rmse": float(np.sqrt(np.mean((p - y) ** 2))), "mae": float(np.mean(np.abs(p - y)))})
    per = pd.DataFrame(rows)
    out = []
    for (f, nm), g in per.groupby(["fitur", "model"], sort=False):
        if nm in ("nol", "konstan"):
            continue
        b = per[(per.fitur == f)].pivot(index="kultur", columns="model", values="rmse")
        for pemb in ("konstan", "nol"):
            dif = (b[pemb] - b[nm]).to_numpy()
            p = float(wilcoxon(dif, alternative="greater").pvalue) if np.any(dif != 0) else 1.0
            out.append({"fitur": f, "model": nm, "pembanding": pemb, "n_kultur": len(dif),
                        "n_model_menang": int((dif > 0).sum()), "median_rmse_model": float(b[nm].median()),
                        "median_rmse_pembanding": float(b[pemb].median()),
                        "median_skill": float(np.median(1 - b[nm] / b[pemb])), "p_wilcoxon_satu_sisi": p})
    rk = pd.DataFrame(out)
    rk["p_holm"] = holm(rk.p_wilcoxon_satu_sisi)
    rk["lolos_kriteria"] = (rk.n_model_menang >= np.ceil(8 / 11 * rk.n_kultur)) & (rk.p_holm <= 0.05)
    return per, rk


def main():
    xl = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xl) or os.path.exists(f"{PRE}_loco_ringkasan.csv"):
        raise SystemExit(f"Menolak menimpa {PRE}*")
    data = siapkan_data()
    E, Z, S, kj0 = V.hitung_efek(data)
    for f, dd in DURASI.items():
        assert D.durasi(Z[f].to_numpy(), D.ARAH[f], D.AMBANG_UTAMA) == dd, f
    T = tabel_kejadian(S, kj0, data)
    # cek: median per kultur luas kejadian ~ luas kurva per kultur tidak harus sama (median per jam vs per kejadian); catat n
    print(T.groupby("fitur").agg(n_kejadian=("luas", "size"), n_kultur=("kultur", "nunique")).to_string(), flush=True)
    a = asosiasi(T)
    kel = kelompok(T)
    per, rk = loco(T)
    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:5]]})
    lembar = {"loco_ringkasan": rk, "asosiasi": a, "kelompok": kel, "loco_per_kultur": per, "kejadian": T, "Penjelasan": penj}
    for nm, df in lembar.items():
        df.to_csv(f"{PRE}_{nm}.csv", index=False)
    with pd.ExcelWriter(xl, engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(5).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 130 if nm == "Penjelasan" else min(max(10, len(str(col)) + 2), 28)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(rk.round(4).to_string(index=False))
        print(a.round(4).to_string(index=False))
        print(kel.round(4).to_string(index=False))
    print("tersimpan", xl, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

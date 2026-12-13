"""Langkah 2: efek pH <- NaHCO3 dgn pembanding MODEL gerak alami (HGB), 11 kultur + K11/K16 (uji baru) + K2 (30 Nov 2026).

Lanjutan prediksi_gerak_alami.py (langkah 1: derau pH turun ~45 % dgn HGB di jendela placebo). Rancangan dikunci
sebelum dijalankan (README 30 Nov).

Model pembanding = HGB (random_state 0) TANPA penjelas pembanding cara 1 / tren cara 2 (keduanya tidak ada di jendela
dosis K11/K16). Penjelas di t0: x[t0]; x[t0] - x[t0 - L jam] (L = 1, 3, 6, 12, 24); jam sin/cos; hari; radiasi & suhu air
di t0; luas perubahan radiasi & suhu air di jendela. Target = luas pH jam 1..6 = sum_H (x[t0 + 4H] - x[t0]). Latih di
jendela PLACEBO (tanpa dosis di [t0 - 45 mnt, t0 + 6 j], semua jam valid, t0 tiap jam) semua kultur KECUALI kultur uji.
Galat = aktual - prediksi, tanpa pemusatan fase (K11 hampir tanpa placebo).

Cek 0 (placebo, efek tidak diintip): rasio MAD galat placebo / MAD cara1_pipeline (prediksi_gerak_alami per_kultur) di 11
kultur; model dipakai bila median <= 0,70. Juga galat placebo fase awal (hari < 3) vs sesudahnya (relevan K16).

A (11 kultur, PASCA-HASIL krn kultur sama): 33 kejadian NaHCO3 dari sebab_variasi_efek_dosis_2026-11-30_kejadian.csv
(fitur ph). Efek = galat model di t0 = s - 1. v_k = SD galat placebo kultur k ^2 / n_k. Efek acak DL + LOCO (mu tanpa k)
vs nol & vs pembanding lama (luas di tabel kejadian), kriteria sama U2: menang vs nol >= 8/11, p_holm <= 0,05. Juga pH
sebelum dosis vs pH di jendela placebo (kembali ke rata-rata).

B (K11, K16, UJI BARU: tidak dipakai di kernel/efek acak/pemilihan model): jendela = tiap kejadian NaHCO3, t0 = s - 1,
dosis lain di jendela BOLEH (efek rangkaian dosis). Kejadian ditipiskan supaya awal jendela berjarak >= 6 j. Hipotesis
satu sisi: rata-rata galat jendela dosis > 0. Null 1: n galat placebo kultur itu sendiri (dgn pengembalian), 10000x.
Null 2: n galat placebo LOCO kultur lain (pool), 10000x. Dilaporkan per kultur; tidak digabung.

C (K2): satu kejadian, studi kasus: galat & z thd SD galat placebo pool.

Keluaran (menolak menimpa): outputs/langkah2_ph_pembanding_model_2026-11-30_{cek_placebo,A_kejadian,A_ringkasan,
A_loco,B_C_ringkasan,B_C_jendela,Penjelasan}.csv + outputs/excels/langkah2_ph_pembanding_model_2026-11-30.xlsx
    python langkah2_ph_pembanding_model.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor

import analisis_sebelum_sesudah_dosis as A
import uji_efek_acak_kernel as UE
from analisis_pola_treatment import siapkan_data
from jalur_excel import jalur_excel
from uji_treatment import kejadian_dosis

PRE = os.path.join("outputs", "langkah2_ph_pembanding_model_2026-11-30")
F, DD, AKSI_COL = "ph", 6, "nahco3_dose"
CUACA = ["solar_radiation", "water_temp"]
LAG = [1, 3, 6, 12, 24]
BARU, KASUS = [11, 16], [2]
N_PERM = 10000
RNG = np.random.default_rng(0)


def mad(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def baris(Kk, d, t0):
    H = np.arange(1, DD + 1)
    x0 = float(Kk.ambil(F, t0))
    r = {"t0": t0, "target": float(np.sum(Kk.ambil(F, t0 + 4 * H) - x0)), "x0": x0}
    for L in LAG:
        r[f"lag_{L}"] = x0 - float(Kk.ambil(F, t0 - 4 * L))
    jam = d.timestamp.iloc[t0].hour + d.timestamp.iloc[t0].minute / 60
    r.update({"jam_sin": np.sin(2 * np.pi * jam / 24), "jam_cos": np.cos(2 * np.pi * jam / 24), "hari": d.hari.iloc[t0]})
    for w in CUACA:
        w0 = float(Kk.ambil(w, t0))
        r[f"{w}_t0"] = w0
        r[f"{w}_luas"] = float(np.sum(Kk.ambil(w, t0 + 4 * H) - w0))
    return r


def main():
    xl = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xl) or os.path.exists(f"{PRE}_A_ringkasan.csv"):
        raise SystemExit(f"Menolak menimpa {PRE}*")
    data = siapkan_data()
    A.FITUR = [F] + CUACA
    Ks = {k: A.Kultur(d) for k, d in data.items()}

    # jendela placebo
    P = []
    for k, Kk in Ks.items():
        for t0 in range(4, Kk.n - 4 * DD - 1, 4):
            if Kk.bebas(t0 - 3, t0 + 4 * DD):
                P.append({"kultur": k, **baris(Kk, data[k], t0)})
    P = pd.DataFrame(P).dropna(subset=["target", "x0"])
    X = [c for c in P.columns if c not in ("kultur", "t0", "target")]
    model = {}
    for k in data:
        tr = P[P.kultur != k]
        model[k] = HistGradientBoostingRegressor(random_state=0).fit(tr[X], tr.target)
    P["galat"] = np.nan
    for k in data:
        m = P.kultur == k
        if m.any():
            P.loc[m, "galat"] = P.loc[m, "target"] - model[k].predict(P.loc[m, X])
    print("jendela placebo per kultur:", P.groupby("kultur").size().to_dict(), flush=True)

    # cek 0
    ref = pd.read_csv(os.path.join("outputs", "prediksi_gerak_alami_2026-11-30_per_kultur.csv"))
    ref = ref[ref.fitur == F].set_index("kultur").cara1_pipeline_mad
    cek = []
    for k, g in P.groupby("kultur"):
        cek.append({"kultur": k, "n_placebo": len(g), "mad_galat_model": mad(g.galat), "sd_galat_model": float(g.galat.std()),
                    "mad_cara1_pipeline": ref.get(k, np.nan), "rasio_mad": mad(g.galat) / ref.get(k, np.nan),
                    "mad_galat_hari_lt3": mad(g.galat[g.hari < 3]) if (g.hari < 3).sum() > 5 else np.nan,
                    "mad_galat_hari_ge3": mad(g.galat[g.hari >= 3]) if (g.hari >= 3).sum() > 5 else np.nan,
                    "mean_ph_placebo": float(g.x0.mean())})
    cek = pd.DataFrame(cek)
    med_rasio = float(cek.rasio_mad.median())
    print(f"cek 0: median rasio MAD 11 kultur = {med_rasio:.3f}", flush=True)
    if med_rasio > 0.70:
        raise SystemExit("cek 0 gagal: model tanpa pembanding tidak menurunkan derau >= 30 %; langkah 2 dihentikan")

    # A
    T = pd.read_csv(os.path.join("outputs", "sebab_variasi_efek_dosis_2026-11-30_kejadian.csv"))
    T = T[T.fitur == F]
    rows = []
    for r in T.itertuples():
        Kk = Ks[r.kultur]
        b = baris(Kk, data[r.kultur], r.s - 1)
        rows.append({"kultur": r.kultur, "s": r.s, "luas_lama": r.luas, "ph_sebelum": b["x0"], "target": b["target"],
                     "prediksi": float(model[r.kultur].predict(pd.DataFrame([b])[X])[0])})
    AK = pd.DataFrame(rows)
    AK["efek_model"] = AK.target - AK.prediksi
    sd = P.groupby("kultur").galat.std()
    ky = AK.groupby("kultur").agg(y=("efek_model", "mean"), y_lama=("luas_lama", "mean"), n=("efek_model", "size"),
                                  ph_sebelum=("ph_sebelum", "mean")).reset_index()
    ky["v"] = sd.reindex(ky.kultur).to_numpy() ** 2 / ky.n
    ky["ph_placebo"] = cek.set_index("kultur").mean_ph_placebo.reindex(ky.kultur).to_numpy()
    r_all = UE.dl(ky.y, ky.v)
    ar = [{"bagian": "A", **r_all, "mu_bagi_se": r_all["mu"] / r_all["se"], "n_kultur": len(ky), "n_kejadian": int(ky.n.sum()),
           "median_efek_lama_per_kultur": float(ky.y_lama.median()), "median_efek_model_per_kultur": float(ky.y.median()),
           "n_kultur_efek_model_positif": int((ky.y > 0).sum()), "n_kultur_efek_lama_positif": int((ky.y_lama > 0).sum()),
           "median_ph_sebelum_dosis": float(ky.ph_sebelum.median()), "median_ph_placebo": float(ky.ph_placebo.median()),
           "n_kultur_ph_sebelum_lt_placebo": int((ky.ph_sebelum < ky.ph_placebo).sum())}]
    lo = []
    for i, row in ky.iterrows():
        o = ky.drop(index=i)
        rr = UE.dl(o.y, o.v)
        pi = 1.96 * np.sqrt(rr["tau"] ** 2 + rr["se"] ** 2 + row.v)
        lo.append({"kultur": int(row.kultur), "n": int(row.n), "y": row.y, "mu_tanpa_k": rr["mu"], "galat_efek_acak": abs(row.y - rr["mu"]),
                   "galat_nol": abs(row.y), "dalam_pi95": bool(abs(row.y - rr["mu"]) <= pi)})
    lo = pd.DataFrame(lo)
    dif = (lo.galat_nol - lo.galat_efek_acak).to_numpy()
    p_nol = float(wilcoxon(dif, alternative="greater").pvalue)
    ar[0].update({"loco_n_menang_vs_nol": int((dif > 0).sum()), "loco_p_vs_nol": p_nol,
                  "loco_pct_dalam_pi95": 100 * float(lo.dalam_pi95.mean()),
                  "lolos_kriteria": bool((dif > 0).sum() >= 8 and p_nol <= 0.05)})
    ar = pd.DataFrame(ar)

    # B & C
    pool_all = P[["kultur", "galat"]].dropna()
    bc, jend = [], []
    for k in BARU + KASUS:
        Kk, d = Ks[k], data[k]
        ev = [s for s, _, _ in kejadian_dosis(d, AKSI_COL)]
        pilih, last = [], -10 ** 9
        for s in ev:
            if s - 1 - last >= 4 * DD and s >= 1 and Kk.bebas(s - 4, s - 1):
                pilih.append(s)
                last = s - 1
        g = []
        for s in pilih:
            b = baris(Kk, d, s - 1)
            if not np.isfinite(b["target"]):
                continue
            e = b["target"] - float(model[k].predict(pd.DataFrame([b])[X])[0])
            g.append(e)
            jend.append({"kultur": k, "s": s, "hari": b["hari"], "ph_sebelum": b["x0"], "efek_model": e})
        g = np.array(g)
        own = P.loc[P.kultur == k, "galat"].dropna().to_numpy()
        oth = pool_all.loc[pool_all.kultur != k, "galat"].to_numpy()
        r = {"bagian": "C" if k in KASUS else "B", "kultur": k, "n_kejadian_nahco3": len(ev), "n_jendela_dipakai": len(g),
             "rata_efek": float(g.mean()) if len(g) else np.nan, "median_efek": float(np.median(g)) if len(g) else np.nan,
             "n_jendela_positif": int((g > 0).sum()), "n_placebo_sendiri": len(own),
             "sd_galat_placebo_pool": float(np.std(oth, ddof=1))}
        if len(g):
            for nm, pool in (("sendiri", own), ("pool_lain", oth)):
                if len(pool) >= 10:
                    nul = RNG.choice(pool, (N_PERM, len(g)), replace=True).mean(axis=1)
                    r[f"P_null_{nm}"] = float((np.sum(nul >= g.mean()) + 1) / (N_PERM + 1))
                else:
                    r[f"P_null_{nm}"] = np.nan
            r["z_vs_pool"] = float(g.mean() / (np.std(oth, ddof=1) / np.sqrt(len(g))))
        bc.append(r)
    bc, jend = pd.DataFrame(bc), pd.DataFrame(jend)

    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:7]]})
    lembar = {"cek_placebo": cek, "A_ringkasan": ar, "A_loco": lo, "A_kejadian": AK, "B_C_ringkasan": bc,
              "B_C_jendela": jend, "Penjelasan": penj}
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
        for nm in ("cek_placebo", "A_ringkasan", "A_loco", "B_C_ringkasan"):
            print(nm)
            print(lembar[nm].round(4).T.to_string() if nm == "A_ringkasan" else lembar[nm].round(4).to_string(index=False))
    print("tersimpan", xl, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Apakah variasi besar efek dosis ANTAR KULTUR lebih besar dari yg diharapkan dari derau saja? (30 Nov 2026)

Lanjutan U2 & sebab_variasi_efek_dosis.py. Dua kemungkinan:
  (a) efek sama di semua kultur, variasi teramati = derau (1-11 kejadian bersih per kultur);
  (b) efek benar-benar berbeda antar kultur (faktor tak tercatat).

Hasil per kejadian = luas efek jam 1..D (cara 1, koreksi cuaca, placebo fase +-2 h, satuan fitur; sama dgn U2 dan
sebab_variasi: sebab_variasi_efek_dosis.tabel_kejadian). Per kultur: median luas kejadiannya (n_k kejadian).
Statistik sebaran antar kultur: S = 1,4826 x MAD median-per-kultur (utama, tahan pencilan) dan SD (pembanding).

Null (a): efek dosis menggeser semua kejadian sama besar -> sebaran antar kultur hanya dari derau. Derau 1 kejadian =
luas placebo (rumus sama di waktu tanpa dosis, sudah koreksi cuaca & fase; jendela H 1..D lengkap). Tiap ulangan
(1000x): per kultur ambil n_k luas placebo acak tanpa pengembalian dari kultur itu sendiri -> median -> S_null.
P = P(S_null >= S_teramati). Geseran bersama tidak mengubah S, jadi null tidak perlu tahu besar efek rata-rata.
Rasio = S_teramati / median S_null (≈ 1: variasi bisa dijelaskan derau; >> 1: ada beda antar kultur).

Asumsi: efek aditif, derau kejadian ~ derau placebo kultur yg sama (placebo dari waktu tanpa dosis, bisa beda fase
walau sudah distandarkan fase +-2 h). Kejadian dalam kultur dianggap saling bebas.

Keluaran (menolak menimpa): outputs/uji_derau_antar_kultur_2026-11-30_{ringkasan,per_kultur,null,Penjelasan}.csv
+ outputs/excels/uji_derau_antar_kultur_2026-11-30.xlsx
    python uji_derau_antar_kultur.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd

import analisis_sebelum_sesudah_dosis as A
import durasi_tss_do_ph as D
import kernel_dosis as K
import sebab_variasi_efek_dosis as SV
from analisis_pola_treatment import siapkan_data
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "uji_derau_antar_kultur_2026-11-30")
N_NULL = 1000
RNG = np.random.default_rng(0)


def sebaran(m):
    m = np.asarray(m, float)
    return 1.4826 * np.median(np.abs(m - np.median(m))), float(np.std(m, ddof=1))


def main():
    xl = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xl) or os.path.exists(f"{PRE}_ringkasan.csv"):
        raise SystemExit(f"Menolak menimpa {PRE}*")
    data = siapkan_data()
    # sama dgn validasi_kernel_dosis.hitung_efek, tetapi placebo ikut disimpan
    target = {f: D.ARAH[f] for f, *_ in K.PASANGAN}
    A.FITUR = list(target) + D.CUACA
    A.FASE_HARI = K.FASE
    A.SINYAL.update({f: "logger" for f in D.CUACA})
    kj0, pl0 = A.hitung(data)
    kj_r, pl_r, _ = D.koreksi_cuaca(kj0, pl0, target)
    kj, pl = A.standarkan_fase(kj_r, pl_r)
    S = {}
    for f, _, khusus, _ in K.PASANGAN:
        g = D.sesi(kj, f, khusus)
        S[f] = g[(g.metode == "cara1") & (g.H <= K.H_MAKS)]
    T = SV.tabel_kejadian(S, kj0, data)
    # cek: tabel kejadian sama dgn sebab_variasi_efek_dosis
    ref = pd.read_csv(os.path.join("outputs", "sebab_variasi_efek_dosis_2026-11-30_kejadian.csv"))
    cek = T.merge(ref, on=["fitur", "kultur", "s"], suffixes=("", "_ref"))
    assert len(cek) == len(T) == len(ref) and np.allclose(cek.luas, cek.luas_ref), "tabel kejadian != sebab_variasi"
    print("cek tabel kejadian = sebab_variasi: OK", flush=True)

    ring, per, nul = [], [], []
    for f, dd in SV.DURASI.items():
        p = pl[(pl.fitur == f) & (pl.metode == "cara1") & (pl.H <= dd)]
        pls = p.groupby(["kultur", "t0"]).efek_koreksi.agg(["sum", "count"])
        pls = pls[pls["count"] == dd]["sum"]
        g = T[T.fitur == f]
        nk = g.groupby("kultur").luas.size()
        med = g.groupby("kultur").luas.median()
        kul = [k for k in nk.index if k in pls.index.get_level_values(0) and len(pls.loc[k]) >= nk[k]]
        pool = {k: pls.loc[k].to_numpy() for k in kul}
        s_mad, s_sd = sebaran(med.loc[kul])
        null = np.array([sebaran([np.median(RNG.choice(pool[k], nk[k], replace=False)) for k in kul]) for _ in range(N_NULL)])
        for k in kul:
            per.append({"fitur": f, "kultur": k, "n_kejadian": int(nk[k]), "median_luas_kejadian": float(med[k]),
                        "n_placebo_luas": len(pool[k]), "placebo_sd_luas_1_kejadian": float(np.std(pool[k], ddof=1)),
                        "placebo_mad_luas_1_kejadian": 1.4826 * float(np.median(np.abs(pool[k] - np.median(pool[k])))),
                        "z_kultur_vs_placebo": float(med[k] / (1.4826 * np.median(np.abs(pool[k] - np.median(pool[k]))) / np.sqrt(nk[k])))})
        for i, nm in enumerate(("mad", "sd")):
            obs = s_mad if i == 0 else s_sd
            ring.append({"fitur": f, "durasi_jam": dd, "statistik": nm, "n_kultur": len(kul),
                         "n_kejadian": int(nk.loc[kul].sum()), "sebaran_teramati": obs,
                         "null_median": float(np.median(null[:, i])), "null_p5": float(np.percentile(null[:, i], 5)),
                         "null_p95": float(np.percentile(null[:, i], 95)),
                         "rasio_teramati_per_null": obs / float(np.median(null[:, i])),
                         "P_null_ge_teramati": float(np.mean(null[:, i] >= obs)),
                         "kultur_dilewati": ",".join(f"K{k}" for k in nk.index if k not in kul)})
        nul.append(pd.DataFrame({"fitur": f, "ulangan": range(N_NULL), "null_mad": null[:, 0], "null_sd": null[:, 1]}))
    ring, per, nul = pd.DataFrame(ring), pd.DataFrame(per), pd.concat(nul, ignore_index=True)
    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:5]]})
    lembar = {"ringkasan": ring, "per_kultur": per, "null": nul, "Penjelasan": penj}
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
        print(ring.round(4).to_string(index=False))
        print(per.round(4).to_string(index=False))
    print("tersimpan", xl, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

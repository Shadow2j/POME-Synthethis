"""Langkah 2 modul dosis (27 Nov 2026): kernel respons sesi dosis dlm satuan fitur, utk generator v8.

Efek per kejadian = efek cara 1 terkoreksi cuaca & distandarkan dgn placebo fase +-2 hari (sama persis dgn
durasi_tss_do_ph.py, kolom efek_koreksi = efek - median placebo, satuan fitur). Per kultur: median per jam H.
Pasangan (fitur <- kejadian, jam durasi D dari outputs/durasi_*_satuan_nyata_2026-11-27_Durasi.csv: cara 1, koreksi
cuaca, ambang z 0,25, ukuran durasi): pH <- NaHCO3, NH3 <- molase (sesi dgn molase), TSS <- sesi dosis, DO <- sesi dosis.

Kernel per jam H = 1..D:
- nyata(H)  = median antar kultur (data nyata), dihaluskan [1/4, 1/2, 1/4] antar jam, sesudah D turun linear ke 0
              dlm TAPER jam (v2; v1: langsung 0 di D + 1). Jam 0 = 0.
- sint(H)   = sama pada sintetis v5k5, median 5 replikat (1 replikat = model m x ronde v0 x 14 kultur).
- tambah(H) = nyata(H) x (1 - rasio), rasio = luas sint / luas nyata (jam 1..D) dipotong ke [0, 1] (v2; v1: selisih per
              jam -> kurva bergerigi krn tanda efek sintetis per jam berganti). Aturan B (keputusan pengguna 27 Nov):
              efek sintetis berlawanan arah dianggap derau -> rasio 0. Kernel tidak pernah lebih besar dari efek nyata.
- Bootstrap kultur 2000x (nyata; sint tetap): luas tambah jam 1..D searah efek -> p5/p50/p95; faktor_atas =
  min(p95 / luas tambah, FAKTOR_MAKS) = batas atas pengali acak U(0, faktor_atas) per sesi di generator (v2; v1 salah tanda
  utk efek turun & tanpa batas: NH3 ekor bootstrap panjang -> rata2 pengali >> 1).
- LOCO: kernel yg sama dgn 1 kultur dikeluarkan (nyata & sintetis), kolom kultur_keluar (0 = semua kultur). Durasi D
  tetap dari semua kultur (bentuk), besar efek per fold tanpa kultur uji.

Keluaran (menolak menimpa): outputs/kernel_dosis_2026-11-27.xlsx + _<lembar>.csv
    python kernel_dosis.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd

import analisis_sebelum_sesudah_dosis as A
import durasi_tss_do_ph as D
from analisis_pola_treatment import siapkan_data
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "kernel_dosis_2026-11-27_v2")
# (fitur, label kejadian di Durasi.csv, aksi khusus utk durasi_tss_do_ph.sesi, tag run nyata)
PASANGAN = [("ph", "NaHCO3", "NaHCO3", "tss_do_ph"), ("nh3", "molase", "molase", "nh3_tds_cod"),
            ("tss", "sesi dosis", None, "tss_do_ph"), ("do", "sesi dosis", None, "tss_do_ph")]
FASE, H_MAKS, N_BOOT, MODEL = 2, 24, 2000, range(5)
TAPER, FAKTOR_MAKS = 3, 2.0
RNG = np.random.default_rng(0)


def durasi_nyata(f, kej, tag):
    d = pd.read_csv(os.path.join("outputs", f"durasi_{tag}_satuan_nyata_2026-11-27_Durasi.csv"))
    r = d[(d.fitur == f) & (d.kejadian == kej) & (d.versi == "koreksi cuaca") & (d.metode == "cara1")
          & (d.fase_hari == FASE) & (d.ambang_z == D.AMBANG_UTAMA) & (d.ukuran == "durasi")]
    assert len(r) == 1, (f, kej, len(r))
    return int(r.nilai_jam.iloc[0])


def efek_per_kultur(data) -> dict:
    """{fitur: DataFrame kultur x H (1..H_MAKS)} median efek_koreksi (satuan fitur) per kultur."""
    target = {f: D.ARAH[f] for f, *_ in PASANGAN}
    A.FITUR = list(target) + D.CUACA
    A.FASE_HARI = FASE
    A.SINYAL.update({f: "logger" for f in D.CUACA})
    kj0, pl0 = A.hitung(data)
    kj_r, pl_r, _ = D.koreksi_cuaca(kj0, pl0, target)
    kj, _ = A.standarkan_fase(kj_r, pl_r)
    out = {}
    for f, _, khusus, _ in PASANGAN:
        g = D.sesi(kj, f, khusus)
        g = g[(g.metode == "cara1") & (g.H <= H_MAKS)]
        out[f] = (g.groupby(["kultur", "H"]).efek_koreksi.median().unstack("H")
                  .reindex(columns=range(1, H_MAKS + 1)))
    return out


def kurva(E: pd.DataFrame, dur: int) -> np.ndarray:
    """median antar kultur -> halus -> potong di dur; indeks 0..H_MAKS (jam 0 = 0)."""
    with np.errstate(all="ignore"):
        n = E.notna().sum().to_numpy()
        m = np.where(n >= D.MIN_KULTUR, E.median().to_numpy(), np.nan)
    m = np.concatenate([[0.0], np.nan_to_num(m)])
    h = m.copy()
    h[1:-1] = 0.25 * m[:-2] + 0.5 * m[1:-1] + 0.25 * m[2:]
    ujung = h[dur]
    h[dur + 1:] = 0.0
    for i in range(1, TAPER):
        if dur + i < len(h):
            h[dur + i] = ujung * (1 - i / TAPER)
    h[0] = 0.0
    return h


def tambah(ny, si, arah, dur):
    ln, ls = ny[1:dur + 1].sum(), si[1:dur + 1].sum()
    rasio = float(np.clip(ls / ln, 0.0, 1.0)) if ln * arah > 0 else 1.0
    return ny * (1 - rasio) * (ny * arah > 0)


def main():
    if os.path.exists(jalur_excel(f"{PRE}.xlsx")):
        raise SystemExit(f"Menolak menimpa {jalur_excel(PRE + '.xlsx')}")
    dur = {f: durasi_nyata(f, kej, tag) for f, kej, _, tag in PASANGAN}
    print("durasi nyata (jam):", dur, flush=True)
    data = siapkan_data()
    ny = efek_per_kultur(data)
    si = [efek_per_kultur(D.ganti_sintetis(data, os.path.join("outputs", "scale2000_v5k5"), m, "v0")) for m in MODEL]

    # cek: median antar kultur nyata = lembar Kurva run durasi nyata
    for f, kej, _, tag in PASANGAN:
        k = pd.read_csv(os.path.join("outputs", f"durasi_{tag}_satuan_nyata_2026-11-27_Kurva.csv"))
        k = k[(k.fitur == f) & (k.kejadian == kej) & (k.versi == "koreksi cuaca") & (k.metode == "cara1")
              & (k.fase_hari == FASE) & (k.H <= H_MAKS)].set_index("H").median_efek_satuan
        dif = np.nanmax(np.abs(ny[f].median().reindex(k.index).to_numpy() - k.to_numpy()))
        assert dif < 1e-9, (f, dif)
    print("cek median nyata = Kurva durasi: OK", flush=True)

    kern, ring, boot_rows = [], [], []
    kultur_semua = sorted(ny[PASANGAN[0][0]].index)
    for f, kej, _, _ in PASANGAN:
        arah, dd = D.ARAH[f], dur[f]
        for keluar in [0] + kultur_semua:
            sel = lambda E: E.drop(index=keluar, errors="ignore")
            kn = kurva(sel(ny[f]), dd)
            ks = np.median([kurva(sel(s[f]), dd) for s in si], axis=0)
            kt = tambah(kn, ks, arah, dd)
            for h in range(0, min(dd + TAPER + 1, H_MAKS + 1)):
                kern.append({"fitur": f, "kejadian": kej, "kultur_keluar": keluar, "H": h, "nyata": kn[h],
                             "sint_v5k5": ks[h], "tambah": kt[h]})
            if keluar:
                continue
            En = ny[f]
            lb = []
            for _ in range(N_BOOT):
                Eb = En.iloc[RNG.integers(0, len(En), len(En))]
                lb.append(arah * tambah(kurva(Eb, dd), ks, arah, dd)[1:dd + 1].sum())
            lb = np.array(lb)
            lt = kt[1:dd + 1].sum()
            p95 = np.percentile(lb, 95)
            ring.append({"fitur": f, "kejadian": kej, "arah": arah, "durasi_jam": dd, "n_kultur": int(En.notna().any(axis=1).sum()),
                         "luas_nyata_satuan_jam": kn[1:dd + 1].sum(), "luas_sint_v5k5_satuan_jam": ks[1:dd + 1].sum(),
                         "luas_tambah_satuan_jam": lt, "puncak_tambah_satuan": kt[np.argmax(np.abs(kt))],
                         "luas_tambah_dgn_taper": kt[1:].sum(), "rasio_sint_dipakai": 1 - lt / kn[1:dd + 1].sum(),
                         "boot_luas_searah_p5": np.percentile(lb, 5), "boot_luas_searah_p50": np.median(lb),
                         "boot_luas_searah_p95": p95, "boot_P_tambah_nol": float(np.mean(lb == 0)),
                         "p95_per_luas": p95 / (arah * lt) if lt else np.nan,
                         "faktor_atas": min(p95 / (arah * lt), FAKTOR_MAKS) if lt else 0.0})
    kern = pd.DataFrame(kern)
    ring = pd.DataFrame(ring)
    loco = (kern[kern.kultur_keluar > 0].groupby(["fitur", "kultur_keluar"]).tambah.sum().rename("luas_tambah").reset_index()
            .merge(ring[["fitur", "luas_tambah_satuan_jam"]], on="fitur"))
    loco["rasio_vs_semua"] = loco.luas_tambah / loco.luas_tambah_satuan_jam
    lr = loco.groupby("fitur").rasio_vs_semua.agg(["min", "median", "max"]).add_prefix("loco_rasio_").reset_index()
    ring = ring.merge(lr, on="fitur")

    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:4]]})
    lembar = {"Ringkasan": ring, "Penjelasan": penj, "Kernel": kern, "LOCO": loco}
    for nm, df in lembar.items():
        df.to_csv(f"{PRE}_{nm}.csv", index=False)
    with pd.ExcelWriter(jalur_excel(f"{PRE}.xlsx"), engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(5).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = 130 if nm == "Penjelasan" else min(max(10, len(str(col)) + 2), 26)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(ring.round(4).T.to_string())
        print(kern[kern.kultur_keluar == 0].round(4).to_string(index=False))
    print("tersimpan", jalur_excel(f"{PRE}.xlsx"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

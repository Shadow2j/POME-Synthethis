"""Rincian per KULTIVASI dari 10 pola dosis data nyata (29 Nov 2026): di kultur mana pola terlihat.

Melengkapi patokan bootstrap di kepatuhan_pola_dosis.py (akurasi data nyata 68 %), yg hanya memberi angka gabungan.
Efek per kejadian = sama persis dgn kepatuhan_pola_dosis.efek_nyata() (cara 1, koreksi cuaca, placebo fase +-2 hari).
Per pola x kultur:
- z_rata2  : rata2 (jam 1..H_efek) dari median z kejadian di kultur itu; H_efek = durasi nyata (pola ada efek) atau
             H_luas (pola tanpa efek). Tanda dikali arah efek -> positif = searah harapan.
- searah   : z_rata2 searah > 0;  jelas : z_rata2 searah >= 0,25 (ambang utama);  berlawanan jelas : <= -0,25
- durasi_kultur : aturan durasi yg sama (mulai jam 1-3, berhenti sebelum 2 jam berturut < 0,25) pada kurva 1 kultur
- luas_satuan   : jumlah median efek_koreksi jam 1..H_luas (satuan fitur)
LOCO (keluarkan 1 kultur): durasi & pembanding nol (N_NOL_BOOT placebo) dihitung ulang dari 13 kultur sisa -> apakah pola
tetap 'ada efek' (durasi >= 1 j & P <= 0,05)? Kultur yg bila dikeluarkan membuat pola hilang = penopang pola.
Bootstrap (dari kepatuhan v2 Per_pola): % dari 100 bootstrap kultur yg memberi status sama dgn data nyata.

Kultur dipakai / tidak (v2, --kultur): per kultur, syarat cara 1 dihitung berurutan (pH, jam ke-1; syarat sama dgn
analisis): kejadian dosis -> sesudah dosis bersih (tanpa dosis lain s.d. jam 1) -> >= 2 pembanding jam kalender sama
(+-1 j) bebas dosis dlm 7 hari sebelumnya -> kultur punya >= 20 placebo (regresi koreksi cuaca per kultur,
durasi_tss_do_ph.koreksi_cuaca) -> >= 10 placebo dlm +-2 hari (fase sama). Kultur tanpa satu pun kejadian yg lolos
semuanya tidak masuk analisis. Ditambah % jam berisi dosis, hari dosis pertama-terakhir & selang median antar dosis.
Dicek: kultur yg lolos = kultur di Per_kultur.

Keluaran (menolak menimpa): outputs/rincian_kultur_pola_dosis_2026-11-29_{Ringkasan,Per_kultur,LOCO}.csv +
outputs/excels/rincian_kultur_pola_dosis_2026-11-29.xlsx;  --kultur: + _Kultur.csv & excels/..._v2.xlsx (dari CSV yg ada)
    python rincian_kultur_pola_dosis.py [--kultur]
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

import analisis_sebelum_sesudah_dosis as A
import durasi_tss_do_ph as D
import kepatuhan_pola_dosis as KP
from analisis_pola_treatment import siapkan_data
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "rincian_kultur_pola_dosis_2026-11-29")
BOOT = os.path.join("outputs", "kepatuhan_pola_dosis_2026-11-29_v2_Per_pola.csv")
LEMBAR = ("Ringkasan", "Per_kultur", "LOCO")
FASE_HARI = 2   # = KP.efek_nyata (placebo +-2 hari)
MIN_PL_CUACA = 20   # = batas len(g) < 20 di durasi_tss_do_ph.koreksi_cuaca (regresi cuaca per kultur x fitur x H)


def durasi_satu(z, arah, ambang=D.AMBANG_UTAMA):
    ok = np.nan_to_num(np.asarray(z, float) * arah, nan=-np.inf) >= ambang
    if not ok[:3].any():
        return 0
    for h in range(int(np.argmax(ok[:3])), len(ok) - 1):
        if not ok[h] and not ok[h + 1]:
            return h
    return len(ok)


def nama(k):
    return f"K{int(k)}"


def kultur_dipakai(dipakai: set) -> pd.DataFrame:
    """Syarat cara 1 dihitung berurutan per kultur (pH, jam ke-1) -> alasan kultur tidak dipakai."""
    A.FITUR = ["ph"]
    rows = []
    for k, d in siapkan_data().items():
        K = A.Kultur(d)
        kej = sorted({(s, e) for a in A.AKSI for s, e, _ in A.kejadian_dosis(d, a)})
        pl = np.array([t0 for t0 in range(4 * A.P_JAM + 4, K.n - 5, 4)
                       if not np.isnan(K.efek("ph", t0, t0 + 1, t0 + 1, placebo=True)[0][0])])
        # = A.standarkan_fase: placebo yg punya >= MIN_PLACEBO placebo dlm +-FASE_HARI hari; kejadian memakai placebo
        # tersaring terdekat (<= 1 hari)
        pl_ok = pl[[np.sum((pl >= t - FASE_HARI * 96) & (pl < t + FASE_HARI * 96)) >= A.MIN_PLACEBO for t in pl]] if len(pl) else pl
        n_b = n_p = n_f = 0
        for s, e in kej:
            if s < 1 or not (K.bebas(e + 5, s + 3) & K.bebas(s - 4, s - 1)):
                continue
            n_b += 1
            if np.isnan(K.efek("ph", s - 1, s, e)[0][0]):
                continue
            n_p += 1
            n_f += int(len(pl) >= MIN_PL_CUACA and len(pl_ok) > 0 and np.min(np.abs(pl_ok - (s - 1))) <= 96)
        hk = d.hari.iloc[[s for s, _ in kej]].to_numpy(float) if kej else np.array([np.nan])
        h0, h1 = hk.min(), hk.max()
        sel = float(np.median(np.diff(hk)) * 24) if len(hk) > 1 else np.nan
        if not kej:
            alasan = "tidak ada dosis"
        elif n_b == 0:
            alasan = "setiap dosis disusul dosis lain dlm 1 jam -> efek tidak bisa dipisah"
        elif n_p == 0 and len(kej) == 1:
            alasan = (f"tidak ada pembanding: hanya 1 dosis, diberikan di hari ke-{h0:.2f} ({24 * h0:.1f} jam sesudah kultivasi "
                      f"mulai) -> belum ada data hari sebelumnya di jam yg sama")
        elif n_p == 0:
            alasan = (f"tidak ada pembanding: {len(kej)} dosis semuanya di hari {h0:.1f}-{h1:.1f} kultivasi, tiap +-{sel:.0f} jam "
                      f"-> jam yg sama di hari-hari sebelumnya juga berisi dosis atau belum ada data, sesudahnya tidak ada dosis")
        elif len(pl) < MIN_PL_CUACA:
            alasan = (f"placebo terlalu sedikit: dosis di {100 * pd.Series(K.ada).rolling(4, min_periods=1).max().mean():.0f} % "
                      f"jam, hanya {len(pl)} waktu tanpa dosis yg bersih di seluruh kultivasi (perlu >= {MIN_PL_CUACA} utk "
                      f"koreksi cuaca per kultur) -> efek tidak bisa dikoreksi cuaca ({n_p} kejadian sebenarnya punya pembanding)")
        elif n_f == 0:
            alasan = (f"placebo fase sama terlalu sedikit: tidak pernah >= {A.MIN_PLACEBO} placebo dlm +-{FASE_HARI} hari "
                      f"sekitar dosis -> z tidak bisa dihitung ({n_p} kejadian punya pembanding)")
        elif n_f <= 3:
            alasan = f"dipakai, tetapi tipis: hanya {n_f} dari {len(kej)} kejadian lolos semua syarat"
        else:
            alasan = "dipakai"
        rows.append({"kultur": nama(k), "dipakai_di_analisis": nama(k) in dipakai, "hari_kultivasi": round(K.n / 96, 1),
                     "pct_jam_ada_dosis": round(100 * pd.Series(K.ada).rolling(4, min_periods=1).max().mean()),
                     "hari_dosis_pertama": round(h0, 2), "hari_dosis_terakhir": round(h1, 2),
                     "selang_median_jam": round(sel, 1),
                     "n_kejadian_dosis": len(kej), "n_sesudah_bersih": n_b, "n_dgn_pembanding": n_p,
                     "n_lolos_semua_syarat": n_f, "n_placebo_seluruh_kultivasi": len(pl), "keterangan": alasan})
    out = pd.DataFrame(rows)
    lolos = set(out[out.n_lolos_semua_syarat > 0].kultur)
    assert lolos == dipakai, (sorted(lolos), sorted(dipakai))
    return out


def tulis_excel(xlsx, ny_idx, ring, per, loco, kul=None):
    per = per.copy()
    per["pola"] = per.fitur + " <- " + per.kejadian
    mat = per.pivot(index="pola", columns="kultur", values="z_rata2_searah")
    mat = mat.reindex(index=[f"{f} <- {k}" for f, k in ny_idx], columns=sorted(mat.columns, key=lambda s: int(s[1:])))
    mat.insert(0, "status", list(ring.set_index(["fitur", "kejadian"]).loc[ny_idx].pola_nyata))
    penj = pd.DataFrame({"isi": [l.strip() for l in (__doc__ or "").split("\n\n")[:5]] + [
        "Lembar Matriks: angka = z rata2 per kultur, sudah dikali arah harapan (positif = searah). Hijau >= 0,25 (jelas "
        "searah), hijau muda 0..0,25, oranye < 0 (berlawanan), merah <= -0,25. Kosong = kultur tanpa kejadian / data.",
        "Cara baca: pola 'ada efek' yg sehat = banyak hijau. Pola 'tanpa efek' yg sehat = campuran (tidak ada arah).",
        "Hubungan dgn akurasi 68 %: bootstrap mengambil 14 kultur acak dgn pengembalian. Bila pola hanya ditopang sedikit "
        "kultur, banyak bootstrap kehilangan pola -> akurasi deteksi turun. Kolom loco_kultur_penentu menunjukkan kultur itu."]})
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        ring.round(3).to_excel(xw, sheet_name="Ringkasan", index=False)
        if kul is not None:
            kul.to_excel(xw, sheet_name="Kultur_dipakai", index=False, startrow=2)
        mat.round(2).to_excel(xw, sheet_name="Matriks")
        per.drop(columns="pola").round(3).to_excel(xw, sheet_name="Per_kultur", index=False)
        loco.round(3).to_excel(xw, sheet_name="LOCO", index=False)
        penj.to_excel(xw, sheet_name="Penjelasan", index=False)
        ws = xw.sheets["Ringkasan"]
        ws.freeze_panes = "C2"
        for i, col in enumerate(ring.columns, 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = 42 if col.startswith("kultur") else max(10, min(len(col) + 1, 22))
            for r in range(1, len(ring) + 2):
                ws.cell(r, i).alignment = Alignment(wrap_text=True, vertical="top")
        if kul is not None:
            ws = xw.sheets["Kultur_dipakai"]
            ws.cell(1, 1, f"Kultur yg dipakai di analisis pola dosis: {int(kul.dipakai_di_analisis.sum())} dari {len(kul)}. "
                          f"Syarat per kejadian dosis (cara 1, berurutan): sesudah dosis bersih -> >= 2 pembanding jam sama "
                          f"dlm 7 hari sebelumnya -> kultur punya >= {MIN_PL_CUACA} placebo (koreksi cuaca) -> >= "
                          f"{A.MIN_PLACEBO} placebo dlm +-{FASE_HARI} hari.").font = Font(
                bold=True, size=12, color="1F4E78")
            ws.cell(2, 1, "Merah = tidak dipakai, kuning = dipakai tetapi tipis (<= 3 kejadian). Syarat ketat agar sisa efek dosis "
                          "lain tidak ikut terhitung sbg 'normal'. Rencana analisis kultur yg tidak dipakai: README (rincian per "
                          "kultivasi, rencana lanjutan).").font = Font(italic=True, color="444444")
            for i, col in enumerate(kul.columns, 1):
                ws.column_dimensions[ws.cell(3, i).column_letter].width = 95 if col == "keterangan" else max(9, min(len(col) + 1, 15))
                ws.cell(3, i).alignment = Alignment(wrap_text=True, vertical="top")
                ws.cell(3, i).font = Font(bold=True)
            for r, row in enumerate(kul.itertuples(index=False), start=4):
                isi = "F8CBAD" if not row.dipakai_di_analisis else "FFF2CC" if row.n_lolos_semua_syarat <= 3 else None
                for c in range(1, kul.shape[1] + 1):
                    ws.cell(r, c).alignment = Alignment(wrap_text=True, vertical="top")
                    if isi:
                        ws.cell(r, c).fill = PatternFill("solid", fgColor=isi)
            ws.freeze_panes = "B4"
        ws = xw.sheets["Matriks"]
        ws.column_dimensions["A"].width = 20
        ws.column_dimensions["B"].width = 11
        for r in range(2, len(mat) + 2):
            for c in range(3, mat.shape[1] + 2):
                v = ws.cell(r, c).value
                if v is None or v == "":
                    continue
                isi = "63BE7B" if v >= 0.25 else "D8EFD3" if v >= 0 else "F8696B" if v <= -0.25 else "FCD5B4"
                ws.cell(r, c).fill = PatternFill("solid", fgColor=isi)
        ws = xw.sheets["Penjelasan"]
        ws.column_dimensions["A"].width = 140
        for c in ws["A"]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ws["A1"].font = Font(bold=True)


def main_kultur():
    xlsx = jalur_excel(f"{PRE}_v2.xlsx")
    if os.path.exists(xlsx) or os.path.exists(f"{PRE}_Kultur.csv"):
        raise SystemExit(f"Menolak menimpa {xlsx}")
    ring, per, loco = (pd.read_csv(f"{PRE}_{nm}.csv") for nm in LEMBAR)
    kul = kultur_dipakai(set(per.kultur))
    kul.to_csv(f"{PRE}_Kultur.csv", index=False)
    tulis_excel(xlsx, list(zip(ring.fitur, ring.kejadian)), ring, per, loco, kul)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 140):
        print(kul.to_string(index=False))
    print("tersimpan", xlsx)
    return 0


def main():
    if "--kultur" in sys.argv[1:]:
        return main_kultur()
    xlsx = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xlsx) or os.path.exists(f"{PRE}_Ringkasan.csv"):
        raise SystemExit(f"Menolak menimpa {xlsx}")
    ny = KP.ukuran("{g}_satuan_nyata")
    efek = KP.efek_nyata()
    asli = KP.ukur_boot(efek, None, 0)
    for c in ("durasi_jam", "z", "luas"):   # efek dihitung ulang = CSV run nyata
        assert np.nanmax(np.abs(asli[c].to_numpy(float) - ny.loc[asli.index, c].to_numpy(float))) < 1e-9, c
    kultur = sorted(set().union(*[set(g.kultur) for g, _, _ in efek.values()]))

    per, loco = [], []
    for (f, kej), (g, pl_f, hl) in efek.items():
        D.H_MAKS = KP.H_MAKS_FITUR[f]
        arah = D.ARAH[f]
        n = ny.loc[(f, kej)]
        h_ef = int(n.durasi_jam) if n.ada_efek else hl
        Z = D.matriks(g, "cara1")
        E = g.groupby(["kultur", "H"]).efek_koreksi.median().unstack("H").reindex(columns=range(1, D.H_MAKS + 1))
        nk = g.groupby("kultur").s.nunique()
        for k in Z.index:
            zr = Z.loc[k]
            zs = np.nanmean(zr[list(range(1, h_ef + 1))].to_numpy(float)) * arah
            per.append({"fitur": f, "kejadian": kej, "pola_nyata": "ada efek" if n.ada_efek else "tanpa efek",
                        "kultur": nama(k), "n_kejadian": int(nk.get(k, 0)), "H_efek_jam": h_ef,
                        "z_rata2_searah": zs, "searah": bool(zs > 0), "jelas_searah": bool(zs >= D.AMBANG_UTAMA),
                        "jelas_berlawanan": bool(zs <= -D.AMBANG_UTAMA), "durasi_kultur_jam": durasi_satu(zr, arah),
                        "luas_satuan": float(np.nansum(E.loc[k, list(range(1, hl + 1))].to_numpy(float)))})
        for k in kultur:
            if k not in Z.index:
                continue
            r = KP.ukur_boot({(f, kej): (g, pl_f, hl)}, np.array([x for x in kultur if x != k]), KP.N_NOL_BOOT).iloc[0]
            loco.append({"fitur": f, "kejadian": kej, "pola_nyata": "ada efek" if n.ada_efek else "tanpa efek",
                         "kultur_keluar": nama(k), "durasi_jam": r.durasi_jam, "nol_P": r.nol_P, "z": r.z,
                         "luas": r.luas, "ada_efek": r.ada_efek, "status_sama": bool(r.ada_efek == n.ada_efek)})
        print(f, kej, "selesai", flush=True)
    per, loco = pd.DataFrame(per), pd.DataFrame(loco)

    boot = pd.read_csv(BOOT)
    boot = boot[boot.versi == "nyata_bootstrap"].set_index(["fitur", "kejadian"])
    ring = []
    for (f, kej), n in ny.iterrows():
        p = per[(per.fitur == f) & (per.kejadian == kej)].sort_values("z_rata2_searah", ascending=False)
        lo = loco[(loco.fitur == f) & (loco.kejadian == kej)]
        ring.append({
            "fitur": f, "kejadian": kej, "pola_nyata": "ada efek" if n.ada_efek else "tanpa efek",
            "durasi_nyata_jam": int(n.durasi_jam), "nol_P": n.nol_P, "z_nyata": n.z, "n_kultur": len(p),
            "n_searah": int(p.searah.sum()), "n_jelas_searah": int(p.jelas_searah.sum()),
            "n_jelas_berlawanan": int(p.jelas_berlawanan.sum()), "n_kultur_durasi_ge1": int((p.durasi_kultur_jam >= 1).sum()),
            "kultur_jelas_searah": ", ".join(p[p.jelas_searah].kultur) or "-",
            "kultur_searah_lemah": ", ".join(p[p.searah & ~p.jelas_searah].kultur) or "-",
            "kultur_berlawanan": ", ".join(p[~p.searah].kultur) or "-",
            "loco_status_sama": f"{int(lo.status_sama.sum())}/{len(lo)}",
            "loco_kultur_penentu": ", ".join(lo[~lo.status_sama].kultur_keluar) or "-",
            "bootstrap_deteksi_sama_pct": boot.loc[(f, kej), "akurasi_deteksi_pct"],
            "bootstrap_akurasi_pola_pct": boot.loc[(f, kej), "akurasi_pct"]})
    ring = pd.DataFrame(ring)
    for nm, df in (("Ringkasan", ring), ("Per_kultur", per), ("LOCO", loco)):
        df.to_csv(f"{PRE}_{nm}.csv", index=False)

    tulis_excel(xlsx, list(ny.index), ring, per, loco)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print(ring.drop(columns=["nol_P"]).round(2).to_string(index=False))
    print("tersimpan", xlsx)
    return 0


if __name__ == "__main__":
    sys.exit(main())

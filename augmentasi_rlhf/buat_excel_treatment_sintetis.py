"""Satu Excel: evaluasi data sintetis terhadap treatment (dosis), gabungan semua uji 14-18 Nov 2026.

Semua angka dibaca dari outputs/*.csv (tidak diketik tangan); menolak menimpa.
  Uji 1  data nyata (uji_treatment.py --langkah 1, 14 kultur)            -> uji_treatment_l1_k5_*
  Uji 2  generator bereaksi thd dosis? (langkah 2: v5k5 14 kultur, v7 13)  -> uji_treatment_l2_k5_*, uji_treatment_l2_v7_*
  Uji 3  world model mengarang efek? + sintetis v5k5 (langkah 3)          -> uji_treatment_l3_k5_*, _l3_pets5_k5_*, _banding_v5_k5_*
  Uji 4a tanam efek sederhana (uji_tanam_efek.py, 17 Nov)                 -> uji_tanam_efek_2026-11-17_*
  Uji 4b tanam efek realistis (uji_tanam_realistis.py, 18 Nov, 8 skenario) -> uji_tanam_realistis_2026-11-18_<tag>_ringkasan.csv
Sheet Uji1-3 dibuat oleh buat_excel_evaluasi.treatment() (sama dgn evaluasi_sintetis_2026-11-16_k5.xlsx).
    python buat_excel_treatment_sintetis.py [--out outputs/evaluasi_treatment_sintetis_2026-11-18.xlsx]
"""
import argparse
import os
import sys

import pandas as pd
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import buat_excel_evaluasi as be
import buat_excel_tanam_efek as bte
from buat_excel_tanam_realistis import UTAMA
from uji_tanam_realistis import PRE0
from jalur_excel import jalur_excel

TAG_18 = {"nyata": "Nyata saja", "sint_gen": "+ sintetis v5k5 dilatih ulang dari data tertanam",
          "sint_gen_v7": "+ sintetis v7 kausal dilatih ulang dari data tertanam",
          "sint_polos": "+ sintetis v5k5 lama (tanpa efek)"}
CARA_17 = {"nyata": "Nyata saja", "sint_tanam": "+ sintetis ikut ditanami efek", "sint_polos": "+ sintetis tanpa efek"}


def uji123():
    """Sheet langkah 1-3 dari buat_excel_evaluasi (konfigurasi 14 kultur: uji treatment _k5, PETS 5 seed)."""
    be.VERSI.clear()
    be.VERSI.update({"v5k5": "v5k5 (14 kultur)", "v7": "v7 aksi kausal (13 kultur)"})
    be.CFG.update(utama="v5k5", t="_k5", pets="pets5_k5", l2={"v5k5": "_k5", "v7": "_v7"})
    return be.treatment()


def tanam17():
    """m terkecil ditemukan & rasio per efek x model x cara latih (K1-16, 1 jam)."""
    s = pd.concat([pd.read_csv(f"{bte.PRE}{tag}_ringkasan.csv").assign(cara=cara) for tag, _, cara in bte.SUMBER])
    d = s[s.diagonal & (s.generasi == "K1-16") & (s.m > 0) & (s.horizon_jam == 1) & (s.model != "LR")]
    rows = []
    for (ak, mo, cara), g in d.groupby(["aksi", "model", "cara"]):
        ok = g[g.ditemukan]
        r = {"Efek": bte.EFEK[ak], "Model": mo, "Cara latih": CARA_17[cara], "_c": list(CARA_17).index(cara),
             "m terkecil ditemukan (1 jam)": ok.m.min() if len(ok) else None}
        r.update({f"Rasio m={m:g}": x for m, x in zip(g.m, g.median_rasio_model_tanam)})
        rows.append(r)
    t = pd.DataFrame(rows)
    t["_m"] = t.Model.map(bte.URUT_MODEL.index)
    return t.sort_values(["Efek", "_m", "_c"]).drop(columns=["_m", "_c"]).reset_index(drop=True)


def tanam18():
    """Pada skenario yg dimiliki semua tag (adil): ditemukan, median rasio 4 pasangan utama, rasio per pasangan."""
    s = {t: pd.read_csv(f"{PRE0}_{t}_ringkasan.csv") for t in TAG_18}
    sama = set.intersection(*(set(x.skenario) for x in s.values()))
    jum, per = [], []
    for t, x in s.items():
        x = x[(x.generasi == "K1-16") & x.skenario.isin(sama) & x.model.isin(["RF", "HGB"])]
        for mo, g in x.groupby("model"):
            h1 = g[g.horizon_jam == 1]
            dt = h1[h1.ditanam]
            u4 = dt[[(a, f) in UTAMA[:4] for a, f in zip(dt.aksi, dt.fitur)]]
            tak = g[g.median_abs_z_tanam < 0.1]
            jum.append({"Model": mo, "Cara latih": TAG_18[t], "n skenario": g.skenario.nunique(),
                        "Pasangan ditanam (1 jam)": len(dt), "Ditemukan": int(dt.ditemukan.sum()),
                        "Median rasio 4 pasangan utama": u4.median_rasio_model_tanam.median(),
                        "Salah alamat 1 jam": int(g[g.horizon_jam == 1].salah_alamat.sum()),
                        "Salah alamat 4 jam": int(g[g.horizon_jam == 4].salah_alamat.sum()),
                        "Efek palsu terbesar |z| (tak ditanami)": tak.median_abs_z_model.max()})
            for a, f in UTAMA:
                p = dt[(dt.aksi == a) & (dt.fitur == f)]
                per.append({"Pasangan": f"{a} -> {f.upper()}", "Model": mo, "Cara latih": TAG_18[t],
                            "Skenario ditanam": len(p), "Ditemukan": int(p.ditemukan.sum()),
                            "Median rasio": p.median_rasio_model_tanam.median()})
    per = pd.DataFrame(per)
    per["_p"] = per.Pasangan.map(list(dict.fromkeys(per.Pasangan)).index)
    return pd.DataFrame(jum), per.sort_values(["_p", "Model"], kind="stable").drop(columns="_p"), sorted(sama)


SEBAB = os.path.join("outputs", "sebab_treatment_2026-11-17_{}.csv")
LOG_DOSIS = jalur_excel(os.path.join("outputs", "cek_log_dosis_2026-11-16.xlsx"))
CONTOH = (1, "2025-08-26 16:20:00")   # kejadian contoh: K1, molase + NaHCO3 280 mL di log pompa (lab: molase 3,5 mL)


def contoh_k1():
    """Data nyata 15 menit K1 sekitar dosis contoh + harapan kalau volume pompa benar-benar masuk reaktor."""
    from timevae_similar import DATASET_PATH, load_cultures
    from uji_treatment import C_MOL, V_ML
    k, t0 = CONTOH
    ev = pd.read_csv(SEBAB.format("Kejadian_Menit"))
    ev = ev[(ev.kultur == k) & (ev.t_mulai == t0)].set_index("fitur")
    c = load_cultures(DATASET_PATH)[k]
    c["timestamp"] = pd.to_datetime(c.timestamp)
    t0 = pd.Timestamp(t0)
    w = c[(c.timestamp >= t0 - pd.Timedelta(hours=4)) & (c.timestamp <= t0 + pd.Timedelta(hours=8))].reset_index(drop=True)
    sesudah = w.timestamp > t0
    lab = x_lab_molase()
    harap_lab = (C_MOL * lab - ev.loc["cod", "nilai_sebelum"] * lab) / (V_ML + lab)
    out = pd.DataFrame({
        "Waktu": w.timestamp.dt.strftime("%Y-%m-%d %H:%M"),
        "Dosis molase log pompa (mL)": w.molasses_dose, "Dosis NaHCO3 log pompa (mL)": w.nahco3_dose,
        "COD nyata (mg/L)": w.cod.round(1),
        "COD harapan bila volume POMPA masuk": (w.cod + sesudah * ev.loc["cod", "harapan"]).round(1),
        "COD harapan bila volume LAB masuk": (w.cod + sesudah * harap_lab).round(1),
        "NH3 nyata (mg/L)": w.nh3.round(2),
        "NH3 harapan pengenceran bila volume POMPA masuk": (w.nh3 + sesudah * ev.loc["nh3", "harapan"]).round(2)})
    ket = {"cod_harap": ev.loc["cod", "harapan"], "cod_efek": ev.loc["cod", "efek"], "nh3_harap": ev.loc["nh3", "harapan"],
           "nh3_efek": ev.loc["nh3", "efek"], "v_mol": ev.v_molase.iloc[0], "v_tot": ev.v_total.iloc[0], "lab": lab,
           "harap_lab": harap_lab, "c_mol": C_MOL, "v": V_ML, "k": k, "t0": t0}
    return out, ket


def x_lab_molase():
    """Volume molase LAB kultur contoh (Ringkasan_per_Kultur di cek_log_dosis); K1 = 1 hari dosis molase."""
    r = pd.read_excel(LOG_DOSIS, sheet_name="Ringkasan_per_Kultur").set_index("Kultur").loc[f"K{CONTOH[0]}"]
    assert r["molase: lab hari dosis"] == 1, "contoh harus kultur dgn 1 hari dosis molase"
    return float(r["molase: lab mL"])


def keterbatasan(ket):
    """Tiap keterbatasan + contoh/angka dari data nyata (CSV/xlsx keluaran skrip, tidak diketik tangan)."""
    lt = pd.read_excel(LOG_DOSIS, sheet_name="Temuan").set_index("Temuan")["Angka (dari data)"]
    nv = pd.read_csv(SEBAB.format("Neraca_Volume"))
    mus = nv.loc[nv.pompa_total_mL.idxmax()]
    pg = pd.read_csv(SEBAB.format("Pengenceran_NH3"))
    vs = pd.read_csv(SEBAB.format("Validitas_Sensor"))
    tm = pd.read_csv(SEBAB.format("Temuan")).set_index("topik")["temuan (dihitung skrip)"]
    va = pd.read_csv(SEBAB.format("Variasi_Aksi"))
    from uji_tanam_realistis import TINGKAT
    nyata = pd.read_csv(f"{PRE0}_nyata_ringkasan.csv")
    n1 = nyata[(nyata.generasi == "K1-16") & (nyata.horizon_jam == 1) & nyata.model.isin(["RF", "HGB"])]
    rendah = n1[n1.skenario.str.startswith("rendah")]
    sedang = n1[n1.skenario.str.startswith("sedang")]
    pets = pd.read_csv(f"{PRE0}_pets_nyata_ringkasan.csv")
    p1 = pets[(pets.generasi == "K1-16") & (pets.horizon_jam == 1) & pets.ditanam]
    pph = p1[(p1.aksi == "NaHCO3") & (p1.fitur == "ph")].median_rasio_model_tanam
    rows = [
        ("DATA DOSIS", "Volume di log pompa tidak sama dgn catatan lab",
         f"{lt['Kultur dgn volume lab vs pompa berbeda']} berbeda; hanya {lt['Kultur yg semua dosisnya cocok']} cocok; "
         f"rasio pompa/lab {lt['Rasio pompa / lab yg tidak cocok (total per kultur)']}. "
         + "; ".join(f"{i}: {v}" for i, v in lt.items() if str(i).startswith("Contoh")), "Semua uji memakai volume pompa; kalau volume lab yg benar, efek yg diharapkan jauh lebih kecil",
         "cek_log_dosis_2026-11-16.xlsx (Temuan, Ringkasan_per_Kultur)"),
        ("DATA DOSIS", "Volume pompa total melebihi isi reaktor",
         f"K{int(mus.kultur)}: total pompa {mus.pompa_total_mL:.0f} mL, padahal reaktor {mus.volume_reaktor_mL:.0f} mL "
         f"({mus.pompa_total_per_volume_reaktor:.2f}x)", "Log pompa tidak bisa dianggap volume yg benar-benar masuk",
         "sebab_treatment_2026-11-17_Neraca_Volume.csv"),
        ("DATA DOSIS", "Dosis besar tidak meninggalkan jejak di sensor",
         f"K{ket['k']} {ket['t0']:%d %b %Y %H:%M}: molase {ket['v_mol']:.0f} mL (+ NaHCO3, total {ket['v_tot']:.0f} mL). "
         f"COD harapan {ket['cod_harap']:+.0f} mg/L, teramati {ket['cod_efek']:+.1f}; NH3 harapan pengenceran "
         f"{ket['nh3_harap']:+.1f}, teramati {ket['nh3_efek']:+.2f}. Bila volume LAB (molase {ket['lab']:g} mL), harapan COD "
         f"hanya {ket['harap_lab']:+.1f} mg/L", "Lihat grafik di lembar Contoh_Data_Nyata; teramati lebih cocok dgn volume lab "
         "daripada volume pompa (satu contoh, bukan bukti umum)",
         "sebab_treatment_2026-11-17_Kejadian_Menit.csv + data 15 menit"),
        ("DATA DOSIS", "Uji pengenceran NH3: cairan dosis tidak mengencerkan reaktor",
         f"{len(pg)} kejadian >= 50 mL: rasio teramati/harapan median {pg.rasio_teramati_per_harapan.median():+.2f} (1 = sesuai volume)",
         "Uji ini tidak butuh nilai C_MOL; menunjukkan volume pompa tidak masuk reaktor", "sebab_treatment_2026-11-17_Pengenceran_NH3.csv"),
        ("DATA DOSIS", "Dosis hampir selalu diberikan bersamaan",
         f"{lt['Baris pompa: >= 2 pompa di menit sama']} memakai >= 2 pompa di menit yg sama; molase = NaHCO3 persis di "
         f"{lt['Baris pompa: molase = NaHCO3 persis']}; median {va.pct_menit_pompa_bersamaan_ge2.median():.0f}% menit pompa per kultur bersamaan",
         "Efek tiap dosis sulit dipisahkan", "cek_log_dosis (Log_Pompa), sebab_treatment_2026-11-17_Variasi_Aksi.csv"),
        ("DATA SENSOR", "Nilai sensor di jam sampel = nilai lab (sensor dijangkarkan ke lab)",
         f"{int(vs.nilai_sama_dgn_lab.sum())}/{len(vs)} pasangan kultur x variabel", "Naik-turun di antara titik lab (COD, DO, TDS) "
         "belum tentu sinyal fisik; efek dosis cepat tidak bisa terlihat", "sebab_treatment_2026-11-17_Validitas_Sensor.csv"),
        ("DATA SENSOR", "TSS bukan ukuran sendiri", tm["TSS"], "Alga -> TSS sebetulnya alga -> kekeruhan",
         "sebab_treatment_2026-11-17_Temuan.csv"),
        ("DESAIN PERCOBAAN", "Tidak ada kultur kontrol (tanpa dosis) dan dosis tidak diacak",
         f"{len(va)} kultur, semuanya diberi dosis", "Efek dosis hanya bisa dibandingkan dgn jam/hari lain di kultur yg sama",
         "sebab_treatment_2026-11-17_Variasi_Aksi.csv"),
        ("DESAIN PERCOBAAN", "Jumlah kultur sedikit",
         f"{len(va)} kultur (7 per generasi sensor); p terkecil uji Wilcoxon 2 sisi dgn 7 kultur = {2 / 2 ** 7:.4f}",
         "Per generasi hampir tidak mungkin signifikan setelah koreksi Holm", "-"),
        ("UJI TANAM", "Besar efek yg ditanam = asumsi kita, bukan nilai kimia tim",
         "C_MOL " + " / ".join(f"{t} {p['c_mol']:g}" for t, p in TINGKAT.items()) + " mg/L; tingkat rendah = jawaban tim. "
         f"Pasangan yg cukup besar utk dinilai (|z| >= 0,25), RF+HGB x 3 waktu paruh: rendah {int(rendah.ditanam.sum())}, "
         f"sedang {int(sedang.ditanam.sum())} dari {len(rendah)}; molase -> COD median z tanam rendah "
         f"{rendah[(rendah.aksi == 'molase') & (rendah.fitur == 'cod')].median_z_tanam.median():.2f}, sedang "
         f"{sedang[(sedang.aksi == 'molase') & (sedang.fitur == 'cod')].median_z_tanam.median():.2f}",
         "Kalau efek kimia sebenarnya sekecil tingkat rendah (jawaban tim), sebagian besar efek di bawah noise sensor "
         "dan tidak bisa dinilai", "uji_tanam_realistis_2026-11-18_nyata_ringkasan.csv"),
        ("UJI TANAM", "Generator gagal (NaN) di skenario tinggi_menetap",
         "v5k5 & v7: ValueError pvals ... NaNs di emulasi sensor; DO tertanam tertahan 0 berjam-jam",
         "Skenario itu tidak ikut dibandingkan (8 dari 9 skenario)",
         "README augmentasi_rlhf, bagian uji tanam realistis"),
        ("WORLD MODEL", "PETS (world model RLHF) meremehkan efek dosis",
         f"latih nyata: ditemukan {int(p1.ditemukan.sum())}/{len(p1)}; rasio NaHCO3 -> pH {pph.min():.2f}-{pph.max():.2f}",
         "Policy RLHF bisa kurang peka terhadap dosis", "uji_tanam_realistis_2026-11-18_pets_nyata_ringkasan.csv"),
    ]
    t = pd.DataFrame(rows, columns=["Kelompok", "Keterbatasan", "Bukti dari data nyata", "Akibatnya", "Sumber (outputs/)"])
    t.insert(0, "No", range(1, len(t) + 1))
    return t


def cara_menjelaskan(ring, ket):
    """Urutan cerita utk presentasi; angka diambil dari lembar Ringkasan (kolom Angka kunci)."""
    assert ring.Pertanyaan.iloc[13].startswith("Pasangan dosis") and ring.Bagian.iloc[14] == "KESIMPULAN", "urutan Ringkasan berubah"
    a = ring.set_index("No")["Angka kunci"]
    j = ring.set_index("No")["Jawaban"]
    rows = [
        (1, "Tujuan", "Data sintetis dipakai untuk melatih world model RLHF. Supaya rekomendasi dosisnya benar, data harus "
         "membawa efek dosis -> state. Jadi kami cek: apakah sintetis membawa efek dosis yg benar?", "-"),
        (2, "Cek dulu data nyatanya (uji 1)", f"Di data nyata efek dosis tidak terlihat. {a[1]}. Contoh: {a[2]}.", "Ringkasan 1-2, Contoh_Data_Nyata"),
        (3, "Kenapa tidak terlihat", f"Log pompa tidak cocok dgn catatan lab dan cairan dosis tidak mengencerkan reaktor "
         f"(contoh K{ket['k']}: pompa {ket['v_mol']:.0f} mL vs lab {ket['lab']:g} mL). Jadi masalahnya di pencatatan dosis, "
         "bukan di model.", "Keterbatasan 1-4"),
        (4, "Generator (uji 2)", f"v5k5 tidak sebab-akibat; v7 sebab-akibat tetapi responsnya kecil/salah arah. {j[5]}: {a[5]}.",
         "Ringkasan 4-5"),
        (5, "World model + sintetis (uji 3)", f"Model tidak mengarang efek dari sintetis, tetapi juga tidak belajar efek dosis. {a[9]}.",
         "Ringkasan 6-9"),
        (6, "Uji tanam: jawaban benar dibuat sendiri (uji 4)", "Karena data nyata tanpa efek, kami TANAM efek yg diketahui ke data "
         "nyata, lalu cek apakah model menemukan kembali. Ini menguji alatnya.", "Ringkasan 10-14"),
        (7, "Hasil uji tanam", f"Model data nyata menemukan efek (alatnya tidak buta). Sintetis dari generator melemahkan efek: "
         f"{a[12]}. Paling hilang: {j[14]}.", "Ringkasan 12-14, Uji4b_*"),
        (8, "Yg berhasil", f"Sintetis yg ikut ditanami efek membantu: {j[10]}; PETS {a[11]}.", "Ringkasan 10-11"),
        (9, "Kesimpulan", f"{j[15]}: {a[15]}. Tetapi sintetis TimeVAE belum bisa mengajarkan efek dosis.", "Ringkasan 15-16"),
        (10, "Keterbatasan (sebut terus terang)", "Volume dosis diragukan, sensor dijangkarkan ke lab, tanpa kultur kontrol, "
         "kultur sedikit, besar efek tanam = asumsi kami.", "Keterbatasan"),
        (11, "Langkah berikut / yg dibutuhkan dari tim", "Nilai kimia dosis (C_MOL, efek NaHCO3 pada pH), konfirmasi volume dosis, "
         "dan bila mungkin percobaan dgn kultur kontrol + uji lab sebelum dan 1-4 jam sesudah dosis. Sambil menunggu: efek "
         "dosis diberikan eksplisit (sintetis ditanami efek atau bagian fisika di world model).", "-"),
    ]
    return pd.DataFrame(rows, columns=["Urutan", "Poin", "Yang dikatakan", "Lihat"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=jalur_excel(os.path.join("outputs", "evaluasi_treatment_sintetis_2026-11-18.xlsx")))
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"Menolak menimpa {a.out}")

    T = uji123()
    ring123 = T.pop("Treatment_Ringkasan")
    t17 = tanam17()
    jum, per, sama = tanam18()

    # --- ringkasan: pertanyaan uji 1-3 (dari treatment()) + uji 4a/4b, jawaban diturunkan dari angka
    tanya = [tuple(r) for r in ring123[ring123.Bagian.isin(["DATA NYATA", "WORLD MODEL", "SINTETIS v5", "GENERATOR"])]
             [["Bagian", "Pertanyaan", "Jawaban", "Angka kunci", "Lihat sheet"]].itertuples(index=False)]
    tanya = [("UJI 1 DATA NYATA" if b == "DATA NYATA" else "UJI 2 GENERATOR" if b == "GENERATOR" else
              "UJI 3 WORLD MODEL", p, j, k, s) for b, p, j, k, s in tanya]
    tanya.sort(key=lambda r: r[0])

    def m_min(efek, mo, cara):   # inf = tidak pernah ditemukan
        x = t17[(t17.Efek == efek) & (t17.Model == mo) & (t17["Cara latih"] == CARA_17[cara])]["m terkecil ditemukan (1 jam)"]
        return float("inf") if x.isna().all() else float(x.iloc[0])
    sel = [(e, mo) for e in bte.EFEK.values() for mo in ("RF", "HGB")]
    teks17 = "; ".join(f"{e} {mo}: " + " / ".join("-" if m_min(e, mo, c) == float("inf") else f"{m_min(e, mo, c):g}"
                                                  for c in CARA_17) for e, mo in sel)
    lebih = {c: sum(m_min(e, mo, c) < m_min(e, mo, "nyata") for e, mo in sel) for c in ("sint_tanam", "sint_polos")}
    kurang = {c: sum(m_min(e, mo, c) > m_min(e, mo, "nyata") for e, mo in sel) for c in ("sint_tanam", "sint_polos")}
    p5 = t17[t17.Model == "PETS"].groupby("Cara latih")["Rasio m=5"].agg(["min", "max", "median"])
    teks_p = "; ".join(f"{c}: {p5.loc[v, 'min']:.2f}-{p5.loc[v, 'max']:.2f}" for c, v in CARA_17.items())
    terbaik = next(c for c, v in CARA_17.items() if v == p5["median"].idxmax())
    tanya += [
        ("UJI 4a TANAM SEDERHANA", "Kalau efek dosis ditanam ke data, apakah sintetis membantu model menemukannya?",
         " ; ".join(f"{c}: lebih peka di {lebih[c]}, kurang peka di {kurang[c]} dari {len(sel)}" for c in lebih),
         f"m terkecil ditemukan (nyata / + sintetis ditanami / + sintetis tanpa efek; '-' = tidak pernah; kecil = lebih peka): "
         f"{teks17}", "Uji4a_Tanam_17Nov"),
        ("UJI 4a TANAM SEDERHANA", "PETS: seberapa besar efek yg ditangkap (rasio model/tanam, m = 5)?",
         ("Diremehkan (rasio < 1)" if (p5["max"] < 1).all() else "Sebagian tepat") + f"; terbaik: {CARA_17[terbaik]}",
         f"rentang rasio 3 efek, {teks_p} (1 = tepat)", "Uji4a_Tanam_17Nov"),
    ]
    j = jum.set_index(["Model", "Cara latih"])
    for mo in ("HGB", "RF"):
        tanya.append(("UJI 4b TANAM REALISTIS", f"{mo}: sintetis dari generator yg dilatih ulang dari data tertanam ikut "
                      "membawa efek dosis?",
                      "Sebagian; selalu di bawah latih nyata saja" if all(
                          j.loc[(mo, TAG_18[t]), "Ditemukan"] < j.loc[(mo, TAG_18["nyata"]), "Ditemukan"]
                          for t in TAG_18 if t != "nyata") else "Lihat sheet",
                      f"ditemukan / {int(j.loc[(mo, TAG_18['nyata']), 'Pasangan ditanam (1 jam)'])} (median rasio 4 pasangan "
                      f"utama), {len(sama)} skenario: " + "; ".join(
                          f"{TAG_18[t]} {int(j.loc[(mo, TAG_18[t]), 'Ditemukan'])} ({j.loc[(mo, TAG_18[t]), 'Median rasio 4 pasangan utama']:.2f})"
                          for t in TAG_18), "Uji4b_Tanam_18Nov"))
    hp = per[per.Model == "HGB"].set_index(["Pasangan", "Cara latih"])["Median rasio"]
    # sisa = rata2 rasio (v5k5, v7) / rasio nyata; hanya pasangan yg ditemukan baik dgn latih nyata (rasio >= 0,5)
    sisa = {p: (hp[(p, TAG_18["sint_gen"])] + hp[(p, TAG_18["sint_gen_v7"])]) / 2 / hp[(p, TAG_18["nyata"])]
            for p in dict.fromkeys(per.Pasangan) if hp[(p, TAG_18["nyata"])] >= 0.5}
    tanya.append(("UJI 4b TANAM REALISTIS", "Pasangan dosis -> state mana yg paling hilang di sintetis (HGB)?",
                  " dan ".join(f"{p} (tersisa {sisa[p] * 100:.0f}%)" for p in sorted(sisa, key=sisa.get)[:2]),
                  "median rasio nyata / v5k5 / v7: " + "; ".join(
                      f"{p} {hp[(p, TAG_18['nyata'])]:.2f} / {hp[(p, TAG_18['sint_gen'])]:.2f} / {hp[(p, TAG_18['sint_gen_v7'])]:.2f}"
                      for p in dict.fromkeys(per.Pasangan)), "Uji4b_Per_pasangan"))
    l3 = pd.concat([be.rd("uji_treatment_l3_k5_ringkasan.csv"), be.rd("uji_treatment_l3_pets5_k5_ringkasan.csv")])
    p3 = {lat: (int(l3[l3.latih == lat].efek_palsu.sum()), int((l3.latih == lat).sum())) for lat in ("nyata", "nyata+v5")}
    js = jum[jum["Cara latih"] != TAG_18["nyata"]]
    sa4 = {1: int(js["Salah alamat 1 jam"].sum()), 4: int(js["Salah alamat 4 jam"].sum())}
    tanya += [
        ("KESIMPULAN", "Amankah sintetis untuk world model (tidak mengarang efek dosis)?",
         "Aman" if p3["nyata+v5"][0] == 0 and sa4[1] + sa4[4] == 0 else
         "Hampir aman (hanya horizon 4 jam)" if p3["nyata+v5"][0] == 0 and sa4[1] == 0 else "Tidak",
         f"uji 3 efek palsu: latih nyata + v5k5 {p3['nyata+v5'][0]} dari {p3['nyata+v5'][1]}, latih nyata saja "
         f"{p3['nyata'][0]} dari {p3['nyata'][1]}; uji 4b salah alamat dgn sintetis (RF/HGB, semua cara sintetis): "
         f"1 jam {sa4[1]}, 4 jam {sa4[4]}", "Uji3_EfekPalsu, Uji4b_Tanam_18Nov"),
        ("KESIMPULAN", "Bisakah sintetis TimeVAE (v5k5/v7) mengajarkan efek dosis ke world model RLHF?", "Belum",
         "data nyata tidak punya efek terukur (uji 1), generator tidak kausal / responsnya kecil (uji 2), dan pada data "
         "tertanam sintetis melemahkan efek (uji 4b). Efek dosis perlu diberikan eksplisit: sintetis ditanami efek "
         "(uji 4a) atau bagian fisika di world model, dgn nilai kimia dari tim", ""),
    ]
    ring = pd.DataFrame(tanya, columns=["Bagian", "Pertanyaan", "Jawaban", "Angka kunci", "Lihat sheet"])
    ring.insert(0, "No", range(1, len(ring) + 1))
    ganti = {"Treatment_L1_Gerbang": "Uji1_Gerbang", "Treatment_L1_Saklar": "Uji1_Saklar",
             "Treatment_DosisBesar": "Uji1-3_DosisBesar", "Treatment_L2_Generator": "Uji2_Generator",
             "Treatment_L2_SebelumSesudah": "Uji2_SebelumSesudah", "Treatment_L3_Utama": "Uji3_EfekPalsu",
             "Treatment_L3_RMSE": "Uji3_RMSE", "Treatment_v5_Akurasi": "Uji3_v5k5_Akurasi",
             "Treatment_v5_EfekDosis": "Uji3_v5k5_EfekDosis", "Treatment_Rinci": "Uji1-3_Rinci"}
    for lama, baru in ganti.items():
        ring["Lihat sheet"] = ring["Lihat sheet"].str.replace(lama, baru, regex=False)

    sumber = pd.DataFrame([
        ("Ringkasan", "pertanyaan + jawaban; uji 1-3 = Treatment_Ringkasan di evaluasi_sintetis_2026-11-16_k5.xlsx"),
        ("Uji1_*, Uji2_*, Uji3_*, Uji1-3_*", "buat_excel_evaluasi.treatment(): uji_treatment_l1_k5_*, uji_treatment_l2_{k5,v7}_*, "
         "uji_treatment_l3_{k5,pets5_k5}_*, uji_treatment_l3_banding_v5_k5_*. v7 langkah 2 = 13 kultur (tanpa K5)"),
        ("Uji4a_Tanam_17Nov", "uji_tanam_efek_2026-11-17{,_sint_tanam,_sint_polos,_pets,_pets_sint_tanam,_pets_sint_polos}"
         "_ringkasan.csv; efek ditanam (pasangan diagonal), K1-16, 1 jam; m = besar lompatan x sd perubahan 15 menit"),
        ("Uji4b_*", "uji_tanam_realistis_2026-11-18_{" + ",".join(TAG_18) + "}_ringkasan.csv; K1-16, RF/HGB, skenario yg dimiliki "
         f"semua: {', '.join(sama)}. Rincian lengkap: uji_tanam_realistis_2026-11-18_evaluasi_v7.xlsx"),
        ("Istilah", "ditemukan = ditanam, p_holm < 0,05, rasio model/tanam 0,5-2; salah alamat = tidak ditanami tapi model "
         "memberi efek signifikan |z| >= 0,5; efek palsu = model memberi efek dosis yg tidak ada di data"),
    ], columns=["Sheet", "Sumber (folder outputs/)"])
    contoh, ket = contoh_k1()
    batas = keterbatasan(ket)
    cerita = cara_menjelaskan(ring, ket)
    sumber.loc[len(sumber)] = ("Cara_Menjelaskan / Keterbatasan / Contoh_Data_Nyata",
                               "urutan cerita (angka dari Ringkasan); keterbatasan dari sebab_treatment_2026-11-17_*.csv, "
                               "cek_log_dosis_2026-11-16.xlsx, uji_tanam_realistis_*; contoh = data 15 menit K"
                               f"{ket['k']} (GABUNGAN_sensor_menit.csv via load_cultures) + harapan dari Kejadian_Menit. "
                               f"Harapan COD = (C_MOL x v_molase - COD x v_total)/(V + v_total), C_MOL {ket['c_mol']:g} "
                               f"(jawaban tim, diragukan), V {ket['v']:g} mL; versi LAB memakai molase lab {ket['lab']:g} mL saja")
    sheets = {"Cara_Menjelaskan": cerita, "Ringkasan": ring, "Keterbatasan": batas, "Contoh_Data_Nyata": contoh,
              **{ganti[k]: v for k, v in T.items()}, "Uji4a_Tanam_17Nov": t17,
              "Uji4b_Tanam_18Nov": jum, "Uji4b_Per_pasangan": per, "Sumber": sumber}

    head = PatternFill("solid", fgColor="1F4E5A")
    hijau, merah = PatternFill("solid", fgColor="C6EFCE"), PatternFill("solid", fgColor="FFC7CE")
    warna = {"UJI 1": "EAF2F8", "UJI 2": "FDEDEC", "UJI 3": "FEF5E7", "UJI 4": "EAF7EE", "KESIM": "F4ECF7"}
    with pd.ExcelWriter(a.out, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for c in ws[1]:
                c.font, c.fill = Font(bold=True, color="FFFFFF"), head
                c.alignment = Alignment(wrap_text=True, vertical="center")
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                lebar = max([len(str(col))] + [len(f"{v:.3f}" if isinstance(v, float) else str(v)) for v in df[col].head(200)])
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, lebar + 2), 60)
                if df[col].dtype.kind == "f":
                    for c in ws[get_column_letter(i)][1:]:
                        c.number_format = "0.00"
                if str(col).startswith(("Rasio", "Median rasio")):   # 0,5-2 hijau, lainnya merah
                    for c in ws[get_column_letter(i)][1:]:
                        if isinstance(c.value, (int, float)):
                            c.fill = hijau if 0.5 <= c.value <= 2 else merah
        ws = xw.sheets["Contoh_Data_Nyata"]
        n = len(contoh) + 1
        for i, (judul, kol) in enumerate(((f"COD K{ket['k']}: nyata vs harapan dosis", (4, 5, 6)),
                                          (f"NH3 K{ket['k']}: nyata vs harapan pengenceran", (7, 8)))):
            ch = LineChart()
            ch.title, ch.height, ch.width = judul, 8, 18
            ch.y_axis.title, ch.x_axis.title = "mg/L", "waktu (15 menit)"
            for c in kol:
                ch.add_data(Reference(ws, min_col=c, max_col=c, min_row=1, max_row=n), titles_from_data=True)
            ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=n))
            ws.add_chart(ch, f"J{2 + i * 18}")
        for name, lebar in (("Ringkasan", (5, 22, 48, 26, 80, 24)), ("Sumber", (30, 110)),
                            ("Keterbatasan", (5, 16, 40, 70, 45, 40)), ("Cara_Menjelaskan", (8, 28, 110, 30))):
            ws = xw.sheets[name]
            for jj, w in enumerate(lebar, 1):
                ws.column_dimensions[get_column_letter(jj)].width = w
            for r in range(2, len(sheets[name]) + 2):
                isi = [ws.cell(r, jj).value for jj in range(1, len(lebar) + 1)]
                ws.row_dimensions[r].height = 15 * max(1, *(-(-len(str(v or "")) // (w - 2)) for v, w in zip(isi, lebar))) + 4
                for jj in range(1, len(lebar) + 1):
                    c = ws.cell(r, jj)
                    c.alignment = Alignment(wrap_text=True, vertical="top")
                    if name == "Ringkasan" and str(isi[1])[:5] in warna:
                        c.fill = PatternFill("solid", fgColor=warna[str(isi[1])[:5]])
                if name == "Ringkasan":
                    ws.cell(r, 4).font = Font(bold=True)
                if name == "Cara_Menjelaskan":
                    ws.cell(r, 2).font = Font(bold=True)
    print(f"Tersimpan {a.out}: " + ", ".join(f"{k} ({len(v)} baris)" for k, v in sheets.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

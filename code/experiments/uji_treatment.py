"""Uji treatment: apakah aksi/dosis punya efek terukur (docs/PROMPT_UJI_TREATMENT_2026-11-14.md).

Langkah 1 (``--langkah 1``, data nyata saja, tanpa melatih model) -- event study di data 15 menit yang
sama dengan pipeline RLHF (``timevae_similar.load_cultures``, 13 kultur ``ml_loco.FOLDS``):

* Kejadian dosis (NaHCO3, molase, alga): bin 15 menit dgn dosis > 0; bin dosis yg berjarak <= 1 jam
  digabung jadi satu kejadian [s, e]. Perubahan state pada horizon h (1, 4, 24 jam):
      delta = rata2(x[e+h-3 .. e+h]) - rata2(x[s-4 .. s-1])     (rata2 1 jam sesudah vs 1 jam sebelum)
* Pembanding per kejadian: awal c dari kultur yg sama, |c - s| <= 3 hari, jam kalender selisih <= 1 jam,
  jendela [c-8, c+L+h] tanpa dosis apa pun (L = e - s) dan tidak bertumpuk dgn [s, e+h] kejadian ini.
  efek = delta_kejadian - median(delta_pembanding); z = efek / (1,4826 x MAD pembanding).
  Kejadian dgn < MIN_PEMBANDING pembanding dibuang (jumlahnya dilaporkan).
* Subset: ``semua`` dan ``bersih`` (tak ada dosis lain, jenis apa pun, di [s-8, s-1] dan [e+1, e+h], dan
  tak ada dosis jenis lain di [s, e]). NaHCO3 dan molase sering diberikan bersamaan (K6, K7, K10, K11).
* Bin tanpa data menit asli (< 8 menit tercatat, diisi interpolasi/ffill oleh DataPipeline) dan K4 sesudah
  2025-11-07 12:00 (nilai pengganti, CLAUDE.md) tidak boleh ada di jendela kejadian maupun pembanding.
* Fitur: pH, NH3, TSS, DO, COD + radiasi (placebo utk dosis; kontrol positif utk lampu).
  COD/DO/TDS/suhu air K1-K9 = interpolasi titik lab, BUKAN sinyal logger (kolom ``bukan_sinyal_logger``).
* Statistik per aksi x subset x generasi (K1-9, K10-16, K1-16) x fitur x horizon:
  - unit kultur (utama): median efek per kultur -> Wilcoxon + uji tanda lintas kultur, dua sisi;
  - unit kejadian (indikatif; kejadian satu kultur tidak independen): Wilcoxon atas efek kejadian;
  - per kultur: Wilcoxon atas efek kejadian di kultur itu.
  Holm: (a) keluarga ``primer`` = pasangan arah fisika (molase->COD naik, NaHCO3->pH naik, alga->TSS naik)
  x subset x generasi x horizon, (b) semua baris sekaligus (eksplorasi).
* Molase->COD: besaran harapan neraca massa per kejadian, (C_MOL - COD_sebelum) x v / (V + v) dgn
  C_MOL = 5000 mg/L dan V = 3000 mL (asumsi ``generative_baseline/src/hybrid_ode.py``).
* Aerasi & lampu: momen nyala<->mati (aerasi > 0,01 L/s, lampu PWM > 5 %), dihitung per kultur & arah;
  "bersih" = keadaan stabil >= 1 jam sebelum dan sesudah. Efeknya dihitung dgn cara yang sama (pembanding
  = jam kalender sama tanpa saklar & tanpa dosis), tetapi kesimpulan bergantung pada jumlahnya.

Gerbang (lulus jika minimal satu baris primer): median efek searah fisika DAN p_holm_primer (unit kultur,
Wilcoxon) < 0,05. Baris yg hanya signifikan di unit kejadian ditandai ``indikatif``.

Keluaran (menolak menulis bila sudah ada): outputs/uji_treatment_l1[_<tag>]_{kejadian,per_kultur,ringkasan,
saklar_jumlah,gerbang,
dosis_besar,dibuang}.csv + _log.txt. ``placebo`` = radiasi utk aksi dosis (seharusnya efek 0).

    python uji_treatment.py --langkah 1 [--tag X]

Langkah 2 (``--langkah 2``, 15 Nov 2026, ``uji_treatment_l2.py``): generator v5 dibangkitkan ulang dgn dosis
asli / dinolkan / digandakan (model ``outputs/scale2000_v5``, tanpa melatih) -> outputs/uji_treatment_l2[_<tag>]_
{kejadian,ringkasan,dosis_besar}.csv + _log.txt.

    python uji_treatment.py --langkah 2 [--seeds 0 1 2 3 4] [--tag X]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from evaluation.ml_loco import FOLDS, _holm
from models.timevae_similar import DATASET_PATH, load_cultures

DOSIS = ["nahco3_dose", "molasses_dose", "algae_dose"]
NAMA = {"nahco3_dose": "NaHCO3", "molasses_dose": "molase", "algae_dose": "alga",
        "aeration_level": "aerasi", "light_pwm": "lampu"}
FITUR = ["ph", "nh3", "tss", "do", "cod", "solar_radiation"]
BUKAN_LOGGER_K1_9 = {"cod", "do", "tds", "water_temp"}
HARAPAN = {("molasses_dose", "cod"): 1, ("nahco3_dose", "ph"): 1, ("algae_dose", "tss"): 1}
HORIZON = {1: 4, 4: 16, 24: 96}          # jam -> langkah 15 menit
GABUNG_LANGKAH = 4                       # bin dosis berjarak <= 1 jam = satu kejadian
JARAK_PEMBANDING = 288                   # +-3 hari
JAM_TOLERANSI_MENIT = 60
MIN_PEMBANDING = 3
MIN_MENIT_PER_BIN = 8
K4_BATAS = pd.Timestamp("2025-11-07 12:00")
C_MOL, V_ML = 5000.0, 3000.0
SAKLAR = {"aeration_level": 0.01, "light_pwm": 5.0}


def generasi(k: int) -> str:
    return "K1-9" if k <= 9 else "K10-16"


class Tee:
    def __init__(self, path, mode="w"):
        self.f, self.out = open(path, mode, encoding="utf-8"), sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def menit_per_bin() -> pd.DataFrame:
    raw = pd.read_csv(DATASET_PATH, usecols=["timestamp", "kultivasi"])
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
    raw = raw.dropna(subset=["timestamp"])
    raw["bin"] = raw["timestamp"].dt.floor("15min")
    return raw.groupby(["kultivasi", "bin"]).size().rename("n_menit").reset_index()


def siapkan(cultures: dict, nmenit: pd.DataFrame) -> dict:
    """Per kultur: DataFrame 15 menit + kolom ``valid`` (data asli) & ``menit_jam`` (jam kalender)."""
    out = {}
    for k in FOLDS:
        d = cultures[k].copy()
        m = nmenit[nmenit.kultivasi == k].set_index("bin")["n_menit"]
        d["n_menit"] = d["timestamp"].map(m).fillna(0).astype(int)
        d["valid"] = d["n_menit"] >= MIN_MENIT_PER_BIN
        if k == 4:
            d.loc[d["timestamp"] >= K4_BATAS, "valid"] = False
        d["menit_jam"] = d["timestamp"].dt.hour * 60 + d["timestamp"].dt.minute
        out[k] = d
    return out


def _r4(x: np.ndarray) -> np.ndarray:
    """r4[j] = rata2 x[j-3..j] (NaN utk j < 3)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    r = np.full(len(x), np.nan)
    r[3:] = (c[4:] - c[:-4]) / 4
    return r


def _bebas(mask: np.ndarray):
    """f(a, b) = True bila mask False di seluruh [a, b] (inklusif); di luar batas -> False."""
    c = np.concatenate([[0], np.cumsum(mask.astype(int))])
    n = len(mask)

    def f(a, b):
        a, b = np.asarray(a), np.asarray(b)
        ok = (a >= 0) & (b < n) & (a <= b)
        aa, bb = np.clip(a, 0, n - 1), np.clip(b, 0, n - 1)
        return ok & (c[bb + 1] - c[aa] == 0)
    return f


def kejadian_dosis(d: pd.DataFrame, aksi: str) -> list[tuple[int, int, float]]:
    idx = np.flatnonzero(d[aksi].to_numpy() > 0)
    ev = []
    for i in idx:
        if ev and i - ev[-1][1] <= GABUNG_LANGKAH:
            ev[-1][1] = i
        else:
            ev.append([i, i])
    v = d[aksi].to_numpy()
    return [(s, e, float(v[s:e + 1].sum())) for s, e in ev]


def kejadian_saklar(d: pd.DataFrame, aksi: str) -> list[dict]:
    on = d[aksi].to_numpy() > SAKLAR[aksi]
    rows = []
    for t in np.flatnonzero(on[1:] != on[:-1]) + 1:
        stabil = t >= 4 and t + 4 <= len(on) and (on[t - 4:t] == on[t - 1]).all() and (on[t:t + 4] == on[t]).all()
        rows.append({"t": int(t), "arah": "nyala" if on[t] else "mati", "stabil_1jam": bool(stabil)})
    return rows


# --------------------------------------------------------------------------- #
# Event study
# --------------------------------------------------------------------------- #
def efek_kejadian(d, k, aksi, events, larangan_pembanding, subset_bersih):
    """events: list (s, e, volume); subset_bersih(s, e, e+h) -> bool.
    larangan_pembanding = mask bin yg tak boleh ada di jendela pembanding (dosis/saklar)."""
    valid_ok = _bebas(~d["valid"].to_numpy())
    larang_ok = _bebas(larangan_pembanding)
    mj = d["menit_jam"].to_numpy()
    n = len(d)
    r4 = {f: _r4(d[f].to_numpy(float)) for f in FITUR}
    cod = d["cod"].to_numpy(float)
    rows, dibuang = [], []
    for s, e, vol in events:
        L = e - s
        for jam, h in HORIZON.items():
            end = e + h
            info = {"aksi": NAMA[aksi], "kultur": k, "generasi": generasi(k), "t_mulai": d["timestamp"].iloc[s],
                    "lama_bin": L + 1, "volume_ml": vol, "horizon_jam": jam}
            if s - 8 < 0 or end >= n or not valid_ok(s - 4, end):
                dibuang.append({**info, "alasan": "jendela keluar batas / data tidak asli"})
                continue
            bersih = bool(subset_bersih(s, e, end))
            c = np.arange(max(8, s - JARAK_PEMBANDING), min(n - L - h, s + JARAK_PEMBANDING + 1))
            dm = np.abs(mj[c] - mj[s])
            c = c[(np.minimum(dm, 1440 - dm) <= JAM_TOLERANSI_MENIT)]
            c = c[(c + L + h < s) | (c - 8 > end)]          # tak bertumpuk dgn [s, e+h]
            c = c[valid_ok(c - 4, c + L + h) & larang_ok(c - 8, c + L + h)]
            if len(c) < MIN_PEMBANDING:
                dibuang.append({**info, "alasan": f"pembanding < {MIN_PEMBANDING}"})
                continue
            harapan = (C_MOL - np.nanmean(cod[s - 4:s])) * vol / (V_ML + vol) if aksi == "molasses_dose" else np.nan
            for f in FITUR:
                de = r4[f][end] - r4[f][s - 1]
                dc = r4[f][c + L + h] - r4[f][c - 1]
                med = np.median(dc)
                mad = 1.4826 * np.median(np.abs(dc - med))
                rows.append({**info, "subset_bersih": bersih, "fitur": f, "n_pembanding": len(c),
                             "delta_kejadian": de, "delta_pembanding_median": med, "efek": de - med,
                             "z": (de - med) / mad if mad > 0 else np.nan,
                             "persentil": (np.sum(dc < de) + 0.5 * np.sum(dc == de)) / len(dc),
                             "harapan_neraca_massa": harapan if f == "cod" else np.nan})
    return rows, dibuang


def jalankan_dosis(data):
    rows, dibuang = [], []
    for k, d in data.items():
        dose = {a: d[a].to_numpy() > 0 for a in DOSIS}
        semua_dosis = np.any(list(dose.values()), axis=0)
        for aksi in DOSIS:
            lain = np.any([dose[a] for a in DOSIS if a != aksi], axis=0)
            semua_ok, lain_ok = _bebas(semua_dosis), _bebas(lain)

            def bersih(s, e, end):
                return semua_ok(s - 8, s - 1) and lain_ok(s, e) and (end == e or semua_ok(e + 1, end))
            r, b = efek_kejadian(d, k, aksi, kejadian_dosis(d, aksi), semua_dosis, bersih)
            rows += r
            dibuang += b
    return rows, dibuang


def jalankan_saklar(data):
    jumlah, rows, dibuang = [], [], []
    for k, d in data.items():
        dose = np.any([d[a].to_numpy() > 0 for a in DOSIS], axis=0)
        sak = {a: kejadian_saklar(d, a) for a in SAKLAR}
        tmask = {a: np.zeros(len(d), bool) for a in SAKLAR}
        for a, ev in sak.items():
            for x in ev:
                tmask[a][x["t"]] = True
        semua_ok = _bebas(dose | tmask["aeration_level"] | tmask["light_pwm"])
        for aksi, ev in sak.items():
            lain = [a for a in SAKLAR if a != aksi][0]
            bersama = {x["t"] for x in sak[lain]}
            for arah in ["nyala", "mati"]:
                sub = [x for x in ev if x["arah"] == arah]
                jumlah.append({"aksi": NAMA[aksi], "kultur": k, "generasi": generasi(k), "arah": arah,
                               "n_saklar": len(sub), "n_stabil_1jam": sum(x["stabil_1jam"] for x in sub),
                               "n_bersamaan_saklar_lain": sum(any(abs(x["t"] - t) <= 1 for t in bersama) for x in sub),
                               "persen_bin_nyala": 100 * float(np.mean(d[aksi].to_numpy() > SAKLAR[aksi]))})
                events = [(x["t"], x["t"], 0.0) for x in sub if x["stabil_1jam"]]

                def bersih(s, e, end):
                    return (semua_ok(s - 8, s - 1) and semua_ok(e + 1, end) and not dose[s]
                            and not tmask[lain][max(s - 1, 0):s + 2].any())
                r, b = efek_kejadian(d, k, aksi, events,
                                     dose | tmask["aeration_level"] | tmask["light_pwm"], bersih)
                for x in r + b:
                    x["aksi"] = f"{NAMA[aksi]}_{arah}"
                rows += r
                dibuang += b
    return jumlah, rows, dibuang


# --------------------------------------------------------------------------- #
# Ringkasan
# --------------------------------------------------------------------------- #
def _arah_harapan(aksi, fitur):
    for (a, f), v in HARAPAN.items():
        if NAMA[a] == aksi and f == fitur:
            return v
    if aksi == "lampu_mati" and fitur == "solar_radiation":
        return -1
    if aksi == "lampu_nyala" and fitur == "solar_radiation":
        return 1
    return 0


def _wil(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return wilcoxon(x).pvalue if len(x) > 1 and np.any(x != 0) else np.nan


def ringkas(kej: pd.DataFrame):
    per_k, rows = [], []
    gen_sets = {"K1-9": ["K1-9"], "K10-16": ["K10-16"], "K1-16": ["K1-9", "K10-16"]}
    for subset in ["semua", "bersih"]:
        ks = kej if subset == "semua" else kej[kej.subset_bersih]
        for (aksi, f, jam, k), g in ks.groupby(["aksi", "fitur", "horizon_jam", "kultur"]):
            per_k.append({"aksi": aksi, "subset": subset, "fitur": f, "horizon_jam": jam, "kultur": k,
                          "generasi": generasi(k), "n_kejadian": len(g), "median_efek": g.efek.median(),
                          "median_z": g.z.median(), "rata2_persentil": g.persentil.mean(), "p_wilcoxon": _wil(g.efek),
                          "median_harapan_neraca_massa": g.harapan_neraca_massa.median()})
        pk = pd.DataFrame(per_k)
        pk = pk[pk.subset == subset]
        for gen, gl in gen_sets.items():
            for (aksi, f, jam), g in ks[ks.generasi.isin(gl)].groupby(["aksi", "fitur", "horizon_jam"]):
                kk = pk[(pk.aksi == aksi) & (pk.fitur == f) & (pk.horizon_jam == jam) & pk.generasi.isin(gl)]
                med_k = kk.median_efek.to_numpy()
                npos, nneg = int((med_k > 0).sum()), int((med_k < 0).sum())
                arah = _arah_harapan(aksi, f)
                logger = "tidak" if f not in BUKAN_LOGGER_K1_9 else {"K1-9": "ya", "K10-16": "tidak", "K1-16": "sebagian"}[gen]
                rows.append({
                    "aksi": aksi, "subset": subset, "generasi": gen, "fitur": f, "horizon_jam": jam,
                    "arah_fisika": {1: "naik", -1: "turun", 0: "-"}[arah], "primer": (arah != 0) and not aksi.startswith(("lampu", "aerasi")),
                    "bukan_sinyal_logger": logger,
                    "placebo": f == "solar_radiation" and aksi in ("NaHCO3", "molase", "alga"),
                    "n_kejadian": len(g), "n_kultur": len(kk),
                    "median_efek": g.efek.median(), "median_efek_per_kultur": np.median(med_k),
                    "median_z": g.z.median(), "rata2_persentil": g.persentil.mean(),
                    "n_kultur_efek_naik": npos, "n_kultur_efek_turun": nneg,
                    "p_wilcoxon_kultur": _wil(med_k),
                    "p_tanda_kultur": binomtest(npos, npos + nneg).pvalue if npos + nneg > 0 else np.nan,
                    "p_min_tercapai_kultur": 2 / 2 ** len(kk) if len(kk) else np.nan,
                    "p_wilcoxon_kejadian": _wil(g.efek),
                    "median_harapan_neraca_massa": g.harapan_neraca_massa.median(),
                    "median_delta_kejadian": g.delta_kejadian.median(),
                    "median_delta_pembanding": g.delta_pembanding_median.median(),
                })
    summ = pd.DataFrame(rows)
    for col_p, out in [("p_wilcoxon_kultur", "p_holm_kultur"), ("p_wilcoxon_kejadian", "p_holm_kejadian")]:
        summ[out] = np.nan
        ok = summ[col_p].notna()
        summ.loc[ok, out] = _holm(summ.loc[ok, col_p].to_numpy())
        summ[out + "_primer"] = np.nan
        okp = ok & summ.primer
        summ.loc[okp, out + "_primer"] = _holm(summ.loc[okp, col_p].to_numpy())
    pk = pd.DataFrame(per_k)
    pk["p_holm_dalam_kultur"] = np.nan
    ok = pk.p_wilcoxon.notna()
    pk.loc[ok, "p_holm_dalam_kultur"] = _holm(pk.loc[ok, "p_wilcoxon"].to_numpy())
    return pk, summ


def dosis_besar(kej: pd.DataFrame, batas: float = 20.0) -> pd.DataFrame:
    """Molase dgn harapan neraca massa COD >= batas mg/L: apakah lonjakan sebesar itu terlihat?"""
    m = kej[(kej.aksi == "molase") & (kej.fitur == "cod") & (kej.harapan_neraca_massa >= batas)]
    rows = []
    for (jam, gen), g in pd.concat([m.assign(gen=m.generasi), m.assign(gen="K1-16")]).groupby(["horizon_jam", "gen"]):
        rows.append({"horizon_jam": jam, "generasi": gen, "batas_harapan_mgL": batas, "n_kejadian": len(g),
                     "kultur": " ".join(str(k) for k in sorted(g.kultur.unique())),
                     "median_harapan": g.harapan_neraca_massa.median(), "median_efek": g.efek.median(),
                     "median_rasio_efek_harapan": (g.efek / g.harapan_neraca_massa).median(),
                     "median_z": g.z.median(),
                     "n_efek_min_separuh_harapan": int((g.efek >= 0.5 * g.harapan_neraca_massa).sum())})
    return pd.DataFrame(rows)


def gerbang(summ: pd.DataFrame) -> pd.DataFrame:
    g = summ[summ.primer].copy()
    tanda = np.where(g.arah_fisika == "naik", 1, -1)
    g["searah_fisika"] = np.sign(g.median_efek_per_kultur) == tanda
    g["lulus_kultur"] = g.searah_fisika & (g.p_holm_kultur_primer < 0.05)
    g["indikatif_kejadian"] = (np.sign(g.median_efek) == tanda) & (g.p_holm_kejadian_primer < 0.05) & ~g.lulus_kultur
    return g


def langkah2(args):
    import experiments.uji_treatment_l2 as l2
    import experiments.uji_treatment_l3 as l3
    pre = os.path.join("outputs", "uji_treatment_l2" + (f"_{args.tag}" if args.tag else ""))
    files = {x: f"{pre}_{x}.csv" for x in ["kejadian", "ringkasan", "dosis_besar", "sebelum_sesudah"]}
    ada = [p for p in files.values() if os.path.exists(p)]
    if ada:
        raise SystemExit(f"Menolak menimpa: {ada}. Pakai --tag lain.")
    sys.stdout = Tee(f"{pre}_log.txt", "a")
    print(f"=== langkah 2 {pd.Timestamp.now():%Y-%m-%d %H:%M} seeds={args.seeds} model_dir={l2.MODEL_DIR} "
          f"TIMEVAE_AKSI={os.environ.get('TIMEVAE_AKSI', 'v5')}")
    kej, kej_all = l2.jalankan(load_cultures(DATASET_PATH), pre, args.seeds, args.l1)
    summ, ss = l3.ringkas(kej), l2.sebelum_sesudah(kej_all)
    for key, df in [("kejadian", kej_all), ("ringkasan", summ), ("dosis_besar", l3.dosis_besar(kej)),
                    ("sebelum_sesudah", ss)]:
        df.to_csv(files[key], index=False)
    pd.set_option("display.width", 250)
    cols = ["latih", "skenario", "aksi", "generasi", "fitur", "horizon_jam", "n_kejadian", "n_kultur", "n_seed",
            "median_efek_model", "median_efek_nyata", "median_abs_z_model", "n_kultur_model_naik",
            "n_kultur_model_turun", "p_holm_model_kultur", "efek_palsu"]
    print("\n=== Primer (nol, K1-16) ===")
    prim = summ[(summ.skenario == "nol") & (summ.generasi == "K1-16") &
                (((summ.aksi == "molase") & (summ.fitur == "cod")) | ((summ.aksi == "NaHCO3") & (summ.fitur == "ph"))
                 | ((summ.aksi == "alga") & (summ.fitur == "tss")))]
    print(prim[cols + ["median_rasio_model_harapan"]].round(4).to_string(index=False))
    print("\n=== Efek palsu (jumlah baris) ===")
    print(summ.groupby(["latih", "skenario"]).efek_palsu.agg(["sum", "size"]).to_string())
    print("\n=== |efek| sebelum vs sesudah dosis (pasangan utama, nol) ===")
    print(ss[(ss.skenario == "nol") & ss.apply(lambda r: (r.aksi, r.fitur) in
             {("molase", "cod"), ("NaHCO3", "ph"), ("alga", "tss")}, axis=1)].round(4).to_string(index=False))
    return 0


def langkah3(args):
    import experiments.uji_treatment_l3 as l3
    pre = os.path.join("outputs", "uji_treatment_l3" + (f"_{args.tag}" if args.tag else ""))
    files = {x: f"{pre}_{x}.csv" for x in ["kejadian", "ringkasan", "rmse_per_fold", "rmse_ringkasan", "dosis_besar"]}
    if args.besar_saja:  # tambah dosis_besar dari kejadian.csv yang sudah ada, tanpa melatih ulang
        if os.path.exists(files["dosis_besar"]):
            raise SystemExit(f"Menolak menimpa: {files['dosis_besar']}")
        db = l3.dosis_besar(pd.read_csv(files["kejadian"]))
        db.to_csv(files["dosis_besar"], index=False)
        print(db[db.skenario == "nol"].round(4).to_string(index=False))
        return 0
    ada = [p for p in files.values() if os.path.exists(p)]
    if ada:
        raise SystemExit(f"Menolak menimpa: {ada}. Pakai --tag lain.")
    sys.stdout = Tee(f"{pre}_log.txt", "a")
    print(f"=== langkah 3 {pd.Timestamp.now():%Y-%m-%d %H:%M} gen={l3.GEN_BASE} folds_n={len(args.folds)} model={args.model} latih={args.latih} "
          f"seeds={args.seeds} folds={args.folds} pets_seed_penuh={args.pets_seed_penuh}")
    cultures = load_cultures(DATASET_PATH)
    kej, rm = l3.jalankan(cultures, pre, args.model, args.latih, args.seeds, args.folds, args.l1, args.pets_seed_penuh)
    summ, rs = l3.ringkas(kej), l3.ringkas_rmse(rm)
    for key, df in [("kejadian", kej), ("ringkasan", summ), ("rmse_per_fold", rm), ("rmse_ringkasan", rs),
                    ("dosis_besar", l3.dosis_besar(kej))]:
        df.to_csv(files[key], index=False)
    pd.set_option("display.width", 250)
    cols = ["model", "latih", "skenario", "aksi", "generasi", "fitur", "horizon_jam", "n_kejadian", "n_kultur",
            "median_efek_model", "median_efek_nyata", "median_abs_z_model", "median_abs_z_nyata",
            "n_kultur_model_naik", "n_kultur_model_turun", "p_holm_model_kultur", "efek_palsu"]
    print("\n=== Efek palsu (skenario nol) ===")
    print(summ[summ.efek_palsu][cols].round(4).to_string(index=False))
    print("\n=== Primer (nol, K1-16) ===")
    prim = summ[(summ.skenario == "nol") & (summ.generasi == "K1-16") &
                (((summ.aksi == "molase") & (summ.fitur == "cod")) | ((summ.aksi == "NaHCO3") & (summ.fitur == "ph"))
                 | ((summ.aksi == "alga") & (summ.fitur == "tss")))]
    print(prim[cols + ["median_rasio_model_harapan"]].round(4).to_string(index=False))
    print("\n=== RMSE satu langkah di jendela dosis vs tebakan nol ===")
    print(rs[rs.fitur.isin(["ph", "nh3", "tss", "do", "cod"])].round(4).to_string(index=False))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langkah", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--model", nargs="+", default=["LinearRegression", "RandomForest", "HistGradientBoosting"],
                    choices=["LinearRegression", "RandomForest", "HistGradientBoosting", "PETS"], help="langkah 3")
    ap.add_argument("--latih", nargs="+", default=["nyata", "nyata+v5"], choices=["nyata", "nyata+v5"], help="langkah 3")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="langkah 2/3: seed generator v5")
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS, help="langkah 3")
    ap.add_argument("--pets-seed-penuh", action="store_true",
                    help="langkah 3: PETS juga diulang per seed (seed latih = seed generator), utk nyata & nyata+v5")
    ap.add_argument("--besar-saja", action="store_true",
                    help="langkah 3: hanya tulis _dosis_besar.csv dari _kejadian.csv yang sudah ada")
    ap.add_argument("--l1", default=os.path.join("outputs", "uji_treatment_l1_kejadian.csv"), help="langkah 3")
    args = ap.parse_args(argv)
    if args.langkah == 2:
        return langkah2(args)
    if args.langkah == 3:
        return langkah3(args)
    pre =os.path.join("outputs", "uji_treatment_l1" + (f"_{args.tag}" if args.tag else ""))
    files = {x: f"{pre}_{x}.csv" for x in ["kejadian", "dibuang", "per_kultur", "ringkasan", "saklar_jumlah", "gerbang", "dosis_besar"]}
    ada = [p for p in list(files.values()) + [f"{pre}_log.txt"] if os.path.exists(p)]
    if ada:
        raise SystemExit(f"Menolak menimpa: {ada}. Pakai --tag lain.")
    sys.stdout = Tee(f"{pre}_log.txt")

    cultures = load_cultures(DATASET_PATH)
    assert sorted(cultures) == FOLDS, sorted(cultures)
    data = siapkan(cultures, menit_per_bin())
    for k, d in data.items():
        print(f"K{k}: {len(d)} bin, bin tanpa data asli {int((~d.valid).sum())}")

    r_dosis, b_dosis = jalankan_dosis(data)
    jumlah, r_sak, b_sak = jalankan_saklar(data)
    kej = pd.DataFrame(r_dosis + r_sak)
    dib = pd.DataFrame(b_dosis + b_sak)
    pk, summ = ringkas(kej)
    gt = gerbang(summ)
    sj = pd.DataFrame(jumlah)
    db = dosis_besar(kej)

    for key, df in [("kejadian", kej), ("dibuang", dib), ("per_kultur", pk), ("ringkasan", summ),
                    ("saklar_jumlah", sj), ("gerbang", gt), ("dosis_besar", db)]:
        df.to_csv(files[key], index=False)

    pd.set_option("display.width", 250)
    print("\n=== Jumlah kejadian dosis per kultur (horizon 1 jam, subset semua) ===")
    k1 = kej[(kej.fitur == "ph") & (kej.horizon_jam == 1) & ~kej.aksi.str.contains("_")]
    print(k1.groupby(["aksi", "kultur"]).agg(n=("efek", "size"), bersih=("subset_bersih", "sum"),
                                             vol_median=("volume_ml", "median")).unstack(0).fillna(0).to_string())
    print("\n=== Kejadian dibuang ===")
    print(dib.groupby(["aksi", "horizon_jam", "alasan"]).size().to_string())
    print("\n=== Saklar aerasi/lampu ===")
    print(sj.groupby(["aksi", "arah"])[["n_saklar", "n_stabil_1jam", "n_bersamaan_saklar_lain"]].sum().to_string())
    print("\n=== Molase dosis besar (harapan COD >= 20 mg/L) ===")
    print(db.round(3).to_string(index=False))
    print("\n=== Gerbang (baris primer) ===")
    cols = ["aksi", "subset", "generasi", "fitur", "horizon_jam", "n_kejadian", "n_kultur", "median_efek",
            "median_efek_per_kultur", "median_harapan_neraca_massa", "n_kultur_efek_naik", "n_kultur_efek_turun",
            "p_wilcoxon_kultur", "p_holm_kultur_primer", "p_holm_kejadian_primer", "lulus_kultur", "indikatif_kejadian"]
    print(gt[cols].round(4).to_string(index=False))
    print(f"\nGERBANG: {'LULUS' if gt.lulus_kultur.any() else 'GAGAL'} "
          f"({int(gt.lulus_kultur.sum())} baris lulus unit kultur, {int(gt.indikatif_kejadian.sum())} indikatif unit kejadian)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

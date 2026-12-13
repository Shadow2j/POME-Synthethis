"""Efek lampu & aerasi di data nyata dan sintetis (4 Des 2026).

Latar: analisis pola dosis (26-29 Nov) hanya mencakup NaHCO3, molase, alga. Analisis saklar lama
(analisis_sebab_treatment.py, 17 Nov) memakai semua saklar per menit, termasuk kedipan. Cek 4 Des (data per menit):
- Tidak ada cahaya matahari: `1_irradiance(W/m2)` (= solar_radiation di pipeline) & lux datar sepanjang hari, ikut lampu
  -> sensor cahaya lampu di dalam ruang. Variasi cahaya hanya dari lampu (mati / level PWM).
- "Aerator/lampu mati" K6-K8, K10, K12, K16 (dan sebagian K9) = kedipan 1-2 menit tiap 23:00 (logger), bukan perlakuan.
- Perlakuan sungguhan: lampu + aerator mati 6 j (00-06) / 12 j (18-06) di K1, K4, K5; aerator saja mati di K1 & K9
  (23 & 52 j); lampu saja mati di K1; perubahan level PWM (mis. 100 -> 69 %) di K6-K16.

Langkah:
1. Inventaris (data per menit, `DATASET_PATH`): episode mati = rentang aerator mati ATAU lampu mati (aerator <= 0,005 L/s,
   lampu <= 5 % PWM). Kelas: gelap + aerator mati (keduanya mati >= 90 % waktu episode), aerator saja (lampu mati <= 10 %),
   lampu saja (aerator mati <= 10 %), campuran; < 60 menit = kedipan (tidak dianalisis). Langkah PWM: level PWM (dibulatkan)
   yg bertahan >= 60 menit, berganti ke level lain (|beda| >= 5, lampu tetap nyala) dlm <= 60 menit.
2. Ukuran per kejadian (data 15 menit pipeline, `siapkan_data`, bin tidak valid dibuang):
   - episode mati, panjang jendela L = min(6 j, lama episode): ABA
       efek_laju  = laju(selama mati, L jam pertama) - rata2(laju L jam sebelum, laju L jam sesudah nyala lagi)
       efek_level = rata2 jam terakhir jendela mati - rata2 1 jam sebelum mati
   - langkah PWM, L = min(3 j, lama level sebelum, lama level sesudah):
       efek_laju  = laju(L jam sesudah) - laju(L jam sebelum); efek_level = rata2 jam ke-L sesudah - rata2 1 jam sebelum
   laju = kemiringan garis lurus (satuan fitur per jam), butuh >= 80 % bin valid. Jendela yg memuat dosis (aksi mana pun)
   atau episode/langkah lain dibuang (jendela 'sesudah' saja yg kena -> efek_laju memakai jendela sebelum saja, dicatat).
3. Placebo: rumus sama pada waktu tanpa lampu/aerator mati, tanpa langkah PWM & tanpa dosis, jam kalender mulai sama
   (+-60 menit), L sama. Placebo dari kultur sendiri bila >= 8, selain itu dari semua kultur segenerasi (K1-9 / K10-16).
   z = (efek - median placebo) / (1,4826 MAD placebo).
4. Ringkasan per kelas x fitur x ukuran: median z, % kejadian searah harapan fisika, jumlah kultur searah, Wilcoxon z
   antar kejadian (kejadian dlm 1 kultur tidak bebas -> indikatif) + Holm per kelas x ukuran. 'ada efek' = Holm < 0,05,
   |median z| >= 0,25 dan >= 2 kultur searah (kelas dgn 1 kultur: cukup Holm & |z|).
5. Sintetis: kejadian & jadwal aksi sama (aksi sintetis = salinan nyata), state diganti v5k5 (`scale2000_v5k5_dimuat`)
   dan v8 (`scale2000_v8`), ronde v0 model m0-m4 (= 5 replikat, sama dgn analisis pola dosis). Placebo dari sintetis
   sendiri. Banding: tanda & besar median efek replikat vs nyata.
Catatan sinyal: COD, DO, TDS & suhu air K1-K9 mengikuti interpolasi lab harian (bukan logger), jadi laju jam-an di K1-9
tidak bisa jadi bukti; pH, NH3, irradiance, TSS = logger. Kelas gelap/aerator/lampu saja hanya ada di K1-9.

Keluaran (menolak menimpa): outputs/lampu_aerasi_2026-12-04_<lembar>.csv + outputs/excels/lampu_aerasi_2026-12-04.xlsx
    python analisis_lampu_aerasi.py [--tanpa-sintetis]
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import durasi_tss_do_ph as D
from analisis_pola_treatment import bin_dosis, siapkan_data
from jalur_excel import jalur_excel
from ml_loco import _holm
from timevae_similar import DATASET_PATH

PRE = os.path.join("outputs", "lampu_aerasi_2026-12-04")
FITUR = ["solar_radiation", "ph", "do", "nh3", "tss", "cod", "tds", "water_temp"]
NAMA_F = {"solar_radiation": "irradiance (sensor cahaya)", "ph": "pH", "do": "DO", "nh3": "NH3", "tss": "TSS",
          "cod": "COD", "tds": "TDS", "water_temp": "suhu air"}
SATUAN = {"solar_radiation": "W/m2", "ph": "unit", "do": "mg/L", "nh3": "mg/L", "tss": "mg/L", "cod": "mg/L",
          "tds": "ppm", "water_temp": "C"}
LOGGER_K1_9 = {"solar_radiation", "ph", "nh3", "tss"}
SINT = {"v5k5": os.path.join("outputs", "scale2000_v5k5_dimuat"), "v8": os.path.join("outputs", "scale2000_v8")}
MODEL = range(5)
AER_MATI, LAMPU_MATI = 0.005, 5.0
MIN_EPISODE, MIN_LEVEL, BEDA_PWM = 60, 60, 5
L_MATI, L_PWM = 6, 3                    # jam
TOL_JAM, MIN_PLACEBO, MIN_VALID = 60, 8, 0.8
AMBANG_Z = 0.25
# arah harapan fisika (laju): gelap/lampu mati -> fotosintesis berhenti: pH & DO turun, serapan NH3 berhenti (laju naik),
# irradiance turun; aerator mati -> transfer O2 & stripping NH3 berkurang: DO turun, NH3 naik. PWM naik = kebalikan gelap.
HARAP = {"gelap + aerator mati": {"solar_radiation": -1, "ph": -1, "do": -1, "nh3": 1},
         "lampu saja": {"solar_radiation": -1, "ph": -1, "do": -1, "nh3": 1},
         "aerator saja": {"do": -1, "nh3": 1},
         "PWM naik": {"solar_radiation": 1, "ph": 1, "do": 1, "nh3": -1},
         "PWM turun": {"solar_radiation": -1, "ph": -1, "do": -1, "nh3": 1}}


def gen(k):
    return "K1-9" if k <= 9 else "K10-16"


# ---------------------------------------------------------------- 1. inventaris (data per menit)
def _runs(mask):
    """-> list (awal, akhir_eksklusif) rentang True berurutan."""
    m = np.concatenate([[0], mask.astype(int), [0]])
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def inventaris(kultur):
    m = pd.read_csv(DATASET_PATH, usecols=["timestamp", "kultivasi", "Aerator_RU (L/s)", "Lampu (PWM%)"])
    m["timestamp"] = pd.to_datetime(m.timestamp)
    ep, st = [], []
    for k, g in m[m.kultivasi.isin(kultur)].groupby("kultivasi"):
        g = g.sort_values("timestamp").reset_index(drop=True)
        t = g.timestamp.to_numpy()
        aer = g["Aerator_RU (L/s)"].fillna(np.inf).to_numpy() <= AER_MATI
        lam = g["Lampu (PWM%)"].fillna(np.inf).to_numpy() <= LAMPU_MATI
        for a, b in _runs(aer | lam):
            ujung = t[b] if b < len(t) else t[-1]
            dur = (ujung - t[a]) / np.timedelta64(1, "m")
            fa, fl = aer[a:b].mean(), lam[a:b].mean()
            if dur < MIN_EPISODE:
                kelas = "kedipan < 1 jam"
            elif fa >= 0.9 and fl >= 0.9:
                kelas = "gelap + aerator mati"
            elif fa >= 0.9 and fl <= 0.1:
                kelas = "aerator saja"
            elif fl >= 0.9 and fa <= 0.1:
                kelas = "lampu saja"
            else:
                kelas = "campuran"
            ep.append({"kultur": int(k), "jenis": "mati", "kelas": kelas, "mulai": pd.Timestamp(t[a]),
                       "selesai": pd.Timestamp(ujung), "lama_menit": dur, "pct_aerator_mati": round(100 * fa),
                       "pct_lampu_mati": round(100 * fl), "jam_mulai": pd.Timestamp(t[a]).hour})
        # langkah PWM: run level konstan >= MIN_LEVEL menit saat lampu nyala
        lv = np.round(g["Lampu (PWM%)"].to_numpy(float))
        runs = []
        batas = np.flatnonzero(np.r_[True, lv[1:] != lv[:-1]])
        for i, a in enumerate(batas):
            b = batas[i + 1] if i + 1 < len(batas) else len(lv)
            ujung = t[b] if b < len(t) else t[-1]
            dur = (ujung - t[a]) / np.timedelta64(1, "m")
            if dur >= MIN_LEVEL and lv[a] > LAMPU_MATI:
                runs.append((t[a], ujung, lv[a], dur))
        for (a0, a1, l0, d0), (b0, b1, l1, d1) in zip(runs[:-1], runs[1:]):
            if abs(l1 - l0) >= BEDA_PWM and (b0 - a1) / np.timedelta64(1, "m") <= 60:
                st.append({"kultur": int(k), "jenis": "PWM", "kelas": "PWM naik" if l1 > l0 else "PWM turun",
                           "mulai": pd.Timestamp(b0), "selesai": pd.Timestamp(b1), "lama_menit": d1,
                           "pwm_sebelum": l0, "pwm_sesudah": l1, "lama_sebelum_menit": d0,
                           "jam_mulai": pd.Timestamp(b0).hour})
    return pd.concat([pd.DataFrame(ep), pd.DataFrame(st)], ignore_index=True)


# ---------------------------------------------------------------- 2-3. ukuran per kejadian + placebo
class Kultur:
    def __init__(self, d, episode_k):
        self.d, self.n = d, len(d)
        self.t = d.timestamp.to_numpy()
        self.valid = d["valid"].to_numpy(bool)
        aksi_lain = (d.aeration_level.to_numpy() <= AER_MATI) | (d.light_pwm.to_numpy() <= LAMPU_MATI)
        lv = np.round(d.light_pwm.to_numpy(float))
        lompat = np.r_[False, np.abs(np.diff(lv)) >= BEDA_PWM]
        self.cs_g = np.r_[0, np.cumsum(bin_dosis(d) | aksi_lain | lompat)]   # placebo: tanpa dosis/mati/langkah PWM
        self.cs_d = np.r_[0, np.cumsum(bin_dosis(d) | aksi_lain)]            # jendela kejadian: tanpa dosis/mati lain
        self.cs_dosis = np.r_[0, np.cumsum(bin_dosis(d))]
        self.mj = d["menit_jam"].to_numpy()

    def awal(self, ts):
        """indeks bin pertama yg mulai >= ts (bin 15 menit diberi label tepi kiri)."""
        return int(np.searchsorted(self.t, np.datetime64(ts), side="left"))

    def akhir(self, ts):
        """indeks eksklusif: bin yg selesai <= ts (t_bin + 15 mnt <= ts)."""
        return int(np.searchsorted(self.t, np.datetime64(pd.Timestamp(ts) - pd.Timedelta(minutes=15)), side="right"))

    def bersih(self, cs, a, b):
        a, b = max(a, 0), min(b, self.n)
        return a < b and cs[b] - cs[a] == 0

    def laju(self, x, a, b):
        if a < 0 or b > self.n or b - a < 4:
            return np.nan
        y, v = x[a:b], self.valid[a:b] & ~np.isnan(x[a:b])
        if v.mean() < MIN_VALID:
            return np.nan
        return np.polyfit(np.arange(a, b)[v] / 4.0, y[v], 1)[0]

    def rata(self, x, a, b):
        if a < 0 or b > self.n:
            return np.nan
        v = self.valid[a:b] & ~np.isnan(x[a:b])
        return np.nan if v.mean() < MIN_VALID else x[a:b][v].mean()

    def ukur_mati(self, x, s, L, e=None, sf=None):
        """ABA: s = bin pertama mati, sf = akhir eksklusif jendela sebelum, e = bin pertama nyala lagi
        (placebo: sf = s, e = s + L)."""
        e = s + L if e is None else e
        sf = s if sf is None else sf
        lo = self.laju(x, s, s + L)
        lb = self.laju(x, sf - L, sf)
        la = self.laju(x, e, e + L)
        ref = np.nanmean([lb, la]) if not (np.isnan(lb) and np.isnan(la)) else np.nan
        return lo - ref, self.rata(x, s + L - 4, s + L) - self.rata(x, sf - 4, sf)

    def ukur_pwm(self, x, s, L, sf=None):
        sf = s if sf is None else sf
        return self.laju(x, s, s + L) - self.laju(x, sf - L, sf), self.rata(x, s + L - 4, s + L) - self.rata(x, sf - 4, sf)


def kejadian_kultur(K, ep_k, x_dict, k):
    """Ukuran nyata/sintetis utk semua episode & langkah PWM 1 kultur."""
    rows = []
    for r in ep_k.itertuples():
        if r.kelas in ("kedipan < 1 jam", "campuran"):
            continue
        s = K.awal(r.mulai)                      # bin pertama sepenuhnya sesudah mulai
        sf = K.akhir(r.mulai)                    # jendela sebelum berakhir di bin yg selesai <= mulai
        if s >= K.n:
            continue
        if r.jenis == "mati":
            e = K.awal(r.selesai)                # bin pertama sepenuhnya nyala lagi
            L = (min(L_MATI * 4, K.akhir(r.selesai) - s) // 4) * 4
            if L < 4:
                continue
            ok_b = K.bersih(K.cs_d, sf - L, sf)
            ok_a = e + L <= K.n and K.bersih(K.cs_d, e, e + L)
            ok_o = K.bersih(K.cs_dosis, s, s + L)
            if not ok_o or not (ok_b or ok_a):
                rows.append({"kultur": k, "kelas": r.kelas, "mulai": r.mulai, "L_jam": L / 4, "dipakai": False,
                             "alasan": "dosis/episode lain di jendela"})
                continue
            for f, x in x_dict.items():
                xb = x.copy()
                if not ok_b:
                    xb[max(sf - L, 0):sf] = np.nan
                if not ok_a:
                    xb[e:e + L] = np.nan
                el, ev = K.ukur_mati(xb, s, L, e, sf)
                rows.append({"kultur": k, "kelas": r.kelas, "mulai": r.mulai, "jam_mulai": r.jam_mulai, "L_jam": L / 4,
                             "lama_jam": r.lama_menit / 60, "dipakai": True,
                             "alasan": "" if ok_b and ok_a else ("tanpa jendela sesudah" if ok_b else "tanpa jendela sebelum"),
                             "fitur": f, "efek_laju": el, "efek_level": ev})
        else:
            L = int(min(L_PWM * 4, r.lama_menit // 15, r.lama_sebelum_menit // 15))
            if L < 4:
                continue
            if not (K.bersih(K.cs_d, sf - L, s + L)):
                rows.append({"kultur": k, "kelas": r.kelas, "mulai": r.mulai, "L_jam": L / 4, "dipakai": False,
                             "alasan": "dosis di jendela"})
                continue
            for f, x in x_dict.items():
                el, ev = K.ukur_pwm(x, s, L, sf)
                rows.append({"kultur": k, "kelas": r.kelas, "mulai": r.mulai, "jam_mulai": r.jam_mulai, "L_jam": L / 4,
                             "lama_jam": r.lama_menit / 60, "dipakai": True, "alasan": "",
                             "pwm_sebelum": r.pwm_sebelum, "pwm_sesudah": r.pwm_sesudah,
                             "fitur": f, "efek_laju": el, "efek_level": ev})
    return rows


def placebo(Ks, x_all, kultur_k, jenis, jam, menit_mulai, L):
    """Ukuran placebo di kultur_k (list kultur pool) pada jam kalender sama +-TOL_JAM."""
    out = []
    for k in kultur_k:
        K, xd = Ks[k], x_all[k]
        dm = np.abs(K.mj - (jam * 60 + menit_mulai))
        cand = np.flatnonzero(np.minimum(dm, 1440 - dm) <= TOL_JAM)
        cand = cand[::4] if len(cand) else cand          # 1 per jam kalender per hari cukup
        for c in cand:
            a, b = c - L, c + (2 * L if jenis == "mati" else L)
            if a < 0 or b > K.n or not K.bersih(K.cs_g, a, b):
                continue
            for f, x in xd.items():
                el, ev = K.ukur_mati(x, c, L) if jenis == "mati" else K.ukur_pwm(x, c, L)
                out.append({"kultur_pl": k, "c": c, "fitur": f, "efek_laju": el, "efek_level": ev})
    return pd.DataFrame(out)


def analisis(data, ep, label):
    Ks = {k: Kultur(d, ep[ep.kultur == k]) for k, d in data.items()}
    x_all = {k: {f: np.where(d["valid"].to_numpy(bool), d[f].to_numpy(float), np.nan) for f in FITUR}
             for k, d in data.items()}
    rows = []
    for k, K in Ks.items():
        rows += kejadian_kultur(K, ep[ep.kultur == k].reset_index(drop=True), x_all[k], k)
    kj = pd.DataFrame(rows)
    pakai = kj[kj.dipakai].copy()
    cache, z_l, z_v, sumber = {}, [], [], []
    for r in pakai.itertuples():
        jenis = "PWM" if r.kelas.startswith("PWM") else "mati"
        mm = pd.Timestamp(r.mulai)
        key = (r.kultur, jenis, mm.hour, mm.minute, int(r.L_jam * 4))
        if key not in cache:
            p = placebo(Ks, x_all, [r.kultur], jenis, mm.hour, mm.minute, int(r.L_jam * 4))
            src = "kultur sendiri"
            if p.empty or p.c.nunique() < MIN_PLACEBO:
                pool = [k for k in Ks if gen(k) == gen(r.kultur)]
                p = placebo(Ks, x_all, pool, jenis, mm.hour, mm.minute, int(r.L_jam * 4))
                src = f"pool {gen(r.kultur)}"
            st = {}
            for f, g in (p.groupby("fitur") if not p.empty else []):
                st[f] = {u: (np.nanmedian(g[u]), 1.4826 * np.nanmedian(np.abs(g[u] - np.nanmedian(g[u]))),
                             int(g[u].notna().sum())) for u in ("efek_laju", "efek_level")}
            cache[key] = (st, src)
        st, src = cache[key]
        s = st.get(r.fitur)
        for u, lst in (("efek_laju", z_l), ("efek_level", z_v)):
            if s is None or s[u][2] < MIN_PLACEBO or not s[u][1] > 1e-6:   # sebaran placebo ~0 -> z tak terdefinisi
                lst.append(np.nan)
            else:
                lst.append((getattr(r, u) - s[u][0]) / s[u][1])
        sumber.append(f"{src} (n={s['efek_laju'][2] if s else 0})")
    pakai["z_laju"], pakai["z_level"], pakai["placebo"] = z_l, z_v, sumber
    pakai["sumber"] = label
    return kj, pakai


def ringkas(pakai):
    rows = []
    for (src, kelas, f), g in pakai.groupby(["sumber", "kelas", "fitur"]):
        arah = HARAP.get(kelas, {}).get(f, 0)
        for u, zc in (("laju", "z_laju"), ("level", "z_level")):
            gg = g.dropna(subset=[zc])
            if gg.empty:
                continue
            z = gg[zc].to_numpy()
            pk = gg.groupby("kultur")[zc].median()
            p = wilcoxon(z).pvalue if len(z) >= 5 and np.any(z != 0) else np.nan
            mz = float(np.median(z))
            rows.append({"sumber": src, "kelas": kelas, "fitur": f, "ukuran": u, "arah_harapan": arah,
                         "n_kejadian": len(gg), "n_kultur": gg.kultur.nunique(),
                         "kultur": ", ".join(f"K{k}" for k in sorted(gg.kultur.unique())),
                         f"median_efek_{u}": float(np.median(gg[f"efek_{u}"])), "satuan": SATUAN[f] + ("/jam" if u == "laju" else ""),
                         "median_z": mz, "pct_searah_harapan": 100 * np.mean(np.sign(z) == arah) if arah else np.nan,
                         "n_kultur_tanda_sama": int((np.sign(pk) == np.sign(mz)).sum()),
                         "median_z_per_kultur": "; ".join(f"K{k} {v:+.2f}" for k, v in pk.items()), "p_wilcoxon": p,
                         "sinyal_K1_9": "logger" if f in LOGGER_K1_9 else "interpolasi lab (K1-9)"})
    R = pd.DataFrame(rows)
    R["p_holm"] = np.nan
    for _, g in R.groupby(["sumber", "kelas", "ukuran"]):
        ok = g.p_wilcoxon.notna()
        if ok.any():
            R.loc[g.index[ok], "p_holm"] = _holm(g.p_wilcoxon[ok].to_numpy())
    syarat_kultur = (R.n_kultur_tanda_sama >= 2) | (R.n_kultur == 1)
    R["status"] = np.where((R.p_holm < 0.05) & (R.median_z.abs() >= AMBANG_Z) & syarat_kultur, "ada efek", "tidak terbukti")
    R["searah_harapan"] = np.where(R.arah_harapan == 0, "-", np.where(np.sign(R.median_z) == R.arah_harapan, "ya", "tidak"))
    R["median_efek"] = R.median_efek_laju.fillna(R.median_efek_level)
    return R.drop(columns=["median_efek_laju", "median_efek_level"])


def banding(Rn, Rs):
    """Nyata vs replikat sintetis per kelas x fitur x ukuran."""
    rows = []
    kunci = ["kelas", "fitur", "ukuran"]
    for key, g in Rn.groupby(kunci):
        n = g.iloc[0]
        r = dict(zip(kunci, key), nyata_median_z=n.median_z, nyata_median_efek=n.median_efek, nyata_status=n.status,
                 satuan=n.satuan, n_kejadian=n.n_kejadian, kultur=n.kultur)
        for v in SINT:
            s = Rs[(Rs.versi == v) & (Rs.kelas == key[0]) & (Rs.fitur == key[1]) & (Rs.ukuran == key[2])]
            if s.empty:
                continue
            r[f"{v}_median_z"] = s.median_z.median()
            r[f"{v}_median_efek"] = s.median_efek.median()
            r[f"{v}_replikat_tanda_sama_nyata"] = int((np.sign(s.median_z) == np.sign(n.median_z)).sum())
            r[f"{v}_replikat_ada_efek"] = int((s.status == "ada efek").sum())
            r[f"{v}_n_replikat"] = len(s)
        rows.append(r)
    return pd.DataFrame(rows)


def temuan(inv, Rn, B):
    T = []
    ik = inv[inv.jenis == "mati"].groupby("kelas").agg(n=("kultur", "size"),
                                                      kultur=("kultur", lambda s: ", ".join(f"K{k}" for k in sorted(set(s)))),
                                                      jam=("jam_mulai", lambda s: ", ".join(map(str, sorted(set(s))))),
                                                      lama=("lama_menit", "median"))
    for kelas, r in ik.iterrows():
        T.append((f"Inventaris: {kelas}", f"{r.n} episode di {r.kultur}; jam mulai {r.jam}; median lama {r.lama:.0f} menit"))
    ip = inv[inv.jenis == "PWM"].groupby("kelas").agg(n=("kultur", "size"),
                                                     kultur=("kultur", lambda s: ", ".join(f"K{k}" for k in sorted(set(s)))))
    for kelas, r in ip.iterrows():
        T.append((f"Inventaris: {kelas}", f"{r.n} langkah level lampu di {r.kultur}"))
    for r in Rn[(Rn.ukuran == "laju") & Rn.fitur.isin(["solar_radiation", "ph", "do", "nh3"])].itertuples():
        b = B[(B.kelas == r.kelas) & (B.fitur == r.fitur) & (B.ukuran == "laju")] if len(B) else B
        sint = ""
        if len(b):
            b = b.iloc[0]
            sint = "; sintetis median z " + ", ".join(
                f"{v} {b.get(f'{v}_median_z', np.nan):+.2f} ({int(b.get(f'{v}_replikat_tanda_sama_nyata', 0))}/"
                f"{int(b.get(f'{v}_n_replikat', 0))} replikat searah nyata)" for v in SINT if f"{v}_median_z" in b)
        T.append((f"{r.kelas} -> laju {NAMA_F[r.fitur]}",
                  f"{r.n_kejadian} kejadian, {r.kultur}; median efek {r.median_efek:+.3g} {r.satuan}, median z {r.median_z:+.2f}, "
                  f"searah harapan {r.searah_harapan}, p Holm {r.p_holm:.3g} -> {r.status}{sint}"))
    return pd.DataFrame(T, columns=["topik", "temuan (dihitung skrip)"])


PENJELASAN = [
    ("Tujuan", "Mengecek efek lampu & aerasi (aksi non-dosis) pada kualitas air, di data nyata dan sintetis v5k5/v8."),
    ("Cahaya", "Tidak ada cahaya matahari di data: irradiance (kolom solar_radiation) & lux datar sepanjang hari dan ikut "
               "lampu -> sensor cahaya lampu. Variasi cahaya = lampu mati atau level PWM berubah."),
    ("Kedipan", "Aerator/lampu 'mati' 1-2 menit tiap 23:00 (K6-K8, K10, K12, K16, sebagian K9) = artefak logger, tidak "
                "dianalisis (lembar Inventaris, kelas 'kedipan < 1 jam')."),
    ("Kelas", "gelap + aerator mati: keduanya mati (K1, K4, K5; 6 j mulai 00:00 atau 12 j mulai 18:00). aerator saja / "
              "lampu saja: satu mati, satu nyala (K1, K9). PWM naik/turun: level lampu berubah >= 5 poin & bertahan >= 1 j."),
    ("efek_laju", "Episode mati: laju selama mati (L jam pertama) - rata2 laju L jam sebelum & L jam sesudah nyala (ABA). "
                  "PWM: laju L jam sesudah - laju L jam sebelum. Satuan fitur per jam."),
    ("efek_level", "Rata2 jam terakhir jendela - rata2 1 jam sebelum. Satuan fitur."),
    ("z", "(efek - median placebo) / (1,4826 MAD placebo). Placebo = rumus sama di waktu tanpa lampu/aerator mati, tanpa "
          "langkah PWM & tanpa dosis, jam kalender mulai sama (+-60 mnt), L sama; dari kultur sendiri bila >= 8, kalau "
          "tidak dari kultur segenerasi."),
    ("Status", "'ada efek' = Holm < 0,05 (Wilcoxon z antar kejadian, per kelas x ukuran), |median z| >= 0,25, dan >= 2 "
               "kultur bertanda sama (atau kelas hanya 1 kultur). Kejadian dlm 1 kultur tidak saling bebas -> indikatif."),
    ("Harapan fisika", "Gelap/lampu mati/PWM turun: irradiance turun, pH & DO turun (fotosintesis berhenti), NH3 laju naik "
                       "(serapan berhenti). Aerator mati: DO turun, NH3 naik (stripping berkurang)."),
    ("Sinyal", "COD, DO, TDS, suhu air K1-K9 = interpolasi lab harian -> laju jam-an di K1-9 bukan bukti. Kelas mati hanya ada "
               "di K1-9, jadi untuk episode mati hanya pH, NH3, TSS, irradiance yang bisa dinilai."),
    ("Sintetis", "Aksi sintetis = salinan nyata, jadi kejadiannya sama; state diganti v5k5 (scale2000_v5k5_dimuat) / v8 "
                 "(scale2000_v8), ronde v0 model m0-m4 = 5 replikat. Placebo dari sintetis sendiri."),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tanpa-sintetis", action="store_true")
    ap.add_argument("--pre", default=PRE, help="awalan keluaran (uji coba: arahkan ke folder lain)")
    a = ap.parse_args(argv)
    pre = a.pre
    xl = jalur_excel(f"{pre}.xlsx")
    if os.path.exists(xl):
        raise SystemExit(f"Menolak menimpa {xl}")
    data = siapkan_data()
    inv = inventaris(list(data))
    print(inv.groupby(["jenis", "kelas"]).size().to_string(), flush=True)
    kj, pk = analisis(data, inv, "nyata")
    Rn = ringkas(pk)
    print(Rn[Rn.ukuran == "laju"][["kelas", "fitur", "n_kejadian", "median_z", "p_holm", "status"]].to_string(), flush=True)
    Rs_all, ks_all = [], []
    if not a.tanpa_sintetis:
        for v, sd in SINT.items():
            for m in MODEL:
                _, ps = analisis(D.ganti_sintetis(data, sd, m, "v0"), inv, f"{v}_m{m}")
                ks_all.append(ps.assign(versi=v, model=m))
                Rs_all.append(ringkas(ps).assign(versi=v, model=m))
    Rs = pd.concat(Rs_all, ignore_index=True) if Rs_all else pd.DataFrame(columns=["versi"])
    B = banding(Rn, Rs) if Rs_all else pd.DataFrame()
    T = temuan(inv, Rn, B)
    lembar = {"Temuan": T, "Penjelasan": pd.DataFrame(PENJELASAN, columns=["istilah", "arti"]),
              "Inventaris": inv, "Kejadian_nyata": kj, "Ringkasan_nyata": Rn, "Banding_sintetis": B,
              "Ringkasan_sintetis": Rs}
    for n, df in lembar.items():
        p = f"{pre}_{n}.csv"
        if os.path.exists(p):
            raise SystemExit(f"Menolak menimpa {p}")
    for n, df in lembar.items():
        df.to_csv(f"{pre}_{n}.csv", index=False)
    if ks_all:
        pd.concat(ks_all, ignore_index=True).to_csv(f"{pre}_Kejadian_sintetis.csv", index=False)
    with pd.ExcelWriter(xl) as w:
        for n, df in lembar.items():
            df.to_excel(w, sheet_name=n, index=False)
    print(T.to_string(), flush=True)
    print("->", xl)
    return 0


if __name__ == "__main__":
    sys.exit(main())

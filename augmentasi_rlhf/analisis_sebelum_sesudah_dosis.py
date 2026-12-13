"""Efek dosis dgn pembanding yg tidak tercemar dosis yg diuji + lama efek + data bersih (26 Nov 2026).

Menjawab saran pembimbing (lihat beda sebelum/sesudah dosis, jangan cuma 1 hari) dan kelemahan
``analisis_pola_treatment.py``: pembanding di sana diambil dari +-3 hari, jadi hari SESUDAH dosis (yg mungkin masih
membawa sisa efek) ikut jadi pembanding.

Notasi: data 15 menit; x = rata2 1 jam (r4) per fitur, NaN di bin tidak valid. Kejadian dosis [s, e] (bin dosis
berjarak <= 1 jam digabung). t0 = s - 1 (bin terakhir sebelum dosis). Delta(H) = x[t0 + 4H] - x[t0].

Cara 1 (pembanding hari sebelum dosis): efek(H) = Delta_kejadian(H) - median Delta_pembanding(H). Pembanding c0 = jam
kalender sama (+-1 jam) dalam 7 hari SEBELUM dosis, dgn seluruh jendela [c0 - 1 jam, c0 + H] bebas dosis apa pun dan
selesai sebelum dosis yg diuji dimulai (minus 1 jam). Minimal 2 pembanding.

Cara 2 (perpanjang tren sebelum dosis, interrupted time series): garis lurus di data mentah 24 jam sebelum dosis
(jendela itu + 1 jam sebelumnya bebas dosis, >= 60 % bin valid), diperpanjang ke t0 + H.
efek(H) = x[t0 + 4H] - prediksi garis.

Kedua cara: kejadian dipakai di horizon H hanya bila tidak ada dosis LAIN dari (e + 1 jam) s.d. t0 + H; dosis aksi lain
dlm +-1 jam (diberikan bersamaan) tidak bisa dipisahkan dan dicatat di kolom 'bersama'.

Placebo: rumus yg SAMA dihitung di waktu tanpa dosis (tiap 1 jam, jendela bebas dosis) per kultur x fitur x cara x H.
z kejadian = (efek - median placebo) / (1,4826 MAD placebo). Unit uji = kultur (median z per kultur), Wilcoxon antar
kultur, Holm per aksi x cara atas fitur x horizon uji. Kalibrasi: uji yg sama diulang 200x dgn kejadian placebo acak
(jumlah per kultur sama) -> proporsi p < 0,05 (harus ~5 %).

Lama efek: kurva median z per jam (1..72 jam) utk pasangan utama; laju penurunan COD alami (orde 1) di periode bersih.
Data bersih: per bin jam sejak dosis terakhir & jam ke dosis berikut (semua aksi) -> kandidat ground truth tanpa dosis.

Opsi --fase (26 Nov, sesudah cek fase): placebo hanya dari +-2 hari di sekitar kejadian -> keluaran berakhiran _fase.

Keluaran (menolak menimpa): outputs/sebelum_sesudah_dosis_2026-11-26[_fase].xlsx + _<lembar>.csv + _data_bersih_per_bin.csv
    python analisis_sebelum_sesudah_dosis.py [--fase]
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from analisis_pola_treatment import AKSI, bin_dosis, siapkan_data
from config import STATE_FEATURES
from ml_loco import _holm
from uji_treatment import NAMA, _r4, generasi, kejadian_dosis
from jalur_excel import jalur_excel

PRE = os.path.join("outputs", "sebelum_sesudah_dosis_2026-11-26")
FITUR = ["ph", "nh3", "tss", "do", "cod", "tds"]
SINYAL = {"ph": "logger", "nh3": "logger", "tss": "1,5 x kekeruhan", "do": "interpolasi lab (K1-9)",
          "cod": "interpolasi lab (K1-9)", "tds": "interpolasi lab (K1-9)"}
H = np.arange(1, 73)                      # jam
H_UJI = [1, 2, 4, 8, 12, 24, 48]
P_JAM = 24                                # panjang jendela tren cara 2
MUNDUR_HARI = 7                           # pembanding cara 1
MIN_PEMB, MIN_PLACEBO, MIN_KULTUR = 2, 10, 6
N_KALIBRASI = 200
ARAH = {("molase", "cod"): 1, ("NaHCO3", "ph"): 1, ("NaHCO3", "tds"): 1, ("alga", "tss"): 1}
BATAS_BERSIH = [12, 24, 48, 72]
RNG = np.random.default_rng(0)
FASE_HARI = 0                             # >0 (opsi --fase): placebo hanya dari +-FASE_HARI hari di sekitar kejadian


class Kultur:
    def __init__(self, d: pd.DataFrame):
        self.d, self.n = d, len(d)
        valid = d["valid"].to_numpy()
        self.ada = bin_dosis(d)
        self.cs = np.concatenate([[0], np.cumsum(self.ada)])
        self.mj = d["menit_jam"].to_numpy()
        self.x, self.raw = {}, {}
        for f in FITUR:
            r = d[f].to_numpy(float).copy()
            r[~valid] = np.nan
            self.raw[f] = r
            x = _r4(d[f].to_numpy(float))
            x[~valid] = np.nan
            self.x[f] = x

    def bebas(self, a, b):
        """True bila tidak ada bin dosis di [a, b] (inklusif, dipotong ke data); rentang kosong -> True."""
        a = np.maximum(np.asarray(a), 0)
        b = np.minimum(np.asarray(b), self.n - 1)
        a, b = np.broadcast_arrays(a, b)
        out = np.ones(a.shape, bool)
        m = b >= a
        out[m] = self.cs[b[m] + 1] - self.cs[a[m]] == 0
        return out

    def ambil(self, f, i):
        i = np.asarray(i)
        ok = (i >= 0) & (i < self.n)
        return np.where(ok, self.x[f][np.clip(i, 0, self.n - 1)], np.nan)

    def efek(self, f, t0, s, e, placebo=False):
        """-> (efek cara 1, efek cara 2), masing-masing array panjang len(H) (NaN = tidak memenuhi syarat)."""
        akhir = t0 + 4 * H
        if placebo:
            bersih = self.bebas(t0 - 3, akhir)
        else:
            bersih = self.bebas(e + 5, akhir) & self.bebas(t0 - 3, s - 1)
        x0 = self.ambil(f, t0)
        ye = self.ambil(f, akhir) - x0
        ye = np.where(bersih, ye, np.nan)
        # cara 1
        c = np.arange(max(4, t0 - MUNDUR_HARI * 96), t0)
        dm = np.abs(self.mj[c] - self.mj[t0])
        c = c[np.minimum(dm, 1440 - dm) <= 60]
        e1 = np.full(len(H), np.nan)
        if len(c):
            ak = c[:, None] + 4 * H[None, :]
            ok = (ak <= s - 5) & self.bebas(c[:, None] - 3, ak)
            yc = np.where(ok, self.ambil(f, ak) - self.ambil(f, c)[:, None], np.nan)
            nc = np.sum(~np.isnan(yc), axis=0)
            with np.errstate(all="ignore"):
                med = np.nanmedian(np.where(nc[None, :] > 0, yc, 0), axis=0)
            e1 = np.where(nc >= MIN_PEMB, ye - med, np.nan)
        # cara 2
        e2 = np.full(len(H), np.nan)
        a0 = t0 - 4 * P_JAM + 1
        if a0 >= 0 and self.bebas(a0 - 4, t0):
            tt = np.arange(a0, t0 + 1)
            y = self.raw[f][a0:t0 + 1]
            v = ~np.isnan(y)
            if v.mean() >= 0.6 and np.ptp(tt[v]) > 0:
                b1, b0 = np.polyfit(tt[v], y[v], 1)
                pred = b0 + b1 * (akhir - 1.5)
                e2 = np.where(bersih, self.ambil(f, akhir) - pred, np.nan)
        return e1, e2


def hitung(data):
    rows_k, rows_p = [], []
    for k, d in data.items():
        K = Kultur(d)
        kej = []
        for a in AKSI:
            for s, e, vol in kejadian_dosis(d, a):
                lain = [NAMA[b] for b in AKSI if b != a and d[b].iloc[max(0, s - 4):e + 5].sum() > 0]
                kej.append((a, s, e, vol, "+".join(lain) or "sendiri"))
        for f in FITUR:
            for a, s, e, vol, bersama in kej:
                if s < 1:
                    continue
                e1, e2 = K.efek(f, s - 1, s, e)
                for metode, ef in (("cara1", e1), ("cara2", e2)):
                    if np.isnan(ef).all():
                        continue
                    rows_k.append(pd.DataFrame({"kultur": k, "generasi": generasi(k), "aksi": NAMA[a], "s": s,
                                                "waktu": d.timestamp.iloc[s], "volume_mL": vol, "bersama": bersama,
                                                "fitur": f, "metode": metode, "H": H, "efek": ef}))
            for t0 in range(4 * P_JAM + 4, K.n - 5, 4):
                e1, e2 = K.efek(f, t0, t0 + 1, t0 + 1, placebo=True)
                for metode, ef in (("cara1", e1), ("cara2", e2)):
                    if np.isnan(ef).all():
                        continue
                    rows_p.append(pd.DataFrame({"kultur": k, "t0": t0, "fitur": f, "metode": metode, "H": H, "efek": ef}))
        print(f"K{k}: {len(kej)} kejadian", flush=True)
    kj = pd.concat(rows_k, ignore_index=True).dropna(subset=["efek"])
    pl = pd.concat(rows_p, ignore_index=True).dropna(subset=["efek"])
    kj["t0"] = kj.s - 1
    return standarkan_fase(kj, pl) if FASE_HARI else standarkan(kj, pl)


def standarkan(kj, pl):
    """Placebo per kultur x fitur x cara x H, seluruh kultivasi."""
    st = (pl.groupby(["kultur", "fitur", "metode", "H"]).efek
          .agg(n_placebo="size", pmed="median", pmad=lambda v: 1.4826 * np.median(np.abs(v - np.median(v))))
          .reset_index())
    st = st[(st.n_placebo >= MIN_PLACEBO) & (st.pmad > 0)]
    kj = kj.merge(st, on=["kultur", "fitur", "metode", "H"])
    pl = pl.merge(st, on=["kultur", "fitur", "metode", "H"])
    for t in (kj, pl):
        t["efek_koreksi"] = t.efek - t.pmed
        t["z"] = t.efek_koreksi / t.pmad
    return kj, pl


def standarkan_fase(kj, pl):
    """Placebo dari FASE yg sama: median & sebaran robust (IQR / 1,349) placebo dlm +-FASE_HARI hari dari t0, per kultur x
    fitur x cara x H. Kejadian memakai statistik placebo terdekat (<= 1 hari). Dosis menumpuk di awal kultivasi, saat COD
    tinggi & turun cepat; tanpa ini, placebo dari fase akhir membuat efek tampak naik (cek 26 Nov)."""
    lebar = f"{2 * FASE_HARI}D"
    pl = pl.sort_values(["kultur", "fitur", "metode", "H", "t0"]).reset_index(drop=True)
    parts = []
    for key, g in pl.groupby(["kultur", "fitur", "metode", "H"], sort=False):
        s = pd.Series(g.efek.to_numpy(), index=pd.to_timedelta(g.t0.to_numpy() * 15, unit="min"))
        r = s.rolling(lebar, center=True, min_periods=MIN_PLACEBO)
        parts.append(pd.DataFrame({"n_placebo": r.count().to_numpy(), "pmed": r.median().to_numpy(),
                                   "pmad": ((r.quantile(0.75) - r.quantile(0.25)) / 1.349).to_numpy()}, index=g.index))
    pl = pl.join(pd.concat(parts))
    pl = pl[(pl.n_placebo >= MIN_PLACEBO) & (pl.pmad > 0)].reset_index(drop=True)
    kj = kj.sort_values(["kultur", "fitur", "metode", "H", "t0"]).reset_index(drop=True)
    kj[["n_placebo", "pmed", "pmad"]] = np.nan
    plg = {key: g for key, g in pl.groupby(["kultur", "fitur", "metode", "H"], sort=False)}
    for key, g in kj.groupby(["kultur", "fitur", "metode", "H"], sort=False):
        p = plg.get(key)
        if p is None:
            continue
        tp = p.t0.to_numpy()
        j = np.clip(np.searchsorted(tp, g.t0.to_numpy()), 1, len(tp) - 1) if len(tp) > 1 else np.zeros(len(g), int)
        j = np.where(np.abs(tp[j - 1] - g.t0.to_numpy()) < np.abs(tp[j] - g.t0.to_numpy()), j - 1, j) if len(tp) > 1 else j
        dekat = np.abs(tp[j] - g.t0.to_numpy()) <= 96
        for c in ("n_placebo", "pmed", "pmad"):
            kj.loc[g.index, c] = np.where(dekat, p[c].to_numpy()[j], np.nan)
    kj = kj.dropna(subset=["pmed", "pmad"])
    for t in (kj, pl):
        t["efek_koreksi"] = t.efek - t.pmed
        t["z"] = t.efek_koreksi / t.pmad
    return kj, pl


def _wil(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < MIN_KULTUR or np.all(x == 0):
        return np.nan
    return float(wilcoxon(x).pvalue)


def per_kultur(kj):
    return (kj.groupby(["aksi", "fitur", "metode", "H", "kultur"])
            .agg(n=("z", "size"), z=("z", "median"), ef=("efek_koreksi", "median")).reset_index())


def uji(kj, pl):
    pk = per_kultur(kj[kj.H.isin(H_UJI)])
    rows = []
    for (a, f, m, h), g in pk.groupby(["aksi", "fitur", "metode", "H"]):
        p = _wil(g.z)
        # kalibrasi placebo: jumlah kejadian per kultur sama, diambil acak dari placebo kultur itu
        frac = np.nan
        if not np.isnan(p):
            plk = {k: v.z.to_numpy() for k, v in pl[(pl.fitur == f) & (pl.metode == m) & (pl.H == h)].groupby("kultur")}
            ps = []
            for _ in range(N_KALIBRASI):
                med = [np.median(RNG.choice(plk[k], size=min(n, len(plk[k])), replace=False))
                       for k, n in zip(g.kultur, g.n) if k in plk]
                ps.append(_wil(med))
            ps = np.array(ps, float)
            frac = float(np.mean(ps[~np.isnan(ps)] < 0.05)) if (~np.isnan(ps)).any() else np.nan
        arah = ARAH.get((a, f), 0)
        mz = g.z.median()
        rows.append({"aksi": a, "fitur": f, "metode": m, "H_jam": h, "sinyal": SINYAL[f],
                     "n_kejadian": int(g.n.sum()), "n_kultur": len(g), "median_z_kultur": mz,
                     "median_efek_kultur": g.ef.median(), "n_kultur_naik": int((g.z > 0).sum()),
                     "n_kultur_turun": int((g.z < 0).sum()), "p_kultur": p, "placebo_proporsi_p<0,05": frac,
                     "arah_harapan": {1: "naik", -1: "turun", 0: "-"}[arah],
                     "searah_harapan": (np.sign(mz) == arah) if arah else np.nan})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for _, idx in t.groupby(["aksi", "metode"]).groups.items():
        ii = [i for i in idx if not np.isnan(t.at[i, "p_kultur"])]
        if ii:
            t.loc[ii, "p_holm"] = _holm(t.loc[ii, "p_kultur"].to_numpy())
    t["nyata"] = (t.p_holm < 0.05) & (t.median_z_kultur.abs() >= 0.25)
    return t


def kurva_durasi(kj):
    pk = per_kultur(kj)
    kv = (pk.groupby(["aksi", "fitur", "metode", "H"])
          .agg(n_kultur=("z", "size"), n_kejadian=("n", "sum"), median_z_kultur=("z", "median"),
               median_efek_kultur=("ef", "median"), n_kultur_naik=("z", lambda v: int((v > 0).sum())),
               n_kultur_turun=("z", lambda v: int((v < 0).sum())))
          .reset_index())
    rows = []
    for (a, f), arah in ARAH.items():
        for m in ("cara1", "cara2"):
            g = kv[(kv.aksi == a) & (kv.fitur == f) & (kv.metode == m) & (kv.n_kultur >= MIN_KULTUR)].sort_values("H")
            if g.empty:
                rows.append({"aksi": a, "fitur": f, "metode": m, "catatan": f"< {MIN_KULTUR} kultur di semua H"})
                continue
            zz = g.median_z_kultur.to_numpy() * arah
            i = int(np.argmax(zz))
            hp, zp = int(g.H.iloc[i]), zz[i]
            sesudah = np.flatnonzero((np.arange(len(zz)) > i) & (zz < zp / 2))
            h_set = int(g.H.iloc[sesudah[0]]) if len(sesudah) else None
            rows.append({"aksi": a, "fitur": f, "metode": m, "H_tersedia": f"{int(g.H.min())}-{int(g.H.max())}",
                         "H_puncak_searah": hp, "z_puncak_searah": zp,
                         "efek_puncak": g.median_efek_kultur.iloc[i],
                         "H_turun_ke_separuh": h_set if h_set else f"> {int(g.H.max())} (tidak turun)",
                         "n_kultur_di_puncak": int(g.n_kultur.iloc[i]),
                         "catatan": "z puncak < 0,25: tidak ada efek searah yg berarti" if zp < 0.25 else ""})
    return kv, pd.DataFrame(rows)


def data_bersih(data):
    rows, ring, laju = [], [], []
    for k, d in data.items():
        ada = bin_dosis(d)
        n = len(d)
        i = np.arange(n)
        last = np.where(ada, i, -1)
        last = np.maximum.accumulate(last)
        nxt = np.where(ada, i, n + 10 ** 6)
        nxt = np.minimum.accumulate(nxt[::-1])[::-1]
        js = np.where(last >= 0, (i - last) / 4, np.inf)
        jk = np.where(nxt < n, (nxt - i) / 4, np.inf)
        valid = d["valid"].to_numpy()
        t = d[["timestamp", "hari", *STATE_FEATURES]].copy()
        t.insert(0, "kultur", k)
        t.insert(3, "valid", valid)
        t.insert(4, "jam_sejak_dosis_terakhir", js)
        t.insert(5, "jam_ke_dosis_berikut", jk)
        rows.append(t)
        tmp = d.assign(_any=ada.astype(float))
        ev = kejadian_dosis(tmp, "_any")
        gap = np.diff([e[0] for e in ev]) / 4 if len(ev) > 1 else np.array([])
        r = {"kultur": k, "generasi": generasi(k), "lama_hari": round(n / 96, 1), "jam_valid": valid.sum() / 4,
             "n_kejadian_dosis_semua_aksi": len(ev), "median_jeda_jam": np.median(gap) if len(gap) else np.nan,
             "jeda_terpanjang_jam": gap.max() if len(gap) else np.nan,
             "hari_dosis_terakhir": round(ev[-1][0] / 96, 1) if ev else np.nan}
        for b in BATAS_BERSIH:
            r[f"jam_bersih_>={b}j"] = float(np.sum(valid & (js >= b)) / 4)
            r[f"%_bersih_>={b}j"] = round(100 * np.mean(valid & (js >= b)) / max(valid.mean(), 1e-9), 1)
        ring.append(r)
        # laju COD alami (orde 1) di segmen bersih >= 24 jam sesudah dosis, hari >= 1, panjang >= 24 jam
        m = valid & (js >= 24) & (d.hari.to_numpy() >= 1)
        cod = d["cod"].to_numpy(float)
        seg = np.split(i[m], np.flatnonzero(np.diff(i[m]) > 1) + 1) if m.any() else []
        for sg in seg:
            if len(sg) < 96 or np.any(cod[sg] <= 0):
                continue
            hari = d.hari.to_numpy()[sg]
            b1 = np.polyfit(hari, np.log(cod[sg]), 1)[0]
            laju.append({"kultur": k, "generasi": generasi(k), "mulai_hari": round(hari[0], 2), "panjang_jam": len(sg) / 4,
                         "cod_awal": cod[sg[0]], "cod_akhir": cod[sg[-1]], "k_per_hari": -b1,
                         "waktu_paruh_jam": (np.log(2) / -b1 * 24) if b1 < 0 else np.inf})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(ring), pd.DataFrame(laju)


def temuan(ut, dur, ring, laju):
    T = []
    for m, nama in (("cara1", "Cara 1 (pembanding hari sebelum dosis)"), ("cara2", "Cara 2 (tren sebelum dosis diperpanjang)")):
        u = ut[ut.metode == m]
        ny = u[u.nyata]
        T.append((nama, f"{len(ny)} dari {int(u.p_kultur.notna().sum())} uji nyata (Holm < 0,05 & |median z| >= 0,25)"
                  + (": " + "; ".join(f"{r.aksi}->{r.fitur} {r.H_jam} j z {r.median_z_kultur:+.2f} ({r.n_kultur_naik} naik/"
                                      f"{r.n_kultur_turun} turun, Holm {r.p_holm:.3f})" for r in ny.itertuples()) if len(ny) else "")))
        cal = u["placebo_proporsi_p<0,05"].dropna()
        if len(cal):
            T.append((f"{nama}: kalibrasi placebo", f"median proporsi p<0,05 pada kejadian palsu {cal.median():.3f} "
                      f"(maks {cal.max():.3f}); ~0,05 = uji tidak bias"))
        for (a, f) in ARAH:
            g = u[(u.aksi == a) & (u.fitur == f)].sort_values("H_jam")
            if len(g):
                T.append((f"{nama}: {a}->{f}", "; ".join(
                    f"{r.H_jam} j z {r.median_z_kultur:+.2f} efek {r.median_efek_kultur:+.3g} ({r.n_kultur_naik}/{r.n_kultur} naik"
                    + (f", p {r.p_kultur:.2f}" if not np.isnan(r.p_kultur) else ", kultur < 6") + ")" for r in g.itertuples())))
    for r in dur.itertuples():
        if isinstance(r.catatan, str) and r.catatan.startswith("<"):
            T.append((f"Lama efek {r.aksi}->{r.fitur} {r.metode}", r.catatan))
        else:
            T.append((f"Lama efek {r.aksi}->{r.fitur} {r.metode}",
                      f"puncak searah di {r.H_puncak_searah} j (z {r.z_puncak_searah:+.2f}, efek {r.efek_puncak:+.3g}); "
                      f"turun ke separuh: {r.H_turun_ke_separuh}" + (f". {r.catatan}" if r.catatan else "")))
    if len(laju):
        pk = laju.groupby("kultur").waktu_paruh_jam.median()
        fin = pk[np.isfinite(pk)]
        T.append(("Laju COD alami (periode >= 24 j sesudah dosis)",
                  f"{len(laju)} segmen di {laju.kultur.nunique()} kultur; waktu paruh COD median {fin.median():.0f} jam "
                  f"(antar kultur {fin.min():.0f}-{fin.max():.0f}); {int((~np.isfinite(pk)).sum())} kultur COD tidak turun. "
                  "Bila COD molase dikonsumsi spt COD lain, separuhnya masih ada sesudah selama itu."))
    for b in BATAS_BERSIH:
        T.append((f"Data bersih >= {b} j sesudah dosis", f"total {ring[f'jam_bersih_>={b}j'].sum():.0f} jam valid "
                  f"({ring[f'jam_bersih_>={b}j'].sum() / ring.jam_valid.sum() * 100:.0f} % jam valid); kultur dgn >= 48 jam: "
                  f"{int((ring[f'jam_bersih_>={b}j'] >= 48).sum())} dari {len(ring)}"))
    return pd.DataFrame(T, columns=["topik", "temuan (dihitung skrip)"])


PENJELASAN = [
    "Tujuan: menguji efek dosis dgn pembanding yg tidak tercemar dosis yg diuji, memperkirakan berapa lama efek "
    "bertahan, dan menandai data yg dapat dipakai sbg ground truth tanpa dosis.",
    "Cara 1: perubahan 1..72 jam sesudah dosis dikurangi median perubahan yg sama di jam kalender sama pada hari-hari "
    "SEBELUM dosis (maks 7 hari), dgn jendela pembanding bebas dosis.",
    "Cara 2: garis lurus 24 jam sebelum dosis diperpanjang; efek = nilai teramati - garis. Jendela 24 jam itu bebas dosis.",
    "Kejadian dipakai di horizon H hanya bila tidak ada dosis lain antara 1 jam sesudah dosis s.d. H. Jadi makin panjang H, "
    "makin sedikit kejadian (lihat n_kejadian/n_kultur).",
    "Placebo: rumus sama dihitung di waktu tanpa dosis -> z = (efek - median placebo) / sebaran placebo. Bias metode "
    "(mis. garis lurus utk penurunan COD yg melengkung) ikut terkoreksi.",
    "Unit uji = kultur (median z per kultur), Wilcoxon antar kultur (min 6 kultur), Holm per aksi x cara. Nyata = Holm < 0,05 "
    "dan |median z| >= 0,25. Kolom placebo_proporsi = seberapa sering uji yg sama 'signifikan' pada kejadian palsu.",
    "Dosis yg diberikan bersamaan (mis. molase + NaHCO3) tidak bisa dipisahkan: efek di baris molase juga memuat NaHCO3.",
    "Lama_efek: dari kurva median z per jam (lembar Kurva); 'turun ke separuh' = jam pertama sesudah puncak saat z < separuh puncak. "
    "Hanya bermakna bila z puncak cukup besar (>= 0,25).",
    "Laju_COD: penurunan COD alami (orde 1) di periode >= 24 jam sesudah dosis apa pun -> waktu paruh COD.",
    "Data_bersih (CSV per bin): jam_sejak_dosis_terakhir & jam_ke_dosis_berikut (semua aksi). inf = belum/tidak ada dosis. "
    "Ground truth tanpa dosis = valid dan jam_sejak_dosis_terakhir >= batas yg dipilih (lihat Lama_efek & Laju_COD).",
    "Sinyal COD/DO/TDS K1-9 = interpolasi titik lab harian: perubahan < 1 hari bukan sinyal fisik.",
]


def main(argv=None):
    global PRE, FASE_HARI
    argv = sys.argv[1:] if argv is None else argv
    if "--fase" in argv:
        FASE_HARI = 2
        PRE = f"{PRE}_fase"
        PENJELASAN.insert(5, f"VERSI --fase: placebo diambil dari +-{FASE_HARI} hari di sekitar tiap kejadian (fase kultivasi sama), "
                             "sebaran = IQR / 1,349. Alasan: dosis menumpuk di awal kultivasi (COD tinggi & turun cepat).")
    xlsx = jalur_excel(f"{PRE}.xlsx")
    if os.path.exists(xlsx):
        raise SystemExit(f"Menolak menimpa {xlsx}")
    data = siapkan_data()
    kj, pl = hitung(data)
    print(f"baris kejadian {len(kj)}, placebo {len(pl)}", flush=True)
    ut = uji(kj, pl)
    kv, dur = kurva_durasi(kj)
    bersih, ring, laju = data_bersih(data)
    T = temuan(ut, dur, ring, laju)
    lembar = {"Temuan": T, "Penjelasan": pd.DataFrame({"isi": PENJELASAN}), "Uji": ut, "Lama_efek": dur, "Kurva": kv,
              "Laju_COD": laju, "Data_bersih_ringkas": ring,
              "Kejadian_efek": kj[kj.H.isin(H_UJI)].drop(columns=["pmed", "pmad", "n_placebo"])}
    for nm, df in lembar.items():
        df.to_csv(f"{PRE}_{nm}.csv", index=False)
    bersih.to_csv(f"{PRE}_data_bersih_per_bin.csv", index=False)
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for nm, df in lembar.items():
            df.round(4).to_excel(xw, sheet_name=nm, index=False)
            ws = xw.sheets[nm]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, 1):
                w = 130 if (nm in ("Temuan", "Penjelasan") and i == df.shape[1]) else min(max(10, len(str(col)) + 2), 30)
                ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    for r in T.itertuples():
        print(f"- [{r.topik}] {r[2]}")
    print("tersimpan", xlsx)
    return 0


if __name__ == "__main__":
    sys.exit(main())

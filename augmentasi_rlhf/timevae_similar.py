"""TimeVAE "mode serupa" untuk augmentasi RLHF (15 menit, fitur paket_rlhf).

Arsitektur (kelas TimeVAE, training VAE) diporting dari
``generative_baseline/src/baselines/deep.py``, dengan tiga perbaikan dari
``docs/RENCANA_AUGMENTASI_RLHF_2026-11-06.md`` langkah 2:
  a) generate() meng-encode jendela NYATA (bukan nol seperti ``deep.gen_timevae`` lama),
     lalu sampel di sekitar laten posteriornya -- "serupa", bukan "dari kondisi saja".
  b) tren per kelompok pola (pulih/tidak pulih; label dari
     ``docs/HASIL_POLA_KULTIVASI_2026-11-05.md`` langkah 2), bukan tren median semua kultur latih.
  c) jam kalender (sin/cos) ditambahkan ke vektor kondisi (celah siklus CO2/cahaya harian).

State yang di-generate TimeVAE (K=12 kanal): ``STATE_FEATURES`` (config.py). Aksi (5 kolom,
``ACTION_FEATURES``) DICOPY dari kultur nyata, bukan digenerate -- menjaga aksi sintetis selalu
dalam rentang yang teramati (RENCANA bagian 5.2: jangan ekstrapolasi aksi di luar dukungan data).
Aksi dipakai sebagai bagian dari vektor kondisi (rata-rata per jendela), bersama hari-ke, jam
kalender, dan indikator kelompok pola.

Belum dikerjakan di sini (langkah 3-5 RENCANA): filter fisika, pemilihan low-confidence via
ketidaksepakatan ensemble PETS, perakitan output akhir, evaluasi.

Jalankan:
    python timevae_similar.py --quick      # cek cepat: 2 kultur, W=16, 2 epoch
    python timevae_similar.py --epochs 200 # latih penuh (berat -- minta persetujuan dulu)
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import Config, STATE_FEATURES, ACTION_FEATURES, WATER_QUALITY_FEATURES
from data_pipeline import DataPipeline

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASET_PATH = os.path.join(
    "..", "Data Kultivasi Mikroalga K1-16", "gabungan", "GABUNGAN_sensor_menit.csv"
)

W_DEFAULT = 96        # 24 jam @ 15 menit
STRIDE_DEFAULT = 8    # jendela tumpang-tindih (2 jam), supaya jumlah sampel jauh lebih banyak

# v7 (15 Nov 2026, eksperimen): AKSI KAUSAL. Uji treatment langkah 2 (uji_treatment_l2.py) menemukan v5 mengubah
# keluaran sama besar 1 jam SEBELUM dosis seperti sesudahnya: aksi masuk lewat rata-rata aksi per jendela 24 jam
# (vektor kondisi), encoder, dan conv decoder dua arah, lalu bagian cepat COD/pH/... dihaluskan dgn rata2 bergerak
# terpusat. v7: (1) rata-rata aksi dibuang dari vektor kondisi; (2) encoder & decoder utama hanya melihat jam kalender;
# (3) aksi masuk lewat "kepala respons aksi" titik-demi-titik (conv 1x1) atas fitur aksi KAUSAL = filter eksponensial
# satu arah (hanya masa lalu & langkah ini) dgn konstanta waktu TAU_AKSI_JAM, dihitung atas seluruh deret kultur;
# (4) kepala hanya ke fitur kualitas air (cuaca/radiasi tidak dipengaruhi aksi); (5) di ``synthesize`` bagian
# kepala ditambahkan SESUDAH penghalusan. Jadi mengubah aksi di t hanya bisa mengubah keluaran di >= t.
# Mati secara bawaan (v5 tetap bisa diulang); nyalakan dgn env TIMEVAE_AKSI=kausal.
AKSI_KAUSAL = os.environ.get("TIMEVAE_AKSI", "v5") == "kausal"
TAU_AKSI_JAM = (1.0, 4.0, 12.0, 48.0)
N_KAL = 2             # kanal per langkah pertama = sin/cos jam

# Label pola dari docs/HASIL_POLA_KULTIVASI_2026-11-05.md langkah 2 (BUKAN label OD680-hari-0).
PULIH = [1, 10, 11, 12, 13, 14, 16]
TIDAK_PULIH = [2, 4, 5, 6, 7, 8, 9]
BATAS = {1, 5, 10}          # kasus batas, tetap masuk kelompok di atas
ALWAYS_EXCLUDE = {3, 15}    # K3 kelebihan molase (jawaban tim), K15 tidak lengkap
# K5 disisihkan untuk uji akhir RLHF (paket_rlhf/README.md). TIMEVAE_PAKAI_K5=1 (15 Nov, keputusan pengguna):
# K5 ikut dipakai (sudah terpakai utk validasi PETS 8-9 Nov) -> 14 kultur / 14 fold LOCO. Default tetap {5}.
RESERVED_TEST = set() if os.environ.get("TIMEVAE_PAKAI_K5", "0") == "1" else {5}


def pattern_group(k: int) -> str:
    if k in PULIH:
        return "pulih"
    if k in TIDAK_PULIH:
        return "tidak_pulih"
    raise ValueError(f"kultur {k} tidak punya label pola (bukan K3/K15/K5, periksa daftar)")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_cultures(dataset_path: str = DATASET_PATH, exclude: set | None = None):
    """Baca + resample 15 menit via DataPipeline (copy dari paket_rlhf).

    Return {kultur_id: DataFrame[timestamp, STATE_FEATURES+ACTION_FEATURES]}."""
    exclude = exclude if exclude is not None else (ALWAYS_EXCLUDE | RESERVED_TEST)
    dp = DataPipeline(Config())
    exclude_runs = [f"kultivasi_{k}" for k in exclude]
    runs = dp.read_and_resample_gabungan(dataset_path, exclude_runs=exclude_runs)
    out = {}
    for df in runs:
        k = int(df["run_id"].iloc[0].split("_")[1])
        cols = ["timestamp"] + STATE_FEATURES + ACTION_FEATURES
        out[k] = df[cols].reset_index(drop=True)
    return out


def hari_ke(df: pd.DataFrame) -> np.ndarray:
    """Hari sejak awal kultur ini (float) -- analog `hari_ke` di generative_baseline."""
    t0 = df["timestamp"].iloc[0]
    return ((df["timestamp"] - t0).dt.total_seconds() / 86400.0).to_numpy()


def calendar_sincos(df: pd.DataFrame) -> np.ndarray:
    """sin/cos jam kalender -- celah siklus CO2/cahaya harian (RENCANA langkah 2c)."""
    hour = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    ang = 2 * np.pi * hour.to_numpy() / 24.0
    return np.stack([np.sin(ang), np.cos(ang)], axis=1)


# --------------------------------------------------------------------------- #
# Tren per kelompok pola (celah #1 RENCANA: tren global menyeret arah OD680 kultur "pulih")
# --------------------------------------------------------------------------- #
def group_trend(cultures: dict, group_ids: list, day_grid: np.ndarray, hk_all: dict):
    """Median per hari (grid) dari STATE_FEATURES, dihitung HANYA dari kultur sekelompok pola."""
    rows = []
    for k in group_ids:
        df = cultures[k]
        hk = hk_all[k]
        for g in day_grid:
            m = (hk >= g - 0.5) & (hk < g + 0.5)
            if m.sum() > 0:
                rows.append([g] + df.loc[m, STATE_FEATURES].mean().tolist())
    tab = pd.DataFrame(rows, columns=["hari"] + STATE_FEATURES).groupby("hari").median()
    grid = tab.index.to_numpy()
    vals = tab.to_numpy()
    return grid, vals


def trend_interp(hk: np.ndarray, grid: np.ndarray, vals: np.ndarray) -> np.ndarray:
    out = np.empty((len(hk), vals.shape[1]))
    for j in range(vals.shape[1]):
        out[:, j] = np.interp(hk, grid, vals[:, j])
    return out


def fit_scaler(resid: np.ndarray):
    """Skala robust (median & MAD), dihitung per kelompok pola setelah detrend."""
    center = np.median(resid, axis=0)
    scale = 1.4826 * np.median(np.abs(resid - center), axis=0) + 1e-6
    return center, scale


# --------------------------------------------------------------------------- #
# Arsitektur (diporting dari generative_baseline/src/baselines/deep.py, generik atas K/cond_dim)
# --------------------------------------------------------------------------- #
def _conv_stack(cin, cout, layers=3, k=3, dil=2, padding_mode="zeros"):
    mods, c = [], cin
    for i in range(layers):
        mods += [nn.Conv1d(c, cout, k, padding=(k // 2) * (dil ** i), dilation=dil ** i,
                           padding_mode=padding_mode),
                 nn.ReLU()]
        c = cout
    return nn.Sequential(*mods)


class TimeVAE(nn.Module):
    """Perbaikan 12 Nov 2026: decoder lama mengulang SATU vektor konstan ke W posisi lalu conv
    berpadding nol -> keluaran konstan kecuali ~7 langkah di tiap tepi (84% langkah sintetis
    garis lurus). Sekarang encoder & decoder juga menerima kanal PER LANGKAH ``s`` (sin/cos jam +
    aksi terskala di tiap langkah, ``step_conditions``) dan conv decoder berpadding replicate."""

    def __init__(self, K, W, cond_dim, step_dim, latent=8, hid=64):
        super().__init__()
        self.K, self.W, self.latent = K, W, latent
        self.enc = _conv_stack(K + step_dim, hid)
        self.fc_mu = nn.Linear(hid + cond_dim, latent)
        self.fc_lv = nn.Linear(hid + cond_dim, latent)
        self.fc_dec = nn.Linear(latent + cond_dim, hid)
        self.dec = _conv_stack(hid + step_dim, hid, padding_mode="replicate")
        self.out = nn.Conv1d(hid, K, 1)

    def encode(self, x, c, s):
        h = self.enc(torch.cat([x, s], dim=1)).mean(dim=2)
        hc = torch.cat([h, c], dim=1)
        return self.fc_mu(hc), self.fc_lv(hc)

    def decode(self, z, c, s):
        h = torch.relu(self.fc_dec(torch.cat([z, c], dim=1)))
        h = h[:, :, None].expand(-1, -1, s.shape[2])
        return self.out(self.dec(torch.cat([h, s], dim=1)))

    def forward(self, x, c, s):
        mu, lv = self.encode(x, c, s)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        return self.decode(z, c, s), mu, lv


class TimeVAEKausal(TimeVAE):
    """v7: encoder & decoder utama hanya menerima kanal jam (N_KAL); aksi lewat ``head`` titik-demi-titik atas fitur
    aksi kausal (kanal per langkah sesudah N_KAL), keluaran kepala dinolkan utk fitur lingkungan."""

    def __init__(self, K, W, cond_dim, step_dim, latent=8, hid=64):
        super().__init__(K, W, cond_dim, N_KAL, latent, hid)
        self.head = nn.Sequential(nn.Conv1d(step_dim - N_KAL, hid, 1), nn.ReLU(), nn.Conv1d(hid, K, 1))
        mask = torch.tensor([c in WATER_QUALITY_FEATURES for c in STATE_FEATURES], dtype=torch.float32)
        self.register_buffer("mask_aksi", mask[None, :, None])

    def respons_aksi(self, s):
        return self.head(s[:, N_KAL:]) * self.mask_aksi

    def encode(self, x, c, s):
        return super().encode(x, c, s[:, :N_KAL])

    def decode(self, z, c, s):
        return super().decode(z, c, s[:, :N_KAL]) + self.respons_aksi(s)


def buat_model(K, W, cond_dim, step_dim):
    return (TimeVAEKausal if AKSI_KAUSAL else TimeVAE)(K, W, cond_dim, step_dim).to(DEVICE)


def respons_aksi_penuh(model, ctx, k) -> np.ndarray:
    """v7: keluaran kepala aksi utk seluruh deret kultur k (skala model), (n, K). Titik-demi-titik, jadi sama
    persis dgn hasil gabungan jendela Hann di ``gen_similar``."""
    s = torch.tensor(ctx.step_all[k], dtype=torch.float32, device=DEVICE)[None].transpose(1, 2)
    with torch.no_grad():
        return model.respons_aksi(s)[0].cpu().numpy().T


def kondisi_jendela(A_sl, hk_akhir, cal_akhir, grp) -> np.ndarray:
    """Vektor kondisi per jendela: [rata2 aksi (v5 saja)] + hari-ke akhir + sin/cos jam akhir + kelompok pola."""
    depan = [] if AKSI_KAUSAL else [A_sl.mean(axis=0)]
    return np.concatenate(depan + [[hk_akhir], cal_akhir, [grp]])


def fitur_aksi_kausal(A: np.ndarray) -> np.ndarray:
    """(n, n_aksi) aksi terskala -> (n, n_aksi x len(TAU)) filter eksponensial satu arah: y_t = a_t + r y_{t-1},
    r = exp(-15 mnt / tau) (satu dosis -> 1 di langkah dosis, lalu meluruh). Hanya masa lalu & langkah ini."""
    from scipy.signal import lfilter
    out = []
    for tau in TAU_AKSI_JAM:
        r = np.exp(-0.25 / tau)
        out.append(lfilter([1.0], [1.0, -r], A, axis=0))
    return np.concatenate(out, axis=1)


def action_scale(cultures, ids) -> np.ndarray:
    """Maks |aksi| per kolom di kultur latih -> aksi per langkah diskalakan ke ~[0, 1]."""
    A = np.concatenate([cultures[k][ACTION_FEATURES].to_numpy(np.float64) for k in ids])
    return np.abs(A).max(axis=0) + 1e-6


def step_conditions(cultures, ids, cal_all, act_scale) -> dict:
    """{kultur: (n, 2 + n_aksi)} = sin/cos jam + aksi terskala, per langkah 15 menit."""
    out = {}
    for k in ids:
        A = cultures[k][ACTION_FEATURES].to_numpy(np.float64) / act_scale
        out[k] = np.concatenate([cal_all[k], fitur_aksi_kausal(A) if AKSI_KAUSAL else A], axis=1)
    return out


DERIVED_FROM_COD = ("bod", "toc")   # rumus firmware (docs/PANDUAN_VARIABEL_DATA.md), bukan ukur


def cod_ratios(cultures, ids) -> dict:
    """Median rasio BOD/COD & TOC/COD di kultur nyata latih (~0,50 & ~0,3175)."""
    real = pd.concat([cultures[k] for k in ids])
    return {c: float((real[c] / real["cod"]).median()) for c in DERIVED_FROM_COD}


def derive_from_cod(values: np.ndarray, ratios: dict, slow: np.ndarray) -> np.ndarray:
    """TOC = rasio x COD sintetis (spt firmware; nyata: std TOC/COD 0,0006, korelasi perubahan 15-mnt
    0,97). BOD (v4, 13 Nov 2026) = rasio x COD bagian LAMBAT + derau cepat BOD sendiri: di data nyata
    perubahan 15-mnt BOD hampir tak berkorelasi dgn COD (0,08; v3 = 1,00 krn BOD = 0,5 x COD).
    ``slow`` = nilai satuan asli tanpa derau cepat."""
    j, b, t = (STATE_FEATURES.index(c) for c in ("cod", "bod", "toc"))
    values[:, b] = np.maximum(ratios["bod"] * slow[:, j] + values[:, b] - slow[:, b], 0.0)
    values[:, t] = ratios["toc"] * values[:, j]
    return values


# Emulasi sensor bertingkat (12 Nov 2026). Nilai 15-mnt nyata selalu kelipatan resolusi/150 (efek
# nilai per-menit CSV yg dibulatkan lalu dirata-rata -- kisi sehalus ini tidak terlihat classifier).
# Yang TERLIHAT: kanal yg nilainya sering TERTAHAN (radiasi K10-16: sensor bilangan bulat, 61-97%
# langkah tak berubah; kanal lain <= 4%). Jadi emulasi hanya utk (kultur, fitur) dgn >= 10% langkah
# tertahan; sigma derau bacaan dikalibrasi supaya % tertahan sama dgn data nyata kultur itu.
SENSOR_READINGS = 150
SENSOR_RESOLUTIONS = (1.0, 0.1, 0.01, 0.001)   # tanpa 10: K16 (nilai 4-5) lolos uji kisi 10/150 tapi bukan sensor puluhan
SENSOR_SIGMAS = np.linspace(0.01, 0.6, 60)
SENSOR_MIN_HOLD = 0.10


def emulate_integer_sensor(x: np.ndarray, sigma: float, rng, n=SENSOR_READINGS) -> np.ndarray:
    """Tiap 15 mnt: n bacaan = round(x + e), e ~ N(0, sigma), lalu dirata-rata (x dlm satuan resolusi)."""
    from scipy.special import ndtr
    base = np.round(x)
    offs = np.arange(-3, 4)
    edges = base[:, None] + offs[None, :] - x[:, None]
    p = ndtr((edges + 0.5) / sigma) - ndtr((edges - 0.5) / sigma)
    p /= p.sum(axis=1, keepdims=True)
    counts = rng.multinomial(n, p)
    return base + (counts * offs).sum(axis=1) / n


def _hold_pct(x: np.ndarray) -> float:
    return float((np.abs(np.diff(x)) < 1e-9).mean())


def detect_resolution(x: np.ndarray, n=SENSOR_READINGS, min_share=0.95):
    """Resolusi terbesar r sehingga >= 95% nilai = kelipatan r/n; None kalau kontinu."""
    for r in SENSOR_RESOLUTIONS:
        u = x * n / r
        if np.mean(np.abs(u - np.round(u)) < 0.02) >= min_share:
            return r
    return None


def calibrate_sensors(cultures, ids, seed=0) -> dict:
    """{(kultur, fitur): (resolusi, sigma)} utk kanal bertingkat yg sering tertahan (BOD/TOC
    dilewati: diturunkan dari COD)."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in ids:
        for c in STATE_FEATURES:
            if c in DERIVED_FROM_COD:
                continue
            x = cultures[k][c].to_numpy(np.float64)
            target = _hold_pct(x)
            r = detect_resolution(x)
            if r is None or target < SENSOR_MIN_HOLD:
                continue
            errs = [abs(_hold_pct(emulate_integer_sensor(x / r, s, rng)) - target) for s in SENSOR_SIGMAS]
            out[(k, c)] = (r, float(SENSOR_SIGMAS[int(np.argmin(errs))]))
    return out


def apply_sensors(values: np.ndarray, k, sensors: dict, rng) -> np.ndarray:
    for j, c in enumerate(STATE_FEATURES):
        if (k, c) in sensors:
            r, sigma = sensors[(k, c)]
            values[:, j] = emulate_integer_sensor(values[:, j] / r, sigma, rng) * r
    return values


def block_bootstrap(pool: np.ndarray, n: int, block: int, rng, overlap: int = 16,
                    radius: int | None = None, period: int | None = None,
                    match: tuple | None = None) -> np.ndarray:
    """Rangkai blok acak dari ``pool`` (semua fitur sekaligus) sampai n baris. Blok berurutan
    tumpang-tindih ``overlap`` langkah dan disambung dgn bobot cos/sin (menjaga varians): tanpa ini
    loncatan di sambungan membesarkan std perubahan 15-mnt pH 1,7x, DO 1,6x (dicek 12 Nov 2026).
    ``radius`` (langkah): blok hanya diambil dari sekitar posisi yg sama (bootstrap LOKAL) -- di skala
    log derau relatif thd level; derau periode level rendah yg dipindah ke periode level tinggi
    membesarkan perubahan 15-mnt COD 2,0x, NH3 2,6x.
    ``period`` (v4): awal blok hanya pos + j*period (|j*period| <= radius) -> blok dari JAM YG SAMA hari
    lain, pola harian derau tetap sejalan jam kalender.
    ``match`` (v6, 14 Nov 2026) = (kondisi_pool, kondisi_target, top): dgn ``period``, kandidat = SEMUA awal
    pos + j*period di seluruh pool (``radius`` diabaikan), dipilih acak dari ``top`` kandidat yg rata2 kondisi
    lambatnya sepanjang blok paling dekat (Euclid) dgn kondisi target di posisi itu. Tujuan: loncatan derau
    nyata menempel di kondisi lambat yg mirip asalnya, bukan hanya di waktu yg sama (cek_letak_lonjakan:
    di v5 loncatan NH3 K8 sintetis terjadi saat TSS ~1.633, nyata ~3.229)."""
    overlap = min(overlap, block // 2)
    span = min(block + overlap, len(pool))
    theta = np.linspace(0, np.pi / 2, overlap + 2)[1:-1][:, None]
    out = np.empty((n + span, pool.shape[1]))
    pos = 0
    hi = len(pool) - span
    if match is not None:
        cond_pool, cond_target, top = match
        cs_pool = np.vstack([np.zeros(cond_pool.shape[1]), np.cumsum(cond_pool, axis=0)])
        cs_tgt = np.vstack([np.zeros(cond_target.shape[1]), np.cumsum(cond_target, axis=0)])
    while pos < n:
        if period is not None and match is not None:
            cand = np.arange(pos % period, hi + 1, period)
            if len(cand) == 0:
                cand = np.array([(min(pos, hi) // period) * period])
            e = min(pos + span, n)
            tgt = (cs_tgt[e] - cs_tgt[pos]) / (e - pos)
            mu = (cs_pool[cand + span] - cs_pool[cand]) / span
            near = cand[np.argsort(((mu - tgt) ** 2).sum(1))[:top]]
            s = int(rng.choice(near))
        elif period is not None:
            cand = [pos + j * period for j in range(-(radius // period), radius // period + 1)
                    if 0 <= pos + j * period <= hi]
            s = int(rng.choice(cand)) if cand else (min(pos, hi) // period) * period
        elif radius is None:
            s = rng.integers(0, hi + 1)
        else:
            s = rng.integers(max(0, min(pos, hi) - radius), min(hi, pos + radius) + 1)
        seg = pool[s:s + span]
        if pos == 0:
            out[:span] = seg
        else:
            out[pos:pos + overlap] = out[pos:pos + overlap] * np.cos(theta) + seg[:overlap] * np.sin(theta)
            out[pos + overlap:pos + span] = seg[overlap:]
        pos += span - overlap
    return out[:n]


# --------------------------------------------------------------------------- #
# Jendela latih: kondisi = rata2 aksi di jendela + hari-ke akhir jendela + sin/cos jam akhir
# jendela + indikator kelompok pola (1.0 pulih / 0.0 tidak pulih).
# --------------------------------------------------------------------------- #
def build_windows(cultures, group_ids, resid, hk_all, cal_all, step_all, W, stride):
    xs, cs, ss = [], [], []
    for k in group_ids:
        X = resid[k]
        A = cultures[k][ACTION_FEATURES].to_numpy(dtype=np.float64)
        hk, cal = hk_all[k], cal_all[k]
        grp = 1.0 if pattern_group(k) == "pulih" else 0.0
        n = len(X)
        if n < W:
            continue
        for s in range(0, n - W + 1, stride):
            sl = slice(s, s + W)
            xs.append(X[sl])
            ss.append(step_all[k][sl])
            cs.append(kondisi_jendela(A[sl], hk[s + W - 1], cal[s + W - 1], grp))
    return np.asarray(xs), np.asarray(cs), np.asarray(ss)


def _batches(n, bs, rng):
    perm = rng.permutation(n)
    for i in range(0, n, bs):
        yield perm[i:i + bs]


def train_timevae(Xw, Cw, Sw, W, epochs, seed, beta=1.0, batch_size=128):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    K, cond_dim, step_dim = Xw.shape[2], Cw.shape[1], Sw.shape[2]
    model = buat_model(K, W, cond_dim, step_dim)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    Xt = torch.tensor(Xw, dtype=torch.float32, device=DEVICE)
    Ct = torch.tensor(Cw, dtype=torch.float32, device=DEVICE)
    St = torch.tensor(Sw, dtype=torch.float32, device=DEVICE).transpose(1, 2)
    for _ in range(epochs):
        for b in _batches(len(Xt), min(batch_size, len(Xt)), rng):
            xb = Xt[b].transpose(1, 2)           # (B, K, W)
            xrec, mu, lv = model(xb, Ct[b], St[b])
            rec = ((xrec - xb) ** 2).mean()
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            loss = rec + beta * kl / K
            opt.zero_grad(); loss.backward(); opt.step()
    return model


# --------------------------------------------------------------------------- #
# Generasi "mode serupa": encode JENDELA NYATA (bukan nol), sampel di sekitar laten posterior.
# Perbaikan langkah 2a: deep.gen_timevae lama memanggil
# `model.encode(torch.zeros(...), c)` -- sampel hanya dari kondisi, bukan dari data nyata.
# --------------------------------------------------------------------------- #
def gen_similar(model, cultures, group_ids, resid, hk_all, cal_all, step_all, W, seed,
                 latent_scale: float = 0.3, stride=None):
    """Jendela tumpang-tindih (default stride W/2) digabung dgn bobot Hann (tepi jendela berbobot
    kecil -> tidak ada loncatan di sambungan). Hasil = bagian halus; derau ditambah di ``synthesize``."""
    stride = stride or W // 2
    torch.manual_seed(seed + 777)
    wts = np.hanning(W + 2)[1:-1]
    model.eval()
    out = {}
    for k in group_ids:
        X = resid[k]
        A = cultures[k][ACTION_FEATURES].to_numpy(dtype=np.float64)
        hk, cal = hk_all[k], cal_all[k]
        grp = 1.0 if pattern_group(k) == "pulih" else 0.0
        n = len(X)
        if n < W:
            continue
        gen = np.zeros_like(X)
        counts = np.zeros(n)
        starts = list(range(0, n - W + 1, stride))
        if starts[-1] != n - W:
            starts.append(n - W)
        for s in starts:
            sl = slice(s, s + W)
            c = torch.tensor(kondisi_jendela(A[sl], hk[sl][-1], cal[sl][-1], grp),
                             dtype=torch.float32, device=DEVICE)[None, :]
            x_real = torch.tensor(X[sl], dtype=torch.float32, device=DEVICE)[None].transpose(1, 2)
            s_step = torch.tensor(step_all[k][sl], dtype=torch.float32, device=DEVICE)[None].transpose(1, 2)
            with torch.no_grad():
                mu, _ = model.encode(x_real, c, s_step)
                z = torch.randn_like(mu) if MODE_BIASA else mu + latent_scale * torch.randn_like(mu)
                g = model.decode(z, c, s_step)
            g = g[0].cpu().numpy().T
            gen[sl] += g * wts[:, None]
            counts[sl] += wts
        gen /= counts[:, None]
        out[k] = gen
    return out


# --------------------------------------------------------------------------- #
# Simpan hasil: format kolom sama seperti DataPipeline.read_and_resample_gabungan, supaya
# bisa langsung disambung ke pipeline paket_rlhf (main.py/train.py) sebagai transisi tambahan.
# --------------------------------------------------------------------------- #
def assemble_synthetic(cultures, synth, scalers, hk_all):
    """synth: {kultur: array sintetis dlm ruang asli (sudah dikali scale + center + tren)}."""
    frames = []
    for k, values in synth.items():
        df = cultures[k][["timestamp"] + ACTION_FEATURES].copy()
        for j, name in enumerate(STATE_FEATURES):
            df[name] = values[:, j]
        df["run_id"] = f"kultivasi_{k}_sintetis"
        df["kultur_asli"] = k
        df["kelompok_pola"] = pattern_group(k)
        df["is_treatment"] = 1
        frames.append(df[["timestamp", "run_id", "kultur_asli", "kelompok_pola", "is_treatment"]
                          + STATE_FEATURES + ACTION_FEATURES])
    return pd.concat(frames, ignore_index=True)


NOISE_BLOCK = 96   # 1 hari: blok derau empiris menjaga loncatan, autokorelasi & korelasi antar-fitur
NOISE_RADIUS = 192  # 2 hari: blok derau diambil dari sekitar waktu yg sama (bootstrap lokal)
# v6 (14 Nov 2026, eksperimen): blok derau fitur FAST_REAL dipilih menurut kemiripan kondisi lambat (lihat
# block_bootstrap ``match`` & synthesize). Mati secara bawaan supaya v5 tetap bisa diulang; nyalakan dgn env
# TIMEVAE_NOISE_MATCH=1.
NOISE_MATCH = os.environ.get("TIMEVAE_NOISE_MATCH", "0") == "1"
NOISE_MATCH_TOP = 3  # dipilih acak dari 3 hari paling mirip: variasi tetap ada
# Pembanding "TimeVAE biasa" (14 Nov 2026): jaringan & pelatihan SAMA, tetapi laten diambil dari prior N(0, I)
# (tidak meng-encode jendela nyata) dan keluaran = decoder + tren saja: tanpa derau empiris, emulasi sensor,
# BOD/TOC dari COD, maupun kisi pencatatan. Mati secara bawaan; nyalakan dgn env TIMEVAE_MODE=biasa.
MODE_BIASA = os.environ.get("TIMEVAE_MODE", "serupa") == "biasa"
# Monod-TimeVAE langkah 3 (6 Des 2026, docs/RENCANA_MONOD_TIMEVAE_2026-12-06.md): tren COD = orde-1 per kultur
# COD0 * (f_inert + (1 - f_inert) exp(-k t)) (= Monod dgn Ks >> S; dipilih di langkah 2, monod_tren_v2.py) menggantikan
# kolom COD tren median kelompok; fitur lain tetap median. Latih: residual COD = nyata - orde-1 kultur itu sendiri.
# Bangkitkan: (k, f_inert) dari kultur latih acak sekelompok + jitter log k ~ N(0, TREN_JITTER), RNG terpisah (derau
# lain tidak bergeser); COD0 = kultur acuan. t = hari_ke - 0,5 (pemasangan memakai rata2 hari [d, d+1) di titik d).
# Mati secara bawaan (v5k5 tidak berubah); nyalakan dgn env TIMEVAE_TREN=orde1.
TREN_ORDE1 = os.environ.get("TIMEVAE_TREN", "") == "orde1"
TREN_JITTER = 0.1
# Opsi 7 Des 2026 (Cara A, disetujui pengguna): sesudah jitter, k dipotong ke [min, maks] k orde-1 kultur LATIH fold itu
# (= pita filter_monod; kultur uji tidak ikut). Jitter tanpa batas membuat 13,6% run keluar pita (kualitas_monod.py).
# Mati secara bawaan; nyalakan dgn env TIMEVAE_TREN_KLIP=1 (hanya berlaku bila TIMEVAE_TREN=orde1).
TREN_KLIP = os.environ.get("TIMEVAE_TREN_KLIP", "") == "1"
# Ablasi 13 Des 2026 (review paper): TIMEVAE_TANPA_DERAU=1 melewati block bootstrap residual nyata (derau empiris) di
# synthesize -> keluaran = tren + decoder (bagian lambat) + emulasi sensor saja. Mati secara bawaan.
TANPA_DERAU = os.environ.get("TIMEVAE_TANPA_DERAU", "0") == "1"


@dataclass
class GenContext:
    cultures: dict
    ids: list
    hk_all: dict
    cal_all: dict
    resid: dict       # residual nyata terskala (setelah buang tren kelompok pola)
    scalers: dict     # {kultur: (center, scale, grid, vals)}
    step_all: dict    # kanal per langkah
    ratios: dict      # BOD/COD, TOC/COD
    sensors: dict     # {(kultur, fitur): (resolusi, sigma)}
    log_eps: dict     # {fitur: eps} fitur positif yg dimodelkan sbg log(x + eps)
    lattice: dict     # {fitur: resolusi} kisi pencatatan (nilai = kelipatan resolusi/150)
    tren_cod: dict = field(default_factory=dict)   # TREN_ORDE1: {kultur: (k, f_inert, cod0)} dipasang per kultur
    tren_log: list = field(default_factory=list)   # TREN_ORDE1: parameter yg dipakai tiap sintesis (audit)


# Fitur yg selalu positif dimodelkan di skala log (12 Nov 2026): decoder linear sempat memberi TSS K1
# & DO K12 negatif (skala TSS K1 jauh beda dari kelompoknya), dan derau sensor nyata membesar seiring
# level -- di skala log derau empiris otomatis jadi multiplikatif. eps = 1% median nyata.
# COD & NH3 dikeluarkan (13 Nov 2026): di skala log ekor kanannya memanjang (skew LOCO COD 2,41 vs
# nyata 1,36; NH3 1,47 vs 0,27). Dimodelkan linear, nilai negatif dipotong ke 0 (NONNEG_LINEAR); uji
# cepat seed 0: skew COD 1,63 vs nyata 1,72, NH3 0,59 vs 0,76, nilai terpotong <=0,5%.
# TSS dikeluarkan juga (v5, 13 Nov 2026, diagnosa_tss_nh3.py): di skala log loncatan derau yg dipindah ke
# level lebih tinggi ikut membesar -> loncatan > q99,9 sintetis 1,8x nyata, maks 1,6x; itulah penyebab TSTR
# LR TSS memburuk. Uji fold K1: linear 1,06x & 0,99x (log 1,17x & 1,08x; K11 9,5x), harga: persentil 1%
# TSS sintetis K2/K6/K7 0,3-0,5x nyata, nilai terpotong di 0 <= 1%.
LOG_FEATURES = ("do", "tds")
NONNEG_LINEAR = ("cod", "nh3", "tss")


def _to_model_space(df: pd.DataFrame, log_eps: dict) -> pd.DataFrame:
    out = df.copy()
    for c, e in log_eps.items():
        out[c] = np.log(out[c].clip(lower=0) + e)
    return out


def _from_model_space(values: np.ndarray, log_eps: dict) -> np.ndarray:
    for c, e in log_eps.items():
        j = STATE_FEATURES.index(c)
        values[:, j] = np.maximum(np.exp(values[:, j]) - e, 0.0)
    for c in NONNEG_LINEAR:
        j = STATE_FEATURES.index(c)
        values[:, j] = np.maximum(values[:, j], 0.0)
    return values


def record_lattice(values: np.ndarray, lattice: dict) -> np.ndarray:
    """Bulatkan ke kisi pencatatan data nyata (nilai per-menit CSV dibulatkan lalu dirata-rata 15 mnt ->
    kelipatan resolusi/150). Kisi ini TERLIHAT classifier pada perubahan 15-mnt fitur berentang sempit:
    discriminator d_pH 0,90 -> 0,59, d_NH3 0,72 -> 0,59 setelah dibulatkan (dicek 12 Nov 2026)."""
    for c, r in lattice.items():
        j = STATE_FEATURES.index(c)
        values[:, j] = np.round(values[:, j] * SENSOR_READINGS / r) * r / SENSOR_READINGS
    return values


def prepare_context(cultures, train_ids) -> GenContext:
    hk_all = {k: hari_ke(cultures[k]) for k in train_ids}
    cal_all = {k: calendar_sincos(cultures[k]) for k in train_ids}
    pooled = pd.concat([cultures[k][STATE_FEATURES] for k in train_ids])
    log_eps = {c: 0.01 * float(pooled[c].median()) for c in LOG_FEATURES}
    lattice = {c: r for c in STATE_FEATURES if (r := detect_resolution(pooled[c].to_numpy(np.float64)))}
    model_cult = {k: _to_model_space(cultures[k], log_eps) for k in train_ids}
    day_grid = np.arange(0, 21, 1.0)
    resid, scalers = {}, {}
    tren_cod = pasang_tren_orde1(cultures, train_ids) if TREN_ORDE1 else {}
    for group_ids_all in (PULIH, TIDAK_PULIH):
        ids = [k for k in train_ids if k in group_ids_all]
        if not ids:
            continue
        grid, vals = group_trend(model_cult, ids, day_grid, hk_all)
        for k in ids:
            tren = trend_interp(hk_all[k], grid, vals)
            if TREN_ORDE1:
                tren[:, J_COD] = kurva_orde1(hk_all[k], *tren_cod[k])
            resid[k] = model_cult[k][STATE_FEATURES].to_numpy(np.float64) - tren
        center, scale = fit_scaler(np.concatenate([resid[k] for k in ids]))
        for k in ids:
            scalers[k] = (center, scale, grid, vals)
            resid[k] = (resid[k] - center) / scale
    return GenContext(cultures, list(train_ids), hk_all, cal_all, resid, scalers,
                      step_conditions(cultures, train_ids, cal_all, action_scale(cultures, train_ids)),
                      cod_ratios(cultures, train_ids), calibrate_sensors(cultures, train_ids), log_eps, lattice,
                      tren_cod)


J_COD = STATE_FEATURES.index("cod")


def kurva_orde1(hk, k, f, cod0):
    return cod0 * (f + (1 - f) * np.exp(-k * (hk - 0.5)))


def pasang_tren_orde1(cultures, ids) -> dict:
    """{kultur: (k, f_inert, cod0)}: orde-1 dipasang ke rata2 harian COD kultur itu (cara monod_tren_v2.py)."""
    from monod_tren import harian
    from monod_tren_v2 import pasang
    out = {}
    for k in ids:
        h = harian(cultures[k])
        p, _ = pasang("orde1", {k: h}, [k], [0])
        out[k] = (float(p[0]), float(p[1]), float(h.cod.iloc[0]))
    return out


def tren_orde1_sampel(ctx, k, seed):
    """(k, f_inert) dari kultur latih acak sekelompok dgn k (+ jitter log k), COD0 dari kultur acuan k."""
    rng = np.random.default_rng([seed, k, 6122026])
    grup = PULIH if k in PULIH else TIDAK_PULIH
    donor = int(rng.choice([j for j in ctx.ids if j in grup]))
    kk, f, _ = ctx.tren_cod[donor]
    kk = kk * float(np.exp(rng.normal(0.0, TREN_JITTER)))
    if TREN_KLIP:
        semua_k = [ctx.tren_cod[j][0] for j in ctx.ids]
        kk = float(np.clip(kk, min(semua_k), max(semua_k)))
    ctx.tren_log.append({"seed": seed, "kultur": k, "donor": donor, "k": kk, "f_inert": f, "cod0": ctx.tren_cod[k][2]})
    return kk, f, ctx.tren_cod[k][2]


def context_windows(ctx: GenContext, W, stride):
    return build_windows(ctx.cultures, ctx.ids, ctx.resid, ctx.hk_all, ctx.cal_all, ctx.step_all, W, stride)


# Fitur yg dinamika dalam-harinya diambil dari data nyata (v4). TSS, radiasi & cuaca tetap skema v3
# (decoder utuh + derau = residual - rekonstruksi): uji LOCO seed 0 utk v4 penuh memperburuk RF di
# TSS (TSTR +16% -> +47%, augmentasi +1% -> +20%) & radiasi (augmentasi -5% -> +48%) -- loncatan nyata
# yg dipindah ke level lain -- dan cuaca TSTR RF/HGB +2-5 poin. Dipilih SETELAH melihat LOCO seed 0.
FAST_REAL = ("cod", "bod", "toc", "ph", "do", "tds", "nh3")
FAST_IDX = [STATE_FEATURES.index(c) for c in FAST_REAL]


def slow_part(a: np.ndarray) -> np.ndarray:
    """Bagian lambat = rata2 bergerak terpusat ``NOISE_BLOCK`` (1 hari)."""
    return pd.DataFrame(a).rolling(NOISE_BLOCK, center=True, min_periods=1).mean().to_numpy()


def noise_pool(model, ctx: GenContext, W) -> dict:
    """Derau empiris per kultur. Fitur ``FAST_REAL`` (v4, 13 Nov 2026): bagian CEPAT residual NYATA
    (residual - rata2 bergerak 1 hari) -- dinamika dalam-hari diambil dari data nyata, decoder hanya
    memberi bagian lambat (lihat ``synthesize``). Fitur lain: skema v3, komponen cepat dari (residual -
    rekonstruksi, laten = rata2 posterior), decoder memberi sisanya.
    v3 memakai (residual - rekonstruksi) dan menambah sampel decoder utuh: getaran jam-an hasil sampel
    laten membuat perubahan 15-mnt kurang berbalik arah (autokorelasi lag-1 delta DO -0,11 vs nyata
    -0,39, TDS -0,14 vs -0,45) & pola harian hilang (korelasi profil jam suhu air 0,09). Uji fold K1:
    v4 DO -0,38, TDS -0,41, profil jam suhu air 0,62."""
    recon = gen_similar(model, ctx.cultures, ctx.ids, ctx.resid, ctx.hk_all, ctx.cal_all, ctx.step_all,
                        W, seed=0, latent_scale=0.0)
    out = {}
    for k in recon:
        r = ctx.resid[k] - recon[k]
        noise = r - slow_part(r)                                   # skema v3
        noise *= noise_gain(ctx.resid[k], recon[k], noise)
        fast = ctx.resid[k] - slow_part(ctx.resid[k])              # skema v4
        if AKSI_KAUSAL:
            act = respons_aksi_penuh(model, ctx, k)
            halus = slow_part(recon[k] - act) + act
        else:
            halus = slow_part(recon[k])
        fast *= noise_gain(ctx.resid[k], halus, fast)
        noise[:, FAST_IDX] = fast[:, FAST_IDX]
        out[k] = noise
    return out


def noise_gain(resid: np.ndarray, smooth: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Penguat derau per fitur (13 Nov 2026) supaya std perubahan 15-mnt (bagian halus + derau) = nyata.
    Di data nyata derau & rekonstruksi berkorelasi negatif (sebagian loncatan sudah ditangkap decoder);
    block bootstrap memasangkan derau secara acak, jadi korelasi itu hilang dan variansnya menumpuk
    (std perubahan 15-mnt COD 1,57x, NH3 1,75x). Dgn asumsi derau bebas dari bagian halus:
    g = sqrt((var_d_nyata - var_d_halus) / var_d_derau), dibatasi [0, 1] (hanya mengecilkan)."""
    v_real, v_smooth, v_noise = (np.var(np.diff(a, axis=0), axis=0) for a in (resid, smooth, noise))
    g = np.sqrt(np.clip(v_real - v_smooth, 0.0, None) / np.maximum(v_noise, 1e-12))
    return np.clip(g, 0.0, 1.0)


# Modul dosis v8 (27 Nov 2026, langkah 3; dasar: kernel_dosis.py -> outputs/kernel_dosis_2026-11-27_v2_*). Mati secara
# bawaan (v5k5 tidak berubah); nyalakan dgn env TIMEVAE_DOSIS=kernel. Sesudah emulasi sensor & sebelum BOD/TOC dari COD
# dan kisi pencatatan (kernel ikut dibulatkan ke kisi; sensor bertingkat NH3/TSS hanya ada di K1, tidak membaca kernel):
# tiap sesi dosis di kolom aksi kultur (bin dosis berjarak <= 1 jam digabung, = uji_treatment) diberi
# kernel 'tambah' fitur terkait (efek nyata dikurangi efek yg sudah dibawa v5k5) x pengali acak U(0, faktor_atas).
# pH <- sesi NaHCO3, NH3 <- sesi molase (pengali x peringkat volume sesi dlm kultur, rata2 1), TSS <- semua sesi; DO
# hanya bila TIMEVAE_DOSIS_DO=1 (efek lemah). TDS/COD/BOD/TOC & cuaca tidak diberi kernel. Kernel sesi yg tumpang-tindih
# digabung dgn MAKS (searah efek), bukan dijumlah: efek sesi beruntun tidak terukur di data nyata. Fold LOCO: kernel
# tanpa kultur yg tidak ada di ctx.ids (kolom kultur_keluar). RNG terpisah -> derau/sensor sama persis dgn v5k5.
DOSIS_KERNEL = os.environ.get("TIMEVAE_DOSIS", "") == "kernel"
DOSIS_DO = os.environ.get("TIMEVAE_DOSIS_DO", "0") == "1"
DOSIS_FILE = os.environ.get("TIMEVAE_DOSIS_FILE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs",
                                                               "kernel_dosis_2026-11-27_v2"))
DOSIS_AKSI = {"ph": ["nahco3_dose"], "nh3": ["molasses_dose"],
              "tss": ["nahco3_dose", "molasses_dose", "algae_dose"], "do": ["nahco3_dose", "molasses_dose", "algae_dose"]}
DOSIS_GABUNG = 4
_DOSIS_TABEL = {}


def _tabel_dosis():
    if not _DOSIS_TABEL:
        _DOSIS_TABEL["kernel"] = pd.read_csv(f"{DOSIS_FILE}_Kernel.csv")
        _DOSIS_TABEL["ringkasan"] = pd.read_csv(f"{DOSIS_FILE}_Ringkasan.csv").set_index("fitur")
    return _DOSIS_TABEL["kernel"], _DOSIS_TABEL["ringkasan"]


def sesi_dosis(A: np.ndarray) -> list[tuple[int, int, float]]:
    """A: (n, kolom aksi) -> [(awal, akhir, volume)]; bin dosis berjarak <= DOSIS_GABUNG langkah digabung."""
    idx = np.flatnonzero((A > 0).any(axis=1))
    ev = []
    for i in idx:
        if ev and i - ev[-1][1] <= DOSIS_GABUNG:
            ev[-1][1] = i
        else:
            ev.append([i, i])
    return [(s, e, float(A[s:e + 1].sum())) for s, e in ev]


def tambah_kernel_dosis(values: np.ndarray, k, ctx: GenContext, seed) -> np.ndarray:
    kern, ring = _tabel_dosis()
    keluar = sorted(set(kern.kultur_keluar.unique()) - {0} - set(ctx.ids))
    keluar = keluar[0] if len(keluar) == 1 else 0
    rng = np.random.default_rng([int(seed), 8, int(k)])
    n = len(values)
    for f, kolom in DOSIS_AKSI.items():
        if f == "do" and not DOSIS_DO:
            continue
        h = kern[(kern.fitur == f) & (kern.kultur_keluar == keluar)].sort_values("H")
        arah, c = int(ring.loc[f, "arah"]), float(ring.loc[f, "faktor_atas"])
        k15 = np.interp(np.arange(4 * int(h.H.max()) + 1) / 4, h.H.to_numpy(float), h.tambah.to_numpy(float))
        ev = sesi_dosis(ctx.cultures[k][kolom].to_numpy(np.float64))
        if not ev or not np.any(k15):
            continue
        u = rng.uniform(0.0, c, len(ev))
        if f == "nh3":
            vol = np.array([v for *_, v in ev])
            u = u * 2 * (pd.Series(vol).rank().to_numpy() - 0.5) / len(vol)
        eff = np.zeros(n)
        for (s, _, _), ui in zip(ev, u):
            t0 = max(s - 1, 0)
            idx = np.arange(t0, min(t0 + len(k15), n))
            seg = ui * k15[:len(idx)]
            eff[idx] = np.where(seg * arah > eff[idx] * arah, seg, eff[idx])
        j = STATE_FEATURES.index(f)
        values[:, j] = values[:, j] + eff
        if f in NONNEG_LINEAR or f in LOG_FEATURES:
            values[:, j] = np.maximum(values[:, j], 0.0)
    return values


def synthesize(model, ctx: GenContext, W, seed, latent_scale, pool: dict) -> dict:
    """Satu ronde: {kultur: array STATE_FEATURES satuan asli} = decoder (fitur FAST_REAL: bagian
    lambatnya saja) + derau empiris
    kultur itu (block bootstrap sejalan jam) -> skala model + tren -> balik dari log -> emulasi sensor
    -> BOD/TOC dari COD -> kisi pencatatan."""
    rng = np.random.default_rng(seed + 1)
    smooth = gen_similar(model, ctx.cultures, ctx.ids, ctx.resid, ctx.hk_all, ctx.cal_all, ctx.step_all,
                         W, seed, latent_scale=latent_scale)
    out = {}
    for k, g in smooth.items():
        g = g.copy()
        center, scale, grid, vals = ctx.scalers[k]
        base = center + trend_interp(ctx.hk_all[k], grid, vals)
        if TREN_ORDE1:
            base[:, J_COD] = center[J_COD] + kurva_orde1(ctx.hk_all[k], *tren_orde1_sampel(ctx, k, seed))
        if MODE_BIASA:
            out[k] = _from_model_space(g * scale + base, ctx.log_eps)
            continue
        if AKSI_KAUSAL:   # v7: haluskan bagian decoder utama saja, respons aksi ditambah sesudahnya (tetap kausal)
            act = respons_aksi_penuh(model, ctx, k)
            g[:, FAST_IDX] = slow_part(g - act)[:, FAST_IDX] + act[:, FAST_IDX]
        else:
            g[:, FAST_IDX] = slow_part(g)[:, FAST_IDX]
        slow = _from_model_space(g * scale + base, ctx.log_eps)
        if NOISE_MATCH:
            # pencocokan kondisi HANYA utk FAST_REAL; TSS/radiasi/cuaca tetap bootstrap lokal v5 (uji cepat
            # v6 semua-fitur: blok mirip terpilih berulang -> loncatan TSS > q99,9 1,4-1,6x nyata, RF TSS
            # K11/K13 memburuk). Korelasi delta lintas kedua kelompok di data nyata |r| <= 0,02.
            rest = [i for i in range(g.shape[1]) if i not in FAST_IDX]
            nz = np.empty_like(g)
            nz[:, FAST_IDX] = block_bootstrap(pool[k][:, FAST_IDX], len(g), NOISE_BLOCK, rng, period=NOISE_BLOCK,
                                              match=(slow_part(ctx.resid[k]), slow_part(g), NOISE_MATCH_TOP))
            nz[:, rest] = block_bootstrap(pool[k][:, rest], len(g), NOISE_BLOCK, rng, radius=NOISE_RADIUS,
                                          period=NOISE_BLOCK)
            g = g + nz
        elif not TANPA_DERAU:
            g = g + block_bootstrap(pool[k], len(g), NOISE_BLOCK, rng, radius=NOISE_RADIUS, period=NOISE_BLOCK)
        v = _from_model_space(g * scale + base, ctx.log_eps)
        v = apply_sensors(v, k, ctx.sensors, rng)
        if DOSIS_KERNEL:   # sesudah sensor: rng.multinomial memakai jumlah angka acak yg bergantung nilai -> bila kernel
            v = tambah_kernel_dosis(v, k, ctx, seed)   # masuk sebelumnya, derau kultur berikutnya ikut bergeser
        v = derive_from_cod(v, ctx.ratios, slow)
        out[k] = record_lattice(v, ctx.lattice)
    return out


def run_full(cultures, train_ids, hk_all, cal_all, w, stride, epochs, seed, latent_scale,
             out_dir=None):
    """Satu pemanggilan latih+generate+rakit, dipakai baik oleh main() (CLI) maupun notebook.
    (hk_all/cal_all dihitung ulang di ``prepare_context``; argumen dipertahankan utk notebook lama.)"""
    ctx = prepare_context(cultures, train_ids)
    Xw, Cw, Sw = context_windows(ctx, w, stride)
    print(f"jendela latih: {Xw.shape} (W={w}, stride={stride}), kultur={train_ids}, perangkat={DEVICE}")
    model = train_timevae(Xw, Cw, Sw, w, epochs, seed)
    values = synthesize(model, ctx, w, seed, latent_scale, noise_pool(model, ctx, w))
    frame = assemble_synthetic(cultures, values, ctx.scalers, ctx.hk_all)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"synth_similar_seed{seed}.csv")
        frame.to_csv(path, index=False)
        print(f"-> {path} ({len(frame)} baris, {frame['run_id'].nunique()} kultur sintetis)")
    return model, frame


# --------------------------------------------------------------------------- #
# Orkestrasi
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET_PATH)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w", type=int, default=W_DEFAULT)
    ap.add_argument("--stride", type=int, default=STRIDE_DEFAULT)
    ap.add_argument("--latent-scale", type=float, default=0.3)
    ap.add_argument("--out", default=None, help="folder output CSV (default: tidak disimpan)")
    ap.add_argument("--quick", action="store_true", help="cek cepat: 2 kultur, W kecil, 2 epoch")
    args = ap.parse_args(argv)

    cultures = load_cultures(args.dataset)
    train_ids = sorted(cultures.keys())
    if args.quick:
        train_ids = train_ids[:2]
        args.epochs, args.w, args.stride = 2, 16, 8

    hk_all = {k: hari_ke(cultures[k]) for k in train_ids}
    cal_all = {k: calendar_sincos(cultures[k]) for k in train_ids}

    out_dir = args.out or (None if args.quick else "outputs")
    _, frame = run_full(cultures, train_ids, hk_all, cal_all, args.w, args.stride,
                         args.epochs, args.seed, args.latent_scale, out_dir=out_dir)

    for k in train_ids:
        real_mean = cultures[k]["cod"].mean()
        synth_mean = frame.loc[frame["kultur_asli"] == k, "cod"].mean()
        print(f"  kultur {k} ({pattern_group(k)}): COD asli rata2={real_mean:.1f}, "
              f"COD sintetis rata2={synth_mean:.1f}")

    print("selesai (--quick, hasil belum disimpan)" if args.quick else "selesai")


if __name__ == "__main__":
    sys.exit(main())

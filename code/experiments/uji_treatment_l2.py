"""Uji treatment langkah 2: apakah generator v5 (TimeVAE mode serupa) bereaksi terhadap dosis? (15 Nov 2026)

Dipanggil lewat ``python uji_treatment.py --langkah 2 [--seeds ...]``. Butuh ``outputs/uji_treatment_l1_kejadian.csv``
dan model v5 ``outputs/scale2000_v5/timevae_v2_seed<m>.pt`` (dilatih ``bangkitkan_skala.py`` di 13 kultur, konteks
``prepare_context(semua kultur)``). Tidak melatih ulang dan tidak mengubah perilaku ``timevae_similar``.

Cara kerja: aksi masuk ke TimeVAE lewat (a) vektor kondisi = rata-rata aksi per jendela dan (b) kanal per langkah
(aksi terskala, ``step_conditions``) di encoder & decoder. Untuk tiap kejadian dosis langkah 1 (NaHCO3/molase/alga,
subset ``semua``) di kultur k, kultur k dibangkitkan ulang dgn model seed m:
    ``fakta`` = aksi asli; ``nol`` = aksi itu dinolkan di bin [s, e]; ``ganda`` = aksi itu x2 di [s, e].
Skala aksi (``action_scale``) tetap dari data asli; laten, blok derau empiris, dan emulasi sensor memakai seed yang
sama, jadi selisih hanya berasal dari aksi. Efek per kejadian, jendela sama dgn langkah 3:
    efek (nol)   = rata2(x_fakta - x_nol)[e+h-3 .. e+h],  efek (ganda) = rata2(x_ganda - x_fakta)[...]
dihitung utk (1) ``keluaran`` = data sintetis akhir (``synthesize``, yg dipakai melatih world model) dan
(2) ``decoder`` = keluaran decoder utuh (``gen_similar`` -> satuan asli), utk melihat apakah decoder bereaksi
walau bagian cepat COD/pH/DO/TDS/NH3 (``FAST_REAL``) di keluaran akhir diambil dari derau nyata.
Ringkasan memakai ``uji_treatment_l3.ringkas`` / ``dosis_besar`` (model = TimeVAE_v5, latih = keluaran/decoder).
Cek sebab-akibat: efek yg sama juga dihitung di jendela SEBELUM dosis (``horizon_jam`` = -1: [s-4, s-1]; -24:
[s-99, s-96]). Generator kausal seharusnya memberi 0 di sana; TimeVAE memakai rata-rata aksi per jendela 24 jam
dan conv dua arah, jadi bisa "bocor" ke masa lalu. Baris ini tidak punya padanan efek nyata langkah 1.
"""
from __future__ import annotations

import dataclasses
import os
import time

import numpy as np
import pandas as pd
import torch

from config import ACTION_FEATURES, STATE_FEATURES
from models.timevae_similar import (AKSI_KAUSAL, DEVICE, _from_model_space, buat_model, action_scale, context_windows, gen_similar,
                             noise_pool, prepare_context, step_conditions, synthesize, trend_interp)
from experiments.uji_treatment_l3 import AKSI_KOLOM, H_LANGKAH, SKENARIO, kejadian_l1

W, STRIDE, LATENT_SCALE = 96, 8, 0.3          # sama dgn bangkitkan_skala.py (v5)
MODEL_DIR = os.environ.get("UJI_L2_MODEL_DIR", os.path.join("outputs", "scale2000_v5"))  # v7: scale2000_v7 + TIMEVAE_AKSI=kausal
FITUR = ["ph", "nh3", "tss", "do", "cod", "solar_radiation"]


def muat_model(ctx, seed):
    Xw, Cw, Sw = context_windows(ctx, W, STRIDE)
    st = torch.load(os.path.join(MODEL_DIR, f"timevae_v2_seed{seed}.pt"), map_location=DEVICE)
    if any(k.startswith("head.") for k in st) != AKSI_KAUSAL:
        raise SystemExit(f"Model di {MODEL_DIR} tidak cocok dgn TIMEVAE_AKSI={os.environ.get('TIMEVAE_AKSI', 'v5')}")
    model = buat_model(Xw.shape[2], W, Cw.shape[1], Sw.shape[2])
    model.load_state_dict(st)
    model.eval()
    return model


def cek_reproduksi(model, ctx, pool, seed):
    """Bangkitkan ronde 0 semua kultur seperti bangkitkan_skala.py, bandingkan dgn CSV skala 2000 (sebelum
    filter fisika baris tidak diubah, run yg lolos dibandingkan)."""
    vals = synthesize(model, ctx, W, seed * 10_000, LATENT_SCALE, pool)
    f = pd.read_csv(os.path.join(MODEL_DIR, f"synth_scale2000_m{seed}_filtered.csv"),
                    usecols=["run_id"] + STATE_FEATURES)
    beda = []
    for k, v in vals.items():
        g = f[f.run_id == f"kultivasi_{k}_sintetis_m{seed}_v0"]
        if len(g) == len(v):
            beda.append(float(np.nanmax(np.abs(g[STATE_FEATURES].to_numpy(float) - v))))
    return len(beda), (max(beda) if beda else np.nan)


def bangkitkan(model, ctx, pool, k, A_mod, seed):
    """Kultur k dgn aksi A_mod -> (keluaran akhir, decoder utuh), satuan asli, (n, 12)."""
    cult = dict(ctx.cultures)
    df = ctx.cultures[k].copy()
    df[ACTION_FEATURES] = A_mod
    cult[k] = df
    step = dict(ctx.step_all)
    step[k] = step_conditions({k: df}, [k], ctx.cal_all, ctx.act_scale)[k]
    c = dataclasses.replace(ctx, cultures=cult, step_all=step, ids=[k])
    akhir = synthesize(model, c, W, seed * 10_000, LATENT_SCALE, pool)[k]
    g = gen_similar(model, c.cultures, [k], c.resid, c.hk_all, c.cal_all, c.step_all, W, seed * 10_000,
                    latent_scale=LATENT_SCALE)[k]
    center, scale, grid, vals = ctx.scalers[k]
    dec = _from_model_space(g * scale + center + trend_interp(ctx.hk_all[k], grid, vals), ctx.log_eps)
    return akhir, dec


def jalankan(cultures, pre, seeds, l1_path):
    l1 = kejadian_l1(l1_path)
    ctx = prepare_context(cultures, sorted(cultures.keys()))
    ctx.act_scale = action_scale(cultures, ctx.ids)   # skala aksi asli, dipakai juga utk aksi yg diubah
    parts = f"{pre}_parts"
    os.makedirs(parts, exist_ok=True)
    fi = [STATE_FEATURES.index(c) for c in FITUR]
    for sd in seeds:
        model = pool = None
        for k in ctx.ids:
            fk = os.path.join(parts, f"s{sd}_K{k}.csv")
            if os.path.exists(fk):
                continue
            if model is None:
                model = muat_model(ctx, sd)
                pool = noise_pool(model, ctx, W)
                n, mx = cek_reproduksi(model, ctx, pool, sd)
                print(f"seed {sd}: cek reproduksi skala2000 v0: {n} kultur dibandingkan, maks |selisih| = {mx:.3g}",
                      flush=True)
            t0 = time.time()
            d = ctx.cultures[k]
            pos = pd.Series(np.arange(len(d)), index=pd.to_datetime(d.timestamp))
            A0 = d[ACTION_FEATURES].to_numpy(float)
            ev = l1[l1.kultur == k][["aksi", "t_mulai", "lama_bin"]].drop_duplicates()
            rows = []
            if not ev.empty:
                base = bangkitkan(model, ctx, pool, k, A0, sd)
                for r in ev.itertuples():
                    s = int(pos[r.t_mulai])
                    e = s + int(r.lama_bin) - 1
                    j = ACTION_FEATURES.index(AKSI_KOLOM[r.aksi])
                    alt = {}
                    for sk, fak in (("nol", 0.0), ("ganda", 2.0)):
                        A = A0.copy()
                        A[s:e + 1, j] *= fak
                        alt[sk] = bangkitkan(model, ctx, pool, k, A, sd)
                    jendela = {jam: slice(e + h - 3, e + h + 1) for jam, h in H_LANGKAH.items() if e + h < len(d)}
                    jendela.update({jam: w for jam, w in ((-1, slice(s - 4, s)), (-24, slice(s - 99, s - 95))) if w.start >= 0})
                    for jam, w in jendela.items():
                        for bi, bagian in enumerate(("keluaran", "decoder")):
                            for sk, dlt in (("nol", base[bi] - alt["nol"][bi]), ("ganda", alt["ganda"][bi] - base[bi])):
                                for jj in fi:
                                    rows.append({"model": "TimeVAE_v7" if AKSI_KAUSAL else "TimeVAE_v5", "latih": bagian, "seed": sd, "kultur": k,
                                                 "aksi": r.aksi, "t_mulai": r.t_mulai, "horizon_jam": jam,
                                                 "skenario": sk, "fitur": STATE_FEATURES[jj],
                                                 "efek_model": float(np.nanmean(dlt[w, jj]))})
            pd.DataFrame(rows).to_csv(fk, index=False)
            print(f"seed {sd} K{k}: {len(ev)} kejadian, {time.time() - t0:.0f}s", flush=True)
    kej = pd.concat([pd.read_csv(os.path.join(parts, p), parse_dates=["t_mulai"]) for p in sorted(os.listdir(parts))
                     if p.endswith(".csv") and os.path.getsize(os.path.join(parts, p)) > 5], ignore_index=True)
    kej = kej.merge(l1[["aksi", "kultur", "generasi", "t_mulai", "horizon_jam", "fitur", "efek", "z",
                        "mad_pembanding", "harapan_neraca_massa", "volume_ml"]],
                    on=["aksi", "kultur", "t_mulai", "horizon_jam", "fitur"], how="left")
    kej["generasi"] = np.where(kej.kultur <= 9, "K1-9", "K10-16")
    return kej[kej.horizon_jam > 0].dropna(subset=["efek"]), kej


def sebelum_sesudah(kej_all: pd.DataFrame) -> pd.DataFrame:
    """Median |efek| per kejadian (rata2 seed) di jendela sebelum (-24, -1 jam) vs sesudah (1, 4 jam) dosis."""
    ev = (kej_all.groupby(["latih", "skenario", "aksi", "fitur", "horizon_jam", "kultur", "t_mulai"], as_index=False)
                 .efek_model.mean())
    ev["abs_efek"] = ev.efek_model.abs()
    t = ev.pivot_table(index=["latih", "skenario", "aksi", "fitur"], columns="horizon_jam", values="abs_efek",
                       aggfunc="median")
    t.columns = [f"median_abs_efek_jam_{c:+d}" for c in t.columns]
    n = ev[ev.horizon_jam == 1].groupby(["latih", "skenario", "aksi", "fitur"]).size().rename("n_kejadian")
    return t.join(n).reset_index()

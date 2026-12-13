"""Filter fisika Monod (COD orde-1) utk run sintetis -- cadangan "v8 + filter Monod" (keputusan pengguna 6 Des 2026:
bila Monod-TimeVAE kurang bagus, pakai TimeVAE v8 + filter fisika Monod).

Bentuk: orde-1 dari monod_tren_v2.py langkah 2 (bentuk Monod teridentifikasi; COD = COD0 (f + (1-f) e^{-k t})).
Per fold LOCO: pita dari kultur NYATA LATIH saja (kultur uji tidak ikut -> tidak bocor):
  k dalam [min, max] k nyata, f_inert <= max f nyata, nRMSE pasangan orde-1 <= max nRMSE nyata.
Run sintetis (rata2 harian COD; hari = indeks baris // 96, run sintetis dibangkitkan kontinu dari hari 0) di luar pita
dibuang utuh. Cek awal 6 Des (seed 0, 6 fold, v8): yg keluar pita mis. sintetis K1 (k di batas 5), K8 (k 2,6).
    from filter_monod import saring; t_lolos, lap = saring(t, latih_ids)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from monod_tren import harian
from monod_tren_v2 import pasang
from timevae_similar import DATASET_PATH, load_cultures


def pasang_orde1(h: pd.DataFrame) -> tuple[float, float, float]:
    """(k, f_inert, nRMSE harian hari >= 1) dari tabel harian berkolom cod (indeks = hari)."""
    p, _ = pasang("orde1", {0: h}, [0], [0])
    k, f = float(p[0]), float(p[1])
    y = h.cod.iloc[0] * (f + (1 - f) * np.exp(-k * h.index.to_numpy(float)))
    nr = float(np.sqrt(np.mean((y[1:] - h.cod.to_numpy(float)[1:]) ** 2)) / max(h.cod.std(), 1e-6))
    return k, f, nr


@lru_cache(maxsize=None)
def _nyata() -> dict:
    c = load_cultures(DATASET_PATH)
    return {k: pasang_orde1(harian(c[k])) for k in c}


def pita(latih_ids) -> dict:
    v = np.array([_nyata()[j] for j in latih_ids if j in _nyata()])
    assert len(v) >= 5, latih_ids
    return {"k_min": v[:, 0].min(), "k_max": v[:, 0].max(), "f_max": v[:, 1].max(), "nrmse_max": v[:, 2].max()}


def saring(t: pd.DataFrame, latih_ids) -> tuple[pd.DataFrame, pd.DataFrame]:
    """t = synth_transitions (kolom run_id, s_cod, s_tss). -> (baris run yg lolos, laporan per run)."""
    b = pita(tuple(sorted(latih_ids)))
    lap = []
    for rid, g in t.groupby("run_id", sort=False):
        h = pd.DataFrame({"hari": np.arange(len(g)) // 96, "cod": g.s_cod.to_numpy(float),
                          "tss": g.s_tss.to_numpy(float)}).groupby("hari").mean()
        k, f, nr = pasang_orde1(h)
        lolos = b["k_min"] <= k <= b["k_max"] and f <= b["f_max"] and nr <= b["nrmse_max"]
        lap.append({"run_id": rid, "k": k, "f_inert": f, "nrmse": nr, "lolos": lolos, **b})
    lap = pd.DataFrame(lap)
    return t[t.run_id.isin(lap.loc[lap.lolos, "run_id"])], lap

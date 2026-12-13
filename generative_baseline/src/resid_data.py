"""Tahap 3 langkah 1 — data residual (nyata − ODE hybrid v4) untuk melatih TimeVAE residual.

Rancangan: ``docs/RANCANGAN_HYBRID_TIMEVAE.md``. Per seed s:
  - in-sample: model ``hybrid_ode_ude_amm_seed<s>.pt`` pada 14 kultur latih
    -> ``outputs/resid_hybrid_seed<s>.npz``
  - LOCO: model lipatan ``hybrid_loco/..._seed<s>_ho<k>.pt`` pada 13 kultur (holdout k dibuang)
    -> ``outputs/resid_hybrid_loco/resid_hybrid_seed<s>_ho<k>.npz``

Isi npz (baris = jam, urut waktu dalam tiap kultur, kultur bertumpuk):
  resid (N,4)  ``hybrid_gen.to_resid``: COD di ruang log(COD + 10), state lain selisih biasa
  pred (N,4)   lintasan ODE murni (untuk cek Spearman ODE tanpa residual)
  u (N,5)      input ODE (cahaya, suhu air, pH, aerator, DO jenuh) -> kondisi TimeVAE opsional
  kultivasi (N,), sensor_lama (N,) 0/1 (K1–9: sensor NH3 lama, noise besar)
  states, u_names

NH3 K1–9 ikut disimpan; ``sensor_lama`` dipakai sebagai kanal kondisi atau untuk membuang
kanal NH3 kultur itu saat latih (``hybrid_gen.fit_residual_ar`` membuangnya).

    python -m src.resid_data            # semua seed config, in-sample + LOCO
    python -m src.resid_data --quick    # self-check seed 0, tanpa tulis output
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from . import hybrid_ode as H
from .baselines import base
from .baselines import hybrid_gen as G

U_NAMES = ["2_light(Lux)", "1_temp_air(C)", "1_ph", "Aerator_RU (L/s)", "do_sat(mg/L)"]
LOCO_DIR = os.path.join(base.OUTPUTS_DIR, "resid_hybrid_loco")


def residuals(df, model_path: str, cultures: list[int]) -> dict:
    m = G.load_model(model_path)
    R, P, U, K = [], [], [], []
    for k in cultures:
        y, u, imp = H.culture_arrays(df, k)
        pred = G.rollout(m, y[0], u, imp)
        R.append(G.to_resid(y.numpy().astype(float), pred)); P.append(pred)
        U.append(u.numpy().astype(float)); K.append(np.full(len(y), k))
    kult = np.concatenate(K)
    return {"resid": np.concatenate(R), "pred": np.concatenate(P), "u": np.concatenate(U),
            "kultivasi": kult, "sensor_lama": (kult < G.NH3_NEW_SENSOR).astype(np.int8),
            "states": np.array(H.STATES), "u_names": np.array(U_NAMES)}


def selfcheck(cfg, df):
    train = list(cfg["splits"]["train"])
    d = residuals(df, G.model_path(0), train)
    assert np.isfinite(d["resid"]).all(), "residual tidak hingga"
    assert set(d["kultivasi"]) == set(train)
    # rekonstruksi: pred + resid = data nyata
    k = train[0]
    y = H.culture_arrays(df, k)[0].numpy().astype(float)
    sel = d["kultivasi"] == k
    y[:, G.J_COD] = np.maximum(y[:, G.J_COD], 0)  # to_resid memotong COD < 0
    assert np.allclose(G.add_resid(d["pred"][sel], d["resid"][sel]), y, atol=1e-3)
    ho = train[0]
    dl = residuals(df, G.model_path(0, ho), [c for c in train if c != ho])
    assert ho not in set(dl["kultivasi"]), "kultur holdout bocor"
    for j, s in enumerate(H.STATES):
        print(f"{s:22s} rerata {d['resid'][:, j].mean():8.3f}  sd {d['resid'][:, j].std():8.3f}")
    print(f"self-check OK; N = {len(d['resid'])} jam, LOCO ho{ho}: {len(dl['resid'])} jam")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="self-check saja")
    args = ap.parse_args()
    cfg, df, _ = base.load_prepared()
    if args.quick:
        selfcheck(cfg, df)
        return
    train = list(cfg["splits"]["train"])
    os.makedirs(LOCO_DIR, exist_ok=True)
    for s in cfg["seeds"]:
        if not os.path.exists(G.model_path(s)):
            print(f"lewati seed {s}: {G.model_path(s)} belum ada")
            continue
        np.savez(os.path.join(base.OUTPUTS_DIR, f"resid_hybrid_seed{s}.npz"),
                 **residuals(df, G.model_path(s), train))
        for ho in train:
            p = G.model_path(s, ho)
            if not os.path.exists(p):
                print(f"lewati seed {s} ho{ho}: model belum ada")
                continue
            np.savez(os.path.join(LOCO_DIR, f"resid_hybrid_seed{s}_ho{ho}.npz"),
                     **residuals(df, p, [c for c in train if c != ho]))
        print(f"seed {s} selesai")
    print("-> outputs/resid_hybrid_seed*.npz & outputs/resid_hybrid_loco/")


if __name__ == "__main__":
    sys.exit(main())

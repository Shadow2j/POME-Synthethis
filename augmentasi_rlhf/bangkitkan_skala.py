"""Bangkitkan ~2000 kultivasi sintetis (5 model x 31 ronde x 13 kultur) dgn TimeVAE decoder v2
(12 Nov 2026): kanal per langkah, jendela tumpang-tindih Hann, derau EMPIRIS per kultur (residual
nyata - rekonstruksi model, block bootstrap 1 hari), emulasi sensor bertingkat per (kultur, fitur),
BOD/TOC dari COD -- semua di ``timevae_similar.prepare_context`` / ``synthesize``. Output ke folder
BARU; data decoder lama di ``outputs/scale2000/`` tidak tertimpa.

Jalankan:
    python bangkitkan_skala.py --seeds 0            # satu model dulu, lalu evaluasi
    python bangkitkan_skala.py --seeds 1 2 3 4      # sisanya

--muat-model DIR (27 Nov 2026, v8): bobot TimeVAE dimuat dari DIR/timevae_v2_seed<k>.pt (tidak dilatih ulang, .pt tidak
disalin), jadi beda dgn generator asal hanya dari opsi env (mis. TIMEVAE_DOSIS=kernel):
    $env:TIMEVAE_PAKAI_K5=1; $env:TIMEVAE_DOSIS="kernel"
    python bangkitkan_skala.py --muat-model outputs/scale2000_v5k5 --rounds 29 --out-dir outputs/scale2000_v8
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

import physics_filter as pf
from config import STATE_FEATURES
from timevae_similar import (
    DATASET_PATH, DEVICE, assemble_synthetic, buat_model, context_windows, load_cultures, noise_pool,
    prepare_context, synthesize, train_timevae,
)

TARGET_KULTUR = 2000
N_MODELS = 5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(N_MODELS)))
    ap.add_argument("--rounds", type=int, default=None, help="default: ceil(2000/13/5) = 31")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--w", type=int, default=96)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--latent-scale", type=float, default=0.3)
    ap.add_argument("--out-dir", default=os.path.join("outputs", "scale2000_v3"))
    ap.add_argument("--muat-model", default=None, help="folder berisi timevae_v2_seed<k>.pt; tanpa latih ulang")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    ada = [s for s in args.seeds if os.path.exists(os.path.join(args.out_dir, f"synth_scale2000_m{s}_filtered.csv"))]
    if ada:
        raise SystemExit(f"Menolak menimpa {args.out_dir}/synth_scale2000_m{ada}_filtered.csv")
    cultures = load_cultures(DATASET_PATH)
    ctx = prepare_context(cultures, sorted(cultures.keys()))
    rounds = args.rounds or math.ceil(math.ceil(TARGET_KULTUR / len(ctx.ids)) / N_MODELS)
    Xw, Cw, Sw = context_windows(ctx, args.w, args.stride)
    print(f"{len(ctx.ids)} kultur, jendela latih {Xw.shape}, kanal per langkah {Sw.shape[2]}, {rounds} ronde/model")
    print("rasio dari COD:", ctx.ratios)
    print("sensor bertingkat (kultur, fitur) -> (resolusi, sigma):", ctx.sensors)

    for seed in args.seeds:
        t0 = time.time()
        if args.muat_model:
            model = buat_model(Xw.shape[2], args.w, Cw.shape[1], Sw.shape[2])
            model.load_state_dict(torch.load(os.path.join(args.muat_model, f"timevae_v2_seed{seed}.pt"), map_location=DEVICE))
            model.eval()
        else:
            model = train_timevae(Xw, Cw, Sw, args.w, args.epochs, seed)
            torch.save(model.state_dict(), os.path.join(args.out_dir, f"timevae_v2_seed{seed}.pt"))
        pool = noise_pool(model, ctx, args.w)
        sd = np.std(np.concatenate(list(pool.values())), axis=0)
        print(f"model seed {seed}: latih selesai {time.time() - t0:.0f}s; std derau empiris (terskala): "
              f"{dict(zip(STATE_FEATURES, sd.round(3)))}", flush=True)

        frames = []
        for r in range(rounds):
            values = synthesize(model, ctx, args.w, seed * 10_000 + r, args.latent_scale, pool)
            frame = assemble_synthetic(cultures, values, ctx.scalers, ctx.hk_all)
            frame["run_id"] = frame["run_id"] + f"_m{seed}_v{r}"
            frames.append(frame)
        gabungan = pd.concat(frames, ignore_index=True)
        del frames
        bersih, _ = pf.filter_synthetic(gabungan, drop_bad_runs=True)
        path = os.path.join(args.out_dir, f"synth_scale2000_m{seed}_filtered.csv")
        bersih.to_csv(path, index=False)
        print(f"  -> {path}: {bersih.run_id.nunique()}/{gabungan.run_id.nunique()} kultivasi lolos filter fisika, "
              f"{len(bersih)} baris, total {time.time() - t0:.0f}s", flush=True)
        del gabungan, bersih
        gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())

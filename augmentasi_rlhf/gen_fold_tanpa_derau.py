"""Ablasi review paper 13 Des 2026: Monod-TimeVAE (monodk) TANPA block bootstrap residual nyata, seed 0.

Sama persis dgn cache loco_gen_gen_monodk (ml_loco._generate_fold, 3 ronde, 200 epoch, W=96, latent 0,3,
TIMEVAE_TREN=orde1 TIMEVAE_TREN_KLIP=1), kecuali TIMEVAE_TANPA_DERAU=1. Satu proses per fold agar bisa paralel.
    python gen_fold_tanpa_derau.py 1 2 4      # -> outputs/loco_gen_gen_monodknn/synth_transitions_fold<k>.csv
"""
import os
import sys

os.environ.update(TIMEVAE_PAKAI_K5="1", TIMEVAE_TREN="orde1", TIMEVAE_TREN_KLIP="1", TIMEVAE_TANPA_DERAU="1")

from ml_loco import FOLDS, _generate_fold  # noqa: E402
from timevae_similar import DATASET_PATH, load_cultures  # noqa: E402

if __name__ == "__main__":
    cultures = load_cultures(DATASET_PATH)
    for k in map(int, sys.argv[1:]):
        train_ids = [f for f in FOLDS if f != k]
        cache = os.path.join("outputs", "loco_gen_gen_monodknn", f"synth_transitions_fold{k}.csv")
        t = _generate_fold(cultures, train_ids, 3, 200, 0, cache)
        assert k not in set(t["kultur_asli"]), f"BOCOR fold {k}"
        print(f"fold {k}: {len(t)} transisi, kultur {sorted(t['kultur_asli'].unique())}", flush=True)

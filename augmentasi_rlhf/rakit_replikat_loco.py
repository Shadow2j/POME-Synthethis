"""Rakit replikat sintetis 14 kultur ber-timestamp dari cache LOCO yg SUDAH ADA (7 Des 2026; tanpa latih ulang generator).

Utk uji kepatuhan pola dosis (durasi_tss_do_ph.py --sumber sintetis -> kepatuhan_pola_dosis.py) pada generator yg hanya
punya keluaran LOCO (Monod-TimeVAE monodk, 5 pembanding). 1 replikat = 1 seed generator (m<seed>), 14 kultur:
  kultur j diambil dari cache fold k != j (k = fold berikutnya setelah j, berputar; model fold itu dilatih dgn 13 kultur
  TERMASUK j, setara replikat v5k5/v8 lama yg dilatih dgn 14 kultur), ronde v0 (bila run v0 kultur j tidak utuh di fold
  itu -> ronde v1/v2, lalu fold berikutnya; tercatat di _log.csv).
Cache LOCO menyimpan transisi (s_t, a_t, delta) tanpa timestamp, urut waktu, hanya pasangan bin berurutan 15 menit.
Timestamp dipasang ulang dari kultur nyata: run diterima hanya bila jumlah transisinya = jumlah pasangan berurutan nyata DAN
aksi tiap transisi = aksi nyata di bin itu (assert). State bin t = s_t; bin sesudah pasangan terakhir segmen = s_t + delta.
Keluaran (menolak menimpa): outputs/replikat_loco_<g>/synth_scale2000_m<seed>_filtered.csv (format durasi_tss_do_ph
--sint-dir; run_id kultivasi_<j>_sintetis_m<seed>_v0) + _log.csv.
    python rakit_replikat_loco.py --gen monodk --seeds 0 1 2 3 4
"""
from __future__ import annotations

import os

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import argparse  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import ACTION_FEATURES, STATE_FEATURES  # noqa: E402
from ml_loco import A_COLS, FOLDS, S_COLS, D_COLS  # noqa: E402
from timevae_similar import DATASET_PATH, load_cultures  # noqa: E402


def pasangan(d: pd.DataFrame) -> np.ndarray:
    dt = d.timestamp.diff().dt.total_seconds().to_numpy()[1:]
    return np.where(np.abs(dt - 900) <= 60)[0]


def rakit_kultur(j, d, P, caches):
    """-> (DataFrame state ber-timestamp, info) atau (None, info)."""
    urut = FOLDS[FOLDS.index(j) + 1:] + FOLDS[:FOLDS.index(j)]
    for k in urut:
        t = caches[k]
        for r in range(3):
            run = t[t.run_id == f"kultivasi_{j}_sintetis_v{r}"]
            if len(run) != len(P):
                continue
            a_nyata = d[ACTION_FEATURES].to_numpy(float)[P]
            if not np.allclose(run[A_COLS].to_numpy(float), a_nyata, atol=1e-9, equal_nan=True):
                continue
            S = np.full((len(d), len(STATE_FEATURES)), np.nan)
            S[P + 1] = run[S_COLS].to_numpy(float) + run[D_COLS].to_numpy(float)
            S[P] = run[S_COLS].to_numpy(float)
            out = pd.DataFrame(S, columns=STATE_FEATURES)
            out.insert(0, "timestamp", d.timestamp.to_numpy())
            out[ACTION_FEATURES] = d[ACTION_FEATURES].to_numpy()
            out = out[~np.isnan(S).all(axis=1)]
            return out, {"kultur": j, "fold_sumber": k, "ronde": f"v{r}", "n_transisi": len(run), "n_baris": len(out)}
    return None, {"kultur": j, "fold_sumber": None, "ronde": None, "n_transisi": 0, "n_baris": 0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = ap.parse_args(argv)
    od = os.path.join("outputs", f"replikat_loco_{a.gen}")
    os.makedirs(od, exist_ok=True)
    cultures = load_cultures(DATASET_PATH)
    log = []
    for s in a.seeds:
        f = os.path.join(od, f"synth_scale2000_m{s}_filtered.csv")
        if os.path.exists(f):
            raise SystemExit(f"Menolak menimpa {f}")
        src = os.path.join("outputs", f"loco_gen_gen_{a.gen}" + ("" if s == 0 else f"_s{s}"))
        caches = {k: pd.read_csv(os.path.join(src, f"synth_transitions_fold{k}.csv")) for k in FOLDS}
        parts = []
        for j in FOLDS:
            d = cultures[j].sort_values("timestamp", kind="stable").reset_index(drop=True)
            out, info = rakit_kultur(j, d, pasangan(d), caches)
            log.append({"seed": s, **info})
            if out is None:
                print(f"seed {s} K{j}: TIDAK ada run utuh di fold mana pun", flush=True)
                continue
            assert info["fold_sumber"] != j
            out.insert(1, "run_id", f"kultivasi_{j}_sintetis_m{s}_v0")
            out.insert(2, "kultur_asli", j)
            parts.append(out)
        pd.concat(parts, ignore_index=True).to_csv(f, index=False)
        print(f"seed {s}: {len(parts)} kultur -> {f}", flush=True)
    lg = pd.DataFrame(log)
    lf = os.path.join(od, "_log.csv")
    lg.to_csv(lf, index=False, mode="a", header=not os.path.exists(lf))
    print(lg.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

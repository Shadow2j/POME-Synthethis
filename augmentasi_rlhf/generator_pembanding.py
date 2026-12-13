"""5 generator pembanding Monod-TimeVAE di LOCO 15 menit (7 Des 2026; arahan pembimbing "5 cara lain generate data").

Algoritma TIDAK ditulis ulang: dipanggil dari generative_baseline/src/baselines (var, copula, deep, diffusion; parameter
bawaan masing-masing). Yang baru hanya adaptor data 15 menit (pola praproses generative_baseline: detrend + skala robust,
dipasang pada kultur LATIH fold saja):
  tren   = median antar kultur latih dari rata2 harian tiap fitur (hari_ke = jam sejak awal kultur / 24), interpolasi;
  skala  = residual - median, dibagi IQR/1,349 (kultur latih); NaN -> 0 di ruang terskala;
  kondisi= 5 aksi nyata (aerasi, NaHCO3, alga, molase, lampu) + hari_ke (VAR: dinormalisasi; deep/difusi: rata2 jendela,
           spt deep.build_windows).
Per fold uji k: dilatih dgn 13 kultur latih saja; 1 run per kultur latih per ronde (RONDE = 3, spt cache Monod-TimeVAE),
aksi = salinan aksi nyata kultur asalnya (aturan sama dgn v5k5/v8/monod). Nilai dikembalikan ke skala asli lalu dipotong ke
[min, maks] nyata latih per fitur (pengganti filter fisika v5k5 yg khusus formatnya; dicatat di laporan).
Transisi: s(t), a(t), delta = s(t+1) - s(t), hanya utk pasangan bin berurutan (celah waktu nyata tidak dilintasi).
  var           : VAR(2) ber-ridge + eksogen (var.fit_var / generate_series), state awal = 2 baris awal kultur latih
  copula        : Gaussian copula + marjinal empiris + AR(1) skor normal (copula.fit_copula / generate_series)
  timevae_polos : TimeVAE generative_baseline (deep.train_timevae / gen_timevae, latent_scale bawaan 0,1), W 96, stride 24
  timegan       : TimeGAN (deep.train_timegan / gen_timegan), W 96, stride 24
  difusi        : DDPM kondisional (diffusion.train_diffusion / gen_diffusion, T 100, 80 epoch), W 96, stride 24
  (W/stride = 24 j / 6 j generative_baseline (jam) dikali 4 utk bin 15 menit.)
Keluaran: outputs/loco_gen_gen_<g>[_sS]/synth_transitions_fold<k>.csv (format = cache ml_loco; dilewati bila sudah ada)
-> ml_loco.py --tag gen_<g> (memakai cache), prediksi_treatment_b.py --gen <g>, loco_distribusi.py --tag gen_<g>.
    python generator_pembanding.py --gen var --seed 0 [--folds 1 2]
"""
from __future__ import annotations

import os

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "generative_baseline"))
from src.baselines import copula as GB_COPULA  # noqa: E402
from src.baselines import deep as GB_DEEP  # noqa: E402
from src.baselines import diffusion as GB_DIF  # noqa: E402
from src.baselines import var as GB_VAR  # noqa: E402

from ml_loco import A_COLS, D_COLS, FOLDS, S_COLS  # noqa: E402
from timevae_similar import DATASET_PATH, STATE_FEATURES, load_cultures  # noqa: E402

GENERATOR = ["var", "copula", "timevae_polos", "timegan", "difusi"]
AKSI = [c[2:] for c in A_COLS]          # kolom aksi di data kultur (tanpa awalan a_)
RONDE = 3
W, STRIDE = 96, 24
EPOCH = {"timevae_polos": 200, "timegan": 200, "difusi": 80}
T_DIF = 100
GB_DEEP.desc = None                     # gen_timegan generative_baseline merujuk nama global `desc` (tanpa ciri kultur)


def siapkan(cultures: dict, ids: list) -> dict:
    """Data kultur latih -> ruang terskala ala generative_baseline (dipasang pada ids saja)."""
    per = {}
    for j in ids:
        d = cultures[j].sort_values("timestamp", kind="stable").reset_index(drop=True)
        hk = (d.timestamp - d.timestamp.iloc[0]).dt.total_seconds().to_numpy() / 86400.0
        per[j] = {"hk": hk, "S": d[STATE_FEATURES].to_numpy(float), "A": d[AKSI].to_numpy(float),
                  "lanjut": (d.timestamp.diff().dt.total_seconds().to_numpy()[1:] == 900)}
    n_hari = int(max(np.floor(p["hk"].max()) for p in per.values())) + 1
    harian = np.full((len(ids), n_hari, len(STATE_FEATURES)), np.nan)
    for i, j in enumerate(ids):
        h = np.floor(per[j]["hk"]).astype(int)
        for g in np.unique(h):
            harian[i, g] = np.nanmean(per[j]["S"][h == g], axis=0)
    grid = np.arange(n_hari, dtype=float) + 0.5
    vals = pd.DataFrame(np.nanmedian(harian, axis=0)).ffill().bfill().to_numpy()
    tren = lambda hk: np.column_stack([np.interp(hk, grid, vals[:, f]) for f in range(vals.shape[1])])  # noqa: E731
    R = np.vstack([per[j]["S"] - tren(per[j]["hk"]) for j in ids])
    center = np.nanmedian(R, axis=0)
    q75, q25 = np.nanpercentile(R, [75, 25], axis=0)
    scale = np.maximum((q75 - q25) / 1.349, 1e-6)
    S_all = np.vstack([per[j]["S"] for j in ids])
    lo, hi = np.nanmin(S_all, axis=0), np.nanmax(S_all, axis=0)
    A_all = np.vstack([per[j]["A"] for j in ids])
    a_mu, a_sd = A_all.mean(axis=0), A_all.std(axis=0) + 1e-8
    for j in ids:
        p = per[j]
        p["X"] = np.nan_to_num((p["S"] - tren(p["hk"]) - center) / scale)
        p["C"] = np.column_stack([(p["A"] - a_mu) / a_sd, p["hk"] / 30.0])
    z = {"X_scaled": np.vstack([per[j]["X"] for j in ids]), "conditions": np.vstack([per[j]["A"] for j in ids]),
         "kultivasi": np.concatenate([np.full(len(per[j]["X"]), j) for j in ids]),
         "hari_ke": np.concatenate([per[j]["hk"] for j in ids])}
    return {"per": per, "ids": ids, "tren": tren, "center": center, "scale": scale, "lo": lo, "hi": hi, "z": z}


def latih_dan_bangkitkan(gen: str, P: dict, seed: int) -> list[dict]:
    """-> [ {kultur: X terskala (T, 12)} per ronde ]"""
    per, ids, z = P["per"], P["ids"], P["z"]
    series = [{"X": per[j]["X"], "cond": per[j]["C"]} for j in ids]
    out = []
    if gen in ("var", "copula"):
        mod = GB_VAR.fit_var(series) if gen == "var" else GB_COPULA.fit_copula(series)
        fn = GB_VAR.generate_series if gen == "var" else GB_COPULA.generate_series
        for r in range(RONDE):
            rng = np.random.default_rng(seed * 10_000 + r)
            out.append({j: fn(mod, s, rng) for j, s in zip(ids, series)})
        return out
    Xw, Cw = GB_DEEP.build_windows(z, None, ids, W, STRIDE)
    mu, sd = Cw.mean(axis=0), Cw.std(axis=0) + 1e-8
    Cwn = (Cw - mu) / sd
    if gen == "timevae_polos":
        m = GB_DEEP.train_timevae(Xw, Cwn, W, EPOCH[gen], seed)
        bangkit = lambda s: GB_DEEP.gen_timevae(m, z, ids, W, mu, sd, s)  # noqa: E731
    elif gen == "timegan":
        E, R, G = GB_DEEP.train_timegan(Xw, Cwn, W, EPOCH[gen], seed)
        bangkit = lambda s: GB_DEEP.gen_timegan(E, R, G, z, ids, W, mu, sd, s)  # noqa: E731
    else:
        sched = GB_DIF.make_schedule(T_DIF)
        m = GB_DIF.train_diffusion(Xw, Cwn, W, EPOCH[gen], seed, sched)
        bangkit = lambda s: GB_DIF.gen_diffusion(m, sched, z, ids, W, mu, sd, s)  # noqa: E731
    for r in range(RONDE):
        X = bangkit(seed * 10_000 + r)
        out.append({j: X[z["kultivasi"] == j] for j in ids})
    return out


def ke_transisi(P: dict, ronde: list[dict]) -> pd.DataFrame:
    rows = []
    for r, Xr in enumerate(ronde):
        for j in P["ids"]:
            p = P["per"][j]
            S = Xr[j] * P["scale"] + P["center"] + P["tren"](p["hk"])
            S = np.clip(S, P["lo"], P["hi"])
            i = np.where(p["lanjut"])[0]               # pasangan (i, i+1) yg berurutan 15 menit
            f = pd.DataFrame(S[i], columns=S_COLS)
            f[A_COLS] = p["A"][i]
            f[D_COLS] = S[i + 1] - S[i]
            f.insert(0, "run_id", f"kultivasi_{j}_sintetis_v{r}")
            f["kultur_asli"] = j
            rows.append(f)
    t = pd.concat(rows, ignore_index=True)
    return t[["run_id"] + S_COLS + A_COLS + D_COLS + ["kultur_asli"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", required=True, choices=GENERATOR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    a = ap.parse_args(argv)
    folder = os.path.join("outputs", f"loco_gen_gen_{a.gen}" + ("" if a.seed == 0 else f"_s{a.seed}"))
    os.makedirs(folder, exist_ok=True)
    cultures = load_cultures(DATASET_PATH)
    for k in a.folds:
        f = os.path.join(folder, f"synth_transitions_fold{k}.csv")
        if os.path.exists(f):
            print(f"fold K{k}: cache ada, dilewati", flush=True)
            continue
        t0 = time.time()
        ids = [j for j in FOLDS if j != k]
        P = siapkan(cultures, ids)
        t = ke_transisi(P, latih_dan_bangkitkan(a.gen, P, a.seed))
        assert k not in set(t.kultur_asli), f"BOCOR fold {k}"
        assert np.isfinite(t[S_COLS + D_COLS].to_numpy()).all(), f"NaN/inf fold {k}"
        t.to_csv(f, index=False)
        print(f"fold K{k}: {t.run_id.nunique()} run, {len(t)} transisi ({time.time() - t0:.0f} s)", flush=True)
    print("selesai")
    return 0


if __name__ == "__main__":
    sys.exit(main())

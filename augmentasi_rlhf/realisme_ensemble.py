"""Uji realisme 5 seed untuk Ensemble Copula + Monod-TimeVAE (50/50), 19 Des 2026.

Menghitung 5 metrik realisme yang sama persis dengan ringkasan_8_generator_5seed.py (Tabel 1):
  1. auc_pembeda            : discriminator AUC 15 menit (state+delta+jam), evaluate_kualitas_sintetis.py
  2. dcr_rasio              : DCR ratio (sintetis->nyata / nyata->nyata), evaluate_hafalan.py
  3. jarak_acf              : median jarak ACF 4 lag per jam, uji_temporal_pembanding.py
  4. temporal_beda_bermakna : jumlah sel beda bermakna dari 60 (Wilcoxon+Holm), uji_temporal_pembanding.py
  5. keragaman_12_sensor    : median rasio SD antar-run / SD antar-14 kultur nyata, kualitas_pembanding.py

Replikat 50/50 per seed s = 0..4: 7 kultur acak dari replikat_loco_copula + 7 kultur sisanya dari
replikat_loco_monodk (deterministik per seed s, total 14 run = 1 run per kultur, sama dengan generator tunggal).
Untuk keragaman_12_sensor per fold k (13 kultur latih): 50/50 run dari loco_gen_gen_copula & loco_gen_gen_monodk.

Jalankan (dari augmentasi_rlhf/):
    python alat/tanpa_ecoqos_jalankan.py realisme_ensemble.py
"""
from __future__ import annotations

import os
import sys

os.environ["TIMEVAE_PAKAI_K5"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import evaluate_hafalan  # noqa: E402
import evaluate_kualitas_sintetis  # noqa: E402
from config import STATE_FEATURES  # noqa: E402
from ml_loco import FOLDS, S_COLS, _holm  # noqa: E402
from timevae_similar import DATASET_PATH, load_cultures  # noqa: E402
from uji_temporal_pembanding import LAGS, _w, per_kultur  # noqa: E402

O = "outputs"
SEEDS = [0, 1, 2, 3, 4]
NAMA = "campur_copula"
G1, G2 = "copula", "monodk"
OUT_PER_SEED = os.path.join(O, f"realisme_{NAMA}_per_seed_2026-12-19.csv")
OUT_RINGKAS = os.path.join(O, f"realisme_{NAMA}_5seed_2026-12-19.csv")


def rakit_replikat(s: int) -> str:
    """Bangun replikat 50/50 (7 kultur G1 + 7 kultur G2) utk seed s."""
    out_dir = os.path.join(O, f"replikat_loco_{NAMA}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"synth_scale2000_m{s}_filtered.csv")
    d1 = pd.read_csv(os.path.join(O, f"replikat_loco_{G1}", f"synth_scale2000_m{s}_filtered.csv"))
    d2 = pd.read_csv(os.path.join(O, f"replikat_loco_{G2}", f"synth_scale2000_m{s}_filtered.csv"))
    kulturs = sorted(set(d1.kultur_asli.unique()) & set(d2.kultur_asli.unique()))
    assert len(kulturs) == 14, f"Harusnya 14 kultur, dapat {len(kulturs)}"
    rng = np.random.default_rng(100 + s)
    pilih_g1 = set(rng.choice(kulturs, size=len(kulturs) // 2, replace=False).tolist())
    p1 = d1[d1.kultur_asli.isin(pilih_g1)].copy()
    p2 = d2[~d2.kultur_asli.isin(pilih_g1)].copy()
    gab = pd.concat([p1, p2], ignore_index=True)
    gab.to_csv(out_path, index=False)
    print(f"[seed {s}] replikat 50/50 ditulis: {len(gab)} baris ({len(pilih_g1)} {G1} + {len(kulturs)-len(pilih_g1)} {G2})",
          flush=True)
    return out_path


def hitung_temporal(replikat_path: str, nyata_u: pd.DataFrame) -> tuple[float, int]:
    """Hitung median jarak ACF & jumlah sel beda bermakna (dari 60), identik uji_temporal_pembanding.py."""
    s = pd.read_csv(replikat_path, parse_dates=["timestamp"])
    U = pd.DataFrame(per_kultur(NAMA, {int(k): d for k, d in s.groupby("kultur_asli")}))
    G = U.set_index(["kultur", "fitur"])
    R = nyata_u.loc[G.index]
    rho = [f"rho_{L}" for L in LAGS]
    dist = (G[rho] - R[rho]).abs().mean(axis=1)
    part = []
    for f in STATE_FEATURES:
        gs, rs = G.xs(f, level="fitur"), R.xs(f, level="fitur")
        r = {"fitur": f}
        for c in rho:
            r[f"p_{c}"] = _w(gs[c].to_numpy(), rs[c].to_numpy())
        r["p_logQ"] = _w(np.log(gs.Q24.to_numpy()), np.log(rs.Q24.to_numpy()))
        part.append(r)
    P = pd.DataFrame(part)
    pc = [f"p_{c}" for c in rho] + ["p_logQ"]
    adj = _holm(P[pc].to_numpy().ravel()).reshape(len(P), len(pc))
    n_beda = int((adj < 0.05).sum())
    return float(dist.median()), n_beda


def hitung_keragaman_12_sensor(s: int, sd_ny: pd.Series) -> float:
    """Median 12 sensor rasio SD antar-run / SD antar-14 kultur nyata (50/50 run G1 & G2 per fold)."""
    suf = f"_s{s}" if s else ""
    per = []
    for k in FOLDS:
        t1 = pd.read_csv(os.path.join(O, f"loco_gen_gen_{G1}{suf}", f"synth_transitions_fold{k}.csv"),
                         usecols=["run_id"] + S_COLS)
        t2 = pd.read_csv(os.path.join(O, f"loco_gen_gen_{G2}{suf}", f"synth_transitions_fold{k}.csv"),
                         usecols=["run_id"] + S_COLS)
        t1["run_id"] = G1 + "_" + t1["run_id"].astype(str)
        t2["run_id"] = G2 + "_" + t2["run_id"].astype(str)
        gab = pd.concat([t1, t2], ignore_index=True)
        per.append(gab.groupby("run_id")[S_COLS].mean().std(ddof=1).to_numpy())
    med = np.median(np.array(per), axis=0)
    rasio = [m / sd_ny[f] for f, m in zip(STATE_FEATURES, med)]
    return float(np.median(rasio))


def main() -> int:
    for f in (OUT_PER_SEED, OUT_RINGKAS):
        if os.path.exists(f):
            raise SystemExit(f"Menolak menimpa {f}")

    cultures = load_cultures(DATASET_PATH)
    sd_ny = pd.DataFrame([cultures[j][STATE_FEATURES].mean() for j in FOLDS]).std(ddof=1)
    nyata_u = pd.DataFrame(per_kultur("nyata", cultures)).set_index(["kultur", "fitur"])

    rows = []
    for s in SEEDS:
        rep_path = rakit_replikat(s)
        tag = f"pembanding_{NAMA}_m{s}"
        evaluate_kualitas_sintetis.main(["--synth-glob", rep_path, "--tag", tag])
        disc = pd.read_csv(os.path.join(O, f"kualitas_sintetis_{tag}_discriminator.csv"))
        auc_pembeda = float(disc[(disc.skala == "15 menit") & (disc.fitur_input == "state+delta+jam")].auc.iloc[0])

        haf_dir = os.path.join(O, f"hafalan_pembanding_{NAMA}_m{s}")
        os.makedirs(haf_dir, exist_ok=True)
        evaluate_hafalan.main(["--in", rep_path, "--out-dir", haf_dir])
        dcr_rasio = float(pd.read_csv(os.path.join(haf_dir, "evaluasi_hafalan_dcr.csv")).ratio.iloc[0])

        jarak_acf, temp_beda = hitung_temporal(rep_path, nyata_u)
        keragaman = hitung_keragaman_12_sensor(s, sd_ny)

        rows.append({
            "generator": NAMA, "seed": s,
            "auc_pembeda": auc_pembeda, "dcr_rasio": dcr_rasio,
            "jarak_acf": jarak_acf, "temporal_beda_bermakna": temp_beda,
            "keragaman_12_sensor": keragaman,
        })
        print(f"==> seed {s}: AUC={auc_pembeda:.3f}, DCR={dcr_rasio:.2f}, ACF={jarak_acf:.3f}, "
              f"temp_beda={temp_beda}/60, keragaman={100*keragaman:.1f}%", flush=True)

    S = pd.DataFrame(rows)
    S.to_csv(OUT_PER_SEED, index=False)

    met = ["auc_pembeda", "dcr_rasio", "jarak_acf", "temporal_beda_bermakna", "keragaman_12_sensor"]
    ring = {"generator": NAMA, "n_seed": len(S)}
    for c in met:
        ring[c] = S[c].mean()
        ring[f"{c}_min"] = S[c].min()
        ring[f"{c}_maks"] = S[c].max()
    R = pd.DataFrame([ring])
    R.to_csv(OUT_RINGKAS, index=False)

    print("\n=== Per seed ===")
    print(S.round(3).to_string(index=False))
    print("\n=== Rata-rata 5 seed ===")
    print(R[["generator", "n_seed"] + met].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

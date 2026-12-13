"""Uji struktur temporal: data nyata vs 8 generator (7 Des 2026).

Pertanyaan: apakah sintetis meniru pola waktu (autokorelasi) kultur asalnya, bukan hanya distribusinya?
Sumber sintetis = replikat LOCO ber-timestamp (`rakit_replikat_loco.py`, replikat m<seed>, 14 kultur, aksi = nyata):
  outputs/replikat_loco_<g>/synth_scale2000_m<seed>_filtered.csv. Kultur sintetis j dibanding dgn kultur nyata j.
Deret: rata2 per jam (grid jam penuh, jam kosong = NaN) -> perubahan per jam dx (hanya pasangan jam berurutan).
Semua jam dipakai (dosis tidak dibuang: aksi sintetis = aksi nyata, jadi jam dosisnya sama).
Per kultur x sensor: autokorelasi dx lag 1, 6, 12, 24 j dan Ljung-Box Q(24) (rumus & fungsi acf dari bukti_data_acak.py).
Statistik per generator x sensor (unit = 14 kultur, berpasangan dgn kultur asal):
  - Wilcoxon rho_sintetis vs rho_nyata per lag, dan log Q sintetis vs log Q nyata; Holm lintas 12 sensor x 5 uji
    dalam satu generator.
  - selisih |rho_sint - rho_nyata| rata2 4 lag per kultur ("jarak ACF"); banding tiap generator vs monodk:
    Wilcoxon jarak ACF lintas 14 kultur, Holm lintas 12 sensor.
Keluaran (menolak menimpa): outputs/uji_temporal_pembanding_2026-12-07_m<seed>_{per_kultur,ringkasan,generator,
banding_monodk}.csv
    python uji_temporal_pembanding.py [--seed 0] [--gens monodk v5k5 v8 var copula timevae_polos timegan difusi]
"""
from __future__ import annotations

import os

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import argparse  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2, wilcoxon  # noqa: E402

from bukti_data_acak import acf  # noqa: E402
from config import STATE_FEATURES  # noqa: E402
from ml_loco import _holm  # noqa: E402
from timevae_similar import DATASET_PATH, load_cultures  # noqa: E402

O = "outputs"
GENS = ["monodk", "v5k5", "v8", "var", "copula", "timevae_polos", "timegan", "difusi"]
LAGS = [1, 6, 12, 24]


def dx_per_jam(d: pd.DataFrame, f: str) -> np.ndarray:
    s = d.set_index("timestamp")[f].astype(float).resample("1h").mean()
    return np.diff(s.to_numpy())


def ukur(dx: np.ndarray) -> dict:
    r = {"n_jam": int(np.isfinite(dx).sum())}
    q, ok = 0.0, True
    for L in range(1, 25):
        rho, m = acf(dx, L)
        if L in LAGS:
            r[f"rho_{L}"] = rho
        if not np.isfinite(rho):
            ok = False
            continue
        q += rho ** 2 / max(m, 1)
    n = r["n_jam"]
    r["Q24"] = n * (n + 2) * q if ok else np.nan
    r["p_ljung_box"] = float(chi2.sf(r["Q24"], 24)) if ok else np.nan
    return r


def per_kultur(sumber: str, frames: dict) -> list[dict]:
    rows = []
    for k, d in frames.items():
        d = d.sort_values("timestamp", kind="stable")
        for f in STATE_FEATURES:
            rows.append({"sumber": sumber, "kultur": k, "fitur": f, **ukur(dx_per_jam(d, f))})
    return rows


def _w(a, b) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    d = a[m] - b[m]
    return float(wilcoxon(d).pvalue) if m.sum() > 5 and np.any(d != 0) else 1.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gens", nargs="+", default=GENS)
    a = ap.parse_args(argv)
    pre = os.path.join(O, f"uji_temporal_pembanding_2026-12-07_m{a.seed}")
    outs = [f"{pre}_{s}.csv" for s in ("per_kultur", "ringkasan", "generator", "banding_monodk")]
    for f in outs:
        if os.path.exists(f):
            raise SystemExit(f"Menolak menimpa {f}")

    cultures = load_cultures(DATASET_PATH)
    rows = per_kultur("nyata", cultures)
    for g in a.gens:
        s = pd.read_csv(os.path.join(O, f"replikat_loco_{g}", f"synth_scale2000_m{a.seed}_filtered.csv"),
                        parse_dates=["timestamp"])
        rows += per_kultur(g, {int(k): d for k, d in s.groupby("kultur_asli")})
    U = pd.DataFrame(rows)
    U.to_csv(outs[0], index=False)

    nyata = U[U.sumber == "nyata"].set_index(["kultur", "fitur"])
    rho = [f"rho_{L}" for L in LAGS]
    ring, jarak = [], []
    for g in a.gens:
        G = U[U.sumber == g].set_index(["kultur", "fitur"])
        R = nyata.loc[G.index]
        dist = (G[rho] - R[rho]).abs().mean(axis=1)
        jarak.append(pd.DataFrame({"generator": g, "jarak_acf": dist}).reset_index())
        part = []
        for f in STATE_FEATURES:
            gs, rs = G.xs(f, level="fitur"), R.xs(f, level="fitur")
            r = {"generator": g, "fitur": f, "n_kultur": len(gs),
                 "lb_sig_nyata": int((rs.p_ljung_box < 0.05).sum()), "lb_sig_sint": int((gs.p_ljung_box < 0.05).sum()),
                 "median_jarak_acf": float(dist.xs(f, level="fitur").median())}
            for c in rho:
                r[f"median_{c}_nyata"], r[f"median_{c}_sint"] = rs[c].median(), gs[c].median()
                r[f"p_{c}"] = _w(gs[c].to_numpy(), rs[c].to_numpy())
            r["p_logQ"] = _w(np.log(gs.Q24.to_numpy()), np.log(rs.Q24.to_numpy()))
            part.append(r)
        P = pd.DataFrame(part)
        pc = [f"p_{c}" for c in rho] + ["p_logQ"]
        adj = _holm(P[pc].to_numpy().ravel()).reshape(len(P), len(pc))
        for i, c in enumerate(pc):
            P[f"{c}_holm"] = adj[:, i]
        P["n_uji_beda_bermakna"] = (adj < 0.05).sum(axis=1)
        ring.append(P)
    S = pd.concat(ring, ignore_index=True)
    S.to_csv(outs[1], index=False)

    J = pd.concat(jarak, ignore_index=True)
    gen = (S.groupby("generator", sort=False)
           .agg(n_sel_beda_bermakna=("n_uji_beda_bermakna", "sum"),
                median_jarak_acf_sensor=("median_jarak_acf", "median"),
                lb_sig_sint=("lb_sig_sint", "sum"), lb_sig_nyata=("lb_sig_nyata", "sum")).reset_index())
    gen["n_sel_total"] = len(STATE_FEATURES) * (len(LAGS) + 1)
    gen["median_jarak_acf_semua"] = gen.generator.map(J.groupby("generator").jarak_acf.median())
    gen = gen.sort_values("median_jarak_acf_semua")
    gen.to_csv(outs[2], index=False)

    ban = []
    if "monodk" in a.gens:
        M = J[J.generator == "monodk"].set_index(["kultur", "fitur"]).jarak_acf
        for g in [x for x in a.gens if x != "monodk"]:
            Gd = J[J.generator == g].set_index(["kultur", "fitur"]).jarak_acf
            part = []
            for f in STATE_FEATURES:
                x, y = Gd.xs(f, level="fitur"), M.xs(f, level="fitur").loc[Gd.xs(f, level="fitur").index]
                part.append({"generator": g, "fitur": f, "median_jarak_gen": x.median(), "median_jarak_monodk": y.median(),
                             "n_kultur_gen_lebih_dekat": int((x < y).sum()), "p": _w(x.to_numpy(), y.to_numpy())})
            P = pd.DataFrame(part)
            P["p_holm"] = _holm(P.p.to_numpy())
            ban.append(P)
        B = pd.concat(ban, ignore_index=True)
        B.to_csv(outs[3], index=False)
        print(B.assign(bermakna=B.p_holm < 0.05).groupby("generator")
              .apply(lambda t: f"gen lebih dekat {int(((t.p_holm < .05) & (t.median_jarak_gen < t.median_jarak_monodk)).sum())}"
                               f", lebih jauh {int(((t.p_holm < .05) & (t.median_jarak_gen > t.median_jarak_monodk)).sum())}"
                               f" dari 12").to_string())
    print(gen.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

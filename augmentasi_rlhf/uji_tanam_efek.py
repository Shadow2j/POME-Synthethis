"""Uji tanam efek (17 Nov 2026): bisakah world model menemukan efek treatment yg SENGAJA kita tanam?

Data nyata tidak menunjukkan efek dosis (uji_treatment L1, analisis_sebab_treatment.py). Di sini efek ditanam ke
data nyata 15 menit (semi-sintetis), jadi "jawaban benar" diketahui. Pertanyaannya bukan apakah dosis berefek,
tetapi apakah alat (LR/RF/HGB, cara langkah 3) mampu menangkap efek sebesar itu bila memang ada.

Efek yg ditanam (lompatan menetap, mulai bin sesudah dosis), per bin dosis b dengan volume v:
    molase -> COD, NaHCO3 -> pH, alga -> TSS
    langkah = m x sd_f x min(v / v_ref_aksi, 3)
  sd_f   = 1,4826 x MAD perubahan 15 menit fitur f (semua kultur, data asli)
  v_ref  = median volume bin dosis > 0 aksi itu (semua kultur); dibatasi 3x agar dosis 280 mL tidak meledak
  m      = kelipatan efek (0 = tanpa efek = uji efek palsu ulang)
Pasangan lain (mis. molase -> pH) TIDAK diberi efek: efek model di situ = salah alamat.

Per fold LOCO k (14 kultur, TIMEVAE_PAKAI_K5=1): latih di transisi 13 kultur lain yg sudah ditanami, rollout di
kultur k persis seperti uji_treatment_l3 (fakta vs aksi dinolkan di [s, e], horizon 1 & 4 jam).
    efek_model = rata2(x_fakta - x_nol)[e+h-3 .. e+h];  efek_tanam = jumlah langkah tertanam di [s, e]
Ringkasan per model x m x aksi x fitur x horizon: median rasio efek_model / efek_tanam (diagonal),
median z = efek_model / sd_f, Wilcoxon unit kultur, Holm per model x m.
    ditemukan = diagonal, p_holm < 0,05 dan 0,5 <= median rasio <= 2
    salah_alamat = bukan diagonal, p_holm < 0,05 dan median |z| >= 0,5

Keluaran (menolak menimpa): outputs/uji_tanam_efek_2026-11-17[_<tag>]_{kejadian,ringkasan,kurva}.csv + _log.txt,
potongan per fold di ..._parts/ (bisa dilanjutkan).
    python uji_tanam_efek.py [--model LR RF HGB] [--m 0 0.5 1 2 5 10] [--folds ...] [--tag X]
"""
from __future__ import annotations

import os

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import argparse
import sys
import time

import numpy as np
import pandas as pd

from config import ACTION_FEATURES, STATE_FEATURES
from data_pipeline import TransitionStandardizer
from ml_loco import A_COLS, D_COLS, FOLDS, S_COLS, _holm, _transitions
from timevae_similar import DATASET_PATH, load_cultures
from uji_treatment import Tee, kejadian_dosis
from uji_treatment_l3 import H_LANGKAH, _fit_pets, _fit_sklearn, _wil, rollout

PRE0 = os.path.join("outputs", "uji_tanam_efek_2026-11-17")
NAMA_MODEL = {"LR": "LinearRegression", "RF": "RandomForest", "HGB": "HistGradientBoosting", "PETS": "PETS"}
AKSI = {"molase": "molasses_dose", "NaHCO3": "nahco3_dose", "alga": "algae_dose"}
TANAM = {"molase": "cod", "NaHCO3": "ph", "alga": "tss"}
FITUR = ["cod", "ph", "tss"]
BATAS_V = 3.0


def generasi(k):
    return "K1-9" if k <= 9 else "K10-16"


def acuan(cultures):
    """sd_f (perubahan 15 menit, robust) dan v_ref per aksi, dari data asli semua kultur."""
    sd = {}
    for f in FITUR:
        d = np.concatenate([np.diff(c[f].to_numpy(float)) for c in cultures.values()])
        sd[f] = float(1.4826 * np.median(np.abs(d - np.median(d))))
    vref = {}
    for a, col in AKSI.items():
        v = np.concatenate([c[col].to_numpy(float) for c in cultures.values()])
        vref[a] = float(np.median(v[v > 0]))
    return sd, vref


def tanam(cultures, m, sd, vref):
    """Salinan kultur dgn lompatan menetap. Return (kultur_baru, {k: array langkah per bin per aksi})."""
    out, langkah = {}, {}
    for k, c in cultures.items():
        c = c.copy()
        L = {}
        for a, col in AKSI.items():
            st = m * sd[TANAM[a]] * np.minimum(c[col].to_numpy(float) / vref[a], BATAS_V)
            L[a] = st
            off = np.concatenate([[0.0], np.cumsum(st)[:-1]])     # dosis di bin b -> terlihat mulai b+1
            c[TANAM[a]] = c[TANAM[a]].to_numpy(float) + off
        out[k], langkah[k] = c, L
    return out, langkah


def tanam_transisi(syn, m, sd, vref):
    """Tanam efek yg sama ke transisi sintetis (baris urut per run_id): delta_f += langkah, s_f += kumulatif sebelumnya."""
    syn = syn.copy()
    for a, col in AKSI.items():
        f = TANAM[a]
        st = m * sd[f] * np.minimum(syn[f"a_{col}"].to_numpy(float) / vref[a], BATAS_V)
        cum = pd.Series(st).groupby(syn["run_id"].to_numpy()).cumsum().to_numpy()
        syn[f"delta_{f}"] = syn[f"delta_{f}"].to_numpy(float) + st
        syn[f"s_{f}"] = syn[f"s_{f}"].to_numpy(float) + (cum - st)
    return syn


def efek(f, std, S, A, ev, L):
    if not ev:              # mis. K2: satu-satunya dosis di awal kultur
        return []
    trajs = []
    for r in ev:
        trajs += [(r["s"], r["e"], None, "fakta"), (r["s"], r["e"], AKSI[r["aksi"]], "nol")]
    x = rollout(f, std, S, A, trajs)
    fi = {g: STATE_FEATURES.index(g) for g in FITUR}
    rows = []
    for i, r in enumerate(ev):
        d = x[2 * i] - x[2 * i + 1]
        n = r["e"] - r["s"]
        for jam, h in H_LANGKAH.items():
            end = n + h
            if end > len(d) - 1 or r["s"] + end >= len(S):
                continue
            for g, j in fi.items():
                rows.append({"aksi": r["aksi"], "s": r["s"], "e": r["e"], "volume": r["v"], "horizon_jam": jam,
                             "fitur": g, "diagonal": TANAM[r["aksi"]] == g,
                             "efek_tanam": float(L[r["aksi"]][r["s"]:r["e"] + 1].sum()) if TANAM[r["aksi"]] == g else 0.0,
                             "efek_model": float(d[end - 3:end + 1, j].mean())})
    return rows


def ringkas(kej, sd):
    keys = ["model", "m", "aksi", "fitur", "horizon_jam"]
    rows = []
    for gen, gl in {"K1-9": ["K1-9"], "K10-16": ["K10-16"], "K1-16": ["K1-9", "K10-16"]}.items():
        for key, g in kej[kej.generasi.isin(gl)].groupby(keys):
            g = g.assign(z=g.efek_model / sd[key[3]],
                         rasio=np.where(g.efek_tanam != 0, g.efek_model / g.efek_tanam.replace(0, np.nan), np.nan))
            pk = g.groupby("kultur").agg(e=("efek_model", "median"))
            rows.append({**dict(zip(keys, key)), "generasi": gen, "diagonal": bool(g.diagonal.iloc[0]),
                         "n_kejadian": len(g), "n_kultur": len(pk), "median_efek_tanam": g.efek_tanam.median(),
                         "median_efek_model": g.efek_model.median(), "median_rasio_model_tanam": g.rasio.median(),
                         "median_z_model": g.z.median(), "median_abs_z_model": g.z.abs().median(),
                         "n_kultur_naik": int((pk.e > 0).sum()), "n_kultur_turun": int((pk.e < 0).sum()),
                         "p_kultur": _wil(pk.e)})
    s = pd.DataFrame(rows)
    s["p_holm"] = np.nan
    for _, idx in s.groupby(["model", "m", "generasi"]).groups.items():
        sub = s.loc[idx, "p_kultur"]
        ok = sub.notna()
        s.loc[sub[ok].index, "p_holm"] = _holm(sub[ok].to_numpy())
    s["ditemukan"] = s.diagonal & (s.m > 0) & (s.p_holm < 0.05) & s.median_rasio_model_tanam.between(0.5, 2)
    s["salah_alamat"] = ~s.diagonal & (s.p_holm < 0.05) & (s.median_abs_z_model >= 0.5)
    return s


def kurva(s):
    """Per model x aksi (diagonal, K1-16, horizon 1 jam): rasio & status di tiap m; m terkecil yg ditemukan."""
    d = s[s.diagonal & (s.generasi == "K1-16") & (s.horizon_jam == 1) & (s.m > 0)]
    rows = []
    for (mo, a), g in d.groupby(["model", "aksi"]):
        g = g.sort_values("m")
        ok = g[g.ditemukan]
        rows.append({"model": mo, "aksi": a, "fitur": TANAM[a],
                     **{f"rasio_m{m:g}": r for m, r in zip(g.m, g.median_rasio_model_tanam)},
                     **{f"ditemukan_m{m:g}": t for m, t in zip(g.m, g.ditemukan)},
                     "m_terkecil_ditemukan": ok.m.min() if len(ok) else np.nan,
                     "salah_alamat_dari_aksi_ini": int(s[~s.diagonal & (s.aksi == a) & (s.model == mo) & (s.generasi == "K1-16")
                                                        & (s.horizon_jam == 1)].salah_alamat.sum())})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", default=["LR", "RF", "HGB"], choices=list(NAMA_MODEL))
    ap.add_argument("--m", nargs="+", type=float, default=[0, 0.5, 1, 2, 5, 10])
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    ap.add_argument("--tag", default="")
    ap.add_argument("--latih", default="nyata", choices=["nyata", "sint_tanam", "sint_polos"],
                    help="nyata = transisi nyata saja; sint_tanam/sint_polos = + sintetis rasio 1 (random_state=k) dari "
                         "outputs/loco_gen_<gen>/, ikut ditanami efek / tidak")
    ap.add_argument("--gen", default="gen_v5k5")
    a = ap.parse_args(argv)
    if a.latih != "nyata" and not a.tag:
        a.tag = a.latih
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "literatur_2026-11-15"))
    from tanpa_ecoqos import matikan   # job latar di PC lab dikurung E-core tanpa ini
    matikan()
    pre = PRE0 + (f"_{a.tag}" if a.tag else "")
    files = {x: f"{pre}_{x}.csv" for x in ("kejadian", "ringkasan", "kurva")}
    ada = [p for p in files.values() if os.path.exists(p)]
    if ada:
        raise SystemExit(f"Menolak menimpa: {ada}. Pakai --tag lain.")
    parts = f"{pre}_parts"
    os.makedirs(parts, exist_ok=True)
    sys.stdout = Tee(f"{pre}_log.txt", "a")
    print(f"=== uji tanam efek {pd.Timestamp.now():%Y-%m-%d %H:%M} model={a.model} m={a.m} folds={a.folds} "
          f"latih={a.latih} gen={a.gen}")

    cultures = load_cultures(DATASET_PATH)
    assert sorted(cultures) == FOLDS == sorted(set(FOLDS) | set(a.folds)), (sorted(cultures), FOLDS)
    sd, vref = acuan(cultures)
    print("sd_f (perubahan 15 menit):", {k: round(v, 4) for k, v in sd.items()}, " v_ref mL:", vref)
    pos = {k: pd.Series(np.arange(len(d)), index=d["timestamp"]) for k, d in cultures.items()}

    for m in a.m:
        tc, L = tanam(cultures, m, sd, vref)
        real = None
        for k in a.folds:
            todo = [mo for mo in a.model if not os.path.exists(os.path.join(parts, f"{mo}_m{m:g}_fold{k}.csv"))]
            if not todo:
                continue
            if real is None:
                real = _transitions({f"kultivasi_{kk}": df for kk, df in tc.items()})
                real["_k"] = real["run_id"].str.split("_").str[1].astype(int)
            d = tc[k]
            S, A = d[STATE_FEATURES].to_numpy(float), d[ACTION_FEATURES].to_numpy(float)
            ev = [{"aksi": ak, "s": s, "e": e, "v": v} for ak, col in AKSI.items()
                  for s, e, v in kejadian_dosis(d, col) if s >= 4 and e + max(H_LANGKAH.values()) < len(d)]
            tr_real = real[real._k != k]
            assert tr_real._k.nunique() == len(FOLDS) - 1 and k not in set(tr_real._k)
            kol = S_COLS + A_COLS + D_COLS
            syn = None
            if a.latih != "nyata":
                pool = pd.read_csv(os.path.join("outputs", f"loco_gen_{a.gen}", f"synth_transitions_fold{k}.csv"))
                assert k not in set(pool["kultur_asli"]), f"sintetis fold {k} memuat kultur uji"
                if a.latih == "sint_tanam":
                    pool = tanam_transisi(pool, m, sd, vref)
                syn = pool.sample(n=min(len(tr_real), len(pool)), random_state=k)
            for mo in todo:
                t0 = time.time()
                if mo == "PETS":   # sama dgn uji_treatment_l3: 10 % nyata latih = validasi dalam, seed latih 0
                    is_val = np.random.default_rng(1000).random(len(tr_real)) < 0.10
                    fit_real, inner_val = tr_real.loc[~is_val], tr_real.loc[is_val]
                    std = TransitionStandardizer()
                    std.fit(fit_real)
                    fit_df = fit_real if syn is None else pd.concat([fit_real, syn], ignore_index=True)
                    f = _fit_pets(fit_df, inner_val, std, 0, os.path.join(parts, "pets_ckpt_tmp"))
                else:
                    std = TransitionStandardizer()
                    std.fit(tr_real)       # standardizer dari nyata latih saja (sama dgn uji_treatment_l3)
                    tr = tr_real if syn is None else pd.concat([tr_real[kol], syn[kol]], ignore_index=True)
                    f = _fit_sklearn(NAMA_MODEL[mo], std.transform_input(tr[S_COLS].values, tr[A_COLS].values),
                                     std.transform_target(tr[D_COLS].values), std)
                rows = efek(f, std, S, A, ev, L[k])
                pd.DataFrame([{"model": mo, "m": m, "kultur": k, "generasi": generasi(k), **r} for r in rows]).to_csv(
                    os.path.join(parts, f"{mo}_m{m:g}_fold{k}.csv"), index=False)
                print(f"m={m:g} K{k} {mo}: {len(ev)} kejadian, {time.time() - t0:.0f}s", flush=True)

    kej = pd.concat([pd.read_csv(os.path.join(parts, p)) for p in sorted(os.listdir(parts))
                     if p.endswith(".csv") and os.path.getsize(os.path.join(parts, p)) > 5], ignore_index=True)
    kej = kej[kej.model.isin(a.model) & kej.m.isin(a.m) & kej.kultur.isin(a.folds)]
    s = ringkas(kej, sd)
    kv = kurva(s)
    for key, df in (("kejadian", kej), ("ringkasan", s), ("kurva", kv)):
        df.to_csv(files[key], index=False)
    pd.set_option("display.width", 250)
    print("\n=== Kurva (diagonal, K1-16, horizon 1 jam): rasio efek model / efek tanam ===")
    print(kv.round(3).to_string(index=False))
    print("\n=== Salah alamat (bukan diagonal, signifikan & |z| >= 0,5) ===")
    sa = s[s.salah_alamat & (s.generasi == "K1-16")]
    print(sa[["model", "m", "aksi", "fitur", "horizon_jam", "median_efek_model", "median_abs_z_model", "p_holm"]]
          .round(4).to_string(index=False) if len(sa) else "tidak ada")
    return 0


if __name__ == "__main__":
    sys.exit(main())

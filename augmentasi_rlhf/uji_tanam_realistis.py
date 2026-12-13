"""Uji tanam efek REALISTIS + uji kepekaan (18 Nov 2026).

Lanjutan uji_tanam_efek.py (lompatan menetap seukuran noise). Di sini efek yg ditanam meniru kimia dosis:
  * besar dari neraca massa / konsentrasi stok (bukan dari noise), sebanding volume, tanpa batas 3x;
  * memudar dgn waktu paruh tau (molase dimakan, pH kembali, alga mengendap/mati);
  * beberapa variabel sekaligus + pengenceran semua konsentrasi oleh volume cairan.
Nilai kimia belum diketahui (menunggu tim) -> diuji kepekaan: 3 tingkat besar x 3 waktu paruh = 9 skenario.

Per bin dosis b, aksi a, volume v (mL), fraksi q = v / (V + v), V = 3000 mL (uji_treatment.V_ML):
  molase : COD += q x C_MOL                       (memudar tau)   ; BOD, TOC ikut = rasio BOD/COD, TOC/COD di b
           DO  -= D_DO x (efek COD molase)        (memudar tau)   ; respirasi saat molase dimakan
  NaHCO3 : pH  += PH_MAX x (1 - exp(-BETA x 1000q / PH_MAX))   (memudar tau; jenuh, 1000q = mL per L)
           TDS += q x C_TDS                       (menetap, garam tidak hilang)
  alga   : TSS += q x C_ALGA                      (memudar tau)
  semua  : f   x= prod (1 - q_total) utk f di PENCAIRAN (menetap; pengenceran perkalian, volume tetap V, sisa
           meluap; dikalikan ke nilai asli, tambahan dosis tidak ikut diencerkan dosis berikutnya)
Tingkat (C_MOL mg/L, BETA pH per mL/L, C_ALGA mg/L): rendah 5000/0,01/500, sedang 15000/0,05/2000, tinggi 50000/0,2/8000
(C_MOL 5000 = jawaban tim 28 Okt; 50000 ~ K3 yg mencapai 60 rb mg/L). Tetap: PH_MAX 1, D_DO 0,005, C_TDS 50000.
Waktu paruh tau: menetap / 12 jam / 2 jam. Offset kumulatif: off[t] = lam x off[t-1] + I[t-1], lam = 0,5^(0,25/tau).
Batas fisik: pH = asli + PH_TOT x tanh(off_pH / PH_TOT), PH_TOT 1,5; konsentrasi & DO >= 0. Karena itu efek_tanam
dihitung LANGSUNG (tanam penuh - tanam dgn aksi dinolkan di [s, e]), bukan dijumlah dari impuls.

Per fold LOCO k (14 kultur): latih (nyata 13 kultur lain yg sudah ditanami [+ sintetis]), rollout kultur k persis
seperti uji_tanam_efek (fakta vs aksi dinolkan di [s, e], horizon 1 & 4 jam), lalu
    efek_model = rata2(x_fakta - x_nol)[end-3 .. end],   efek_tanam = efek SEBENARNYA yg ditanam di jendela sama.
--latih: nyata | sint_polos (+ sintetis v5k5 lama, tanpa efek) | sint_gen (+ sintetis dari generator TimeVAE yg
DILATIH ULANG dari 13 kultur tertanam: ml_loco._generate_fold, 3 ronde, 200 epoch, seed 0; cache per skenario).
Ringkasan per skenario x model x latih x aksi x fitur x horizon x generasi; Holm per skenario x model x latih x generasi:
    ditanam      = median |z_tanam| >= 0,25 (z = efek / sd perubahan 15 menit fitur itu)
    ditemukan    = ditanam, p_holm < 0,05, 0,5 <= median rasio model/tanam <= 2
    salah_alamat = median |z_tanam| < 0,1, p_holm < 0,05, median |z_model| >= 0,5
Keluaran (menolak menimpa): outputs/uji_tanam_realistis_2026-11-18_<tag>_{kejadian,ringkasan}.csv + _log.txt, _parts/.
    python uji_tanam_realistis.py [--model RF HGB] [--latih nyata] [--skenario ...] [--folds ...] --tag X
"""
from __future__ import annotations

import os

for _k, _v in {"TIMEVAE_PAKAI_K5": "1", "TIMEVAE_AKSI": "v5", "TIMEVAE_MODE": "serupa", "TIMEVAE_NOISE_MATCH": "0"}.items():
    os.environ.setdefault(_k, _v)          # = generator v5k5 (alat/run_v7.ps1 -Versi v5k5)

import argparse
import functools
import sys
import time

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from config import ACTION_FEATURES, STATE_FEATURES
from data_pipeline import TransitionStandardizer
from ml_loco import A_COLS, D_COLS, FOLDS, S_COLS, _generate_fold, _holm, _transitions
from timevae_similar import DATASET_PATH, load_cultures
from uji_treatment import V_ML, Tee, kejadian_dosis
from uji_treatment_l3 import H_LANGKAH, _fit_pets, _fit_sklearn, _wil, rollout

PRE0 = os.path.join("outputs", "uji_tanam_realistis_2026-11-18")
NAMA_MODEL = {"LR": "LinearRegression", "RF": "RandomForest", "HGB": "HistGradientBoosting", "PETS": "PETS"}
AKSI = {"molase": "molasses_dose", "NaHCO3": "nahco3_dose", "alga": "algae_dose"}
TINGKAT = {"rendah": {"c_mol": 5000.0, "beta": 0.01, "c_alga": 500.0},
           "sedang": {"c_mol": 15000.0, "beta": 0.05, "c_alga": 2000.0},
           "tinggi": {"c_mol": 50000.0, "beta": 0.2, "c_alga": 8000.0}}
TAU = {"menetap": np.inf, "12j": 12.0, "2j": 2.0}
SKENARIO = [f"{t}_{u}" for t in TINGKAT for u in TAU]
PH_MAX, D_DO, C_TDS = 1.0, 0.005, 50000.0
PH_TOT = 1.5      # batas total tambahan pH (tanh), supaya dosis beruntun tidak membuat pH > 10-11
PENCAIRAN = ["cod", "bod", "toc", "tss", "tds", "nh3"]
FITUR = ["cod", "bod", "toc", "tss", "ph", "do", "tds", "nh3"]   # yg dilaporkan (kualitas air)
GEN = {"rounds": 3, "epochs": 200, "seed": 0}

# Skenario tambahan "pome" (20 Nov): rumus dosis simulator pome-safe-rlhf (DataSintesis/mock_data_generator.py
# simulate_process langkah 1 + GeneratorParams; code/config.py). Tidak ada di SKENARIO -> default tidak berubah.
#   V 2500 mL, semua cairan (termasuk larutan NaHCO3) mengencerkan; molase COD += 5000 x v/(V+v), memudar dgn laju
#   k_fast_cod 0,38/hari (tau = 24 ln2 / 0,38 = 43,8 jam), BOD/TOC ikut rasio, DO -= 0,42 x (0,38/24) / 2,1 x efek COD
#   (defisit kuasi-tunak: o2_per_cod x laju oksidasi / kLa permukaan+aerator); NaHCO3 stok 8,333 g/L: DIC & muatan +=
#   mol/(V+v), pH baru dari solve_ph (kesetimbangan muatan, bioprocess_core pome-safe-rlhf; DIC awal 0,014 + 0,0012 x
#   NH3/14 spt generator mereka; impuls dihitung dari keadaan ASLI tiap bin, menetap), TDS += massa garam (menetap);
#   alga TSS += 1519 x v/(V+v) (algae_stock_mg_per_ml = 1,2 x 1,266; menetap).
SKENARIO_EXTRA = ["pome"]
POME = {"v_ml": 2500.0, "c_mol": 5000.0, "tau": 24 * np.log(2) / 0.38, "d_do": 0.42 * (0.38 / 24) / 2.1,
        "nahco3_g_per_ml": 5.0 / 600.0, "c_alga": 1.2 * 1.266 * 1000.0}
POME_CORE = os.path.join("D:\\", "PunyaRaymond", "UTAMA", "pome-safe-rlhf", "code", "models", "bioprocess_core.py")


@functools.lru_cache(maxsize=1)
def _pome_core():
    """bioprocess_core pome-safe-rlhf (dibaca saja, dimuat dari path, tidak disalin)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("pome_bioprocess_core", POME_CORE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@functools.lru_cache(maxsize=None)
def _dph_pome(ph, nh3, temp, tds, mol_l, dil):
    """Kenaikan pH oleh NaHCO3 (mol/L sesudah campur) dari kesetimbangan muatan, dibanding pengenceran saja."""
    core = _pome_core()
    tan = max(nh3, 0.1) / 1000.0 / core.MW_N
    ion = float(core.ionic_strength_from_tds(max(tds, 200.0)))
    dic = float(np.clip(0.014 + 0.0012 * max(nh3, 0.1) / 14.0, 0.010, 0.042))
    z = core.compute_conservative_charge_z(ph, dic, tan, temp, ion)
    ph2 = core.solve_ph(dic * dil + mol_l, z * dil + mol_l, tan * dil, temp, ion)
    ph1 = core.solve_ph(dic * dil, z * dil, tan * dil, temp, ion)
    return ph2 - ph1


def impuls_pome(c):
    """Seperti impuls(), utk skenario pome. Impuls pH: selisih pH sesudah - sebelum dosis dari kesetimbangan muatan."""
    core = _pome_core()
    n = len(c)
    x = {f: c[f].to_numpy(float) for f in STATE_FEATURES}
    vtot = sum(c[col].to_numpy(float) for col in AKSI.values())
    V = POME["v_ml"]
    out = {}
    for a, col in AKSI.items():
        v = c[col].to_numpy(float)
        q = np.divide(v, V + vtot, out=np.zeros(n), where=v > 0)
        lu, te = {}, {}
        if a == "molase":
            dc = q * POME["c_mol"]
            lu["cod"] = dc
            lu["bod"] = dc * np.divide(x["bod"], x["cod"], out=np.zeros(n), where=x["cod"] != 0)
            lu["toc"] = dc * np.divide(x["toc"], x["cod"], out=np.zeros(n), where=x["cod"] != 0)
            lu["do"] = -POME["d_do"] * dc
        elif a == "NaHCO3":
            mol_l = v * POME["nahco3_g_per_ml"] / core.MW_NAHCO3 * 1000.0 / (V + vtot)
            dph = np.zeros(n)
            for i in np.flatnonzero(v > 0):
                dph[i] = _dph_pome(float(x["ph"][i]), float(x["nh3"][i]), float(x["water_temp"][i]), float(x["tds"][i]),
                                   float(mol_l[i]), float(V / (V + vtot[i])))
            te["ph"] = dph
            te["tds"] = mol_l * core.MW_NAHCO3 * 1000.0
        else:
            te["tss"] = q * POME["c_alga"]
        out[a] = {"luruh": lu, "tetap": te}
    return out, 0.5 ** (0.25 / POME["tau"])


def generasi(k):
    return "K1-9" if k <= 9 else "K10-16"


def sd_fitur(cultures):
    """sd robust perubahan 15 menit per fitur state (data asli semua kultur)."""
    out = {}
    for f in STATE_FEATURES:
        d = np.concatenate([np.diff(c[f].to_numpy(float)) for c in cultures.values()])
        out[f] = float(1.4826 * np.median(np.abs(d - np.median(d))))
    return out


def impuls(c, sk):
    """{aksi: {"luruh": {f: I}, "tetap": {f: I}}}: tambahan per bin dosis (sebelum dirambatkan)."""
    if sk == "pome":
        return impuls_pome(c)
    t, u = sk.split("_")
    p = TINGKAT[t]
    n = len(c)
    x = {f: c[f].to_numpy(float) for f in STATE_FEATURES}
    out = {}
    for a, col in AKSI.items():
        v = c[col].to_numpy(float)
        q = v / (V_ML + v)
        lu, te = {}, {}
        if a == "molase":
            dc = q * p["c_mol"]
            lu["cod"] = dc
            lu["bod"] = dc * np.divide(x["bod"], x["cod"], out=np.zeros(n), where=x["cod"] != 0)
            lu["toc"] = dc * np.divide(x["toc"], x["cod"], out=np.zeros(n), where=x["cod"] != 0)
            lu["do"] = -D_DO * dc
        elif a == "NaHCO3":
            lu["ph"] = PH_MAX * (1 - np.exp(-p["beta"] * 1000 * q / PH_MAX))
            te["tds"] = q * C_TDS
        else:
            lu["tss"] = q * p["c_alga"]
        out[a] = {"luruh": lu, "tetap": te}
    return out, 0.5 ** (0.25 / TAU[u])


def faktor_cair(c, v_ml=V_ML):
    """Pengenceran perkalian (volume reaktor tetap V, kelebihan meluap): F[t] = prod_{b<t} (1 - q_total[b])."""
    v = sum(c[col].to_numpy(float) for col in AKSI.values())
    q = v / (v_ml + v)
    return np.exp(np.concatenate([[0.0], np.cumsum(np.log1p(-q))[:-1]]))


def rambat(I, lam):
    """off[0] = 0; off[t] = lam x off[t-1] + I[t-1] (dosis di b terlihat mulai b+1)."""
    return lfilter([0.0, 1.0], [1.0, -lam], np.asarray(I, float))


def offset(c, sk):
    """Offset kumulatif per fitur (sebelum batas fisik)."""
    I, lam = impuls(c, sk)
    tot = {f: np.zeros(len(c)) for f in STATE_FEATURES}
    for a in AKSI:
        for jenis, l in (("luruh", lam), ("tetap", 1.0)):
            for f, arr in I[a][jenis].items():
                tot[f] = tot[f] + rambat(arr, l)
    return tot


def nilai_tanam(c, sk):
    """{f: deret tertanam} dgn batas fisik: pH asli + PH_TOT x tanh(off / PH_TOT); konsentrasi & DO >= 0."""
    off = offset(c, sk)
    F = faktor_cair(c, POME["v_ml"] if sk == "pome" else V_ML)
    out = {}
    for f in STATE_FEATURES:
        x = c[f].to_numpy(float) * (F if f in PENCAIRAN else 1.0)
        if f == "ph":
            out[f] = x + PH_TOT * np.tanh(off[f] / PH_TOT)
        elif f in FITUR:
            out[f] = np.maximum(x + off[f], 0.0)
        else:
            out[f] = x + off[f]
    return out


def tanam(cultures, sk):
    out = {}
    for k, c in cultures.items():
        c2 = c.copy()
        for f, v in nilai_tanam(c, sk).items():
            c2[f] = v
        out[k] = c2
    return out


def efek_tanam(c, sk, penuh, a, s, e, j_awal, j_akhir):
    """Efek SEBENARNYA dosis aksi a di [s, e] = tertanam penuh - tertanam dgn aksi a dinolkan di [s, e]
    (dihitung langsung, jadi batas fisik & pengenceran ikut benar), rata2 state s+j_awal .. s+j_akhir."""
    c0 = c.copy()
    c0.iloc[s:e + 1, c0.columns.get_loc(AKSI[a])] = 0.0
    nol = nilai_tanam(c0, sk)
    w = slice(s + j_awal, s + j_akhir + 1)
    return {f: float((penuh[f][w] - nol[f][w]).mean()) for f in FITUR}


def efek(f, std, S, A, ev, c, sk):
    if not ev:
        return []
    trajs = []
    for r in ev:
        trajs += [(r["s"], r["e"], None, "fakta"), (r["s"], r["e"], AKSI[r["aksi"]], "nol")]
    x = rollout(f, std, S, A, trajs)
    fi = {g: STATE_FEATURES.index(g) for g in FITUR}
    penuh = nilai_tanam(c, sk)
    rows = []
    for i, r in enumerate(ev):
        d = x[2 * i] - x[2 * i + 1]
        n = r["e"] - r["s"]
        for jam, h in H_LANGKAH.items():
            end = n + h
            if end > len(d) - 1 or r["s"] + end >= len(S):
                continue
            tn = efek_tanam(c, sk, penuh, r["aksi"], r["s"], r["e"], end - 3, end)
            for g, j in fi.items():
                rows.append({"aksi": r["aksi"], "s": r["s"], "e": r["e"], "volume": r["v"], "horizon_jam": jam,
                             "fitur": g, "efek_tanam": tn[g], "efek_model": float(d[end - 3:end + 1, j].mean())})
    return rows


def ringkas(kej, sd):
    keys = ["skenario", "model", "latih", "aksi", "fitur", "horizon_jam"]
    rows = []
    for gen, gl in {"K1-9": ["K1-9"], "K10-16": ["K10-16"], "K1-16": ["K1-9", "K10-16"]}.items():
        for key, g in kej[kej.generasi.isin(gl)].groupby(keys):
            s_f = sd[key[4]]
            zt, zm = g.efek_tanam / s_f, g.efek_model / s_f
            besar = zt.abs() >= 0.1                           # rasio hanya dari kejadian yg efek tanamnya terukur
            rasio = (g.efek_model[besar] / g.efek_tanam[besar])
            pk = g.groupby("kultur").agg(e=("efek_model", "median"), t=("efek_tanam", "median"))
            rows.append({**dict(zip(keys, key)), "generasi": gen, "n_kejadian": len(g), "n_kultur": len(pk),
                         "median_efek_tanam": g.efek_tanam.median(), "median_efek_model": g.efek_model.median(),
                         "median_z_tanam": zt.median(), "median_abs_z_tanam": zt.abs().median(),
                         "median_z_model": zm.median(), "median_abs_z_model": zm.abs().median(),
                         "n_kejadian_rasio": int(besar.sum()),
                         "median_rasio_model_tanam": rasio.median() if len(rasio) else np.nan,
                         "n_kultur_searah_tanam": int((np.sign(pk.e) == np.sign(pk.t)).sum()),
                         "p_kultur": _wil(pk.e)})
    s = pd.DataFrame(rows)
    s["p_holm"] = np.nan
    for _, idx in s.groupby(["skenario", "model", "latih", "generasi"]).groups.items():
        sub = s.loc[idx, "p_kultur"]
        ok = sub.notna()
        s.loc[sub[ok].index, "p_holm"] = _holm(sub[ok].to_numpy())
    s["ditanam"] = s.median_abs_z_tanam >= 0.25
    s["ditemukan"] = s.ditanam & (s.p_holm < 0.05) & s.median_rasio_model_tanam.between(0.5, 2)
    s["salah_alamat"] = (s.median_abs_z_tanam < 0.1) & (s.p_holm < 0.05) & (s.median_abs_z_model >= 0.5)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", default=["RF", "HGB"], choices=list(NAMA_MODEL))
    ap.add_argument("--latih", default="nyata", choices=["nyata", "sint_polos", "sint_gen"])
    ap.add_argument("--skenario", nargs="+", default=SKENARIO, choices=SKENARIO + SKENARIO_EXTRA)
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    ap.add_argument("--gen-lama", default="gen_v5k5", help="cache sintetis utk sint_polos")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "literatur_2026-11-15"))
    from tanpa_ecoqos import matikan   # job latar di PC lab dikurung E-core tanpa ini
    matikan()
    pre = f"{PRE0}_{a.tag}"
    files = {x: f"{pre}_{x}.csv" for x in ("kejadian", "ringkasan")}
    ada = [p for p in files.values() if os.path.exists(p)]
    if ada:
        raise SystemExit(f"Menolak menimpa: {ada}. Pakai --tag lain.")
    parts = f"{pre}_parts"
    os.makedirs(parts, exist_ok=True)
    sys.stdout = Tee(f"{pre}_log.txt", "a")
    print(f"=== uji tanam realistis {pd.Timestamp.now():%Y-%m-%d %H:%M} model={a.model} latih={a.latih} "
          f"skenario={a.skenario} folds={a.folds} TIMEVAE_AKSI={os.environ['TIMEVAE_AKSI']} "
          f"TIMEVAE_DOSIS={os.environ.get('TIMEVAE_DOSIS', '')}")

    cultures = load_cultures(DATASET_PATH)
    assert sorted(cultures) == FOLDS, sorted(cultures)
    sd = sd_fitur(cultures)
    print("sd perubahan 15 menit:", {k: round(v, 4) for k, v in sd.items()})

    for sk in a.skenario:
        tc = tanam(cultures, sk)
        real = None
        for k in a.folds:
            todo = [mo for mo in a.model if not os.path.exists(os.path.join(parts, f"{sk}_{mo}_fold{k}.csv"))]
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
            train_ids = sorted(tr_real._k.unique())
            assert len(train_ids) == len(FOLDS) - 1 and k not in train_ids
            kol = S_COLS + A_COLS + D_COLS
            syn = None
            if a.latih != "nyata":
                if a.latih == "sint_polos":
                    pool = pd.read_csv(os.path.join("outputs", f"loco_gen_{a.gen_lama}", f"synth_transitions_fold{k}.csv"))
                else:
                    t0 = time.time()
                    _gen_nama = "v8" if os.environ.get("TIMEVAE_DOSIS") == "kernel" else os.environ["TIMEVAE_AKSI"]
                    cache = os.path.join(f"{PRE0}_gen_{_gen_nama}", sk, f"synth_transitions_fold{k}.csv")
                    pool = _generate_fold(tc, train_ids, GEN["rounds"], GEN["epochs"], GEN["seed"], cache)
                    print(f"  generator {sk} K{k}: {len(pool)} transisi sintetis ({time.time() - t0:.0f}s)", flush=True)
                assert k not in set(pool["kultur_asli"]), f"sintetis fold {k} memuat kultur uji"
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
                    std.fit(tr_real)
                    tr = tr_real if syn is None else pd.concat([tr_real[kol], syn[kol]], ignore_index=True)
                    f = _fit_sklearn(NAMA_MODEL[mo], std.transform_input(tr[S_COLS].values, tr[A_COLS].values),
                                     std.transform_target(tr[D_COLS].values), std)
                rows = efek(f, std, S, A, ev, cultures[k], sk)
                pd.DataFrame([{"skenario": sk, "model": mo, "latih": a.latih, "kultur": k, "generasi": generasi(k), **r}
                              for r in rows]).to_csv(os.path.join(parts, f"{sk}_{mo}_fold{k}.csv"), index=False)
                print(f"{sk} K{k} {mo}: {len(ev)} kejadian, {time.time() - t0:.0f}s", flush=True)

    kej = pd.concat([pd.read_csv(os.path.join(parts, p)) for p in sorted(os.listdir(parts))
                     if p.endswith(".csv") and os.path.getsize(os.path.join(parts, p)) > 5], ignore_index=True)
    kej = kej[kej.model.isin(a.model) & kej.skenario.isin(a.skenario) & kej.kultur.isin(a.folds)]
    s = ringkas(kej, sd)
    for key, df in (("kejadian", kej), ("ringkasan", s)):
        df.to_csv(files[key], index=False)
    pd.set_option("display.width", 250)
    u = s[(s.generasi == "K1-16") & (s.horizon_jam == 1) & s.ditanam]
    print("\n=== Pasangan yg ditanam (K1-16, 1 jam): rasio model/tanam, ditemukan ===")
    print(u[["skenario", "model", "aksi", "fitur", "median_z_tanam", "median_rasio_model_tanam", "p_holm", "ditemukan"]]
          .round(3).to_string(index=False))
    sa = s[s.salah_alamat & (s.generasi == "K1-16")]
    print("\n=== Salah alamat ===")
    print(sa[["skenario", "model", "aksi", "fitur", "horizon_jam", "median_abs_z_model", "p_holm"]].round(3)
          .to_string(index=False) if len(sa) else "tidak ada")
    return 0


if __name__ == "__main__":
    sys.exit(main())

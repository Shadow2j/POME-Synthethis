"""Analisis cepat untuk review pembimbing 22 Des 2026 (naskah JWPE "copula and first-order TimeVAE ensemble").

Tidak melatih generator; hanya memakai berkas sintetis yang sudah ada.

Keluaran (outputs/revisi_jwpe_2026-12-22/):
  auc_komponen_ensemble.csv   AUC diskriminator ensemble (dihitung ulang, harus = Tabel 4) dipecah per komponen:
                              hanya kultur yg disalin dari copula vs nyata, hanya kultur dari first-order TimeVAE
                              vs nyata (prediksi yg SAMA, himpunan evaluasi dipecah), + AUC per fold rata2.
  auc_komponen_terpisah.csv   pembanding: diskriminator dilatih ulang pada separuh copula saja / separuh FO saja.
  keragaman_ensemble.csv      keragaman 12 kanal & 10 kanal (tanpa BOD, TOC) ensemble per seed.
  kinetika_sintetis.csv       COD orde-1 per run sintetis (k, penyisihan, hari pertama <= 350, tidak pernah lolos)
  kinetika_sintetis_ringkas.csv ringkasan per generator (median/IQR lintas seed x run) + baris data nyata.
  aturan_pemantauan.csv       aturan "belum <= 350 mg/L pada hari D -> periksa" pada 14 run nyata, D = 6..14.
    python revisi_jwpe_2026-12-22_cepat.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

import evaluate_kualitas_sintetis as eks  # noqa: E402
from config import STATE_FEATURES  # noqa: E402
from ml_loco import FOLDS, S_COLS  # noqa: E402
from timevae_similar import DATASET_PATH, PULIH, load_cultures  # noqa: E402

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
OUT = os.path.join(O, "revisi_jwpe_2026-12-22")
os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
LIMIT = 350.0
GEN_KIN = ["campur_copula", "copula", "monodk", "v5k5", "var", "timevae_polos", "timegan", "difusi"]


# ------------------------------------------------------------------------------------------- 1. AUC per komponen
def _fitur_disc():
    return STATE_FEATURES + [f"d_{c}" for c in STATE_FEATURES] + ["jam_sin", "jam_cos"]


def _siapkan_D(real, synth):
    D = eks._balanced(real, synth)
    hour = D["timestamp"].dt.hour + D["timestamp"].dt.minute / 60
    D["jam_sin"], D["jam_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    return D


def _prediksi(D, cols):
    X, y, groups = D[cols].to_numpy(np.float64), D["y"].to_numpy(), D["kultur"].to_numpy()
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=len(np.unique(groups))).split(X, y, groups):
        pred[te] = HistGradientBoostingClassifier(random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return y, pred


def asal_kultur(s):
    """kultur -> 'copula' / 'monodk' utk replikat ensemble seed s (dicocokkan dgn nilai COD baris pertama)."""
    e = pd.read_csv(os.path.join(O, "replikat_loco_campur_copula", f"synth_scale2000_m{s}_filtered.csv"),
                    usecols=["kultur_asli", "cod"])
    c = pd.read_csv(os.path.join(O, "replikat_loco_copula", f"synth_scale2000_m{s}_filtered.csv"),
                    usecols=["kultur_asli", "cod"])
    e0, c0 = e.groupby("kultur_asli").cod.first(), c.groupby("kultur_asli").cod.first()
    return {int(k): ("copula" if np.isclose(e0[k], c0[k]) else "monodk") for k in e0.index}


def auc_komponen():
    real = eks._add_deltas(eks._real())
    cols = _fitur_disc()
    rows, rows2 = [], []
    for s in SEEDS:
        asal = asal_kultur(s)
        synth = eks._add_deltas(eks._synth(os.path.join(O, "replikat_loco_campur_copula",
                                                        f"synth_scale2000_m{s}_filtered.csv")))
        D = _siapkan_D(real, synth)
        y, p = _prediksi(D, cols)
        kul = D["kultur"].to_numpy()
        r = {"seed": s, "auc_gabungan": roc_auc_score(y, p),
             "n_kultur_copula": sum(v == "copula" for v in asal.values())}
        for g in ("copula", "monodk"):
            m = np.isin(kul, [k for k, v in asal.items() if v == g])
            r[f"auc_separuh_{g}"] = roc_auc_score(y[m], p[m])
            # rata2 AUC per fold (1 kultur nyata vs sintetisnya), hanya kultur komponen g
            r[f"auc_per_fold_{g}"] = np.mean([roc_auc_score(y[kul == k], p[kul == k])
                                              for k, v in asal.items() if v == g])
            r[f"skor_sintetis_median_{g}"] = float(np.median(p[m & (y == 1)]))
        r["skor_nyata_median"] = float(np.median(p[y == 0]))
        r["auc_per_fold_semua"] = np.mean([roc_auc_score(y[kul == k], p[kul == k]) for k in asal])
        rows.append(r)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        # pembanding: diskriminator dilatih ulang hanya pd separuh komponen itu
        for g in ("copula", "monodk"):
            ks = [k for k, v in asal.items() if v == g]
            Dg = D[D.kultur.isin(ks)]
            yg, pg = _prediksi(Dg, cols)
            rows2.append({"seed": s, "komponen": g, "n_kultur": len(ks), "auc_dilatih_ulang": roc_auc_score(yg, pg)})
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(OUT, "auc_komponen_ensemble.csv"), index=False)
    pd.DataFrame(rows2).to_csv(os.path.join(OUT, "auc_komponen_terpisah.csv"), index=False)
    print(A.round(3).to_string(index=False))
    print(pd.DataFrame(rows2).round(3).to_string(index=False))


def auc_komponen_adil():
    """Tiap separuh ensemble dinilai diskriminator yg dilatih pada generator tunggalnya (14 run):
    prediksi diskriminator copula-saja pd kultur yg diambil dari copula + diskriminator FO-saja pd kultur lainnya."""
    real = eks._add_deltas(eks._real())
    cols = _fitur_disc()
    rows = []
    for s in SEEDS:
        asal = asal_kultur(s)
        ys, ps, r = [], [], {"seed": s}
        for g in ("copula", "monodk"):
            synth = eks._add_deltas(eks._synth(os.path.join(O, f"replikat_loco_{g}", f"synth_scale2000_m{s}_filtered.csv")))
            D = _siapkan_D(real, synth)
            y, p = _prediksi(D, cols)
            kul = D["kultur"].to_numpy()
            r[f"auc_{g}_tunggal"] = roc_auc_score(y, p)
            m = np.isin(kul, [k for k, v in asal.items() if v == g])
            r[f"auc_separuh_{g}_diskriminator_tunggal"] = roc_auc_score(y[m], p[m])
            ys.append(y[m]); ps.append(p[m])
        r["auc_ensemble_diskriminator_per_komponen"] = roc_auc_score(np.concatenate(ys), np.concatenate(ps))
        rows.append(r)
        print({k: round(v, 3) for k, v in r.items()}, flush=True)
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(OUT, "auc_komponen_adil.csv"), index=False)
    print(A.round(3).to_string(index=False), "\n", A.mean().round(3).to_dict())


# ------------------------------------------------------------------------------------------- 2. keragaman 10 kanal
def keragaman_ensemble():
    cultures = load_cultures(DATASET_PATH)
    sd_ny = pd.DataFrame([cultures[j][STATE_FEATURES].mean() for j in FOLDS]).std(ddof=1)
    rows = []
    for s in SEEDS:
        suf = f"_s{s}" if s else ""
        per = []
        for k in FOLDS:
            parts = []
            for g in ("copula", "monodk"):
                t = pd.read_csv(os.path.join(O, f"loco_gen_gen_{g}{suf}", f"synth_transitions_fold{k}.csv"),
                                usecols=["run_id"] + S_COLS)
                t["run_id"] = g + "_" + t["run_id"].astype(str)
                parts.append(t)
            gab = pd.concat(parts, ignore_index=True)
            per.append(gab.groupby("run_id")[S_COLS].mean().std(ddof=1).to_numpy())
        med = np.median(np.array(per), axis=0)
        rasio = pd.Series([m / sd_ny[f] for f, m in zip(STATE_FEATURES, med)], index=STATE_FEATURES)
        rows.append({"seed": s, "keragaman_12": rasio.median(), "keragaman_10": rasio.drop(["bod", "toc"]).median()})
    K = pd.DataFrame(rows)
    K.to_csv(os.path.join(OUT, "keragaman_ensemble.csv"), index=False)
    print(K.round(3).to_string(index=False), "\nrata2:", K.mean().round(3).to_dict())


# ------------------------------------------------------------------------------------------- 3. kinetika sintetis
def orde1(t, s0, k, f):
    return s0 * (f + (1 - f) * np.exp(-k * t))


def fit_run(ts, cod):
    hari = ((ts - ts.iloc[0]).dt.total_seconds() // 86400).astype(int)
    c = pd.Series(cod.to_numpy(), index=hari.to_numpy()).groupby(level=0).mean()
    t = c.index.to_numpy(float) + 0.5
    y = c.to_numpy()
    try:
        p, _ = curve_fit(orde1, t, y, p0=[y[0], 0.3, max(y.min() / y[0], 0.01)],
                         bounds=([0, 1e-3, 0], [5 * y.max(), 5, 1]), maxfev=20000)
    except (RuntimeError, ValueError):
        p = [np.nan] * 3
    lolos = np.flatnonzero(y <= LIMIT)
    return {"k": p[1], "f": p[2], "efisiensi_akhir": 100 * (1 - y[-1] / y[0]),
            "hari_pertama_350": float(c.index[lolos[0]]) if len(lolos) else np.nan,
            "tidak_pernah_350": len(lolos) == 0, "n_hari": len(y)}


def kinetika_sintetis():
    rows = []
    for g in GEN_KIN:
        for s in SEEDS:
            f = os.path.join(O, f"replikat_loco_{g}", f"synth_scale2000_m{s}_filtered.csv")
            if not os.path.exists(f):
                print("tidak ada", f)
                continue
            d = pd.read_csv(f, usecols=["timestamp", "run_id", "kultur_asli", "cod"], parse_dates=["timestamp"])
            for rid, r in d.groupby("run_id"):
                r = r.sort_values("timestamp")
                rows.append({"generator": g, "seed": s, "run_id": rid, "kultur": int(r.kultur_asli.iloc[0]),
                             **fit_run(r.timestamp, r.cod)})
    for k, d in load_cultures(DATASET_PATH).items():
        rows.append({"generator": "nyata", "seed": 0, "run_id": f"K{k}", "kultur": k, **fit_run(d.timestamp, d.cod)})
    K = pd.DataFrame(rows)
    K.to_csv(os.path.join(OUT, "kinetika_sintetis.csv"), index=False)
    ring = []
    for g, d in K.groupby("generator", sort=False):
        per_seed_never = d.groupby("seed").tidak_pernah_350.sum()
        ring.append({"generator": g, "n_run": len(d), "k_median": d.k.median(), "k_q1": d.k.quantile(0.25),
                     "k_q3": d.k.quantile(0.75), "efisiensi_median": d.efisiensi_akhir.median(),
                     "hari_350_median": d.hari_pertama_350.median(),
                     "tidak_pernah_350_per_seed": per_seed_never.mean(),
                     "tidak_pernah_350_min": per_seed_never.min(), "tidak_pernah_350_maks": per_seed_never.max()})
    R = pd.DataFrame(ring)
    R.to_csv(os.path.join(OUT, "kinetika_sintetis_ringkas.csv"), index=False)
    print(R.round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------- 3b. realisme fisik
def do_sat(T):
    """DO jenuh air tawar (mg/L) pada suhu T (deg C), polinomial APHA 4500-O."""
    return 14.652 - 0.41022 * T + 0.007991 * T ** 2 - 0.000077774 * T ** 3


def realisme_fisik():
    """Cek yang TIDAK dipaksakan penyaring: DO/DO jenuh, rasio BOD/COD & TOC/COD (tetap per run di data nyata),
    baris yg dibuang penyaring (panjang run sintetis vs nyata), nilai di batas rentang latih (tanda pemotongan)."""
    cu = load_cultures(DATASET_PATH)
    pj = {k: len(d) for k, d in cu.items()}
    nyata = pd.concat([d.assign(kultur=k) for k, d in cu.items()], ignore_index=True)

    def ukur(d, nama, s):
        r = d.do / do_sat(d.water_temp)
        bc, tc = d.bod / d.cod, d.toc / d.cod
        return {"generator": nama, "seed": s, "n_baris": len(d),
                "do_persen_jenuh_p99": 100 * r.quantile(0.99),
                "persen_baris_do_di_atas_130_jenuh": 100 * (r > 1.30).mean(),
                "persen_baris_do_di_atas_100_jenuh": 100 * (r > 1.0).mean(),
                "bod_cod_sd_dalam_run": float(bc.groupby(d.kultur).std().median()),
                "toc_cod_sd_dalam_run": float(tc.groupby(d.kultur).std().median()),
                "persen_baris_ph_luar_6_10_5": 100 * (~d.ph.between(6.0, 10.5)).mean(),
                "persen_baris_negatif": 100 * (d[STATE_FEATURES] < 0).any(axis=1).mean()}

    rows = [ukur(nyata, "nyata", 0)]
    for g in GEN_KIN:
        for s in SEEDS:
            f = os.path.join(O, f"replikat_loco_{g}", f"synth_scale2000_m{s}_filtered.csv")
            if not os.path.exists(f):
                continue
            d = pd.read_csv(f).rename(columns={"kultur_asli": "kultur"})
            r = ukur(d, g, s)
            n = d.groupby("kultur").size()
            r["persen_baris_dibuang"] = 100 * (1 - n.sum() / sum(pj[int(k)] for k in n.index))
            rows.append(r)
    F = pd.DataFrame(rows)
    F.to_csv(os.path.join(OUT, "realisme_fisik_per_seed.csv"), index=False)
    R = F.groupby("generator", sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()
    R.to_csv(os.path.join(OUT, "realisme_fisik.csv"), index=False)
    print(R.round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------- 4. aturan pemantauan
def aturan_pemantauan():
    kin = pd.read_csv(os.path.join(O, "revisi_jwpe_2026-12-13", "kinetika_per_run.csv"))
    n = len(kin)
    rows = []
    for D in range(6, 15):
        alarm = ~(kin.hari_pertama_350 <= D)          # NaN (tidak pernah lolos) -> alarm
        tak_lolos = kin.hari_pertama_350.isna()       # kejadian yg ingin ditangkap: tidak pernah <= 350
        akhir_lewat = kin.margin_akhir < 0            # hari terakhir di atas batas
        rows.append({"hari_D": D, "n_run": n, "n_alarm": int(alarm.sum()),
                     "alarm_kultur": " ".join(f"K{k}" for k in kin.kultur[alarm]),
                     "n_alarm_palsu_akhirnya_lolos": int((alarm & ~tak_lolos).sum()),
                     "laju_alarm_palsu": float((alarm & ~tak_lolos).sum() / (~tak_lolos).sum()),
                     "tangkap_tidak_pernah_lolos": int((alarm & tak_lolos).sum()),
                     "n_akhir_di_atas_batas": int(akhir_lewat.sum()),
                     "tangkap_akhir_di_atas_batas": int((alarm & akhir_lewat).sum())})
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(OUT, "aturan_pemantauan.csv"), index=False)
    print(A.to_string(index=False))


if __name__ == "__main__":
    bagian = sys.argv[1:] or ["aturan", "keragaman", "kinetika", "auc"]
    if "aturan" in bagian:
        aturan_pemantauan()
    if "keragaman" in bagian:
        keragaman_ensemble()
    if "kinetika" in bagian:
        kinetika_sintetis()
    if "auc" in bagian:
        auc_komponen()
    if "fisik" in bagian:
        realisme_fisik()
    if "auc_adil" in bagian:
        auc_komponen_adil()

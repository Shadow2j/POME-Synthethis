"""Kurva belajar prediksi treatment B: apakah sintetis Monod-TimeVAE membantu saat kultur nyata SEDIKIT? (7 Des 2026)

Disetujui pengguna 7 Des (tanpa membuang data: semua 14 kultur tetap dipakai sbg kultur uji LOCO).
Per fold uji k (14) dan ukuran n kultur nyata latih (N_KULTUR; 13 = semua):
  subset = n kultur acak dari 13 kultur latih (berlapis: >= 1 kultur PULIH & >= 1 TIDAK_PULIH), diulang ULANG kali
  (n = 13: 1 kali, subset = semua). Lengan:
    nyata   : sampel dari subset saja
    +monodk : subset + sintetis Monod-TimeVAE (TIMEVAE_TREN=orde1, k dipotong TIMEVAE_TREN_KLIP=1) yg DILATIH ULANG
              hanya dgn subset itu (1 run per kultur subset, ronde v0) -> sintetis tidak membawa info kultur lain.
              n = 13 memakai cache LOCO outputs/loco_gen_gen_monodk (seed 0), ronde v0.
Model & metrik = prediksi_treatment_b.py (5 model, varian lengkap; AUC/PR-AUC + regresi RMSE dst.).
Banding: per (n, target, model) selisih (+monodk - nyata) per fold (rata2 ulangan), Wilcoxon atas 14 fold, Holm per
(n, metrik) atas 30 sel (klasifikasi) / 25 sel (regresi).
Keluaran (menolak menimpa): outputs/kurva_belajar_2026-12-07[_tag]_per_fold.csv; ringkasan:
outputs/kurva_belajar_2026-12-07_{ringkasan,banding}.csv. Cache sintetis subset: outputs/kurva_belajar_2026-12-07_gen/.
    python kurva_belajar.py --folds 1 2 4 5 --tag bagian1          # paralel per bagian
    python kurva_belajar.py --ringkas bagian1 bagian2 bagian3 bagian4
"""
from __future__ import annotations

import os

os.environ["TIMEVAE_TREN"] = "orde1"
os.environ["TIMEVAE_TREN_KLIP"] = "1"
os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import prediksi_treatment_b as B  # noqa: E402
from ml_loco import _generate_fold, _holm  # noqa: E402
from timevae_similar import DATASET_PATH, PULIH, TIDAK_PULIH, load_cultures  # noqa: E402

TGL = "2026-12-07"
PRE = os.path.join("outputs", f"kurva_belajar_{TGL}")
GEN_DIR = f"{PRE}_gen"
N_KULTUR = [3, 6, 13]
ULANG = 2
EPOCHS = 200


def subset(k: int, n: int, r: int) -> list:
    latih = [j for j in B.FOLDS if j != k]
    if n >= len(latih):
        return latih
    rng = np.random.default_rng([k, n, r, 7122026])
    while True:
        s = sorted(int(x) for x in rng.choice(latih, n, replace=False))
        if any(j in PULIH for j in s) and any(j in TIDAK_PULIH for j in s):
            return s


def sintetis(cultures, k: int, n: int, r: int, ids: list) -> tuple[np.ndarray, np.ndarray]:
    if n >= len(B.FOLDS) - 1:
        t = pd.read_csv(os.path.join("outputs", "loco_gen_gen_monodk", f"synth_transitions_fold{k}.csv"))
    else:
        cache = os.path.join(GEN_DIR, f"fold{k}_n{n}_r{r}.csv")
        t = _generate_fold(cultures, ids, 1, EPOCHS, r, cache)
    t = t[t.run_id.str.endswith("_v0")]
    assert set(t.kultur_asli) <= set(ids), (k, n, r, sorted(set(t.kultur_asli) - set(ids)))
    return B.sampel_transisi(t)


def jalankan(k, nyata, cultures):
    Xte, Yte = nyata[k]
    lab_te = B.label(Yte)
    baris = []
    for n in N_KULTUR:
        for r in range(1 if n >= len(B.FOLDS) - 1 else ULANG):
            ids = subset(k, n, r)
            t0 = time.time()
            Xn = np.vstack([nyata[j][0] for j in ids])
            Yn = np.vstack([nyata[j][1] for j in ids])
            Xs, Ys = sintetis(cultures, k, n, r, ids)
            print(f"  fold {k} n {n} ulang {r}: subset {ids}, sintetis {len(Xs)} sampel ({time.time() - t0:.0f} s)", flush=True)
            sc = StandardScaler().fit(Xn)        # skala dari nyata latih saja
            Xt = sc.transform(Xte)
            for lengan, X, Y in [("nyata", Xn, Yn), ("monodk", np.vstack([Xn, Xs]), np.vstack([Yn, Ys]))]:
                Xa, lab = sc.transform(X), B.label(Y)
                dasar = {"fold_uji": k, "n_kultur": n, "ulang": r, "subset": " ".join(map(str, ids)), "lengan": lengan,
                         "n_latih": len(X), "n_nyata_latih": len(Xn)}
                for tg in B.KLAS:
                    y, yt = lab[tg], lab_te[tg]
                    if y.all() or not y.any() or yt.all() or not yt.any():
                        continue
                    for m in B.MODEL_K:
                        met, _ = B.metrik_k(yt, B.skor(B.MODEL_K[m]().fit(Xa, y), Xt))
                        baris.append({**dasar, "tugas": "klasifikasi", "target": tg, "model": m, **met})
                for tg in B.REGR:
                    j = B.AKSI.index(B.REGR[tg])
                    y, yt = Y[:, j], Yte[:, j]
                    for m in B.MODEL_R:
                        baris.append({**dasar, "tugas": "regresi", "target": tg, "model": m,
                                      **B.metrik_r(yt, B.MODEL_R[m]().fit(Xa, y).predict(Xt))})
    return baris


def ringkas(tags):
    out = [f"{PRE}_{s}.csv" for s in ["ringkasan", "banding"]]
    for f in out:
        if os.path.exists(f):
            raise SystemExit(f"Menolak menimpa {f}")
    pf = pd.concat([pd.read_csv(f"{PRE}_{t}_per_fold.csv") for t in tags], ignore_index=True)
    assert not pf.duplicated(["fold_uji", "n_kultur", "ulang", "lengan", "tugas", "target", "model"]).any()
    met = {"klasifikasi": ["auc", "pr_auc"], "regresi": ["rmse"]}
    rows_r, rows_b = [], []
    for tugas, ms in met.items():
        d = pf[pf.tugas == tugas]
        per = d.groupby(["n_kultur", "target", "model", "fold_uji", "lengan"])[ms].mean().reset_index()  # rata2 ulangan
        for m in ms:
            for (n, tg, mdl), g in per.groupby(["n_kultur", "target", "model"]):
                w = g.pivot(index="fold_uji", columns="lengan", values=m).dropna()
                dlt = (w.monodk - w.nyata).to_numpy()
                baik = dlt < 0 if m == "rmse" else dlt > 0
                rows_r.append({"n_kultur": n, "tugas": tugas, "target": tg, "model": mdl, "metrik": m, "n_fold": len(w),
                               "median_nyata": w.nyata.median(), "median_monodk": w.monodk.median(),
                               "median_selisih": float(np.median(dlt)), "n_monodk_lebih_baik": int(baik.sum()),
                               "p_wilcoxon": wilcoxon(dlt).pvalue if np.any(dlt != 0) and len(dlt) > 1 else 1.0})
    r = pd.DataFrame(rows_r)
    for _, i in r.groupby(["n_kultur", "metrik"]).groups.items():
        r.loc[i, "p_holm"] = _holm(r.loc[i, "p_wilcoxon"].to_numpy())
    r.to_csv(out[0], index=False)
    for (n, m), g in r.groupby(["n_kultur", "metrik"]):
        baik = g.median_selisih < 0 if m == "rmse" else g.median_selisih > 0
        sig = g.p_holm < 0.05
        rows_b.append({"n_kultur": n, "metrik": m, "n_sel": len(g), "n_arah_baik": int(baik.sum()),
                       "n_sig_baik": int((sig & baik).sum()), "n_sig_buruk": int((sig & ~baik).sum()),
                       "median_selisih_semua_sel": float(g.median_selisih.median()), "min_p_holm": float(g.p_holm.min())})
    b = pd.DataFrame(rows_b)
    b.to_csv(out[1], index=False)
    print(b.round(4).to_string(index=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", nargs="+", type=int, default=B.FOLDS)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ringkas", nargs="+", default=None, help="tag bagian yg digabung -> ringkasan & banding")
    a = ap.parse_args(argv)
    if a.ringkas:
        return ringkas(a.ringkas)
    f = f"{PRE}{'_' + a.tag if a.tag else ''}_per_fold.csv"
    if os.path.exists(f):
        raise SystemExit(f"Menolak menimpa {f}")
    os.makedirs(GEN_DIR, exist_ok=True)
    cultures = load_cultures(DATASET_PATH)
    nyata = B.muat_nyata()
    baris = []
    for k in a.folds:
        t0 = time.time()
        baris += jalankan(k, nyata, cultures)
        pd.DataFrame(baris).to_csv(f, index=False)          # simpan tiap fold (aman bila terputus)
        print(f"fold K{k} selesai {time.time() - t0:.0f} s", flush=True)
    print("selesai")
    return 0


if __name__ == "__main__":
    sys.exit(main())

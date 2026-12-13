"""Banding TimeVAE biasa vs v5 (serupa) -- semua angka dari outputs/*.csv."""
import os
import pandas as pd

O = r"D:\PunyaRaymond\UTAMA\KP-Mikroalga\augmentasi_rlhf\outputs"
V = ["biasa", "v5"]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
r = lambda f: pd.read_csv(os.path.join(O, f))

print("== diskriminator AUC")
d = pd.concat([r(f"kualitas_sintetis_{v}_discriminator.csv").set_index(["skala", "fitur_input"]).auc.rename(v) for v in V], axis=1)
print(d.round(3).to_string())

print("\n== per fitur (gabungan semua sintetis vs nyata)")
cols = ["rasio_std", "ks", "rasio_std_delta15", "autocorr_lag1_sintetis", "autocorr_lag1_nyata", "amp_harian_sintetis", "amp_harian_nyata"]
pf = pd.concat([r(f"kualitas_sintetis_{v}_per_fitur.csv").set_index("fitur")[cols].add_suffix("_" + v) for v in V], axis=1)
for c in ["rasio_std", "ks", "rasio_std_delta15", "amp_harian"]:
    sub = [x for x in pf.columns if x.startswith(c + "_") and ("nyata" in x or "sintetis" in x or x.endswith(tuple(V)))]
    print(pf[sub].round(3).to_string(), "\n")

print("== tabel ppt: gap std % & skew")
t = pd.concat([r(f"kualitas_sintetis_{v}_ringkas_ppt.csv").set_index("fitur")[["gap_mean_persen", "gap_std_persen", "skew_sintetis"]].add_suffix("_" + v) for v in V]
              + [r("kualitas_sintetis_v5_ringkas_ppt.csv").set_index("fitur")[["skew_nyata"]]], axis=1)
print(t.round(2).to_string())

print("\n== DCR rasio")
for v in V:
    h = r(os.path.join(f"hafalan_{v}", "evaluasi_hafalan_dcr.csv"))
    print(v, round(h.ratio.min(), 1), "-", round(h.ratio.max(), 1))
k = pd.concat([r(f"kualitas_sintetis_{v}_dcr_per_kultur.csv").set_index("kultur").rasio.rename(v) for v in V], axis=1)
print("DCR per kultur (median, maks):", {v: (round(k[v].median(), 2), round(k[v].max(), 2)) for v in V})

for jenis in ("tstr", "gen"):
    f = [f"ml_loco_ringkasan_{jenis}_{v}_5seed.csv" for v in V]
    if not all(os.path.exists(os.path.join(O, x)) for x in f):
        continue
    M = {"LinearRegression": "LR", "RandomForest": "RF", "HistGradientBoosting": "HGB"}
    med, rows = [], []
    for v, x in zip(V, f):
        s = r(x); s["model"] = s.model.map(M)
        sig = s[s.p_holm < 0.05]
        rows.append({"versi": v, "sig_buruk": int((sig.median_selisih_persen > 0).sum()), "sig_baik": int((sig.median_selisih_persen < 0).sum())})
        med.append(s.set_index(["model", "fitur"]).median_selisih_persen.rename(v))
    print(f"\n== LOCO {jenis} 5 seed"); print(pd.DataFrame(rows).to_string(index=False))
    print(pd.concat(med, axis=1).round(1).to_string())
f = [f"loco_distribusi_gen_{v}_5seed_ringkasan.csv" for v in V]
if all(os.path.exists(os.path.join(O, x)) for x in f):
    cols = ["median_abs_gap_mean_sintetis", "median_ks_sintetis", "median_abs_selisih_skew_sintetis", "n_fold_ks_sintetis_lebih_dekat"]
    D = pd.concat([r(x).set_index("fitur")[cols].add_suffix("_" + v) for v, x in zip(V, f)]
                  + [r(f[1]).set_index("fitur")[["median_abs_gap_mean_nyata_lain", "median_ks_nyata_lain"]]], axis=1)
    print("\n== LOCO distribusi 5 seed"); print(D.round(3).to_string())

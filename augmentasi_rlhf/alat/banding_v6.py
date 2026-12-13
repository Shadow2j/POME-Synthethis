"""Banding ringkasan LOCO 5 seed v3/v4/v5/v6 (semua angka dibaca dari outputs/*.csv)."""
import os
import pandas as pd

O = r"D:\PunyaRaymond\UTAMA\KP-Mikroalga\augmentasi_rlhf\outputs"
V = ["v3", "v4", "v5", "v6"]
M = {"LinearRegression": "LR", "RandomForest": "RF", "HistGradientBoosting": "HGB"}
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)

for jenis in ("tstr", "gen"):
    rows, med, mx = [], [], []
    for v in V:
        d = pd.read_csv(os.path.join(O, f"ml_loco_ringkasan_{jenis}_{v}_5seed.csv"))
        d["model"] = d.model.map(M)
        sig = d[d.p_holm < 0.05]
        rows.append({"versi": v, "sig_buruk": int((sig.median_selisih_persen > 0).sum()),
                     "sig_baik": int((sig.median_selisih_persen < 0).sum()),
                     "daftar_buruk": "; ".join(f"{r.model} {r.fitur} {r.median_selisih_persen:+.1f}"
                                               for r in sig[sig.median_selisih_persen > 0].itertuples())})
        med.append(d.set_index(["model", "fitur"]).median_selisih_persen.rename(v))
        mx.append(d.set_index(["model", "fitur"]).max_selisih_persen.rename(v))
    print(f"\n===== {jenis}: jumlah signifikan (Holm<0,05)")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n===== {jenis}: median selisih % per model-fitur")
    print(pd.concat(med, axis=1).round(1).to_string())
    print(f"\n===== {jenis}: fold terburuk (maks selisih %)")
    print(pd.concat(mx, axis=1).round(0).to_string())

dist = []
for v in V:
    d = pd.read_csv(os.path.join(O, f"loco_distribusi_gen_{v}_5seed_ringkasan.csv")).set_index("fitur")
    dist.append(d[["median_abs_gap_mean_sintetis", "median_ks_sintetis", "n_fold_ks_sintetis_lebih_dekat",
                   "median_abs_selisih_skew_sintetis", "n_fold_skew_sintetis_lebih_dekat"]]
                .add_suffix("_" + v))
D = pd.concat(dist, axis=1)
print("\n===== distribusi: KS median per versi")
print(D[[f"median_ks_sintetis_{v}" for v in V]].round(3).to_string())
print("\n===== distribusi: |selisih skew| median per versi")
print(D[[f"median_abs_selisih_skew_sintetis_{v}" for v in V]].round(2).to_string())
print("\n===== distribusi: n fold KS sintetis lebih dekat / skew lebih dekat (dari 13)")
print(D[[f"n_fold_ks_sintetis_lebih_dekat_{v}" for v in V] + [f"n_fold_skew_sintetis_lebih_dekat_{v}" for v in V]].to_string())

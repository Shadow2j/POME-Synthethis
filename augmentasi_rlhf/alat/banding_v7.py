"""Banding 2 versi generator (default v5 vs v7) -- semua angka dibaca dari outputs/*.csv;
tulis outputs/banding_<a>_<b>_ringkas.csv. Jalankan dari augmentasi_rlhf/: python alat/banding_v7.py [a b]
(mis. v5 v5k5 = K5 ikut dipakai, 14 kultur; 16 Nov)."""
import os
import sys

import pandas as pd

O = r"D:\PunyaRaymond\UTAMA\KP-Mikroalga\augmentasi_rlhf\outputs"
V = sys.argv[1:3] if len(sys.argv) >= 3 else ["v5", "v7"]
TAG_L2 = {"v5": "", "v7": "_v7", "v5k5": "_k5"}  # akhiran file uji_treatment_l2
PASANGAN = {("molase", "cod"), ("NaHCO3", "ph"), ("alga", "tss")}
r = lambda f: pd.read_csv(os.path.join(O, f))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)


def kualitas(v):
    d = r(f"kualitas_sintetis_{v}_discriminator.csv")
    pp = r(f"kualitas_sintetis_{v}_ringkas_ppt.csv").set_index("fitur")
    pf = r(f"kualitas_sintetis_{v}_per_fitur.csv").set_index("fitur")
    h = r(os.path.join(f"hafalan_{v}", "evaluasi_hafalan_dcr.csv"))
    return {"AUC pembeda 15 mnt (state+delta+jam)": round(d.loc[d.fitur_input == "state+delta+jam", "auc"].iloc[0], 3),
            "AUC pembeda per jam": round(d.loc[d.fitur_input == "state+delta", "auc"].iloc[0], 3),
            "Gap mean terbesar (%)": round(pp.gap_mean_persen.abs().max(), 1),
            "Gap std (%) terbaik..terburuk": f"{pp.gap_std_persen.max():.1f}..{pp.gap_std_persen.min():.1f}",
            "Rasio std delta15 TSS/NH3/Radiasi": "/".join(f"{pf.loc[f, 'rasio_std_delta15']:.2f}" for f in ("tss", "nh3", "solar_radiation")),
            "Skew DO (nyata {:.2f})".format(pp.loc["do", "skew_nyata"]): round(pp.loc["do", "skew_sintetis"], 2),
            "DCR rasio min..maks": f"{h.ratio.min():.1f}..{h.ratio.max():.1f}"}


def uji(v):
    out = {}
    for j, nama in (("tstr", "TSTR"), ("gen", "Augmentasi")):
        s = r(f"ml_loco_ringkasan_{j}_{v}_5seed.csv")
        sig = s.p_holm < 0.05
        out[f"{nama} LOCO: lebih baik/lebih buruk/tidak berbeda"] = (
            f"{int((sig & (s.median_selisih_persen < 0)).sum())}/{int((sig & (s.median_selisih_persen > 0)).sum())}/"
            f"{int((~sig).sum())}")
    return out


def treatment(v):
    tag = TAG_L2[v]
    ss = r(f"uji_treatment_l2{tag}_sebelum_sesudah.csv")
    ss = ss[(ss.latih == "keluaran") & (ss.skenario == "nol")]
    sm = r(f"uji_treatment_l2{tag}_ringkasan.csv")
    sm = sm[(sm.latih == "keluaran") & (sm.skenario == "nol") & (sm.generasi == "K1-16") & (sm.horizon_jam == 1)]
    db = r(f"uji_treatment_l2{tag}_dosis_besar.csv")
    db = db[(db.latih == "keluaran") & (db.skenario == "nol") & (db.generasi == "K1-16") & (db.horizon_jam == 1)].iloc[0]
    out = {}
    for a, f in sorted(PASANGAN):
        x = ss[(ss.aksi == a) & (ss.fitur == f)].iloc[0]
        y = sm[(sm.aksi == a) & (sm.fitur == f)].iloc[0]
        out[f"{a}->{f}: median |efek| 1 jam SEBELUM / 1 jam sesudah"] = f"{x['median_abs_efek_jam_-1']:.4g} / {x['median_abs_efek_jam_+1']:.4g}"
        out[f"{a}->{f}: kultur naik/turun (1 jam)"] = f"{int(y.n_kultur_model_naik)}/{int(y.n_kultur_model_turun)}"
    out["molase besar K1-16 1 jam: median efek / harapan (mg/L)"] = f"{db.median_efek_model:.2f} / {db.median_harapan:.1f}"
    out["efek palsu (baris, keluaran)"] = f"{int(r(f'uji_treatment_l2{tag}_ringkasan.csv').query('latih == \"keluaran\"').efek_palsu.sum())}"
    return out


def main():
    rows = {}
    for v in V:
        for k, x in {**kualitas(v), **uji(v), **treatment(v)}.items():
            rows.setdefault(k, {})[v] = x
    t = pd.DataFrame(rows).T.reset_index().rename(columns={"index": "ukuran"})
    out = os.path.join(O, f"banding_{V[0]}_{V[1]}_ringkas.csv")
    if os.path.exists(out):
        raise SystemExit(f"{out} sudah ada, tidak ditimpa")
    t.to_csv(out, index=False)
    print(t.to_string(index=False))
    for j in ("tstr", "gen"):
        a = r(f"ml_loco_ringkasan_{j}_{V[0]}_5seed.csv").set_index(["model", "fitur"]).median_selisih_persen.rename(V[0])
        b = r(f"ml_loco_ringkasan_{j}_{V[1]}_5seed.csv").set_index(["model", "fitur"]).median_selisih_persen.rename(V[1])
        print(f"\n== {j}: median selisih RMSE % vs model data nyata")
        print(pd.concat([a, b], axis=1).round(1).to_string())


if __name__ == "__main__":
    main()

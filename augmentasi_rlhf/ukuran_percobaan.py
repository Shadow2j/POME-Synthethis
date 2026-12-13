"""Berapa kejadian dosis yg dibutuhkan agar efek dosis terdeteksi? (15 Nov 2026)

Dari event study langkah 1 (``outputs/uji_treatment_l1_kejadian.csv``): tiap kejadian punya derau pembanding
sigma = 1,4826 x MAD perubahan di jendela pembanding tanpa dosis (= efek / z). Itulah sebaran efek satu kejadian bila
dosis TIDAK berefek. Dgn sigma = median per (aksi, fitur, generasi, horizon), uji dua sisi alfa 0,05 dan kuasa 80 %:
    efek minimal terdeteksi (MDE) dgn n kejadian = (1,96 + 0,84) x sigma / sqrt(n)
    n kejadian yg dibutuhkan utk efek d        = ((1,96 + 0,84) x sigma / d)^2
Pendekatan normal (uji-t/Wilcoxon atas efek per kejadian); kejadian dianggap independen. Kejadian dalam satu kultur
tidak sepenuhnya independen, dan uji antar kultur (Wilcoxon median per kultur) butuh minimal 6 kultur agar p dua
sisi bisa < 0,05 (p terkecil n=5: 0,0625; n=6: 0,031). Jadi n di bawah = batas bawah; sebarkan ke >= 6 kultur.
Fitur COD/DO K1-K9 = interpolasi titik lab (bukan sinyal logger): sigma-nya tidak mewakili sensor.
Tingkat kultur: efek dosis bisa berbeda antar kultur. sigma_kultur = 1,4826 x MAD median-efek-per-kultur antar
kultur (dari data, mencampur derau dan variasi kultur); MDE antar kultur dgn c kultur = (1,96 + 0,84) x sigma_kultur
/ sqrt(c). Ini batas yg mengikat bila kesimpulan harus berlaku utk kultur baru.

Jalankan dari augmentasi_rlhf/:  python ukuran_percobaan.py  -> outputs/ukuran_percobaan_{mde,n_butuh}.csv
"""
import os

import numpy as np
import pandas as pd

O = "outputs"
Z = 1.959964 + 0.841621          # alfa 0,05 dua sisi, kuasa 80 %
N_LIST = [5, 10, 20, 40, 80]
C_LIST = [6, 10, 15]
TARGET = {"cod": [10, 25, 50], "ph": [0.02, 0.05, 0.1], "tss": [10, 25, 50], "nh3": [1, 2, 5], "do": [0.1, 0.25, 0.5]}
PASANGAN = {"molase": "cod", "NaHCO3": "ph", "alga": "tss"}


def main():
    out = {x: os.path.join(O, f"ukuran_percobaan_{x}.csv") for x in ("mde", "n_butuh")}
    ada = [p for p in out.values() if os.path.exists(p)]
    if ada:
        raise SystemExit(f"Menolak menimpa: {ada}")
    k = pd.read_csv(os.path.join(O, "uji_treatment_l1_kejadian.csv"))
    k = k[k.aksi.isin(PASANGAN) & k.horizon_jam.isin([1, 4]) & (k.z.abs() > 0)].copy()
    k["sigma"] = (k.efek / k.z).abs()
    rows = []
    for (a, f, g, h), d in k.groupby(["aksi", "fitur", "generasi", "horizon_jam"]):
        s = d.sigma.median()
        r = {"aksi": a, "fitur": f, "generasi": g, "horizon_jam": h, "pasangan_fisika": PASANGAN[a] == f,
             "bukan_sinyal_logger": f in ("cod", "do") and g == "K1-9", "n_kejadian_data": len(d),
             "n_kultur_data": d.kultur.nunique(), "sigma_median": s, "median_efek_teramati": d.efek.median(),
             "mde_n_data": Z * s / np.sqrt(len(d))}
        r.update({f"mde_n{n}": Z * s / np.sqrt(n) for n in N_LIST})
        pk = d.groupby("kultur").efek.median()
        sk = 1.4826 * float(np.median(np.abs(pk - pk.median())))
        r.update({"sigma_kultur": sk, "mde_kultur_data": Z * sk / np.sqrt(len(pk))})
        r.update({f"mde_kultur_c{c}": Z * sk / np.sqrt(c) for c in C_LIST})
        if f == "cod":
            hm = d.harapan_neraca_massa.dropna()
            r["median_harapan_neraca_massa"] = hm.median() if len(hm) else np.nan
        rows.append(r)
    mde = pd.DataFrame(rows)
    nb = []
    for _, r in mde[mde.fitur.isin(TARGET)].iterrows():
        for d in TARGET[r.fitur]:
            nb.append({"aksi": r.aksi, "fitur": r.fitur, "generasi": r.generasi, "horizon_jam": r.horizon_jam,
                       "pasangan_fisika": r.pasangan_fisika, "bukan_sinyal_logger": r.bukan_sinyal_logger,
                       "sigma_median": r.sigma_median, "efek_target": d,
                       "n_kejadian_butuh": int(np.ceil((Z * r.sigma_median / d) ** 2)),
                       "sigma_kultur": r.sigma_kultur,
                       "n_kultur_butuh": max(6, int(np.ceil((Z * r.sigma_kultur / d) ** 2)))})
    nb = pd.DataFrame(nb)
    mde.to_csv(out["mde"], index=False)
    nb.to_csv(out["n_butuh"], index=False)
    pd.set_option("display.width", 250)
    p = mde[mde.pasangan_fisika]
    print(p[["aksi", "fitur", "generasi", "horizon_jam", "n_kejadian_data", "n_kultur_data", "sigma_median",
             "median_efek_teramati", "mde_n_data", "mde_n10", "mde_n20", "sigma_kultur", "mde_kultur_data"]
            + [f"mde_kultur_c{c}" for c in C_LIST]].round(4).to_string(index=False))
    print()
    print(nb[nb.pasangan_fisika].round(4).to_string(index=False))
    print("tersimpan:", out)


if __name__ == "__main__":
    main()

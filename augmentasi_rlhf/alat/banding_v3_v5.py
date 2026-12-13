import os
import pandas as pd

os.chdir(r"D:\PunyaRaymond\UTAMA\KP-Mikroalga\augmentasi_rlhf\outputs")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)

h3 = pd.read_csv("hafalan_v3/evaluasi_hafalan_dcr.csv")
h5 = pd.read_csv("hafalan_v5/evaluasi_hafalan_dcr.csv")
print("=== DCR global (ratio = sintetis->nyata / nyata->nyata) ===")
print(pd.DataFrame({"file": h3.file, "ratio_v3": h3.ratio, "ratio_v5": h5.ratio,
                    "dsyn_v3": h3.min_dist_synth, "dsyn_v5": h5.min_dist_synth}).round(3).to_string(index=False))

d3 = pd.read_csv("kualitas_sintetis_v3_dcr_per_kultur.csv")
d5 = pd.read_csv("kualitas_sintetis_v5_dcr_per_kultur.csv")
print("\n=== DCR per kultur (rasio < 1: lebih dekat ke kultur asal drpd kultur lain) ===")
print(pd.DataFrame({"kultur": d3.kultur, "rasio_v3": d3.rasio, "rasio_v5": d5.rasio}).round(3).to_string(index=False))
print("min/median/maks v3:", round(d3.rasio.min(),3), round(d3.rasio.median(),3), round(d3.rasio.max(),3))
print("min/median/maks v5:", round(d5.rasio.min(),3), round(d5.rasio.median(),3), round(d5.rasio.max(),3))

x3 = pd.read_csv("kualitas_sintetis_v3_discriminator.csv")
x5 = pd.read_csv("kualitas_sintetis_v5_discriminator.csv")
print("\n=== Discriminator AUC ===")
print(x3.merge(x5, on=["skala", "fitur_input"], suffixes=("_v3", "_v5")).round(3).to_string(index=False))

s3 = pd.read_csv("kualitas_sintetis_v3_discriminator_satu_fitur.csv")
s5 = pd.read_csv("kualitas_sintetis_v5_discriminator_satu_fitur.csv")
s = s3.merge(s5, on="fitur", suffixes=("_v3", "_v5"))
print("\n=== AUC satu fitur (top 10 v5) ===")
print(s.sort_values("auc_satu_fitur_v5", ascending=False).head(10).round(3).to_string(index=False))

p3 = pd.read_csv("kualitas_sintetis_v3_per_fitur.csv")
p5 = pd.read_csv("kualitas_sintetis_v5_per_fitur.csv")
cols = ["gap_mean_persen", "rasio_std", "ks", "rasio_std_delta15", "ks_delta15"]
print("\n=== Per fitur ===")
print(p3[["fitur"] + cols].merge(p5[["fitur"] + cols], on="fitur", suffixes=("_v3", "_v5")).round(3).to_string(index=False))

k3 = pd.read_csv("kualitas_sintetis_v3_korelasi.csv")
k5 = pd.read_csv("kualitas_sintetis_v5_korelasi.csv")
print("\n|selisih korelasi| rata2 v3 %.3f v5 %.3f ; maks v3 %.3f v5 %.3f" %
      (k3.selisih_abs.mean(), k5.selisih_abs.mean(), k3.selisih_abs.max(), k5.selisih_abs.max()))
q3 = pd.read_csv("kualitas_sintetis_v3_per_kultur.csv")
q5 = pd.read_csv("kualitas_sintetis_v5_per_kultur.csv")
print("%% (kultur x fitur) lebih mirip kultur asal: v3 %.1f v5 %.1f" %
      (q3.lebih_mirip_dari_kultur_lain.mean() * 100, q5.lebih_mirip_dari_kultur_lain.mean() * 100))

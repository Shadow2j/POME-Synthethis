"""Evaluasi ablation Monod-TimeVAE tanpa resampling residual (monodknn, seed 0) dgn metrik yg sama dgn
ringkasan_8_generator_5seed.per_seed. Prasyarat (dijalankan oleh alat/run_eval_tanpa_derau_2026-12-13.sh):
rakit_replikat_loco --gen monodknn, evaluate_kualitas_sintetis --tag pembanding_monodknn_m0, evaluate_hafalan.
Pola waktu dihitung di folder sementara (uji_temporal_pembanding menolak menimpa berkas m0 yg ada).
-> outputs/revisi_jwpe_2026-12-13/ablation_tanpa_derau.csv"""
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uji_temporal_pembanding as utp  # noqa: E402
from kualitas_pembanding import keragaman_sensor  # noqa: E402

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
R = os.path.join(O, "revisi_jwpe_2026-12-13")
TMP = os.path.join(R, "_temporal_tmp")
for g in ["monodknn", "monodk"]:
    os.makedirs(os.path.join(TMP, f"replikat_loco_{g}"), exist_ok=True)
    dst = os.path.join(TMP, f"replikat_loco_{g}", "synth_scale2000_m0_filtered.csv")
    if not os.path.exists(dst):
        shutil.copy(os.path.join(O, f"replikat_loco_{g}", "synth_scale2000_m0_filtered.csv"), dst)
utp.O = TMP
if not os.path.exists(os.path.join(TMP, "uji_temporal_pembanding_2026-12-07_m0_generator.csv")):
    utp.main(["--seed", "0", "--gens", "monodknn", "monodk"])
t = pd.read_csv(os.path.join(TMP, "uji_temporal_pembanding_2026-12-07_m0_generator.csv")).set_index("generator")
k = keragaman_sensor(["monodknn"], 0)
a = pd.read_csv(os.path.join(O, "kualitas_sintetis_pembanding_monodknn_m0_discriminator.csv"))
r = {"generator": "monodknn", "seed": 0,
     "auc_pembeda": a[(a.skala == "15 menit") & (a.fitur_input == "state+delta+jam")].auc.iloc[0],
     "dcr_rasio": pd.read_csv(os.path.join(O, "hafalan_pembanding_monodknn_m0", "evaluasi_hafalan_dcr.csv")).ratio.iloc[0],
     "jarak_acf": t.median_jarak_acf_semua["monodknn"], "temporal_beda_bermakna": t.n_sel_beda_bermakna["monodknn"],
     "jarak_acf_monodk_cek": t.median_jarak_acf_semua["monodk"], "temporal_monodk_cek": t.n_sel_beda_bermakna["monodk"],
     "keragaman_12_sensor": k[k.generator == "monodknn"].rasio_ke_nyata.median()}
pd.DataFrame([r]).to_csv(os.path.join(R, "ablation_tanpa_derau.csv"), index=False)
print(r)

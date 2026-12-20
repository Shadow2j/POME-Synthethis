#!/bin/bash
# 20 Des 2026: prediksi treatment seed 1-4 untuk 8 generator Tabel 5 paper (seed 0 sudah ada).
# Ensemble VAR (campur) sengaja tidak dijalankan. Satu proses per generator, 2 thread OpenMP tiap proses.
# Jalankan dari augmentasi_rlhf/.  Gabung sesudahnya: lihat docs/paper (langkah gabung 5 seed).
P="$USERPROFILE/anaconda3/python.exe"
L=alat/log
export OMP_NUM_THREADS=2
for g in campur_copula monodk copula v5k5 var timevae_polos timegan difusi; do
  "$P" -u alat/tanpa_ecoqos_jalankan.py prediksi_treatment_b.py --gen $g --seeds 1 2 3 4 --tanpa-nyata \
      --varian lengkap --tanpa-ringkasan --tag s1-4_$g > $L/prediksi_treatment_5seed_$g.log 2>&1 &
done
wait
echo "semua selesai"; grep -l Traceback $L/prediksi_treatment_5seed_*.log

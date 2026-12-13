# 8 Des: PETS LOCO 14 fold x 5 seed (nyata | +VAR | +Monod | +campur 50/50), 10 proses (5 seed x 2 kelompok fold)
export TIMEVAE_PAKAI_K5=1 KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="$USERPROFILE/anaconda3/python.exe"
L=alat/log
run() { "$PY" -W ignore alat/tanpa_ecoqos_jalankan.py pets_loco_campur.py --seed $1 --folds $3 --tag 2026-12-08_s$1$2 > $L/pets_campur_s$1$2.log 2>&1; }
for s in 0 1 2 3 4; do
  run $s a "1 2 4 5 6 7 8" &
  run $s b "9 10 11 12 13 14 16" &
done
wait
TAGS=""; for s in 0 1 2 3 4; do TAGS="$TAGS 2026-12-08_s${s}a 2026-12-08_s${s}b"; done
"$PY" -W ignore ml_loco_campur.py --prefix pets_loco_campur --ringkas $TAGS --keluar 2026-12-08 > $L/pets_campur_ringkas.log 2>&1
echo selesai >> $L/pets_campur_ringkas.log

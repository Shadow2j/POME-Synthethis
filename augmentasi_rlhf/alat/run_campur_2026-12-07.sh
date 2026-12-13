# 7 Des: ml_loco_campur 5 seed (nyata | +VAR | +Monod | +campur 50/50), 3 proses paralel per kelompok fold
export TIMEVAE_PAKAI_K5=1
PY="$USERPROFILE/anaconda3/python.exe"
L=alat/log
run() { "$PY" -W ignore alat/tanpa_ecoqos_jalankan.py ml_loco_campur.py --folds $2 --tag 2026-12-07_$1 > $L/ml_loco_campur_$1.log 2>&1; }
run a "1 2 4 5 6" & run b "7 8 9 10 11" & run c "12 13 14 16" & wait
"$PY" -W ignore ml_loco_campur.py --ringkas 2026-12-07_a 2026-12-07_b 2026-12-07_c --keluar 2026-12-07 > $L/ml_loco_campur_ringkas.log 2>&1
echo selesai >> $L/ml_loco_campur_ringkas.log

# Ablasi review 13 Des: monodk tanpa resampling residual (seed 0, 14 fold, 5 proses paralel)
export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY="$USERPROFILE/anaconda3/python.exe"
L=alat/log
for grp in "1 2 4" "5 6 7" "8 9 10" "11 12 13" "14 16"; do
  "$PY" -W ignore alat/tanpa_ecoqos_jalankan.py gen_fold_tanpa_derau.py $grp > "$L/tanpa_derau_${grp// /_}.log" 2>&1 &
done
wait
echo "gen selesai $(date)" >> $L/tanpa_derau_status.log

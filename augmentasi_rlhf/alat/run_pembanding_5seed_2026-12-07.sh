# 7 Des: VAR & Copula seed 1-4 (generate -> ml_loco), 2 jalur paralel (var | copula)
export TIMEVAE_PAKAI_K5=1
PY="$USERPROFILE/anaconda3/python.exe"
L=alat/log
jalur() {
  g=$1
  for s in 1 2 3 4; do
    "$PY" -W ignore alat/tanpa_ecoqos_jalankan.py generator_pembanding.py --gen $g --seed $s > $L/pembanding_${g}_s$s.log 2>&1 || return 1
    "$PY" -W ignore alat/tanpa_ecoqos_jalankan.py ml_loco.py --tag gen_${g}_s$s > $L/pembanding_loco_${g}_s$s.log 2>&1 || return 1
  done
  echo "jalur $g selesai" >> $L/pembanding_5seed_status.log
}
jalur var & jalur copula & wait
date >> $L/pembanding_5seed_status.log

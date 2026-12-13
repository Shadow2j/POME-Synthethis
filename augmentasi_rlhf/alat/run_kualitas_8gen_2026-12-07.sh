# 7 Des: AUC pembeda + DCR, 8 generator, replikat LOCO m0 (tag pembanding_<g>_m0; keluaran baru)
export TIMEVAE_PAKAI_K5=1
PY="$USERPROFILE/anaconda3/python.exe"
L=alat/log
for g in monodk v5k5 v8 var copula timevae_polos timegan difusi; do
  f=outputs/replikat_loco_$g/synth_scale2000_m0_filtered.csv
  "$PY" -W ignore alat/tanpa_ecoqos_jalankan.py evaluate_kualitas_sintetis.py --synth-glob "$f" --tag pembanding_${g}_m0 > $L/kualitas_pembanding_${g}_m0.log 2>&1
  "$PY" -W ignore alat/tanpa_ecoqos_jalankan.py evaluate_hafalan.py --in "$f" --out-dir outputs/hafalan_pembanding_${g}_m0 > $L/hafalan_pembanding_${g}_m0.log 2>&1
done
echo selesai >> $L/kualitas_8gen_status.log

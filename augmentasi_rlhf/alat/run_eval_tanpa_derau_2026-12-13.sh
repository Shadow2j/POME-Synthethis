export TIMEVAE_PAKAI_K5=1 KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONIOENCODING=utf-8
PY="$USERPROFILE/anaconda3/python.exe"
J() { "$PY" -W ignore alat/tanpa_ecoqos_jalankan.py "$@"; }
L=alat/log
f=outputs/replikat_loco_monodknn/synth_scale2000_m0_filtered.csv
[ -f $f ] || J rakit_replikat_loco.py --gen monodknn --seeds 0 > $L/rakit_monodknn.log 2>&1
J evaluate_kualitas_sintetis.py --synth-glob "$f" --tag pembanding_monodknn_m0 > $L/kualitas_monodknn_m0.log 2>&1 &
mkdir -p outputs/hafalan_pembanding_monodknn_m0
J evaluate_hafalan.py --in "$f" --out-dir outputs/hafalan_pembanding_monodknn_m0 > $L/hafalan_monodknn_m0.log 2>&1 &
wait
J revisi_jwpe_eval_tanpa_derau_2026-12-13.py > $L/eval_tanpa_derau.log 2>&1
echo "eval selesai $(date)" >> $L/tanpa_derau_status.log

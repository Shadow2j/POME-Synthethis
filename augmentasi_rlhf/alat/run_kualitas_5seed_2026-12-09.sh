# 9 Des: uji kualitas semua seed (m1-m4; m0 sudah ada) utk 8 generator: AUC pembeda + DCR, durasi efek dosis (utk kepatuhan),
# TSTR, keragaman 12 sensor, pola waktu; lalu kepatuhan pola dosis 5 replikat.
export TIMEVAE_PAKAI_K5=1 KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="$USERPROFILE/anaconda3/python.exe"
J() { "$PY" -W ignore alat/tanpa_ecoqos_jalankan.py "$@"; }
L=alat/log
ST=$L/kualitas_5seed_status.log
GENS="monodk v5k5 v8 var copula timevae_polos timegan difusi"
# A. replikat ber-timestamp m1-m4 dari cache LOCO (monodk sudah ada)
for g in v5k5 v8 var copula timevae_polos timegan difusi; do
  J rakit_replikat_loco.py --gen $g --seeds 1 2 3 4 > $L/rakit_${g}_m1-4.log 2>&1 || echo "GAGAL rakit $g" >> $ST
done
echo "A rakit selesai $(date)" >> $ST
# B. per generator: AUC pembeda + DCR (+ durasi efek dosis utk generator tanpa replikat lama)
jalur() {
  g=$1
  for s in 1 2 3 4; do
    f=outputs/replikat_loco_$g/synth_scale2000_m${s}_filtered.csv
    J evaluate_kualitas_sintetis.py --synth-glob "$f" --tag pembanding_${g}_m$s > $L/kualitas_pembanding_${g}_m$s.log 2>&1 || echo "GAGAL kualitas $g m$s" >> $ST
    mkdir -p outputs/hafalan_pembanding_${g}_m$s
    J evaluate_hafalan.py --in "$f" --out-dir outputs/hafalan_pembanding_${g}_m$s > $L/hafalan_pembanding_${g}_m$s.log 2>&1 || echo "GAGAL hafalan $g m$s" >> $ST
    case $g in monodk|v5k5|v8) ;; *)
      J durasi_tss_do_ph.py --sumber sintetis --sint-dir outputs/replikat_loco_$g --model $s --tag tss_do_ph_satuan_${g}_m$s > $L/durasi_tss_do_ph_${g}_m$s.log 2>&1 || echo "GAGAL durasi1 $g m$s" >> $ST
      J durasi_tss_do_ph.py --sumber sintetis --sint-dir outputs/replikat_loco_$g --model $s --fitur nh3 tds cod --h-maks 72 --tag nh3_tds_cod_satuan_${g}_m$s > $L/durasi_nh3_tds_cod_${g}_m$s.log 2>&1 || echo "GAGAL durasi2 $g m$s" >> $ST ;;
    esac
  done
  echo "jalur $g selesai $(date)" >> $ST
}
# C. TSTR seed 1-4 (v5k5/v8 sudah ada) + keragaman sensor + pola waktu
jalur_tstr() {
  for g in monodk var copula timevae_polos timegan difusi; do
    for s in 1 2 3 4; do
      d=outputs/loco_gen_tstr_${g}_s$s
      [ -d $d ] || cp -r outputs/loco_gen_gen_${g}_s$s $d
      J ml_loco.py --latih sintetis --tag tstr_${g}_s$s > $L/tstr_${g}_s$s.log 2>&1 || echo "GAGAL tstr $g s$s" >> $ST
    done
  done
  for s in 1 2 3 4; do
    J kualitas_pembanding.py --keragaman-sensor --seed $s --tag s$s > $L/keragaman_sensor_s$s.log 2>&1 || echo "GAGAL keragaman s$s" >> $ST
  done
  echo "jalur tstr+keragaman selesai $(date)" >> $ST
}
for g in $GENS; do jalur $g & done
jalur_tstr &
wait
for s in 1 2 3 4; do
  J uji_temporal_pembanding.py --seed $s > $L/uji_temporal_pembanding_m$s.log 2>&1 || echo "GAGAL temporal m$s" >> $ST
done
J kepatuhan_pola_dosis.py --versi $GENS --replikat 0 1 2 3 4 --nyata-boot 0 --tag pembanding_5rep > $L/kepatuhan_pembanding_5rep.log 2>&1 || echo "GAGAL kepatuhan" >> $ST
echo "semua_selesai $(date)" >> $ST

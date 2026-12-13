# 8 Des: TimeVAE polos, TimeGAN, difusi seed 1-4 (generate -> ml_loco), 3 jalur paralel; mulai sesudah PETS campur selesai
export TIMEVAE_PAKAI_K5=1 KMP_DUPLICATE_LIB_OK=TRUE
PY="$USERPROFILE/anaconda3/python.exe"
L=alat/log
until grep -q selesai $L/pets_campur_ringkas.log 2>/dev/null; do sleep 120; done
jalur() {
  g=$1
  for s in 1 2 3 4; do
    "$PY" -W ignore alat/tanpa_ecoqos_jalankan.py generator_pembanding.py --gen $g --seed $s > $L/pembanding_${g}_s$s.log 2>&1 || return 1
    "$PY" -W ignore alat/tanpa_ecoqos_jalankan.py ml_loco.py --tag gen_${g}_s$s > $L/pembanding_loco_${g}_s$s.log 2>&1 || return 1
  done
  echo "jalur $g selesai" >> $L/pembanding_deep_5seed_status.log
}
jalur timevae_polos & jalur timegan & jalur difusi & wait
date >> $L/pembanding_deep_5seed_status.log
echo semua_selesai >> $L/pembanding_deep_5seed_status.log

# menunggu semua job 7 Des selesai (atau ada Traceback)
L=alat/log
cek() {
  n=0
  for g in timevae_polos timegan difusi; do grep -q "Audit kebocoran" $L/pembanding_loco_$g.log && n=$((n+1)); done
  for g in var copula timevae_polos timegan difusi; do grep -q "^selesai" $L/prediksi_pembanding_$g.log && n=$((n+1)); done
  for i in 1 2 3 4; do grep -q "^selesai" $L/prediksi_treatment_b_monodk_bagian$i.log && n=$((n+1)); grep -q "^selesai" $L/kurva_belajar_bagian$i.log && n=$((n+1)); done
  for g in monodk var copula timevae_polos timegan difusi; do grep -q "Audit kebocoran" $L/tstr_$g.log && n=$((n+1)); done
  echo $n
}
until [ "$(cek)" -ge 22 ] || grep -l "Traceback" $L/pembanding_loco_{timevae_polos,timegan,difusi}.log $L/prediksi_pembanding_*.log $L/prediksi_treatment_b_monodk_bagian*.log $L/kurva_belajar_bagian*.log $L/tstr_*.log 2>/dev/null | grep -q .; do sleep 120; done
date; echo "selesai: $(cek)/22"; grep -l "Traceback" $L/pembanding_loco_*.log $L/prediksi_pembanding_*.log $L/prediksi_treatment_b_monodk_bagian*.log $L/kurva_belajar_bagian*.log $L/tstr_*.log 2>/dev/null

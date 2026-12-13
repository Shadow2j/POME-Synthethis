"""Paket data untuk deck progres "UTAMA (2).pptx" (Pola Dosis & Generator v8, 30 Nov 2026).

Mengemas ke satu zip:
- angka sumber tiap slide (CSV + Excel dari outputs/);
- data nyata 15 menit 14 kultur (load_cultures, yang dipakai semua analysis);
- data sintetis pilihan: ronde v0 dari 5 model (m0-m4) untuk v5k5 dan v8 = 5 replikat x 14 kultur, jadwal dosis
  nyata, yaitu set yang dipakai di analisis pola dosis (banding durasi, kepatuhan). Data skala 2000 penuh (2.030
  kultivasi, 5 x 173 MB per versi) tidak dibawa.
- README_ISI.md: peta slide -> file.
Tidak ada angka yang dihitung ulang; semua file disalin apa adanya, kecuali data nyata (diekspor dari loader) dan
sintetis (disaring baris run_id *_v0).

Jalankan:  python buat_paket_progres.py      (menolak menimpa zip yang sudah ada)
"""
from __future__ import annotations

import io
import os
import sys
import zipfile

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import pandas as pd  # noqa: E402

from timevae_similar import DATASET_PATH, load_cultures  # noqa: E402

ZIP = os.path.join("..", "Data_Progres_Pola_Dosis_2026-11-30.zip")
O, X = "outputs", os.path.join("outputs", "excels")

# folder di zip -> daftar file sumber (relatif thd augmentasi_rlhf/)
BAGIAN = {
    "1_evaluasi_ML_v5k5 (slide 3-4)": [
        f"{X}/evaluasi_sintetis_2026-11-16_v5k5.xlsx",
        f"{O}/kualitas_sintetis_v5k5_ringkas_ppt.csv", f"{O}/kualitas_sintetis_v5k5_discriminator.csv",
        f"{O}/kualitas_sintetis_v5k5_per_fitur.csv", f"{O}/hafalan_v5k5/evaluasi_hafalan_dcr.csv",
        f"{O}/ml_loco_ringkasan_gen_v5k5_5seed.csv", f"{O}/ml_loco_ringkasan_tstr_v5k5_5seed.csv",
        f"{O}/ml_loco_per_fold_gen_v5k5_5seed.csv", f"{O}/ml_loco_per_fold_tstr_v5k5_5seed.csv",
        f"{O}/pembanding_nol_ringkasan_tstr_v5k5_5seed.csv",
        f"{O}/loco_distribusi_gen_v5k5_5seed_ringkasan.csv", f"{O}/loco_distribusi_gen_v5k5_5seed_per_fold.csv",
    ],
    "2_pola_dosis_data_nyata (slide 6-10)": [
        f"{X}/pola_treatment_2026-11-18.xlsx", f"{O}/pola_treatment_2026-11-18_Temuan.csv",
        f"{O}/pola_treatment_2026-11-18_Jadwal_per_kultur.csv", f"{O}/pola_treatment_2026-11-18_Kombinasi.csv",
        f"{O}/pola_treatment_2026-11-18_Kebijakan.csv", f"{O}/pola_treatment_2026-11-18_Rasio_molase_NaHCO3.csv",
        f"{X}/kepatuhan_pola_dosis_2026-11-29_v2_sederhana_v2.xlsx",
        f"{X}/durasi_tss_do_ph_satuan_nyata_2026-11-27.xlsx", f"{X}/durasi_nh3_tds_cod_satuan_nyata_2026-11-27.xlsx",
        f"{O}/durasi_tss_do_ph_satuan_nyata_2026-11-27_Durasi.csv", f"{O}/durasi_tss_do_ph_satuan_nyata_2026-11-27_Kurva.csv",
        f"{O}/durasi_nh3_tds_cod_satuan_nyata_2026-11-27_Durasi.csv",
        f"{O}/durasi_nh3_tds_cod_satuan_nyata_2026-11-27_Kurva.csv",
        f"{X}/rincian_kultur_pola_dosis_2026-11-29_v2.xlsx",
        f"{O}/rincian_kultur_pola_dosis_2026-11-29_Ringkasan.csv", f"{O}/rincian_kultur_pola_dosis_2026-11-29_Per_kultur.csv",
        f"{O}/rincian_kultur_pola_dosis_2026-11-29_LOCO.csv", f"{O}/rincian_kultur_pola_dosis_2026-11-29_Kultur.csv",
        f"{X}/contoh_data_nyata_dosis_2026-11-29.xlsx", f"{O}/contoh_data_nyata_dosis_2026-11-29_Daftar.csv",
    ],
    "3_kepatuhan_v5k5_vs_nyata (slide 12-15)": [
        f"{X}/kepatuhan_pola_dosis_2026-11-29_v2.xlsx",
        f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_Ringkasan.csv", f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_Per_pola.csv",
        f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_Per_cek.csv", f"{O}/kepatuhan_pola_dosis_2026-11-29_v2_Per_replikat.csv",
        f"{X}/banding_durasi_nyata_vs_v5k5_2026-11-27.xlsx", f"{O}/banding_durasi_nyata_vs_v5k5_2026-11-27_Ringkasan.csv",
        f"{O}/banding_durasi_nyata_vs_v5k5_2026-11-27_Kurva.csv",
        f"{O}/uji_treatment_l3_k5_ringkasan.csv", f"{O}/uji_treatment_l3_k5_rmse_ringkasan.csv",
    ],
    "4_generator_v8 (slide 17-20)": [
        f"{X}/kernel_dosis_2026-11-27_v2.xlsx", f"{O}/kernel_dosis_2026-11-27_v2_Ringkasan.csv",
        f"{O}/kernel_dosis_2026-11-27_v2_Kernel.csv", f"{O}/kernel_dosis_2026-11-27_v2_LOCO.csv",
        f"{X}/banding_durasi_nyata_vs_v8_2026-11-27.xlsx", f"{O}/banding_durasi_nyata_vs_v8_2026-11-27_Ringkasan.csv",
        f"{O}/banding_durasi_nyata_vs_v8_2026-11-27_Kurva.csv",
        f"{X}/evaluasi_sintetis_pola_dosis_2026-11-29_v2.xlsx",
        f"{O}/kualitas_sintetis_v8_ringkas_ppt.csv", f"{O}/kualitas_sintetis_v8_discriminator.csv",
        f"{O}/hafalan_v8/evaluasi_hafalan_dcr.csv",
        f"{O}/ml_loco_ringkasan_gen_v8_5seed.csv", f"{O}/ml_loco_ringkasan_tstr_v8_5seed.csv",
        f"{O}/uji_treatment_l3_v8_ringkasan.csv", f"{O}/uji_treatment_l3_v8_rmse_ringkasan.csv",
        f"{O}/uji_tanam_realistis_2026-11-18_nyata_ringkasan.csv",
        f"{O}/uji_tanam_realistis_2026-11-18_sint_gen_ringkasan.csv",
        f"{O}/uji_tanam_realistis_2026-11-18_sint_gen_v8_ringkasan.csv",
    ],
    "5_contoh_efek_dosis_nyata_v5k5_v8": [
        f"{X}/contoh_efek_dosis_2026-11-29_v2.xlsx", f"{O}/contoh_efek_dosis_2026-11-29_v2_Ringkasan.csv",
        f"{O}/contoh_efek_dosis_2026-11-29_v2_ph_NaHCO3.csv", f"{O}/contoh_efek_dosis_2026-11-29_v2_nh3_molase.csv",
        f"{O}/contoh_efek_dosis_2026-11-29_v2_tss_sesi_dosis.csv",
    ],
}
SINT = {"v5k5": f"{O}/scale2000_v5k5_dimuat", "v8": f"{O}/scale2000_v8"}

README = """# Data progres: Pola Dosis & Generator v8 (deck "UTAMA (2).pptx", 30 Nov 2026)

Semua angka di deck dibaca dari file di folder 1-5 (disalin apa adanya dari `augmentasi_rlhf/outputs/`).
Untuk membaca, buka Excel-nya dulu: setiap Excel punya lembar Penjelasan.

| Slide | Isi | File utama |
|---|---|---|
| 3 | v5k5 mirip & aman (AUC, DCR, augmentasi, TSTR) + tabel distribusi | 1/ `kualitas_sintetis_v5k5_*`, `hafalan_v5k5_...dcr.csv`, `ml_loco_ringkasan_*_v5k5_5seed.csv`, `loco_distribusi_gen_v5k5_5seed_ringkasan.csv` |
| 4 | Uji ML LOCO per fitur x model | 1/ `ml_loco_ringkasan_{gen,tstr}_v5k5_5seed.csv` (+ `_per_fold`), tebakan nol `pembanding_nol_...csv` |
| 6 | Pola jadwal dosis K1-9 vs K10-16 | 2/ `pola_treatment_2026-11-18_Temuan.csv`, `_Jadwal_per_kultur.csv` (jam dosis per kultur) |
| 7-8 | Metode & lima pola efek | 2/ `kepatuhan_..._sederhana_v2.xlsx` lembar Efek_Dosis; kurva `durasi_*_satuan_nyata_*` |
| 9 | Per kultivasi, LOCO, alasan kultur tidak dipakai | 2/ `rincian_kultur_pola_dosis_2026-11-29_v2.xlsx` (lembar Kultur_dipakai) |
| 10 | Fitur belum dipakai (contoh dosis terbesar) | 2/ `contoh_data_nyata_dosis_2026-11-29.xlsx` |
| 12, 14, 15, 20 | Kepatuhan nyata / v5k5 / v8 | 3/ `kepatuhan_pola_dosis_2026-11-29_v2.xlsx` + CSV |
| 13 | Lama efek nyata vs v5k5; uji treatment | 3/ `banding_durasi_nyata_vs_v5k5_*`, `uji_treatment_l3_k5_*` |
| 17 | Kernel v8 | 4/ `kernel_dosis_2026-11-27_v2.xlsx` |
| 18 | Luas & lama efek v8 | 4/ `banding_durasi_nyata_vs_v8_*` |
| 19 | Uji non-melingkar v8 | 4/ `evaluasi_sintetis_pola_dosis_2026-11-29_v2.xlsx` (ringkasan semua uji), `kualitas_sintetis_v8_*`, `ml_loco_*_v8_5seed`, `uji_treatment_l3_v8_*`, `uji_tanam_*` |
| (contoh) | 1 kejadian tipikal per pola: deret 15 mnt nyata vs v5k5 vs v8 + pembanding | 5/ `contoh_efek_dosis_2026-11-29_v2.xlsx` |

## Data
- `6_data_nyata/data_nyata_15mnt_K*.csv`: 14 kultur (K1, K2, K4-K14, K16; K3 & K15 dikeluarkan), resample 15 menit
  dari `GABUNGAN_sensor_menit.csv` (loader `timevae_similar.load_cultures`, sama dgn semua analisis). Kolom dosis =
  mL dari log pompa (diragukan: K1 280 mL di log vs 3,5 mL di lembar lab). COD/DO/TDS K1-K9 mengikuti interpolasi
  titik lab harian, bukan sinyal sensor per jam.
- `7_data_sintetis/{v5k5,v8}_replikat_m*_v0.csv`: 5 replikat (model m0-m4, ronde v0) x 14 kultur, jadwal dosis
  nyata. Ini set yang dianalisis di slide 13, 14, 15, 18, 20 ("median 5 replikat"). v5k5 = `scale2000_v5k5_dimuat`
  (model v5k5 yang sama dgn v8, tanpa kernel), v8 = `scale2000_v8`; keduanya sudah lolos filter fisika.
  Kolom `kultur_asli` = kultur nyata yang menjadi acuan. Data skala penuh (2.030 kultivasi per versi, 5 x 173 MB)
  tidak dibawa; ada di `augmentasi_rlhf/outputs/scale2000_*`.

## Catatan koreksi untuk deck
- Slide 9: alasan K16 yang benar = 25 dosis semua di hari 0,1-2,1 (tiap 2 jam), bukan "jam tetap"; K11 = placebo
  hanya 16 (< 20 utk koreksi cuaca). Lihat lembar Kultur_dipakai.
- Slide 4: TSTR 1 / 2 / 33 = 1 membaik (HGB pH -1,7 %) + 2 memburuk (keduanya LR).
- Slide 17: faktor atas pH 1,47 -> rata-rata pengali pH 0,74 (efek pH v8 rata-rata di bawah kernel).
- v8 berstatus eksplorasi; generator utama v5k5.
"""


def tambah_csv(zf: zipfile.ZipFile, nama: str, df: pd.DataFrame) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    zf.writestr(nama, buf.getvalue())


def main() -> int:
    if os.path.exists(ZIP):
        raise SystemExit(f"Menolak menimpa {ZIP}")
    hilang = [p for fs in BAGIAN.values() for p in fs if not os.path.exists(p)]
    if hilang:
        raise SystemExit("File sumber tidak ada:\n" + "\n".join(hilang))
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("README_ISI.md", README)
        for folder, files in BAGIAN.items():
            for p in files:
                nama = os.path.basename(p) if "hafalan" not in p else p.split("/")[-2] + "_" + os.path.basename(p)
                zf.write(p, f"{folder}/{nama}")
        kultur = load_cultures(DATASET_PATH)
        assert len(kultur) == 14, sorted(kultur)
        for k, d in sorted(kultur.items()):
            tambah_csv(zf, f"6_data_nyata/data_nyata_15mnt_K{k}.csv", d)
        print("data nyata:", sorted(kultur), sum(len(d) for d in kultur.values()), "baris")
        for versi, folder in SINT.items():
            for m in range(5):
                bag = [c[c.run_id.str.endswith("_v0")] for c in
                       pd.read_csv(f"{folder}/synth_scale2000_m{m}_filtered.csv", chunksize=200_000)]
                df = pd.concat(bag, ignore_index=True)
                assert df.kultur_asli.nunique() == 14 and df.run_id.nunique() == 14, (versi, m, df.run_id.nunique())
                tambah_csv(zf, f"7_data_sintetis/{versi}_replikat_m{m}_v0.csv", df)
                print(versi, f"m{m}", len(df), "baris")
    print("tersimpan", os.path.abspath(ZIP), f"{os.path.getsize(ZIP) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

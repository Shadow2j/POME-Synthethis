"""Paket data progres versi 4 Des 2026 = isi zip 30 Nov (buat_paket_progres.py, folder 1-7, tanpa diubah) +
8_analisis_lanjutan_30nov: analisis 30 Nov yang dibuat SESUDAH zip 30 Nov (validasi kernel U2, sebab variasi efek,
   uji derau antar kultur, efek acak, gerak alami, pembanding model pH, bukti data acak);
9_lampu_aerasi: analisis_lampu_aerasi.py (4 Des): efek lampu & aerasi di data nyata vs v5k5/v8.
Semua file disalin apa adanya; data nyata & sintetis diekspor dgn cara yg sama persis dgn buat_paket_progres.py.

Jalankan:  python buat_paket_progres_2026-12-04.py      (menolak menimpa zip yang sudah ada)
"""
from __future__ import annotations

import os
import sys
import zipfile

os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

import pandas as pd  # noqa: E402

import buat_paket_progres as P0  # noqa: E402
from timevae_similar import DATASET_PATH, load_cultures  # noqa: E402

ZIP = os.path.join("..", "Data_Progres_Pola_Dosis_2026-12-04.zip")
O, X = P0.O, P0.X
L = f"{O}/lampu_aerasi_2026-12-04"

BAGIAN = dict(P0.BAGIAN)
BAGIAN["8_analisis_lanjutan_30nov"] = [
    f"{X}/validasi_kernel_dosis_2026-11-30_U2.xlsx",
    *[f"{O}/validasi_kernel_dosis_2026-11-30_U2_{s}.csv" for s in ("ringkasan", "per_kultur", "kurva", "volume_nh3", "Penjelasan")],
    f"{X}/sebab_variasi_efek_dosis_2026-11-30.xlsx",
    *[f"{O}/sebab_variasi_efek_dosis_2026-11-30_{s}.csv" for s in ("loco_ringkasan", "asosiasi", "kelompok", "loco_per_kultur",
                                                                  "kejadian", "Penjelasan")],
    f"{X}/uji_derau_antar_kultur_2026-11-30.xlsx",
    *[f"{O}/uji_derau_antar_kultur_2026-11-30_{s}.csv" for s in ("ringkasan", "per_kultur", "Penjelasan")],
    f"{X}/uji_efek_acak_kernel_2026-11-30.xlsx",
    *[f"{O}/uji_efek_acak_kernel_2026-11-30_{s}.csv" for s in ("ringkasan", "loco_ringkasan", "per_kultur", "Penjelasan")],
    f"{X}/prediksi_gerak_alami_2026-11-30.xlsx",
    *[f"{O}/prediksi_gerak_alami_2026-11-30_{s}.csv" for s in ("ringkasan", "per_kultur", "Penjelasan")],
    f"{X}/langkah2_ph_pembanding_model_2026-11-30.xlsx",
    *[f"{O}/langkah2_ph_pembanding_model_2026-11-30_{s}.csv" for s in ("cek_placebo", "A_ringkasan", "A_loco", "A_kejadian",
                                                                      "B_C_ringkasan", "B_C_jendela", "Penjelasan")],
    f"{X}/bukti_data_acak_2026-11-30.xlsx",
    *[f"{O}/bukti_data_acak_2026-11-30_{s}.csv" for s in ("ringkasan", "uji_keacakan", "uji_keacakan_ringkasan")],
]
BAGIAN["9_lampu_aerasi"] = [
    f"{X}/lampu_aerasi_2026-12-04.xlsx",
    *[f"{L}_{s}.csv" for s in ("Temuan", "Penjelasan", "Inventaris", "Kejadian_nyata", "Ringkasan_nyata",
                               "Banding_sintetis", "Ringkasan_sintetis", "Kejadian_sintetis")],
]

README = P0.README.replace(
    '# Data progres: Pola Dosis & Generator v8 (deck "UTAMA (2).pptx", 30 Nov 2026)',
    '# Data progres: Pola Dosis, Generator v8, Lampu & Aerasi (versi 4 Des 2026)') + """
## Tambahan versi 4 Des 2026
Folder 1-7 sama persis dgn zip 30 Nov. Baru:

| Folder | Isi | Buka dulu |
|---|---|---|
| 8_analisis_lanjutan_30nov | Analisis 30 Nov sesudah zip lama: validasi kernel v8 LOCO (U2), sebab variasi efek dosis, uji derau antar kultur, meta-analisis efek acak, prediksi gerak alami, efek pH <- NaHCO3 dgn pembanding model, bukti NH3/TSS mirip derau | `bukti_data_acak_2026-11-30.xlsx` (lembar Ringkasan), `langkah2_ph_pembanding_model_2026-11-30.xlsx` |
| 9_lampu_aerasi | Efek lampu & aerasi (aksi non-dosis) di data nyata vs v5k5/v8 | `lampu_aerasi_2026-12-04.xlsx` lembar Temuan & Penjelasan |

Catatan 9_lampu_aerasi:
- Tidak ada cahaya matahari: kolom `solar_radiation` = sensor irradiance di bawah lampu (datar sepanjang hari).
- Aerator/lampu "mati" 1-2 menit tiap 23:00 di banyak kultur = artefak logger (Inventaris, kelas `kedipan < 1 jam`).
- Perlakuan sungguhan hanya: gelap + aerator mati (K1, K4, K5; K2 1 episode tidak terpakai krn dosis di jendela),
  aerator saja (K1, K9), lampu saja (K1), dan perubahan level lampu PWM (terpakai K10-K12; banyak kejadian K10 dibuang
  krn dosis di jendela).
- `Banding_sintetis`: apakah v5k5/v8 menunjukkan respons yg sama di kejadian yg sama (aksi sintetis = salinan nyata).
"""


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
            P0.tambah_csv(zf, f"6_data_nyata/data_nyata_15mnt_K{k}.csv", d)
        print("data nyata:", sorted(kultur), sum(len(d) for d in kultur.values()), "baris")
        for versi, folder in P0.SINT.items():
            for m in range(5):
                bag = [c[c.run_id.str.endswith("_v0")] for c in
                       pd.read_csv(f"{folder}/synth_scale2000_m{m}_filtered.csv", chunksize=200_000)]
                df = pd.concat(bag, ignore_index=True)
                assert df.kultur_asli.nunique() == 14 and df.run_id.nunique() == 14, (versi, m, df.run_id.nunique())
                P0.tambah_csv(zf, f"7_data_sintetis/{versi}_replikat_m{m}_v0.csv", df)
                print(versi, f"m{m}", len(df), "baris")
    print("tersimpan", os.path.abspath(ZIP), f"{os.path.getsize(ZIP) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Komposisi awal kultivasi (jawaban tim 5 Nov) -> konsentrasi awal di reaktor (mg/L).

Tabel tim (contoh K4, "komposisi awal selalu sama"): inokulum 500 mL, POME 2000 mL (1850 steril + 150
deoiling pond), stok Bold: K2HPO4, KH2PO4, MgSO4, NaNO3, CaCl2, NaCl masing-masing 22,5; Fe, B, EDTA,
trace masing-masing 0,125; NaHCO3 7 g; molase 5 g; sterilisasi: NaOCl 2,4 mL lalu Na2S2O3 1,2 g.

Satuan mengikuti variabel di dataset: cairan dalam mL, padatan dalam g, hasil dalam mg/L.

ASUMSI (belum dikonfirmasi tim; tandai bila dipakai sebagai bukti):
  A1. Angka 22,5 / 0,125 = mL larutan stok Bold Basal Medium (BBM). Untuk 2,5 L, resep BBM memakai
      10 mL/L stok makro = 25 mL, dekat dengan 22,5.
  A2. Konsentrasi stok mengikuti resep BBM UTEX (g/L): NaNO3 25; K2HPO4 7,5; KH2PO4 17,5;
      MgSO4·7H2O 7,5; CaCl2·2H2O 2,5; NaCl 2,5.
  A3. Inokulum (500 mL) dibiakkan di BBM 1× (10 mL stok per L), jadi ikut membawa nitrat, K, Na, P.
  A4. Molase tebu ±50% gula (b/b); COD sukrosa 1,12 g COD/g -> COD molase ±0,56 g COD/g molase.
  A5. Na2S2O3 anhidrat. NaOCl tidak dihitung (konsentrasi larutan tidak diketahui).
POME tidak dihitung: komposisinya (K+, N organik, COD) tidak diketahui; COD POME = COD awal terukur
dikurangi COD dari molase.

    python -m src.komposisi        # cetak tabel
"""
from __future__ import annotations

import pandas as pd

V_INOKULUM_ML, V_POME_ML = 500.0, 2000.0
V_TOTAL_ML = V_INOKULUM_ML + V_POME_ML          # 2500 = hybrid_ode.V0_REAL_ML
STOK_ML = 22.5                                   # tiap stok makro BBM (A1)
STOK_G_PER_L = {"NaNO3": 25.0, "K2HPO4": 7.5, "KH2PO4": 17.5, "NaCl": 2.5}   # A2
BBM_1X_ML_PER_L = 10.0                           # A3
NAHCO3_G, MOLASE_G, TIOSULFAT_G = 7.0, 5.0, 1.2
COD_PER_G_MOLASE = 0.5 * 1.12                    # A4

MR = {"N": 14.007, "Na": 22.990, "K": 39.098, "P": 30.974,
      "NaNO3": 84.995, "K2HPO4": 174.18, "KH2PO4": 136.09, "NaCl": 58.44, "NaHCO3": 84.007, "Na2S2O3": 158.11}


def _garam_g(stok_ml: float) -> dict:
    """Massa garam (g) dari stok_ml mL tiap stok makro."""
    return {s: stok_ml / 1000 * c for s, c in STOK_G_PER_L.items()}


def konsentrasi_awal() -> pd.DataFrame:
    """Konsentrasi awal di reaktor (mg/L) per komponen, dipisah sumbernya."""
    vol_l = V_TOTAL_ML / 1000
    sumber = {"stok Bold (22,5 mL)": _garam_g(STOK_ML),
              "inokulum BBM 1× (500 mL)": _garam_g(BBM_1X_ML_PER_L * V_INOKULUM_ML / 1000)}
    rows = []
    for nama, g in sumber.items():
        rows += [
            dict(komponen="NO3-N", sumber=nama, mg=1000 * g["NaNO3"] * MR["N"] / MR["NaNO3"]),
            dict(komponen="K+", sumber=nama, mg=1000 * (g["K2HPO4"] * 2 * MR["K"] / MR["K2HPO4"]
                                                        + g["KH2PO4"] * MR["K"] / MR["KH2PO4"])),
            dict(komponen="PO4-P", sumber=nama, mg=1000 * (g["K2HPO4"] * MR["P"] / MR["K2HPO4"]
                                                          + g["KH2PO4"] * MR["P"] / MR["KH2PO4"])),
            dict(komponen="Na+", sumber=nama, mg=1000 * (g["NaNO3"] * MR["Na"] / MR["NaNO3"]
                                                        + g["NaCl"] * MR["Na"] / MR["NaCl"])),
        ]
    rows += [
        dict(komponen="Na+", sumber="NaHCO3 7 g", mg=1000 * NAHCO3_G * MR["Na"] / MR["NaHCO3"]),
        dict(komponen="Na+", sumber="Na2S2O3 1,2 g", mg=1000 * TIOSULFAT_G * 2 * MR["Na"] / MR["Na2S2O3"]),
        dict(komponen="C anorganik (mM)", sumber="NaHCO3 7 g", mg=NAHCO3_G / MR["NaHCO3"] * 1e3),  # mmol
        dict(komponen="COD molase", sumber="molase 5 g (A4)", mg=1000 * MOLASE_G * COD_PER_G_MOLASE),
    ]
    d = pd.DataFrame(rows)
    d["mg_per_L"] = d["mg"] / vol_l          # untuk C anorganik: mmol / L = mM
    return d


def ringkas() -> pd.Series:
    """Total per komponen (mg/L; C anorganik dalam mM)."""
    return konsentrasi_awal().groupby("komponen")["mg_per_L"].sum()


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    print(konsentrasi_awal().round(2).to_string(index=False))
    print("\nTotal:\n" + ringkas().round(1).to_string())

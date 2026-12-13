"""Jalankan seluruh pipeline lokal (setara perintah cepat §14).

Deep dijalankan opsional (butuh torch). Notebook Colab adalah alternatif deep.
"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ["-m", "src.verify_relations"],
    ["-m", "src.preprocess"],
    ["-m", "src.baselines.var"],
    ["-m", "src.baselines.copula"],
    ["-m", "src.baselines.deep", "--epochs", "120"],
    ["-m", "src.baselines.diffusion", "--epochs", "60", "--timesteps", "100"],
    ["-m", "src.baselines.hybrid_gen"],
    ["-m", "src.evaluate"],
    ["-m", "src.tstr"],
    ["-m", "src.stats_tests"],
    ["-m", "src.benchmark_sim"],
    ["-m", "src.report"],
    ["-m", "src.make_slides"],
    ["audit_a3.py"],
]


def main():
    skip_deep = "--no-deep" in sys.argv
    for step in STEPS:
        if skip_deep and ("deep" in " ".join(step) or "diffusion" in " ".join(step)):
            continue
        print("\n" + "=" * 70 + f"\n>> python {' '.join(step)}\n" + "=" * 70)
        r = subprocess.run([sys.executable, *step], cwd=HERE)
        if r.returncode != 0:
            print(f"!! gagal: {' '.join(step)}")
            return r.returncode
    print("\nSelesai. Rapor ringkas: outputs/LAPORAN_HASIL.md "
          "(semua tabel CSV lainnya ada di outputs/).")


if __name__ == "__main__":
    sys.exit(main())

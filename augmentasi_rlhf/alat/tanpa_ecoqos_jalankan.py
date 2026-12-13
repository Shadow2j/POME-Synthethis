"""Jalankan skrip Python dgn power throttling (EcoQoS) dimatikan utk proses ini (PC lab: proses latar tanpa jendela
dikurung di E-core). Pakai: python alat/tanpa_ecoqos_jalankan.py <skrip.py> [arg ...]  (dari augmentasi_rlhf/)."""
import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "literatur_2026-11-15"))
import tanpa_ecoqos  # noqa: E402

if __name__ == "__main__":
    print(f"EcoQoS dimatikan: {tanpa_ecoqos.matikan()}", flush=True)
    skrip = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(skrip)))
    runpy.run_path(skrip, run_name="__main__")

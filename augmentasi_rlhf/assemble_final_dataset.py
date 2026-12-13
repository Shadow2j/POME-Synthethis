"""Rakit deliverable akhir: gabungkan transisi sintetis low-confidence dari semua seed jadi SATU
file siap pakai, format kolom SAMA dengan ``paket_rlhf``'s ``build_transitions()`` output
(``run_id``, ``is_treatment``, ``timestamp``, ``s_<fitur>``, ``a_<fitur>``, ``delta_<fitur>``) --
supaya bisa langsung digabung (``pd.concat``) dengan ``processed_transitions.csv`` nyata di sana
utk melatih PETS dgn volume data lebih besar (tujuan awal sesi ini, lihat `docs/HANDOFF_SESI.md`).

Memakai ulang logika seleksi dari ``evaluate_utilitas_pets.py`` (seleksi top-K% di level
TRANSISI, bukan baris mentah), dijalankan utk setiap seed lalu digabung. Kolom tambahan
``synth_seed`` ditambahkan supaya bisa dilacak asalnya (dan supaya mudah di-exclude per-seed
kalau mau diuji ulang -- lihat ``evaluate_utilitas_pets.py``'s keterbatasan "satu kali latih").

Jalankan:
    python assemble_final_dataset.py                     # seed 0,1,2, top-frac 0.3
    python assemble_final_dataset.py --seeds 0 1 2 --top-frac 0.3
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from evaluate_utilitas_pets import _synth_transitions_scored


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--top-frac", type=float, default=0.3)
    ap.add_argument("--out-dir", default=os.path.join("outputs", "final"))
    args = ap.parse_args(argv)

    frames = []
    for seed in args.seeds:
        path = os.path.join("outputs", "selected", f"synth_similar_seed{seed}_selected.csv")
        if not os.path.exists(path):
            print(f"Lewati seed {seed}: {path} tidak ditemukan (jalankan low_confidence_select.py dulu).",
                  file=sys.stderr)
            continue
        trans = _synth_transitions_scored(path)
        thresh = trans["low_confidence_score"].quantile(1.0 - args.top_frac)
        top = trans.loc[trans["low_confidence_score"] >= thresh].copy()
        top["synth_seed"] = seed
        frames.append(top)
        print(f"seed {seed}: {len(trans)} transisi valid, dipilih top {args.top_frac*100:.0f}%: {len(top)}")

    if not frames:
        print("Tidak ada data terpilih dari seed manapun.", file=sys.stderr)
        return 1

    gabungan = pd.concat(frames, ignore_index=True)
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "synth_transitions_terpilih.csv")
    gabungan.to_csv(out_path, index=False)

    print(f"\nTotal transisi sintetis terpilih (semua seed): {len(gabungan)}")
    print(f"Kultur sintetis asal: {sorted(gabungan['run_id'].unique().tolist())}")
    print(f"Kolom: {list(gabungan.columns)}")
    print(f"-> disimpan ke {out_path}")
    print(
        "\nCara pakai di paket_rlhf: pd.concat([pd.read_csv('processed_transitions.csv'), "
        "pd.read_csv('synth_transitions_terpilih.csv').drop(columns=['low_confidence_score','synth_seed'])])"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

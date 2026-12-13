"""Excel keluaran disimpan di outputs/excels/ (29 Nov 2026, merapikan outputs/); CSV tetap di outputs/.

    jalur_excel("outputs/x.xlsx") -> "outputs/excels/x.xlsx" (folder dibuat bila belum ada)

Skrip memakai jalur ini baik utk menulis maupun utk cek 'menolak menimpa', jadi cek tetap melihat Excel lama.
"""
import os


def jalur_excel(p: str) -> str:
    d, nama = os.path.split(p)
    if os.path.basename(d) != "excels":
        d = os.path.join(d, "excels")
    os.makedirs(d or ".", exist_ok=True)
    return os.path.join(d, nama)

"""Matikan power throttling (EcoQoS) Windows untuk proses tertentu, tanpa hak admin.

Di i7-12700 + Windows 11, proses latar tanpa jendela dijadwalkan ke E-core, sehingga semua job latar berbagi
sekitar 4 inti. Ini memanggil SetProcessInformation(ProcessPowerThrottling) dengan EXECUTION_SPEED dimatikan.

    python tanpa_ecoqos.py <pid> [<pid> ...]     # proses lain (milik user yang sama)
    import tanpa_ecoqos; tanpa_ecoqos.matikan()  # proses sendiri
"""
import ctypes
import sys
from ctypes import wintypes

PROCESS_SET_INFORMATION = 0x0200
PROCESS_POWER_THROTTLING = 4            # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
EXECUTION_SPEED = 0x1


class _State(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]


def matikan(pid: int | None = None) -> bool:
    if sys.platform != "win32":
        return False
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    h = k32.GetCurrentProcess() if pid is None else k32.OpenProcess(PROCESS_SET_INFORMATION, False, pid)
    if not h:
        return False
    st = _State(1, EXECUTION_SPEED, 0)      # kontrol EXECUTION_SPEED, state 0 = tanpa throttling
    ok = bool(k32.SetProcessInformation(h, PROCESS_POWER_THROTTLING, ctypes.byref(st), ctypes.sizeof(st)))
    if pid is not None:
        k32.CloseHandle(h)
    return ok


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, "ok" if matikan(int(p)) else f"gagal (galat {ctypes.get_last_error()})")

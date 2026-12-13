"""Metrik fidelity temporal tambahan — DTW & spektrum daya (PSD).

Melengkapi ACF (``evaluate.structure_metrics``) sesuai rencana evaluasi:
  * **DTW** — Dynamic Time Warping antar lintasan (bentuk, bukan titik-waktu).
    Dibandingkan **per kultivasi pasangan** (nyata K vs sintetis K), lalu
    dinormalisasi dengan baseline **antar-kultur nyata** -> ``dtw_ratio``.
    Ratio ~1 berarti jarak sintetis sebanding keragaman antar-kultur nyata.
  * **PSD** — jarak log-spektral (Welch) antara nyata & sintetis yang berpasangan.

Deret diringkas ke ``L`` titik (interpolasi linier) sebelum DTW agar biaya
O(L^2) tetap kecil — cukup untuk membandingkan **bentuk** lintasan.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

L_DEFAULT = 64
EPS = 1e-12


def _resample(x: np.ndarray, L: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.full(L, x.mean() if len(x) else 0.0)
    return np.interp(np.linspace(0, len(x) - 1, L), np.arange(len(x)), x)


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-12 else 1.0)


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """DTW klasik O(n*m) pada deret yang sudah disamakan panjang & di-z-score."""
    a, b = _z(np.asarray(a, float)), _z(np.asarray(b, float))
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        row, prev = D[i], D[i - 1]
        for j in range(1, m + 1):
            row[j] = abs(a[i - 1] - b[j - 1]) + min(prev[j], row[j - 1], prev[j - 1])
    return float(D[n, m] / (n + m))


def _psd_grid(x: np.ndarray, n: int = 32) -> np.ndarray | None:
    x = np.asarray(x, float)
    if len(x) < 8:
        return None
    f, p = welch(x, fs=1.0, nperseg=min(len(x), 128))
    grid = np.linspace(f[1], f[-1], n)
    return np.interp(grid, f, p)


def _log_spectral(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.log10(p + EPS) - np.log10(q + EPS)) ** 2)))


def _by_culture(frame, col: str) -> dict[int, np.ndarray]:
    out = {}
    for k, d in frame.groupby("kultivasi"):
        v = d.sort_values("hari_ke", kind="stable")[col].to_numpy(dtype=float)
        if np.isfinite(v).sum() > 2:
            out[int(k)] = v
    return out


def dtw_baseline_by_variable(real, generated, L: int = L_DEFAULT) -> dict[str, float]:
    """Baseline DTW antar-kultur nyata per variabel (**bebas model**).

    Dipakai sebagai penyebut ``dtw_ratio``: di ``temporal_metrics`` (rata-rata
    seluruh kultur) dan di ``per_culture_dtw_psd`` (per kultur). Satu
    implementasi saja supaya kedua jalur memakai definisi yang sama persis.
    """
    out: dict[str, float] = {}
    for col in generated:
        r = _by_culture(real, col)
        rr = sorted(r)
        if len(rr) > 1:
            vals = [dtw_distance(_resample(r[rr[i]], L),
                                 _resample(r[rr[(i + 1) % len(rr)]], L))
                    for i in range(len(rr))]
            out[col] = float(np.nanmean(vals))
        else:
            out[col] = float("nan")
    return out


def per_culture_dtw_psd(real, synth, generated, baseline: dict | None = None,
                        L: int = L_DEFAULT) -> list[dict]:
    """``dtw_ratio`` & ``psd_logdist`` **per kultivasi** (bahan uji berpasangan).

    Nilai per-kultur diperlukan untuk membandingkan model secara berpasangan
    pada kultur yang sama. Penyebut DTW adalah baseline nyata yang sama untuk
    semua model -> definisi identik dengan ``dtw_ratio`` di ``temporal_metrics``.
    """
    if baseline is None:
        baseline = dtw_baseline_by_variable(real, generated, L)
    rows = []
    for col in generated:
        r, s = _by_culture(real, col), _by_culture(synth, col)
        b = baseline.get(col, np.nan)
        for k in sorted(set(r) & set(s)):
            d = dtw_distance(_resample(r[k], L), _resample(s[k], L))
            pr, ps = _psd_grid(r[k]), _psd_grid(s[k])
            rows.append({
                "kultivasi": int(k), "variabel": col,
                "dtw_ratio": float(d / b) if (b and np.isfinite(b) and b > 0) else np.nan,
                "psd_logdist": (_log_spectral(pr, ps)
                                if (pr is not None and ps is not None) else np.nan)})
    return rows


def temporal_metrics(real, synth, generated, L: int = L_DEFAULT):
    """Kembalikan (dict skalar rata-rata, list baris per-variabel)."""
    base_all = dtw_baseline_by_variable(real, generated, L)
    per_var = []
    for col in generated:
        r = _by_culture(real, col)
        s = _by_culture(synth, col)
        kk = sorted(set(r) & set(s))
        if not kk:
            continue
        # --- DTW: pasangan berpasangan vs baseline antar-kultur nyata ---- #
        d_syn = [dtw_distance(_resample(r[k], L), _resample(s[k], L)) for k in kk]
        d_syn_m, base_m = float(np.nanmean(d_syn)), float(base_all.get(col, np.nan))
        ratio = d_syn_m / base_m if base_m > 0 else np.nan
        # --- PSD: jarak log-spektral berpasangan --------------------------- #
        ls = []
        for k in kk:
            pr, ps = _psd_grid(r[k]), _psd_grid(s[k])
            if pr is not None and ps is not None:
                ls.append(_log_spectral(pr, ps))
        per_var.append({"variabel": col, "dtw_synth": d_syn_m,
                        "dtw_real_baseline": base_m, "dtw_ratio": ratio,
                        "psd_logdist": float(np.nanmean(ls)) if ls else np.nan})
    scalar = {
        "dtw_ratio": float(np.nanmean([v["dtw_ratio"] for v in per_var] or [np.nan])),
        "psd_logdist": float(np.nanmean([v["psd_logdist"] for v in per_var] or [np.nan])),
    }
    return scalar, per_var

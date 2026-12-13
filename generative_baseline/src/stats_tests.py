"""Tahap 6 — uji signifikansi & interval kepercayaan (statistik inferensial).

Melengkapi tabel **deskriptif** (mean ± std) dengan uji **berpasangan**, supaya
selisih antar-model tidak lagi dibaca dari angka titik saja.

Bahan (ditulis pipeline, tidak dihitung ulang di sini):
  * ``outputs/metrics_per_kultur.csv`` — ``src/evaluate.py``
  * ``outputs/tstr_per_fold.csv``      — ``src/tstr.py``

Keluaran:
  * ``outputs/stats_significance.csv`` — uji berpasangan per metrik/pasangan model
  * ``outputs/stats_metric_ci.csv``    — rata-rata + CI 95% per model

Prinsip yang dipegang (dan mengapa):

1. **Unit uji = kultur / lipatan**, bukan baris dan bukan seed. Lima seed adalah
   lima realisasi acak dari model yang sama pada data yang sama → itu derau Monte
   Carlo, bukan variasi populasi; karena itu seed dirata-ratakan **di dalam** unit.
2. **Uji berpasangan (Wilcoxon signed-rank).** Setiap model dinilai pada kultur
   uji yang sama dengan acuan nyata yang sama, sehingga "kultur ini memang sulit"
   saling menghapus pada selisih. Karena itu uji berpasangan lebih kuat daripada
   membandingkan dua rata-rata tak-berpasangan.
3. **CI bootstrap meng-*resample* kultur**, bukan baris: baris dalam satu kultur
   berautokorelasi (lihat pilar temporal), sehingga bootstrap per-baris akan
   memberi CI yang palsu sempit.
4. **Koreksi Holm** di dalam satu keluarga uji (satu metrik × semua pasangan),
   karena 5 model = 10 pasangan; tanpa koreksi ~5% di antaranya "signifikan" palsu.
5. **Ekuivalensi TSTR↔TRTR diuji TOST** (lewat CI 95% terhadap margin yang
   dideklarasikan **sebelum** melihat hasil), karena gagal menolak H₀ **bukan**
   bukti setara.

Batasan yang dicetak apa adanya:
  * lipatan LOCO berbagi 13 dari 14 kultur → uji pada unit kultur bersifat
    **sedikit anti-konservatif** (p lebih kecil dari seharusnya);
  * OOD (K3 & K15) hanya **n = 2** → tidak diuji, tetap deskriptif.

Jalankan: ``python -m src.stats_tests``
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .baselines import base

OUT = base.OUTPUTS_DIR
BOOT = 10_000
BOOT_SEED = 0
# Margin ekuivalensi TSTR↔TRTR pada Spearman, **dideklarasikan di muka** (bukan
# dipilih setelah melihat hasil) dan sama dengan ambang derau yang sudah dipakai
# laporan untuk OOD: selisih Spearman ≈ 0,05 masih derau.
MARGIN_TOST = 0.05
MIN_UNIT = 6          # minimal unit untuk uji berpasangan
N_OOD = 2             # K3 & K15 -> tidak diuji

# Arah kualitas per metrik. "perbandingan" = tidak ada arah monoton (uji tetap
# sah untuk "berbeda/tidak", tetapi tidak diinterpretasikan sebagai lebih baik).
METRIK_ARAH: dict[str, str] = {
    "ks": "kecil lebih baik",
    "corr_frobenius": "kecil lebih baik",
    "acf_lag1_diff": "kecil lebih baik",
    "dtw_ratio": "kecil lebih baik",
    "psd_logdist": "kecil lebih baik",
    "clip_row_frac": "kecil lebih baik",
    "min_dist_synth": "kecil lebih baik",
    "do_leq_sat_frac": "perbandingan",
    "ph_wajar_frac": "perbandingan",
    "cod_molase_coupling": "perbandingan",
}

CAT_UNIT = ("unit = kultur; seed dirata-ratakan dalam unit; "
            "lipatan LOCO berbagi 13/14 kultur -> sedikit anti-konservatif")
CAT_SEED = "5 seed = ulangan acak model, bukan variasi populasi (bukan n)"


# --------------------------------------------------------------------------- #
# Alat statistik
# --------------------------------------------------------------------------- #
def idn(x, nd: int = 3) -> str:
    """Desimal koma (gaya dokumen)."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{float(x):.{nd}f}".replace(".", ",")


def holm(pvals: list[float]) -> list[float]:
    """Koreksi Holm–Bonferroni (step-down), menjaga galat keluarga."""
    m = len(pvals)
    if not m:
        return []
    order = sorted(range(m), key=lambda i: (np.inf if not np.isfinite(pvals[i])
                                            else pvals[i]))
    adj = [np.nan] * m
    prev = 0.0
    for rank, i in enumerate(order):
        p = pvals[i]
        if not np.isfinite(p):
            adj[i] = np.nan
            continue
        val = min(1.0, max((m - rank) * p, prev))
        adj[i] = val
        prev = val
    return adj


def boot_mean_ci(x: np.ndarray, rng, B: int = BOOT, alpha: float = 0.05):
    """Rata-rata + CI 95% percentile dengan **resample unit** (kultur)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan, np.nan, np.nan)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(x.mean()), float(lo), float(hi)


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """p dua sisi uji berpasangan Wilcoxon signed-rank."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < MIN_UNIT:
        return np.nan
    if np.allclose(d, 0.0):
        return 1.0
    try:
        return float(wilcoxon(d, alternative="two-sided",
                              zero_method="wilcox").pvalue)
    except Exception:
        return np.nan


def kesimpulan_beda(delta: float, p_holm: float, arah: str,
                    model_a: str = "A", model_b: str = "B") -> str:
    if not np.isfinite(p_holm):
        return "unit tidak cukup untuk diuji"
    if p_holm >= 0.05:
        return "belum dapat dibedakan (p_holm \u2265 0,05)"
    if arah in ("kecil lebih baik", "besar lebih baik"):
        a_better = (delta < 0) if arah == "kecil lebih baik" else (delta > 0)
        return f"beda bermakna; lebih baik: {model_a if a_better else model_b}"
    return "beda bermakna (arah kualitas tidak dimaknai)"


def kesimpulan_tost(lo: float, hi: float, margin: float) -> str:
    """Ekuivalensi lewat CI: setara hanya bila seluruh CI di dalam \u00b1margin.

    Ambangnya dua sisi, tetapi arah selisih tetap disebut supaya \\"berbeda\\" tidak
    disalahbaca sebagai \\"lebih baik\\" (di sini \u0394 = TSTR \u2212 TRTR).
    """
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "unit tidak cukup untuk diuji"
    if lo > -margin and hi < margin:
        return f"setara (CI 95% seluruhnya dalam \u00b1{idn(margin, 2)})"
    if hi < -margin:
        return f"berbeda: TSTR lebih rendah melampaui \u2212{idn(margin, 2)}"
    if lo > margin:
        return f"berbeda: TSTR lebih tinggi melampaui +{idn(margin, 2)}"
    return "belum dapat disimpulkan (CI melewati batas margin)"


# --------------------------------------------------------------------------- #
# Muat & rapikan bahan mentah
# --------------------------------------------------------------------------- #
def _pivot_generatif() -> dict[str, dict[str, tuple[np.ndarray, list[int]]]]:
    """{metrik: {model: (nilai per kultur, daftar kultur)}} — seed dirata-ratakan."""
    path = os.path.join(OUT, "metrics_per_kultur.csv")
    df = pd.read_csv(path)
    # rata-ratakan seed & variabel di dalam (model, kultur, metrik)
    g = (df.groupby(["model", "kultivasi", "metrik"])["nilai"].mean()
           .reset_index())
    out: dict[str, dict[str, tuple[np.ndarray, list[int]]]] = {}
    for metrik, gm in g.groupby("metrik"):
        per_model: dict[str, tuple[np.ndarray, list[int]]] = {}
        kult_sets = []
        prov = {}
        for model, gg in gm.groupby("model"):
            gg = gg.sort_values("kultivasi")
            prov[model] = (gg["nilai"].to_numpy(dtype=float),
                           gg["kultivasi"].to_numpy().tolist())
            kult_sets.append(set(prov[model][1]))
        common = sorted(set.intersection(*kult_sets)) if kult_sets else []
        for model, (vals, ks) in prov.items():
            m = {k: v for k, v in zip(ks, vals)}
            per_model[model] = (np.array([m[k] for k in common], dtype=float),
                                common)
        out[metrik] = per_model
    return out


def _pivot_tstr() -> pd.DataFrame:
    """tstr_per_fold.csv dengan seed dirata-ratakan per (model, predict, target, unit)."""
    df = pd.read_csv(os.path.join(OUT, "tstr_per_fold.csv"))
    keys = ["model", "predictor", "target", "split", "holdout"]
    return df.groupby(keys, as_index=False)[["spearman", "r2_demeaned",
                                             "rmse", "pearson"]].mean()


def _pair_frame(df: pd.DataFrame, metric: str, model_a: str, model_b: str,
                keys: list[str]):
    """Ambil pasangan (A, B) pada unit yang sama untuk satu metrik."""
    sub = df[df["model"].isin([model_a, model_b])]
    piv = sub.pivot_table(index=keys, columns="model", values=metric,
                          aggfunc="mean")
    piv = piv[[model_a, model_b]].dropna()
    return piv[model_a].to_numpy(dtype=float), piv[model_b].to_numpy(dtype=float)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    needed = ["metrics_per_kultur.csv", "tstr_per_fold.csv"]
    missing = [f for f in needed if not os.path.exists(os.path.join(OUT, f))]
    if missing:
        print("Bahan belum lengkap:", ", ".join(missing))
        print("Jalankan dulu: python -m src.evaluate  dan  "
              "$env:TSTR_CACHE='0'; python -m src.tstr")
        return 1

    rng = np.random.default_rng(BOOT_SEED)
    rows: list[dict] = []
    ci_rows: list[dict] = []

    # ---------------- 1) kualitas generatif: 5 model ---------------------- #
    gen = _pivot_generatif()
    print(f"Uji kualitas generatif: {len(gen)} metrik, "
          f"{len(next(iter(gen.values())))} model")
    for metrik, per_model in gen.items():
        models = sorted(per_model)
        arah = METRIK_ARAH.get(metrik, "perbandingan")
        pairs = [(a, b) for i, a in enumerate(models) for b in models[i + 1:]]
        p_raw = []
        for a, b in pairs:
            va, _ = per_model[a]
            vb, _ = per_model[b]
            p_raw.append(wilcoxon_p(va, vb))
        p_adj = holm(p_raw)
        for (a, b), pra, padj in zip(pairs, p_raw, p_adj):
            va, units = per_model[a]
            vb, _ = per_model[b]
            delta = va - vb
            n_fin = int(np.isfinite(delta).sum())
            m_a, lo_a, hi_a = boot_mean_ci(va, rng)
            m_b, lo_b, hi_b = boot_mean_ci(vb, rng)
            m_d, lo_d, hi_d = boot_mean_ci(delta, rng)
            rows.append({
                "keluarga": "generatif", "metrik": metrik, "target": "",
                "predictor": "", "model_A": a, "model_B": b,
                "n_unit": n_fin, "mean_A": m_a, "mean_B": m_b,
                "delta": m_d, "ci95_lo": lo_d, "ci95_hi": hi_d,
                "p_raw": pra, "p_holm": padj, "margin": np.nan, "arah": arah,
                "kesimpulan": kesimpulan_beda(m_d, padj, arah, a, b),
                "catatan": CAT_UNIT})
            for mname, m, lo, hi in ((a, m_a, lo_a, hi_a), (b, m_b, lo_b, hi_b)):
                ci_rows.append({"keluarga": "generatif", "metrik": metrik,
                                "target": "", "predictor": "", "model": mname,
                                "n_unit": int(len(units)), "mean": m,
                                "ci95_lo": lo, "ci95_hi": hi})

    # ---------------- 2) utilitas TSTR: model vs model --------------------- #
    t = _pivot_tstr()
    tstr = t[t["split"] == "TSTR"]
    gen_models = [m for m in ("copula", "var", "timevae", "timegan", "diffusion", "hybrid")
                  if m in set(tstr["model"])]
    model_pairs = [(a, b) for i, a in enumerate(gen_models) for b in gen_models[i + 1:]]
    print(f"Uji utilitas TSTR: {gen_models} vs TRTR, "
          f"{tstr['target'].nunique()} target x {tstr['predictor'].nunique()} prediktor")
    for metric in ("spearman", "r2_demeaned"):
        if metric not in t.columns:
            continue
        for pred, gp in t.groupby("predictor"):
            fam = []
            for target, gt in gp.groupby("target"):
                for ma, mb in model_pairs:
                    va, vb = _pair_frame(gt, metric, ma, mb, ["holdout"])
                    if len(va) >= MIN_UNIT:
                        fam.append((target, ma, mb, va, vb))
            p_raw = [wilcoxon_p(va, vb) for *_, va, vb in fam]
            p_adj = holm(p_raw)
            for (target, ma, mb, va, vb), pra, padj in zip(fam, p_raw, p_adj):
                m_d, lo_d, hi_d = boot_mean_ci(va - vb, rng)
                label = "spearman" if metric == "spearman" else "r2_demeaned"
                arah = "besar lebih baik" if metric == "spearman" else "perbandingan"
                rows.append({
                    "keluarga": "tstr_model", "metrik": label, "target": target,
                    "predictor": pred, "model_A": ma,
                    "model_B": mb, "n_unit": int(len(va)),
                    "mean_A": float(np.nanmean(va)), "mean_B": float(np.nanmean(vb)),
                    "delta": m_d, "ci95_lo": lo_d, "ci95_hi": hi_d,
                    "p_raw": pra, "p_holm": padj, "margin": np.nan, "arah": arah,
                    "kesimpulan": kesimpulan_beda(m_d, padj, arah, ma, mb),
                    "catatan": CAT_UNIT})

    # ---------------- 3) TOST: TSTR setara TRTR? --------------------------- #
    for metric in ("spearman",):
        for (pred, target, model), g in t.groupby(["predictor", "target", "model"]):
            if model == "TRTR(nyata)":
                continue
            tb = t[(t["predictor"] == pred) & (t["target"] == target)
                   & (t["model"] == "TRTR(nyata)")]
            if tb.empty:
                continue
            piv = pd.concat([g.assign(k="TSTR"), tb.assign(k="TRTR")])
            pv = piv.pivot_table(index="holdout", columns="k", values=metric)
            pv = pv[["TSTR", "TRTR"]].dropna()
            if len(pv) < MIN_UNIT:
                continue
            va = pv["TSTR"].to_numpy(dtype=float)
            vb = pv["TRTR"].to_numpy(dtype=float)
            m_d, lo_d, hi_d = boot_mean_ci(va - vb, rng)
            rows.append({
                "keluarga": "tstr_tost", "metrik": metric, "target": target,
                "predictor": pred, "model_A": model, "model_B": "TRTR(nyata)",
                "n_unit": int(len(pv)), "mean_A": float(np.nanmean(va)),
                "mean_B": float(np.nanmean(vb)), "delta": m_d,
                "ci95_lo": lo_d, "ci95_hi": hi_d, "p_raw": np.nan,
                "p_holm": np.nan, "margin": MARGIN_TOST, "arah": "setara?",
                "kesimpulan": kesimpulan_tost(lo_d, hi_d, MARGIN_TOST),
                "catatan": (f"TOST lewat CI: margin \u00b1{MARGIN_TOST:.2f} "
                            f"dideklarasikan di muka; {CAT_UNIT}")})

    sig = pd.DataFrame(rows)
    ci = pd.DataFrame(ci_rows)
    sig.to_csv(os.path.join(OUT, "stats_significance.csv"), index=False)
    ci.to_csv(os.path.join(OUT, "stats_metric_ci.csv"), index=False)

    # ---------------- laporan singkat ke layar ----------------------------- #
    prim = ["1_cod(mg/L)", "1_do(mg/L)", "1_ph", "od680_estimasi(AU)", "1_nh3(mg/L)"]
    print("\n== Peringkat kualitas generatif (metrik berarah: kecil = lebih baik) ==")
    means = ci.pivot_table(index="metrik", columns="model", values="mean")
    show = sig[(sig["keluarga"] == "generatif")
               & (sig["arah"] == "kecil lebih baik")]
    for metrik, gm in show.groupby("metrik"):
        if metrik not in means.index:
            continue
        best = means.loc[metrik].idxmin()
        rows_b = gm[(gm["model_A"] == best) | (gm["model_B"] == best)]
        notes = []
        for _, r in rows_b.iterrows():
            # selisih selalu dibaca sebagai (terbaik \u2212 lawan); CI ikut dibalik
            a_is_best = r["model_A"] == best
            other = r["model_B"] if a_is_best else r["model_A"]
            d = r["delta"] if a_is_best else -r["delta"]
            lo = r["ci95_lo"] if a_is_best else -r["ci95_hi"]
            hi = r["ci95_hi"] if a_is_best else -r["ci95_lo"]
            notes.append(f"vs {other}: \u0394={idn(d, 3)} "
                         f"[{idn(lo, 3)}; {idn(hi, 3)}] p_holm={idn(r['p_holm'], 4)}")
        print(f"  {metrik:<20} terbaik: {best:<9} " + " | ".join(notes))

    print("\n== Utilitas: TSTR vs TRTR (margin ekuivalen "
          f"\u00b1{MARGIN_TOST:.2f}, prediktor xgb) ==")
    tost = sig[(sig["keluarga"] == "tstr_tost") & (sig["predictor"] == "xgb")
               & (sig["target"].isin(prim))]
    for _, r in tost.iterrows():
        print(f"  {r['target']:<20} {r['model_A']:<7} \u0394={idn(r['delta'], 3)} "
              f"[{idn(r['ci95_lo'], 3)}; {idn(r['ci95_hi'], 3)}] -> {r['kesimpulan']}")

    print("\n== Batasan yang dipegang ==")
    print(f"  - {CAT_UNIT}")
    print(f"  - {CAT_SEED}")
    print(f"  - OOD (K3 & K15) n={N_OOD} -> tidak diuji (tetap deskriptif di tstr_ood.csv)")
    print(f"  - koreksi Holm per keluarga uji (metrik/prediktor)")
    print(f"\n-> {os.path.join('outputs', 'stats_significance.csv')}")
    print(f"-> {os.path.join('outputs', 'stats_metric_ci.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

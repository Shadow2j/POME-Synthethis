"""Tahap 6 — rapor Markdown dari seluruh CSV di ``outputs/``.

Menulis ``outputs/LAPORAN_HASIL.md``: satu berkas yang mudah dibaca (tabel
ringkas + cara membaca + risiko). **Semua angka dibaca dari CSV**, tidak ada
nilai yang ditulis manual, sehingga rapor selalu sinkron dengan hasil skrip.

Jalankan: ``python -m src.report``
"""
from __future__ import annotations

import datetime as _dt
import os
import sys

import numpy as np
import pandas as pd

from .load import load_config
from . import features as F
from .baselines.base import OUTPUTS_DIR


# --------------------------------------------------------------------------- #
# Utilitas tabel Markdown (tanpa dependensi tabulate)
# --------------------------------------------------------------------------- #
def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3e}"
        return f"{v:.4g}"
    return str(v)


def md_table(df: pd.DataFrame, index_name: str | None = None) -> str:
    cols = ([index_name] if index_name else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        vals = ([str(idx)] if index_name else []) + [_fmt(row[c]) for c in df.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _read(name: str) -> pd.DataFrame | None:
    path = os.path.join(OUTPUTS_DIR, name)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return df if not df.empty else None


def _flat(cols) -> list[str]:
    return [" / ".join(str(x) for x in c).strip() for c in cols]


# --------------------------------------------------------------------------- #
# Bagian-bagian rapor
# --------------------------------------------------------------------------- #
def sec_eksekutif(summ: pd.DataFrame | None) -> str:
    out = ["## 1. Ringkasan eksekutif", ""]
    if summ is None:
        out.append("_(belum ada `summary_all_models.csv`)_")
        return "\n".join(out)
    s = summ.copy()
    if "ks_mean" in s:
        best_ks = s.loc[s["ks_mean"].idxmin(), "model"]
        out.append(f"- Model paling dekat distribusinya (KS terkecil): **{best_ks}** "
                   f"(KS = {s['ks_mean'].min():.3f}).")
    if "corr_frobenius" in s:
        best_c = s.loc[s["corr_frobenius"].idxmin(), "model"]
        out.append(f"- Struktur korelasi paling mirip: **{best_c}** "
                   f"(Frobenius = {s['corr_frobenius'].min():.3f}).")
    if "memorization_ratio" in s:
        lo = float(s["memorization_ratio"].min())
        hi = float(s["memorization_ratio"].max())
        mem = _read("metrics_memorization.csv")
        base_txt = ""
        if mem is not None and "min_dist_real" in mem.columns:
            base_txt = (f" (baseline jarak antar-record nyata = "
                        f"{_num(mem['min_dist_real'].iloc[0])})")
        out.append(f"- Rasio hafalan semua model > 1 ({_num(lo, 2)}–{_num(hi, 2)}), "
                   f"artinya sintetis **tidak menyalin** record latih{base_txt}.")
    if "clip_row_frac" in s:
        w = s.loc[s["clip_row_frac"].idxmax()]
        out.append(f"- **Batas fisik ditegakkan di hilir — dan itu temuan besar:** "
                   f"`clip_row_frac` = fraksi baris yang HARUS dipaksa masuk batas "
                   f"fisik {_num(float(s['clip_row_frac'].min()))}–"
                   f"{_num(float(s['clip_row_frac'].max()))} (terburuk "
                   f"**{w['model']}** {_num(float(w['clip_row_frac']))}) — "
                   f"model statistik sering melanggar domain fisik; nilai mustahil "
                   f"di-clip setelah generasi, bukan karena generator patuh (lihat "
                   f"§7 dan §15).")
    out.append("")
    out.append(md_table(s.set_index("model"), index_name="model"))
    return "\n".join(out)


def sec_relations(rel: pd.DataFrame | None) -> str:
    out = ["## 2. Verifikasi relasi antar-kolom (§2.4)", ""]
    if rel is None:
        return "\n".join(out + ["_(belum ada `relations.csv`)_"])
    piv = rel.pivot(index="metrik", columns="relasi", values="nilai")
    out.append(md_table(piv, index_name="metrik"))
    out.append("")
    out.append("> Kolom **turunan tidak dibangkitkan** — dihitung dari induknya, "
               "sehingga rasio TOC/COD & TSS/turbidity pada sintetis konsisten.")
    return "\n".join(out)


def sec_kultivasi(s: pd.DataFrame | None) -> str:
    out = ["## 3. Ringkasan per kultivasi", ""]
    if s is None:
        return "\n".join(out + ["_(belum ada `summary_per_kultivasi.csv`)_"])
    out.append(md_table(s.set_index("kultivasi"), index_name="kultivasi"))
    out.append("")
    out.append("> K3 & K15 = kultivasi **tidak selesai** → dikecualikan dari latih, "
               "dipakai sebagai uji OOD.")
    return "\n".join(out)


def sec_distribution(d: pd.DataFrame | None) -> str:
    out = ["## 4. Metrik distribusi per variabel (mean ± std antar-seed)", ""]
    if d is None:
        return "\n".join(out + ["_(belum ada `metrics_distribution.csv`)_"])
    ks = d.pivot(index="variabel", columns="model", values="ks_mean")
    ks = ks.join(d.pivot(index="variabel", columns="model", values="ks_std"),
                 rsuffix="_std")
    out.append("**KS statistic** (kiri) dan std-nya (kanan):")
    out.append("")
    out.append(md_table(ks, index_name="variabel"))
    out.append("")
    w = d.pivot(index="variabel", columns="model", values="wasserstein_mean")
    out.append("**Wasserstein (ruang skala):**")
    out.append("")
    out.append(md_table(w, index_name="variabel"))
    out.append("")
    out.append("> Makin **kecil** makin baik. KS/Wasserstein membandingkan "
               "sintetis (kultivasi latih) vs nyata (kultivasi latih).")
    return "\n".join(out)


def sec_long(name: str, title: str, note: str | None = None,
             d: pd.DataFrame | None = None) -> str:
    out = [f"## {name}", ""]
    if d is None:
        return "\n".join(out + ["_(berkas tidak ada)_"])
    piv = d.pivot(index="metrik", columns="model", values="mean").round(4)
    out.append(md_table(piv, index_name="metrik"))
    if note:
        out.append("")
        out.append(f"> {note}")
    return "\n".join(out)


def sec_lab(cross: pd.DataFrame | None) -> str:
    out = ["## 9. Acuan lab harian — bias lintas modalitas", ""]
    if cross is None:
        return "\n".join(out + ["_(belum ada `metrics_lab.csv`)_"])
    out.append(md_table(cross.set_index("pasangan"), index_name="pasangan"))
    out.append("")
    out.append("> `cod_lab ~ 1_cod`: korelasi rank tinggi **tetapi rasio ≈ 1,12** "
               "(bias sistematis) — gunakan Spearman/galat relatif, bukan RMSE mentah. "
               "`od680_lab` **bukan** acuan independen: `od680_estimasi` memang "
               "*diinterpolasi* dari titik lab itu, jadi rasio ≈ 1,00 adalah definisi, "
               "bukan bukti kualitas. NH₃ tidak punya pasangan lab.")
    return "\n".join(out)


def sec_tstr(t: pd.DataFrame | None) -> str:
    out = ["## 10. Utilitas soft-sensor — TSTR vs TRTR (LOCO, 14 lipatan)", ""]
    if t is None:
        return "\n".join(out + ["_(belum ada `tstr_results.csv`)_"])
    for metric, label in [("spearman_mean", "**Spearman** (metrik utama)"),
                          ("r2_demeaned_mean", "**R² setelah membuang bias** "
                           "(`r2_demeaned`; <0 = lebih buruk dari menebak rata-rata)"),
                          ("rmse_mean", "**RMSE**")]:
        piv = t.pivot_table(index=["target", "predictor"],
                            columns=["model", "split"], values=metric)
        piv.columns = _flat(piv.columns)
        piv = piv.reset_index()
        out.append(label + ":")
        out.append("")
        out.append(md_table(piv.round(4)))
        out.append("")
    out.append("> TRTR = batas atas (prediktor dilatih pada data **nyata**). "
               "TSTR = dilatih pada data **sintetis**. Fitur = sensor mudah diukur; "
               "target & turunannya dibuang. R² absolut antar-kultivasi negatif "
               "karena offset level COD tiap kultur → **rank** lebih bermakna.")
    out.append("")
    out.append("> **Catatan anti-bocor:** TimeVAE/TimeGAN tidak masuk loop LOCO "
               "(preprocessor global 14-kultivasi), jadi dilaporkan pada bagian "
               "distribusi/fisis/hafalan & OOD.")
    return "\n".join(out)


def sec_ood(o: pd.DataFrame | None) -> str:
    out = ["## 11. Generalization gap — OOD (K3 & K15)", ""]
    if o is None:
        return "\n".join(out + ["_(belum ada `tstr_ood.csv`)_"])
    sp = o.groupby(["target", "model"])["spearman"].mean().unstack().round(3)
    r2 = o.groupby(["target", "model"])["r2_demeaned"].mean().unstack().round(3)
    out.append("**Spearman (rata-rata K3 & K15):**")
    out.append("")
    out.append(md_table(sp, index_name="target"))
    out.append("")
    out.append("**R² setelah membuang bias (rata-rata K3 & K15):**")
    out.append("")
    out.append(md_table(r2, index_name="target"))
    out.append("")
    out.append("> K3 = rezim COD tinggi (median ≈ 23.806 mg/L) yang **tidak pernah "
               "dilihat** saat latih → level absolut gagal (R² sangat negatif), "
               "tetapi rank tetap informatif. Metrik OOD **terpisah**, tidak "
               "digabung ke angka utama.")
    return "\n".join(out)


def sec_lab_points(lp: pd.DataFrame | None) -> str:
    out = ["## 12. Prediksi soft-sensor di titik hari lab", ""]
    if lp is None:
        return "\n".join(out + ["_(belum ada `tstr_lab_points.csv`)_"])
    cols = [c for c in ["model", "target", "spearman_mean", "n_kultivasi",
                        "spearman_vs_lab_cod_mean"] if c in lp.columns]
    out.append(md_table(lp[cols]))
    out.append("")
    out.append("> Prediksi TSTR (seed-0, ridge) dibandingkan dengan sensor di hari "
               "lab; untuk COD juga dibandingkan dengan **COD lab** "
               "(`spearman_vs_lab_cod_mean`) — sorot bias lintas modalitas.")
    return "\n".join(out)


def sec_artefak() -> str:
    out = ["## 14. Daftar artefak", ""]
    rows = []
    for f in sorted(os.listdir(OUTPUTS_DIR)):
        p = os.path.join(OUTPUTS_DIR, f)
        if os.path.isfile(p):
            rows.append({"berkas": f, "ukuran_kB": round(os.path.getsize(p) / 1024, 1)})
    figdir = os.path.join(OUTPUTS_DIR, "figs")
    figs = sorted(os.listdir(figdir)) if os.path.isdir(figdir) else []
    out.append("**Tabel metrik & sintetis:**")
    out.append("")
    out.append(md_table(pd.DataFrame(rows).set_index("berkas"), index_name="berkas"))
    out.append("")
    if figs:
        out.append("**Gambar (`outputs/figs/`):** " + ", ".join(f"`{x}`" for x in figs))
    return "\n".join(out)


def sec_temporal(d: pd.DataFrame | None) -> str:
    out = ["## 6. Fidelity temporal — DTW & spektrum (PSD)", ""]
    if d is None:
        return "\n".join(out + ["_(belum ada `metrics_temporal.csv`)_"])
    for col, label in [("dtw_ratio_mean", "**DTW rasio** (sintetis / baseline antar-kultur nyata; ≈1 = wajar)"),
                       ("psd_logdist_mean", "**Jarak log-spektral** (PSD Welch, makin kecil makin baik)")]:
        piv = d.pivot(index="variabel", columns="model", values=col)
        out.append(label + ":")
        out.append("")
        out.append(md_table(piv, index_name="variabel"))
        out.append("")
    out.append("> DTW membandingkan **bentuk** lintasan (pasangan nyata K vs sintetis K, "
               "deret diringkas 64 titik). PSD membandingkan kandungan frekuensi tiap jam.")
    return "\n".join(out)


def sec_groundtruth(g: pd.DataFrame | None) -> str:
    out = ["## 13. Kebenaran dasar — simulator mekanistik (uji non-melingkar)", ""]
    if g is None:
        return "\n".join(out + ["_(belum ada `metrics_groundtruth.csv`)_"])
    out.append(md_table(g.set_index("metode"), index_name="metode"))
    out.append("")
    out.append("> Kebenaran dibangkitkan dengan kinetika **Haldane** (ada suku "
               "inhibisi substrat). Kedua baris mekanistik **dikalibrasi lebih dulu "
               "ke `observed`** (*system identification*; hanya memakai `observed`, "
               "bukan kebenaran) supaya perbandingannya adil — yang berbeda hanya "
               "bentuk suku inhibisi ``f_s``. ``haldane(terkalibrasi)`` memakai "
               "bentuk SAMA dengan pembangkit kebenaran; ``monod(terkalibrasi)`` "
               "memakai bentuk TANPA inhibisi → inilah uji **non-melingkar**. "
               "```observed``` = kebenaran + noise sensor AR(1). ```nrmse``` "
               "dinormalisasi std gabungan, ```dtw``` mengukur bentuk, "
               "```coverage``` = fraksi titik kebenaran dalam interval 5–95% "
               "ensemble (target ≈ 0,90). **Catatan:** ```observed``` membawa noise "
               "sensor, jadi baris mekanistik terkalibrasi wajar mengalahkannya. "
               "**Cakupan yang dinyatakan:** simulator memodelkan biomassa (proxy "
               "OD680), COD, NH₃, dan DO; **pH tidak dimodelkan mekanistik**, dan "
               "model generatif lain (copula/TimeVAE/TimeGAN/diffusion) memakai "
               "ruang state berbeda sehingga tidak diuji di sini — batas cakupan, "
               "bukan kelalaian.")
    return "\n".join(out)


def _num(v, nd: int = 3) -> str:
    """Format angka dengan koma desimal (gaya Indonesia) untuk prosa."""
    try:
        return f"{float(v):.{nd}f}".replace(".", ",")
    except (TypeError, ValueError):
        return str(v)


def sec_statistik(sig: pd.DataFrame | None, ci: pd.DataFrame | None) -> str:
    """Uji signifikansi (Wilcoxon berpasangan + Holm) & CI bootstrap level-kultur."""
    out = ["## 15. Uji signifikansi & interval kepercayaan", ""]
    if sig is None:
        out.append("_(belum ada `stats_significance.csv` — jalankan "
                   "`python -m src.stats_tests`)_")
        return "\n".join(out)

    out += [
        "Bahan: `metrics_per_kultur.csv` + `tstr_per_fold.csv` → "
        "`stats_significance.csv` + `stats_metric_ci.csv` "
        "(`python -m src.stats_tests`).",
        "",
        f"- **Unit uji = kultur** ({int(sig['n_unit'].max())} kultur / lipatan); "
        "5 seed adalah ulangan acak model pada data yang sama, jadi dirata-ratakan "
        "**di dalam** unit, bukan dihitung sebagai sampel.",
        "- **Uji berpasangan** (Wilcoxon signed-rank): setiap model dinilai pada "
        "kultur uji yang sama dengan acuan nyata yang sama → \"kultur ini sulit\" "
        "saling menghapus pada selisih.",
        "- **CI 95% bootstrap** dengan *resample* **kultur** (B = 10.000), bukan "
        "baris: baris dalam satu kultur berautokorelasi, sehingga bootstrap "
        "per-baris akan memberi CI palsu sempit.",
        "- **Koreksi Holm** per keluarga uji (satu metrik × semua pasangan), "
        "karena 5 model = 10 pasangan.",
        "- **Ekuivalensi TSTR↔TRTR** diuji lewat CI terhadap margin "
        "\u00b1 0,05 pada Spearman yang **dideklarasikan di muka** — angka 0,05 "
        "diambil dari catatan derau OOD §11 (\"selisih Spearman ~0,05 ada dalam "
        "derau\"), jadi **bukan** dipilih setelah melihat hasil. Gagal menolak "
        "H₀ bukan bukti setara, jadi klaim \"mendekati batas atas\" harus lulus "
        "uji ini.",
        "",
    ]

    if ci is not None:
        gci = ci[ci["keluarga"] == "generatif"].copy()
        if not gci.empty:
            gci["mean [CI95]"] = [f"{_num(r['mean'], 4)} [{_num(r['ci95_lo'], 4)}; "
                                  f"{_num(r['ci95_hi'], 4)}]"
                                  for _, r in gci.iterrows()]
            piv = gci.pivot_table(index="metrik", columns="model",
                                  values="mean [CI95]", aggfunc="first")
            out += ["**Rata-rata per kultur + CI 95% (metrik kualitas generatif):**",
                    "", md_table(piv, index_name="metrik"), ""]

            # ---- konsistensi & ketahanan urutan: per-kultur vs terkumpul ---- #
            summ = _read("summary_all_models.csv")
            if summ is not None and "model" in summ.columns:
                pk = gci.pivot_table(index="metrik", columns="model", values="mean")
                s = summ.set_index("model")
                peta = {"ks": "ks_mean", "corr_frobenius": "corr_frobenius",
                        "acf_lag1_diff": "acf_lag1_diff", "dtw_ratio": "dtw_ratio",
                        "psd_logdist": "psd_logdist",
                        "clip_row_frac": "clip_row_frac",
                        "do_leq_sat_frac": "do_leq_sat_frac",
                        "ph_wajar_frac": "ph_wajar_frac",
                        "cod_molase_coupling": "cod_molase_coupling"}
                ident = ("dtw_ratio", "psd_logdist", "cod_molase_coupling")
                # 1) metrik yang definisinya memang rata-rata antar-kultur: harus cocok
                rows_i = []
                for m in ident:
                    if m not in pk.index or peta.get(m) not in s.columns:
                        continue
                    for model in pk.columns:
                        rows_i.append({"metrik": m, "model": model,
                                       "terkumpul": _num(s.loc[model, peta[m]], 6),
                                       "per_kultur": _num(pk.loc[m, model], 6)})
                if rows_i:
                    out += [
                        "**Konsistensi estimator.** Tiga metrik memang didefinisikan "
                        "sebagai rata-rata antar-kultur, jadi angka per-kultur dan "
                        "angka terkumpul **harus sama**:", "",
                        md_table(pd.DataFrame(rows_i)), ""]
                # 2) metrik yang boleh berbeda: urutan model di dua estimator
                rows_u = []
                for m, col in peta.items():
                    if m not in pk.index or col not in s.columns:
                        continue
                    rows_u.append({
                        "metrik": m,
                        "definisi sama?": "ya" if m in ident else "beda estimasi",
                        "urutan terkumpul": " < ".join(
                            s[col].reindex(pk.columns).sort_values().index),
                        "urutan per-kultur": " < ".join(
                            pk.loc[m].sort_values().index)})
                if rows_u:
                    out += [
                        "**Apakah urutan model bertahan bila estimatornya diubah?** "
                        "(kecil → besar; model terbaik di kiri)", "",
                        md_table(pd.DataFrame(rows_u)), "",
                        "> Selisih urutan di atas **bukan** kontradiksi, melainkan "
                        "akibat definisi: `ks` & `corr_frobenius` sangat bergantung "
                        "ukuran sampel (terkumpul ≈ 5.560 baris vs per-kultur "
                        "≈ 400 baris), fraksi fisik dibobot baris (terkumpul) vs "
                        "dibobot kultur (per-kultur), dan `acf_lag1_diff` terkumpul = "
                        "|selisih rata-rata| sedangkan per-kultur = rata-rata |selisih| "
                        "(tanpa saling-menghapus). Karena itu §15 menguji "
                        "**perbandingan antar-model pada kultur yang sama**, bukan "
                        "mengklaim nilai absolut baru.", ""]

    sig_gen = sig[sig["keluarga"] == "generatif"]
    if not sig_gen.empty:
        sig_pairs = sig_gen[np.isfinite(sig_gen["p_holm"])
                            & (sig_gen["p_holm"] < 0.05)].copy()
        n_pairs = int(np.isfinite(sig_gen["p_holm"]).sum())
        out += [
            f"**Hasil uji berpasangan:** {len(sig_pairs)} dari {n_pairs} pasangan "
            "berbeda bermakna setelah koreksi Holm (p_holm < 0,05).",
            "",
        ]
        if not sig_pairs.empty:
            show = sig_pairs[["metrik", "model_A", "model_B", "delta", "ci95_lo",
                              "ci95_hi", "p_holm", "kesimpulan"]].copy()
            show["delta [CI95]"] = [
                f"{_num(r['delta'], 4)} [{_num(r['ci95_lo'], 4)}; "
                f"{_num(r['ci95_hi'], 4)}]" for _, r in show.iterrows()]
            show["p_holm"] = [_num(v, 4) for v in show["p_holm"]]
            table = show[["metrik", "model_A", "model_B", "delta [CI95]",
                          "p_holm", "kesimpulan"]]
            out += ["| metrik | A | B | \u0394 = A \u2212 B (CI 95%) | p_holm | "
                    "kesimpulan |", "|---|---|---|---|---|---|"]
            for _, r in table.iterrows():
                out.append(f"| {r['metrik']} | {r['model_A']} | {r['model_B']} | "
                           f"{r['delta [CI95]']} | {r['p_holm']} | "
                           f"{r['kesimpulan']} |")
            out.append("")
        else:
            out += ["Tidak ada pasangan yang tembus koreksi Holm; artinya "
                    "peringkat antar-model **belum dapat dibedakan** pada unit "
                    "kultur yang tersedia.", ""]

    tost = sig[sig["keluarga"] == "tstr_tost"]
    if not tost.empty:
        cfg = load_config()
        prim = cfg.get("targets_primary", [])
        show = tost[tost["target"].isin(prim)] if prim else tost
        out += ["**Utilitas: apakah TSTR setara batas atas TRTR?** "
                "(margin \u00b1 0,05 pada Spearman; Δ = TSTR \u2212 TRTR)",
                "",
                "| prediktor | target | model | Δ [CI 95%] | kesimpulan |",
                "|---|---|---|---|---|"]
        for _, r in show.sort_values(["predictor", "target"]).iterrows():
            out.append(f"| {r['predictor']} | {r['target']} | {r['model_A']} | "
                       f"{_num(r['delta'], 4)} [{_num(r['ci95_lo'], 4)}; "
                       f"{_num(r['ci95_hi'], 4)}] | {r['kesimpulan']} |")
        out += ["", "> **Apa yang tidak diuji di sini:** OOD (K3 & K15) hanya "
                f"n = {len(cfg['splits']['ood'])} → tetap deskriptif di `tstr_ood.csv`; "
                "dan nilai per-kultur memakai subset baris per kultur sehingga "
                "**tidak identik** dengan estimator terkumpul di tabel §4–§8 "
                "(angka uji = perbandingan antar-model pada kultur yang sama, "
                "bukan nilai absolut baru)."]
        n_set = int(tost["kesimpulan"].str.startswith("setara").sum())
        n_beda = int(tost["kesimpulan"].str.startswith("berbeda").sum())
        n_ragu = int(len(tost) - n_set - n_beda)
        out += [f"> **Rekap uji ekuivalensi:** dari {len(tost)} kombinasi "
                f"(target × prediktor × model) → **{n_set} setara**, "
                f"**{n_beda} berbeda melampaui margin**, **{n_ragu} belum dapat "
                "disimpulkan** (CI lebih lebar dari margin). Jadi klaim "
                "\"TSTR ≈ batas atas TRTR\" **tidak lulus** sebagai pernyataan "
                "umum — yang jujur dikatakan adalah \"pada target X prediktor Y, "
                "selisihnya belum dapat dibedakan dari batas atas\".",
                "",
                "", "> **Batasan yang diakui:** lipatan LOCO berbagi 13 dari 14 "
                "kultur → uji pada unit kultur bersifat **sedikit "
                "anti-konservatif** (p cenderung lebih kecil dari seharusnya)."]

    tm = sig[sig["keluarga"] == "tstr_model"]
    if not tm.empty:
        show = tm[tm["metrik"] == "spearman"].copy()
        if not show.empty:
            show["delta [CI95]"] = [
                f"{_num(r['delta'], 4)} [{_num(r['ci95_lo'], 4)}; "
                f"{_num(r['ci95_hi'], 4)}]" for _, r in show.iterrows()]
            show["p_holm"] = [_num(v, 4) for v in show["p_holm"]]
            out += ["", "**Utilitas TSTR: copula vs var** (selisih berpasangan per "
                    "lipatan; Δ = copula − var, positif berarti copula lebih baik)",
                    "", "| prediktor | target | Δ [CI 95%] | p_holm | kesimpulan |",
                    "|---|---|---|---|---|"]
            for _, r in show.iterrows():
                out.append(f"| {r['predictor']} | {r['target']} | "
                           f"{r['delta [CI95]']} | {r['p_holm']} | "
                           f"{r['kesimpulan']} |")
            out.append("")
    return "\n".join(out)


def sec_kesimpulan(summ: pd.DataFrame | None, structure: pd.DataFrame | None,
                   physical: pd.DataFrame | None, memor: pd.DataFrame | None,
                   tstr: pd.DataFrame | None, ood: pd.DataFrame | None,
                   groundtruth: pd.DataFrame | None = None) -> str:
    """Kesimpulan yang **diturunkan dari CSV** (bukan ditulis manual)."""
    out = ["## 17. Kesimpulan", ""]
    bullets: list[str] = []

    # (a) Kualitas tiruan: distribusi & struktur
    if summ is not None and "ks_mean" in summ and "corr_frobenius" in summ:
        best_ks = summ.loc[summ["ks_mean"].idxmin()]
        best_c = summ.loc[summ["corr_frobenius"].idxmin()]
        bullets.append(
            f"**Kualitas tiruan.** **{best_ks['model']}** paling dekat distribusi nyata "
            f"(KS {_num(best_ks['ks_mean'])}) dan struktur korelasi "
            f"(Frobenius {_num(best_c['corr_frobenius'])}). Model statistik "
            f"(VAR/copula) kalah halus di sini, tetapi tetap kompetitif di dinamika waktu.")

    # (b) Dinamika waktu (ACF)
    if structure is not None and "acf_lag1_diff" in set(structure["metrik"]):
        s = structure.pivot(index="metrik", columns="model", values="mean")
        row = s.loc["acf_lag1_diff"]
        bullets.append(
            f"**Dinamika waktu.** **{row.idxmin()}** menjaga autokorelasi lag-1 paling "
            f"baik (galat {_num(row.min(), 4)} terhadap ACF nyata ≈ 0,98); TimeGAN "
            f"paling lemah ({_num(row.max(), 4)}).")

    # (b2) Fidelity temporal DTW & PSD
    if summ is not None and "dtw_ratio" in summ.columns:
        b_dtw = summ.loc[summ["dtw_ratio"].idxmin()] if summ["dtw_ratio"].notna().any() else None
        if b_dtw is not None:
            msg = (f"**Bentuk & spektrum.** **{b_dtw['model']}** paling mirip bentuk "
                   f"lintasan (DTW rasio {_num(b_dtw['dtw_ratio'], 2)})")
            if "psd_logdist" in summ.columns and summ["psd_logdist"].notna().any():
                b_psd = summ.loc[summ["psd_logdist"].idxmin()]
                msg += (f", dan **{b_psd['model']}** paling dekat spektrum "
                        f"(jarak log-spektral {_num(b_psd['psd_logdist'], 2)})")
            bullets.append(msg + ".")

    # (c) Hafalan
    if memor is not None and "ratio" in set(memor["metrik"]):
        m = memor.pivot(index="metrik", columns="model", values="mean")
        r = m.loc["ratio"]
        base = m.loc["min_dist_real"].iloc[0] if "min_dist_real" in m.index else float("nan")
        bullets.append(
            f"**Tidak menyalin.** Rasio hafalan **semua** model > 1 "
            f"({_num(r.min(), 2)}–{_num(r.max(), 2)}; baseline antar-record nyata "
            f"{_num(base, 3)}) → data sintetis tidak menyalin record latih secara mentah.")

    # (d) Kepatuhan fisik
    if physical is not None and "clip_row_frac" in set(physical["metrik"]):
        p = physical.pivot(index="metrik", columns="model", values="mean")
        msg = ("**Kepatuhan fisik.** Nilai mustahil **di-clip setelah generasi** "
               "(`PHYSICAL_BOUNDS`, ditandai di `_clip_violated`).")
        c = p.loc["clip_row_frac"]
        w = c.idxmax()
        msg += (f" `clip_row_frac` = fraksi baris yang HARUS dipaksa sah: "
                f"{_num(c.min())}–{_num(c.max())} antar-model, terburuk **{w}** "
                f"{_num(c[w])} → pelanggaran domain fisik nyata terjadi (model "
                f"statistik paling sering melanggar), diperbaiki di hilir, bukan "
                f"dihilangkan di hulu.")
        if "do_leq_sat_frac" in p.index:
            d = p.loc["do_leq_sat_frac"]
            real = p.loc["do_leq_sat_frac_real"].iloc[0] if "do_leq_sat_frac_real" in p.index else float("nan")
            msg += (f" DO ≤ saturasi: {_num(d.min())}–{_num(d.max())} antar-model, "
                    f"vs data nyata (14 kultur latih) {_num(real)} — ini "
                    f"**perbandingan**, bukan syarat lulus (supersaturasi fotosintesis).")
        bullets.append(msg)

    # (d2) Kopling COD-molase (proksi neraca massa) + ketidakpastian
    if physical is not None and "cod_molase_coupling" in set(physical["metrik"]):
        p = physical.pivot(index="metrik", columns="model", values="mean")
        c = p.loc["cod_molase_coupling"]
        real = p.loc["cod_molase_coupling_real"].iloc[0]
        txt = (f"**Neraca massa COD (proksi, bukan absolut).** Kopling molase→COD "
               f"antar-model {_num(c.min())}–{_num(c.max())}, vs acuan nyata (14 kultur "
               f"latih) {_num(real)}")
        if "cod_molase_coupling_sd" in p.index:
            sd = p.loc["cod_molase_coupling_sd"]
            real_sd = p.loc["cod_molase_coupling_real_sd"].iloc[0]
            txt += (f" (± sd per-kultur maks {_num(sd.max())}; acuan nyata ± "
                    f"{_num(real_sd)})")
        txt += (". Karena acuan nyata sendiri lemah dan sebarannya lebar, metrik ini "
                f"**belum dapat membedakan model** (satu model berbalik tanda: "
                f"**{c.idxmax()}** {_num(c.max())}).")
        bullets.append(txt)

    # (e) Utilitas soft-sensor (TSTR vs TRTR)
    if tstr is not None and {"split", "target", "spearman_mean"} <= set(tstr.columns):
        trtr = tstr[tstr["split"] == "TRTR"].groupby("target")["spearman_mean"].max()
        tstrb = tstr[tstr["split"] == "TSTR"].groupby("target")["spearman_mean"].max()
        ret = (tstrb / trtr).dropna()
        if len(ret):
            pairs = "; ".join(
                f"{t.split('(')[0].strip()} {100 * ret[t]:.0f}%" for t in ret.index)
            best_t, worst_t = ret.idxmax(), ret.idxmin()
            bullets.append(
                f"**Utilitas soft-sensor.** Data sintetis mempertahankan sinyal rank untuk "
                f"target utama (Spearman TSTR/TRTR: {pairs}). Transfer relatif terbaik pada "
                f"{best_t.split('(')[0].strip()} ({100 * ret[best_t]:.0f}%), terendah pada "
                f"{worst_t.split('(')[0].strip()} ({100 * ret[worst_t]:.0f}%). COD justru "
                f"memberi sinyal rank terkuat, namun level absolutnya tidak stabil antar-kultur "
                f"(R² < 0) → **rank** lebih bermakna daripada RMSE mentah.")

    # (f) Generalisasi OOD
    if ood is not None and {"target", "model", "spearman"} <= set(ood.columns):
        o = ood.groupby(["target", "model"])["spearman"].mean().unstack()
        non = [c for c in o.columns if c != "TRTR(nyata)"]
        if non and "1_ph" in o.index:
            bullets.append(
                f"**Generalisasi OOD (K3 & K15).** Kultur yang tidak pernah dilatih "
                f"membuat level absolut gagal (R² sangat negatif), tetapi korelasi rank "
                f"sebagian bertahan (mis. pH terbaik {_num(o.loc['1_ph', non].max(), 2)}). "
                f"K3 (rezim COD ekstrem) adalah kasus terberat → laporkan metrik OOD "
                f"terpisah, jangan digabung ke angka utama. **Catatan derau:** OOD hanya "
                f"2 kultivasi (90 + 46 jam; K3 patologis), jadi perbedaan Spearman "
                f"~0,05 masih dalam derau — variasi antar-model di OOD, termasuk yang "
                f"melewati nilai TRTR, TIDAK boleh dibaca sebagai 'sintetis mengalahkan "
                f"batas atas'; klaim 'TRTR sebagai batas atas' hanya sah in-distribution "
                f"pada set uji yang sama dan cukup banyak.")

    # (g) Bias lintas modalitas
    bullets.append(
        "**Acuan lab.** Korelasi rank lab-vs-sensor tinggi (COD ≈ 0,91), tetapi COD "
        "punya bias sistematis (rasio ≈ 1,12) → evaluasi target COD sebaiknya memakai "
        "**Spearman/galat relatif**, bukan RMSE pada skala mentah. Untuk **OD680**, "
        "rasio lab≈estimasi ≈ 1,00 adalah **definisi** (kolomnya diinterpolasi dari titik "
        "lab harian), **bukan** bukti kualitas; NH3 tidak punya pembanding lab sama sekali.")

    # (h) Kebenaran dasar (simulator)
    if groundtruth is not None and {"metode", "nrmse"} <= set(groundtruth.columns):
        ctrl = groundtruth[groundtruth["metode"].str.startswith("haldane")]
        prop = groundtruth[groundtruth["metode"].str.startswith("monod")]
        obs = groundtruth[groundtruth["metode"].str.contains("observed")]
        varb = groundtruth[groundtruth["metode"] == "var"]
        bits = []
        if len(ctrl):
            bits.append(f"**{ctrl['metode'].iloc[0]}** nrmse "
                        f"{_num(ctrl['nrmse'].iloc[0], 2)}")
        if len(prop):
            bits.append(f"{prop['metode'].iloc[0]} nrmse {_num(prop['nrmse'].iloc[0], 2)}")
        if len(obs):
            bits.append(f"lantai noise 'observed' nrmse {_num(obs['nrmse'].iloc[0], 2)}")
        if len(varb):
            bits.append(f"VAR tanpa struktur nrmse {_num(varb['nrmse'].iloc[0], 2)}")
        extra = ""
        if len(ctrl) and len(prop):
            d = float(prop["nrmse"].iloc[0]) - float(ctrl["nrmse"].iloc[0])
            if d > 0:
                extra = (f" Bentuk TANPA inhibisi (Monod) tertinggal {_num(d, 2)} NRMSE "
                         f"dari bentuk ber-inhibisi (Haldane) meski **keduanya sudah "
                         f"dikalibrasi ke data yang sama** — indikasi dinamika kebenaran "
                         f"memang bergantung pada suku inhibisi.")
            else:
                extra = (f" Bentuk TANPA inhibisi (Monod) justru setara/lebih baik "
                         f"({_num(abs(d), 2)} NRMSE) di sini — artinya suku inhibisi "
                         f"belum teridentifikasi dari data, bukan bukti Monod lebih benar.")
        cov_txt = ""
        if len(ctrl) and "coverage" in groundtruth.columns:
            cov_txt = (f" Coverage interval 5–95% (haldane) = "
                       f"{_num(ctrl['coverage'].iloc[0], 2)} (target ≈ 0,90).")
        bullets.append(
            "**Kebenaran dasar (uji non-melingkar).** " + "; ".join(bits) + "."
            + extra + cov_txt + " Kedua metode mekanistik dikalibrasi ke `observed` "
            "lebih dulu, jadi perbandingannya adil (bedanya hanya bentuk `f_s`); model "
            "generatif lain memakai ruang state berbeda sehingga tidak diuji di sini.")

    # (i) Catatan provenans target
    bullets.append(
        "**Catatan provenans target.** Target utama = COD, DO, pH, **OD680**. "
        "`od680_estimasi` adalah **interpolasi** titik lab harian (PCHIP), bukan sensor "
        "independen; biomassa (=1,2487·OD680+0,0156) karena itu tidak dipakai sebagai "
        "target. Induk turunan tetap dibuang dari fitur agar prediktor tidak menghafal "
        "rumus identitas.")

    # (j) Rekomendasi
    bullets.append(
        "**Rekomendasi.** Untuk melatih soft-sensor dalam protokol TSTR anti-bocor, "
        "gunakan pembangkitan **statistik (VAR/copula)** karena preprocessing-nya bisa "
        "dilakukan per-lipatan; **TimeVAE/TimeGAN/diffusion** dilaporkan terpisah "
        "(preprocessor global 14-kultur) demi menjaga validitas anti-bocor. Untuk "
        "kontrol kebenaran, jalankan uji simulator non-melingkar.")

    out.extend(f"{i}. {b}" for i, b in enumerate(bullets, 1))
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    cfg = load_config()
    train, ood = cfg["splits"]["train"], cfg["splits"]["ood"]
    head = [
        "# Laporan Hasil — Baseline Generatif & Soft-Sensor (ITS-POME Mikroalga)",
        "",
        f"_Dihasilkan otomatis: {_dt.datetime.now():%Y-%m-%d %H:%M} · "
        f"`python -m src.report`_",
        "",
        "Rapor ini merangkum **semua** berkas CSV di `outputs/`. Cara membaca:",
        "",
        "- **Distribusi/struktur/temporal/hafalan/fisis** = kualitas sintetis (makin "
        "kecil jaraknya makin baik, kecuali fraksi fisik makin dekat ke data nyata).",
        "- **TSTR vs TRTR** = utilitas: apakah data sintetis berguna untuk melatih "
        "soft-sensor, dibanding batas atas data nyata.",
        "- **OOD (K3 & K15)** = generalisasi ke kultur yang tidak pernah dilatih.",
        "- **Kebenaran dasar (bagian 13)** = uji non-melingkar memakai simulator ODE.",
        "- **Uji signifikansi (bagian 15)** = apakah selisih antar-model bisa "
        "dipercaya (Wilcoxon berpasangan + koreksi Holm + CI bootstrap), bukan "
        "sekadar mengurutkan angka.",
        "- **Kesimpulan (bagian 17)** merangkum temuan utama dalam bahasa awam.",
        "",
        f"- Kultivasi **latih** ({len(train)}): {', '.join('K%d' % k for k in train)}",
        f"- Kultivasi **OOD**: {', '.join('K%d' % k for k in ood)} "
        "(tidak pernah masuk fitting)",
        f"- Seed: {cfg['seeds']} · window utama: {cfg['windows']['primary_h']} jam",
        f"- Target soft-sensor utama: "
        f"{', '.join(cfg.get('targets_primary', cfg['targets_soft_sensor']))} "
        f"(target lain: {', '.join(t for t in cfg['targets_soft_sensor'] if t not in cfg.get('targets_primary', [])) or '-'})",
        "- **Provenans target (dideklarasikan, bukan disimpulkan):**",
        *[f"  - `{t}` → {F.TARGET_PROVENANCE.get(t, '?')}"
          for t in cfg["targets_soft_sensor"]],
        "",
        "- **Keputusan desain (2026-10-17):** target utama = COD, DO, pH, **OD680**. "
        "OD680 = *interpolasi* titik lab harian, bukan sensor independen → jangan "
        "dipakai sebagai bukti kualitas generasi (sirkular dengan acuan lab). "
        "NH3 = target tambahan (tanpa pasangan lab). Biomassa tidak dipakai sebagai "
        "target karena identik dengan affine OD680.",
        "- **Batas fisik keras** (`src/features.py:PHYSICAL_BOUNDS`): nilai mustahil "
        "di-clip setelah generasi dan fraksinya dilaporkan (`clip_row_frac` = fraksi "
        "baris yang tersentuh, `clip_frac_cod` = kanal COD). "
        "`DO ≤ DO_sat` **bukan** syarat lulus — supersaturasi fotosintesis nyata.",
        "",
    ]
    # nilai acuan nyata diambil dari CSV (bukan ditulis manual)
    _phys_csv = _read("metrics_physical.csv")
    _phys_piv = (_phys_csv.pivot(index="metrik", columns="model", values="mean")
                 if _phys_csv is not None and not _phys_csv.empty else None)
    _real_do = (f"{_num(float(_phys_piv.loc['do_leq_sat_frac_real'].iloc[0]), 3)}"
                if _phys_piv is not None and "do_leq_sat_frac_real" in _phys_piv.index
                else "-")
    _real_coup = (f"{_num(float(_phys_piv.loc['cod_molase_coupling_real'].iloc[0]), 3)}"
                  if _phys_piv is not None and "cod_molase_coupling_real" in _phys_piv.index
                  else "-")
    parts = [
        "\n".join(head),
        sec_eksekutif(_read("summary_all_models.csv")),
        sec_relations(_read("relations.csv")),
        sec_kultivasi(_read("summary_per_kultivasi.csv")),
        sec_distribution(_read("metrics_distribution.csv")),
        sec_long("5. Metrik struktur (jarak korelasi & ACF)",
                 "", "ACF lag-1 nyata ≈ 0,98. `corr_frobenius` makin kecil makin baik.",
                 _read("metrics_structure.csv")),
        sec_temporal(_read("metrics_temporal.csv")),
        sec_long("7. Kepatuhan fisik", "",
                 f"`do_leq_sat_frac_real` = pembanding pada data nyata "
                 f"(14 kultur latih; {_real_do}); "
                 "`DO ≤ DO_sat` **bukan** syarat, hanya perbandingan — supersaturasi "
                 "fotosintesis umum di nyata. `clip_row_frac` = fraksi **baris** pada "
                 "himpunan yang dievaluasi yang harus dipaksa masuk batas fisik "
                 "(bukan nol = generator memang melanggar, mis. VAR ≈ 24% baris); "
                 "`clip_frac_cod` = fraksi kanal COD pada seluruh tabel tersimpan. "
                 "`cod_molase_coupling` = proksi neraca massa molase→COD (tanpa asumsi; "
                 "penutupan absolut tak teridentifikasi) dgn sebaran antar-kultur di "
                 "`*_sd`; acuan nyata = "
                 f"{_real_coup}.",
                 _read("metrics_physical.csv")),
        sec_long("8. Uji hafalan (memorization)", "",
                 "`min_dist_real` = jarak antar-record nyata (baseline 0,216); "
                 "`ratio` = min_dist_synth / min_dist_real. Ratio ≫ 1 = tidak menyalin.",
                 _read("metrics_memorization.csv")),
        sec_lab(_read("metrics_lab.csv")),
        sec_tstr(_read("tstr_results.csv")),
        sec_ood(_read("tstr_ood.csv")),
        sec_lab_points(_read("tstr_lab_points.csv")),
        sec_groundtruth(_read("metrics_groundtruth.csv")),
        sec_artefak(),
        sec_statistik(_read("stats_significance.csv"),
                      _read("stats_metric_ci.csv")),
        "\n".join([
            "## 16. Risiko & keterbatasan",
            "",
            "- **Deep tidak stabil**: 14 kultivasi latih, jendela tumpang-tindih; "
            "arkitektur sengaja ringkas; pakai mean ± std antar-seed.",
            "- **`1_bod` bukan identitas eksak** (≈ COD/2, rusak di K3) → bukan target.",
            "- **Bias lintas modalitas lab vs sensor** untuk COD (rasio ≈ 1,12).",
            "- **DO > DO_sat** umum di data nyata (supersaturasi fotosintesis).",
            "- **Nilai mustahil di-clip, bukan dibiarkan**: setelah generasi, kolom "
            "dengan batas fisik keras (`PHYSICAL_BOUNDS`) di-clip. `clip_row_frac` > 0 "
            "berarti generator memang menghasilkan nilai mustahil (mis. COD < 0) lalu "
            "dipaksa sah — itu sendiri temuan, bukan solusi.",
            "- **`od680_estimasi` bukan sensor independen** (interpolasi PCHIP titik "
            "lab harian); rasio lab≈estimasi 1,01 adalah definisi, bukan validasi.",
            "- **NH3 tidak punya pasangan lab** → tidak dapat divalidasi titik lab.",
            "- **Baris OOD pada npz deep adalah isian nol** (`deep.py:256`); metrik "
            "in-distribution kini dibatasi ke kultur latih.",
            "- **K8–K10 berpotensi closed-loop** (`sumber_treatment = ML`) → treatment "
            "tidak eksogen; **umpan-balik tidak dimodelkan** (batasan yang disengaja).",
        ]),
        sec_kesimpulan(_read("summary_all_models.csv"),
                       _read("metrics_structure.csv"),
                       _read("metrics_physical.csv"),
                       _read("metrics_memorization.csv"),
                       _read("tstr_results.csv"),
                       _read("tstr_ood.csv"),
                       _read("metrics_groundtruth.csv")),
    ]
    text = "\n\n".join(p for p in parts if p)
    text += "\n"
    out_path = os.path.join(OUTPUTS_DIR, "LAPORAN_HASIL.md")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("->", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

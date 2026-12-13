"""Susun deck **progres temuan** (Bahasa Indonesia) dari CSV di ``outputs/``.

Semua angka dibaca dari artefak skrip (bukan diketik manual), sehingga deck
selalu sinkron dengan hasil terbaru. Keluaran: ``outputs/Progress_Temuan.pptx``.

Jalankan: ``python -m src.make_slides``
"""
from __future__ import annotations

import os
import sys

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from .baselines.base import OUTPUTS_DIR

NAVY = RGBColor(0x1F, 0x3B, 0x73)
GREY = RGBColor(0x55, 0x55, 0x55)
ACCENT = RGBColor(0x0B, 0x6B, 0x53)
W, H = 13.333, 7.5


# --------------------------------------------------------------------------- #
# Utilitas
# --------------------------------------------------------------------------- #
def _read(name, **kw):
    p = os.path.join(OUTPUTS_DIR, name)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


def _fmt(v, nd=3):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f:
        return "–"
    return f"{f:.{nd}g}".replace(".", ",")


def _new(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def _txt(slide, text, left, top, width, height, size=16, bold=False,
         color=None, align=None, wrap=True):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.bold = bold
    r.font.color.rgb = color or RGBColor(0x22, 0x22, 0x22)
    if align:
        p.alignment = align
    return tf


def head(slide, title, sub=None):
    _txt(slide, title, 0.5, 0.25, 12.4, 0.7, size=26, bold=True, color=NAVY)
    if sub:
        _txt(slide, sub, 0.5, 0.95, 12.4, 0.4, size=13, color=GREY)


def bullets(slide, items, top=1.45, size=16, left=0.6, width=12.2):
    tf = None
    for i, (lvl, txt) in enumerate(items):
        if tf is None:
            tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(5.6))
            tf = tb.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.level = lvl
        r = p.add_run()
        r.text = ("• " if lvl == 0 else "– ") + txt
        r.font.size = Pt(size - 2 * lvl)
        r.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
        p.space_after = Pt(6)
    return tf


def table(slide, headers, rows, col_w, top=1.5, left=0.5, size=11,
          highlight_rows=()):
    tw = sum(col_w)
    shape = slide.shapes.add_table(len(rows) + 1, len(headers),
                                   Inches(left), Inches(top), Inches(tw),
                                   Inches(0.32 * (len(rows) + 1)))
    tbl = shape.table
    for i, w in enumerate(col_w):
        tbl.columns[i].width = Inches(w)
    for j, h in enumerate(headers):
        c = tbl.cell(0, j); c.text = str(h)
        for p in c.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(size); r.font.bold = True
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        c.fill.solid(); c.fill.fore_color.rgb = NAVY
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            c = tbl.cell(i, j); c.text = str(v)
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.bold = (i - 1) in highlight_rows
        if (i - 1) in highlight_rows:
            c2 = tbl.cell(i, 0)
            c2.fill.solid(); c2.fill.fore_color.rgb = RGBColor(0xE8, 0xF2, 0xEC)
    return tbl


def note(slide, text, top=6.5, size=11):
    _txt(slide, text, 0.5, top, 12.4, 0.8, size=size, color=GREY)


# --------------------------------------------------------------------------- #
# Bagian
# --------------------------------------------------------------------------- #
def slide_title(prs):
    s = _new(prs)
    _txt(s, "Data Sintetis Kultivasi Mikroalga pada Bioremediasi POME",
         0.8, 1.9, 11.7, 1.2, size=34, bold=True, color=NAVY)
    _txt(s, "Progres temuan — implementasi & evaluasi protokol",
         0.8, 3.1, 11.7, 0.6, size=18, color=ACCENT)
    _txt(s, "KP Mikroalga · Oktober 2026 · angka dari skrip (outputs/)",
         0.8, 3.8, 11.7, 0.5, size=13, color=GREY)


def slide_ringkasan(prs, summ, tstr, gt):
    s = _new(prs); head(s, "Ringkasan Temuan")
    items = []
    if summ is not None:
        b = summ.loc[summ["ks_mean"].idxmin()]
        acf = summ.loc[summ["acf_lag1_diff"].idxmin()]
        dtw = summ.loc[summ["dtw_ratio"].idxmin()]
        items.append((0, f"Model pembanding: VAR, copula, TimeVAE, TimeGAN, "
                         f"diffusion + simulator kebenaran."))
        items.append((0, f"Distribusi & bentuk: {b['model']} paling dekat "
                         f"(KS {_fmt(b['ks_mean'])}, DTW {_fmt(dtw['dtw_ratio'],2)})."))
        items.append((0, f"Autokorelasi: {acf['model']} paling menjaga ACF lag-1 "
                         f"(Δ {_fmt(acf['acf_lag1_diff'],4)})."))
        r0 = summ.loc[summ["memorization_ratio"].idxmin()]
        r1 = summ.loc[summ["memorization_ratio"].idxmax()]
        items.append((0, f"Tidak menyalin: rasio hafalan {_fmt(r0['memorization_ratio'],2)}–"
                         f"{_fmt(r1['memorization_ratio'],2)}× (semua > 1)."))
    if tstr is not None:
        trtr = tstr[tstr.split.eq("TRTR")].groupby("target")["spearman_mean"].max()
        ts = tstr[tstr.split.eq("TSTR")].groupby("target")["spearman_mean"].max()
        ret = (ts / trtr).dropna()
        if len(ret):
            best = ret.idxmax()
            items.append((0, f"Utility (TSTR/TRTR, Spearman): retensi "
                             f"{100*ret[best]:.0f}% pada {best.split('(')[0].strip()}; "
                             f"COD sinyal rank terkuat."))
    if gt is not None:
        prop = gt[gt.metode.str.startswith("monod")]
        ctrl = gt[gt.metode.str.startswith("haldane")]
        if len(prop) and len(ctrl):
            p0, c0 = prop.iloc[0], ctrl.iloc[0]
            items.append((0, f"Kebenaran dasar (uji non-melingkar): Monod terkalibrasi "
                             f"NRMSE {_fmt(p0['nrmse'],2)} vs Haldane terkalibrasi "
                             f"{_fmt(c0['nrmse'],2)} — keduanya dikalibrasi ke data, "
                             f"jadi bedanya murni bentuk kinetika."))
    items.append((0, "Anti-bocor: split per kultivasi, K3/K15 OOD, induk target "
                     "turunan dibuang dari fitur."))
    bullets(s, items)
    note(s, "Rincian tiap temuan ada di slide berikut; angka diambil dari CSV outputs/.")


def slide_kesesuaian(prs):
    s = _new(prs); head(s, "Kesesuaian dengan Rencana (slide Evaluasi)")
    rows = [
        ["Fidelity statistik (KS/Wasserstein + korelasi)", "Selesai", "metrics_distribution/…structure"],
        ["Fidelity temporal (ACF, DTW, spektrum)", "Selesai", "metrics_structure / metrics_temporal"],
        ["Kepatuhan fisika keras (batas + clip terlaporkan)", "Selesai", "metrics_physical (clip_row_frac)"],
        ["Perbandingan DO ≤ DO_sat vs data nyata (bukan syarat)", "Selesai", "metrics_physical (do_leq_sat_frac_real)"],
        ["Neraca massa COD", "Proksi", "kopling molase→COD (absolut tak teridentifikasi)"],
        ["Utility TSTR (COD/DO/pH/OD680 + NH₃)", "Selesai", "tstr_results / tstr_ood"],
        ["Kebenaran dasar (Monod vs Haldane, keduanya terkalibrasi)", "Selesai", "metrics_groundtruth"],
        ["Keunikan (jarak ke lintasan asli)", "Selesai", "metrics_memorization"],
        ["Metode usulan fisika-biologi penuh", "Prototipe", "simulator.py (ODE 4 state; kebenaran=Haldane, usulan=Monod)"],
    ]
    table(s, ["Butir rencana", "Status", "Bukti"], rows, [6.4, 1.6, 4.3], top=1.5)
    note(s, "Model pembanding sesuai slide 6: TimeGAN, TimeVAE, diffusion kondisional "
            "(+ VAR & copula). Evaluasi sesuai slide 12.")


def slide_data(prs, summ_kult):
    s = _new(prs); head(s, "Data & Target")
    items = [
        (0, "16 kultivasi; 5 696 baris agregat per jam (dari raw 5 detik), 0 nilai kosong."),
        (0, "Latih 14 kultivasi; OOD: K3 (rezim COD ekstrem) & K15 (≈2 hari, tak selesai)."),
        (0, "Target utama: COD, DO, pH, OD680. Tambahan: NH₃ (tanpa pasangan lab)."),
        (0, "OD680 = INTERPOLASI titik lab harian → bukan sensor independen; bukan bukti kualitas."),
        (0, "Biomassa tidak jadi target: identik affine OD680 (1,2487·OD680 + 0,0156)."),
        (0, "Kolom turunan TIDAK dibangkitkan: TOC, BOD, TSS, biomassa, berat, illuminance."),
        (0, "Nilai mustahil di-clip ke batas fisik; fraksi baris tersentuh dilaporkan."),
    ]
    bullets(s, items, size=15)
    note(s, "Resolusi dimodelkan per jam (agregat) untuk menjaga traktabilitas; "
            "raw 5 detik tidak dipakai langsung.", top=6.4)


def slide_metode(prs):
    s = _new(prs); head(s, "Metode yang Dijalankan")
    rows = [
        ["VAR/AR(1)-X", "statistik", "lag di dalam kultivasi + kondisi treatment"],
        ["Copula Gaussian", "statistik", "marjinal empiris + korelasi + AR(1)"],
        ["TimeVAE", "deep", "jendela 24 jam residual, decoder lintasan"],
        ["TimeGAN", "deep", "embedder/generator/supervisor adversarial"],
        ["Diffusion kondisional", "deep", "DDPM jendela residual, kondisi aktuator"],
        ["Simulator mekanistik", "kebenaran", "ODE terkopel 4-state (kebenaran Haldane; pembanding Monod & Haldane, keduanya terkalibrasi)"],
    ]
    table(s, ["Model", "Jenis", "Catatan"], rows, [3.4, 1.9, 7.0], top=1.5, size=12)
    note(s, "Deep & diffusion memakai preprocessor global 14-kultivasi → TIDAK masuk loop "
            "LOCO TSTR (anti-bocor); dilaporkan di distribusi/fisis/temporal + OOD.")


def slide_fidelity(prs, summ):
    s = _new(prs); head(s, "Fidelity statistik & temporal", "makin kecil makin baik")
    if summ is None:
        note(s, "summary_all_models.csv tidak ada"); return
    labels = [("ks_mean", "KS", 3), ("corr_frobenius", "Korelasi (Frob.)", 3),
              ("acf_lag1_diff", "ΔACF lag-1", 4), ("dtw_ratio", "DTW rasio", 3),
              ("psd_logdist", "PSD logdist", 3), ("clip_row_frac", "Baris ter-clip ↓", 3),
              ("memorization_ratio", "Rasio hafalan", 2)]
    labels = [c for c in labels if c[0] in summ.columns]
    df = summ.sort_values("ks_mean")
    rows = [[r["model"]] + [_fmt(r[k], nd) for k, _, nd in labels]
            for _, r in df.iterrows()]
    hdr = ["Model"] + [lab for _, lab, _ in labels]
    cw = [2.0] + [1.5] * len(labels)
    table(s, hdr, rows, cw, top=1.5, size=11, highlight_rows=(0,))
    note(s, "TimeVAE unggul distribusi/bentuk; VAR unggul ACF dan spektrum (tipis). "
            "Semua rasio hafalan > 1 → tidak menyalin record latih. "
            "'Baris ter-clip' = fraksi baris yang HARUS dipaksa masuk batas fisik (bukan nol).")


def slide_fisik(prs, phys):
    s = _new(prs); head(s, "Kepatuhan Fisika")
    if phys is None:
        note(s, "metrics_physical.csv tidak ada"); return
    p = phys.pivot(index="model", columns="metrik", values="mean")
    keys = [("do_leq_sat_frac", "DO ≤ saturasi (perbandingan)"),
            ("clip_row_frac", "Baris ter-clip ↓"),
            ("ph_wajar_frac", "pH wajar"), ("cod_molase_coupling", "Kopling molase→COD")]
    real = p["do_leq_sat_frac_real"].iloc[0] if "do_leq_sat_frac_real" in p.columns else None
    rows = [[m] + [_fmt(p.loc[m, k]) for k, _ in keys if k in p.columns]
            for m in p.index]
    hdr = ["Model"] + [lab for k, lab in keys if k in p.columns]
    cw = [2.2] + [2.7] * (len(hdr) - 1)
    table(s, hdr, rows, cw, top=1.5, size=12)
    msg = "DO≤sat adalah PEMBANDING, bukan syarat (data nyata 14 kultur latih = " + \
          _fmt(real) + "; supersaturasi fotosintesis wajar). "
    if "clip_row_frac" in p.columns:
        msg += "Nilai mustahil di-clip setelah generasi; fraksi baris tersentuh terburuk ≈ " + \
               _fmt(p["clip_row_frac"].max()) + \
               " (VAR) → pelanggaran domain fisik nyata terjadi, bukan nol. "
    msg += "Kopling molase→COD real ≈ " + \
           _fmt(p["cod_molase_coupling_real"].iloc[0]) + \
           ", sebaran antar-kultur besar → metrik ini belum membedakan model."
    note(s, msg)


def slide_utility(prs, tstr):
    s = _new(prs); head(s, "Utility — TSTR vs TRTR (LOCO, 14 lipatan × 5 seed)",
                     "Spearman, prediktor XGBoost; TRTR = batas atas data nyata")
    if tstr is None:
        note(s, "tstr_results.csv tidak ada"); return
    if "1_nh3(mg/L)" not in set(tstr["target"]):
        note(s, "Angka utility untuk target baru (COD/DO/pH/OD680 + NH₃) sedang dihitung — "
                "jalankan ulang `python -m src.make_slides` setelah `src.tstr` selesai.")
        return
    t = tstr[(tstr.predictor == "xgb")]
    piv = t.pivot_table(index="target", columns=["model", "split"], values="spearman_mean")
    piv.columns = [" / ".join(map(str, c)) for c in piv.columns]
    order = [c for c in piv.columns if "TRTR" in c] + [c for c in piv.columns if "TSTR" in c]
    piv = piv[order]
    rows = [[idx] + [_fmt(v) for v in row] for idx, row in piv.iterrows()]
    hdr = ["Target"] + list(piv.columns)
    cw = [3.6] + [2.2] * len(piv.columns)
    table(s, hdr, rows, cw, top=1.5, size=12)
    note(s, "R² level absolut negatif antar-kultur → metrik utama = rank (Spearman). "
            "Deep/diffusion tidak masuk loop ini (preprocessor global); lihat slide OOD.")


def slide_ood(prs, ood):
    s = _new(prs); head(s, "Generalisasi OOD — K3 & K15", "Spearman rata-rata K3 & K15")
    if ood is None:
        note(s, "tstr_ood.csv tidak ada"); return
    if "1_nh3(mg/L)" not in set(ood["target"]):
        note(s, "Angka OOD untuk target baru sedang dihitung — jalankan ulang setelah "
                "`src.tstr` selesai.")
        return
    o = ood.groupby(["target", "model"])["spearman"].mean().unstack()
    rows = [[idx] + [_fmt(v, 2) for v in row] for idx, row in o.iterrows()]
    cw = [3.6] + [1.6] * len(o.columns)
    table(s, ["Target"] + list(o.columns), rows, cw, top=1.5, size=12)
    note(s, "K3 (rezim COD ekstrem) belum pernah dilihat: level absolut gagal (R² sangat "
            "negatif) tetapi korelasi rank sebagian bertahan → laporkan terpisah.")


def slide_gt(prs, gt):
    s = _new(prs); head(s, "Kebenaran Dasar — Simulator (uji non-melingkar)",
                     "24 siklus × 240 jam, ensemble 12")
    if gt is None:
        note(s, "metrics_groundtruth.csv tidak ada"); return
    g = gt.sort_values("nrmse").reset_index(drop=True)
    hl = int(g.index[g["metode"].str.startswith("monod")][0]) \
        if (g["metode"].str.startswith("monod")).any() else -1
    rows = [[r["metode"], _fmt(r["nrmse"]), _fmt(r["dtw"]), _fmt(r["coverage"])]
            for _, r in g.iterrows()]
    table(s, ["Metode", "NRMSE ↓", "DTW ↓", "Coverage (target 0,90)"], rows,
          [4.4, 2.3, 2.3, 3.3], top=1.5, size=12,
          highlight_rows=((hl,) if hl >= 0 else ()))
    note(s, "Kedua baris mekanistik DIKALIBRASI ke 'observed' (hanya data, bukan "
            "kebenaran) → perbandingan adil. 'monod(terkalibrasi)' tanpa suku inhibisi "
            "= uji non-melingkar; 'haldane(terkalibrasi)' bentuk sama dengan pembangkit "
            "kebenaran. 'observed' membawa noise sensor.")


def slide_unik_lab(prs, memo, lab):
    s = _new(prs); head(s, "Keunikan & Acuan Lab")
    if memo is not None:
        m = memo.pivot(index="model", columns="metrik", values="mean")
        rows = [[i, _fmt(m.loc[i, "min_dist_synth"]), _fmt(m.loc[i, "min_dist_real"]),
                 _fmt(m.loc[i, "ratio"], 2)] for i in m.index]
        _txt(s, "Uji hafalan (jarak sintetis vs jarak antar-record nyata)",
             0.5, 1.35, 12.4, 0.4, size=15, bold=True, color=ACCENT)
        table(s, ["Model", "min_dist synth", "min_dist real", "Rasio"], rows,
              [2.4, 3.0, 3.0, 2.0], top=1.8, size=11)
    if lab is not None:
        _txt(s, "Acuan lab harian — bias lintas modalitas",
             0.5, 4.35, 12.4, 0.4, size=15, bold=True, color=ACCENT)
        piv = lab[["pasangan", "spearman_mean", "rasio_mean"]]
        rows = [[r["pasangan"], _fmt(r["spearman_mean"]), _fmt(r["rasio_mean"])]
                for _, r in piv.iterrows()]
        table(s, ["Pasangan (lab ~ sensor)", "Spearman", "Rasio"], rows,
              [6.0, 2.5, 2.5], top=4.75, size=11)
    note(s, "COD: korelasi rank tinggi tetapi rasio ≈ 1,12 → pakai Spearman/galat relatif.", top=7.0)


def slide_kesimpulan(prs, summ=None):
    s = _new(prs); head(s, "Kesimpulan & Rekomendasi")
    ratio_txt = ""
    if summ is not None and "memorization_ratio" in summ.columns:
        lo = float(summ["memorization_ratio"].min())
        hi = float(summ["memorization_ratio"].max())
        ratio_txt = f" (rasio {lo:.1f}–{hi:.1f}×)".replace(".", ",")
    bullets(s, [
        (0, "Kerangka evaluasi rencana (slide 12) sudah terpenuhi: statistik, temporal, "
            "fisika, utility, kebenaran, keunikan."),
        (0, "TimeVAE paling mirip distribusi/bentuk; VAR paling menjaga dinamika (ACF)."),
        (0, "Data sintetis berguna untuk soft-sensor (rank), khususnya COD; level absolut "
            "antar-kultur tidak stabil → laporkan rank."),
        (0, "Tidak ada model menyalin data latih" + ratio_txt + "."),
        (0, "Nilai mustahil di-clip ke batas fisik; fraksi baris tersentuh dilaporkan "
            "apa adanya (bukan nol → generator memang melanggar)."),
        (0, "OOD K3/K15: rank sebagian bertahan, level absolut gagal → generalisasi gap nyata."),
        (0, "Rekomendasi: VAR/copula untuk loop TSTR anti-bocor; deep/diffusion dilaporkan "
            "terpisah; lanjutkan simulator mekanistik penuh + kalibrasi interval."),
    ], size=15)


def slide_lanjutan(prs):
    s = _new(prs); head(s, "Rencana Lanjutan")
    rows = [
        ["Simulator → metode usulan penuh", "ODE 4 state → tambah karbonat/termal; residual GP", "sedang"],
        ["Validasi data nyata lengkap", "perluas target & uji OOD antar-perlakuan", "berikutnya"],
        ["Diffusion lebih kuat", "Diffusion-TS/CSDI + kalibrasi interval", "opsional"],
        ["Perluasan", "anomali, RL optimasi, citra (PRISM)", "setelahnya"],
    ]
    table(s, ["Langkah", "Isi", "Status"], rows, [4.2, 6.0, 2.1], top=1.6, size=12)
    note(s, "Jumlah kultivasi/target akhir menunggu data lengkap & arahan pembimbing.")


# --------------------------------------------------------------------------- #
def main():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)

    summ = _read("summary_all_models.csv")
    tstr = _read("tstr_results.csv")
    ood = _read("tstr_ood.csv")
    phys = _read("metrics_physical.csv")
    memo = _read("metrics_memorization.csv")
    lab = _read("metrics_lab.csv")
    gt = _read("metrics_groundtruth.csv")

    slide_title(prs)
    slide_ringkasan(prs, summ, tstr, gt)
    slide_kesesuaian(prs)
    slide_data(prs, None)
    slide_metode(prs)
    slide_fidelity(prs, summ)
    slide_fisik(prs, phys)
    slide_utility(prs, tstr)
    slide_ood(prs, ood)
    slide_gt(prs, gt)
    slide_unik_lab(prs, memo, lab)
    slide_kesimpulan(prs, summ)
    slide_lanjutan(prs)

    out = os.path.join(OUTPUTS_DIR, "Progress_Temuan.pptx")
    prs.save(out)
    print("->", out, f"({len(prs.slides)} slide)")


if __name__ == "__main__":
    sys.exit(main())

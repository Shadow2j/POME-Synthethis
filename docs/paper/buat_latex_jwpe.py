"""Generator LaTeX Elsevier (elsarticle-num) untuk naskah & suplemen JWPE (19 Des 2026).

Mengimpor seluruh teks, angka CSV, tabel, gambar, dan daftar pustaka langsung dari
``buat_paper_jwpe_2026-12-13.py`` agar 100% sinkron dengan versi Word.

Keluaran siap unggah ke Overleaf / Editorial Manager di ``docs/paper/jwpe_latex/``:
  - JWPE_Manuscript.tex
  - JWPE_Supplementary.tex
  - Figure_1.png .. Figure_4.png, Figure_S1.png
  - elsarticle-num.bst

Jalankan (dari docs/paper/):
    python buat_latex_jwpe.py
"""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "jwpe_latex")


def _load_jwpe():
    spec = importlib.util.spec_from_file_location("jwpe_src", os.path.join(HERE, "buat_paper_jwpe_2026-12-13.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["jwpe_src"] = mod
    spec.loader.exec_module(mod)
    return mod


# Konversi karakter Unicode umum -> LaTeX aman (pdflatex + utf8)
UNI_MAP = [
    ("−", r"$-$"),
    ("–", "--"),
    ("—", "---"),
    ("≤", r"$\le$"),
    ("≥", r"$\ge$"),
    ("±", r"$\pm$"),
    ("×", r"$\times$"),
    ("·", r"$\cdot$"),
    ("≈", r"$\approx$"),
    ("→", r"$\rightarrow$"),
    ("↓", r"$\downarrow$"),
    ("↑", r"$\uparrow$"),
    ("∉", r"$\notin$"),
    ("∝", r"$\propto$"),
    ("°", r"$^\circ$"),
    ("μ", r"$\mu$"),
    ("µ", r"$\mu$"),
    ("Δ", r"$\Delta$"),
    ("α", r"$\alpha$"),
    ("φ", r"$\varphi$"),
    ("₀", r"$_0$"),
    ("₁", r"$_1$"),
    ("₂", r"$_2$"),
    ("₃", r"$_3$"),
    ("₅", r"$_5$"),
    ("₆", r"$_6$"),
    ("₇", r"$_7$"),
    ("₈", r"$_8$"),
    ("₉", r"$_9$"),
    ("⁻¹", r"$^{-1}$"),
    ("⁻", r"$^-$"),
    ("²", r"$^2$"),
    ("ᵃ", r"$^a$"),
    ("“", "``"),
    ("”", "''"),
    ("‘", "`"),
    ("’", "'"),
]


def esc(text: str) -> str:
    """Escape karakter khusus LaTeX lalu konversi simbol Unicode ke perintah LaTeX."""
    s = str(text)
    s = s.replace("\\", r"\textbackslash{}")
    for ch, rep in [("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                    ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(ch, rep)
    for u, rep in UNI_MAP:
        s = s.replace(u, rep)
    # Rapikan pola umum seperti O$_2$, NH$_3$, NaHCO$_3$, R$^2$, COD$_0$, OD$_6$$_8$$_0$
    s = s.replace(r"$_6$$_8$$_0$", r"$_{680}$")
    s = s.replace(r"K\_s", r"$K_s$")
    s = s.replace(r"K\_S", r"$K_S$")
    return s


EQ_LATEX = {
    "(1)": r"\frac{dX}{dt} = (\mu - k_d)X, \quad \mu = \mu_{\max}\, f_I(I_{\mathrm{avg}})\, f_T(T)\, \frac{N}{K_N + N}\, \frac{K_{iA}}{K_{iA} + \varphi N}\, \exp\!\big(\tanh(\mathrm{NN})\big)",
    "(2)": r"\frac{dS}{dt} = -r_S, \quad r_S = k_S\, \frac{S}{K_S + S}\, \frac{O}{K_O + O}",
    "(3)": r"\frac{dN}{dt} = -Y_N \mu X - k_{\mathrm{strip}} \varphi N",
    "(4)": r"\frac{dO}{dt} = Y_O \mu X - k_r X - Y_{OS} r_S + \left(k_{La0} + k_{La,a}\frac{Q}{Q_{\mathrm{ref}}}\right)(O_{\mathrm{sat}} - O)",
    "(5)": r"\frac{dX}{dt} = \left(\frac{\mu_{\max} S}{K_s + S} - k_d\right) X, \quad \frac{dS}{dt} = -\frac{\mu_{\max}}{Y}\frac{S}{K_s + S} X, \quad \mathrm{COD} = S + f\,\mathrm{COD}_0",
    "(6)": r"\mathrm{COD}(t) = \mathrm{COD}_0 \left[f + (1 - f)\exp(-k t)\right]",
}


def format_citations(text: str, ref_keys: set[str], order: dict[str, int]) -> str:
    """Ubah [k1, k2] menjadi \\cite{k1,k2} sebelum esc() dijalankan."""
    tokens = {}

    def repl(m):
        ks = [x.strip() for x in m.group(1).split(",")]
        if not all(k in ref_keys for k in ks):
            return m.group(0)
        for k in ks:
            order.setdefault(k, len(order) + 1)
        tok = f"CITEPLACEHOLDER{len(tokens)}END"
        tokens[tok] = r"\cite{" + ",".join(ks) + "}"
        return tok

    tmp = re.sub(r"\[([a-z0-9, ]+)\]", repl, text)
    out = esc(tmp)
    for tok, cmd in tokens.items():
        out = out.replace(tok, cmd)
    return out


def render_table(cap: str, head: list[str], rows: list[list], note: str, label: str, twocol: bool = False) -> str:
    """Render tabel LaTeX bergaya Elsevier (booktabs + resizebox agar tidak meluber)."""
    cap_clean = re.sub(r"^Table\s+S?\d+\.\s*", "", cap)
    ncols = len(head)
    colspec = "l" + "l" * (ncols - 1)
    env = "table*" if twocol else "table"
    lines = [
        r"\begin{" + env + r"}[t]",
        r"\centering",
        r"\caption{" + esc(cap_clean) + r"}",
        r"\label{" + label + r"}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + colspec + r"}",
        r"\toprule",
        " & ".join(r"\textbf{" + esc(h) + "}" for h in head) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(esc(v) for v in r) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{2pt}",
        r"\begin{flushleft}\footnotesize " + esc(note) + r"\end{flushleft}",
        r"\end{" + env + r"}",
    ]
    return "\n".join(lines)


def render_figure(fig_file: str, cap: str, label: str, twocol: bool = False) -> str:
    cap_clean = re.sub(r"^Fig\.\s+S?\d+\.\s*", "", cap)
    env = "figure*" if twocol else "figure"
    w = r"0.92\textwidth" if twocol else r"0.95\textwidth"
    return "\n".join([
        r"\begin{" + env + r"}[t]",
        r"\centering",
        r"\includegraphics[width=" + w + r"]{" + fig_file + r"}",
        r"\caption{" + esc(cap_clean) + r"}",
        r"\label{" + label + r"}",
        r"\end{" + env + r"}",
    ])


def build_manuscript(J, twocol: bool = False) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    T = J.tabel()
    F = J.figures()
    ref_keys = set(J.REF.keys())
    order: dict[str, int] = {}

    # Salin gambar utama (Figure_1..5.png) & elsarticle-num.bst
    main_figs = [k for k in ["F0", "F1", "F2", "F3", "F4"] if k in F]
    fig_map = {k: f"Figure_{i}.png" for i, k in enumerate(main_figs, 1)}
    for k, fn in fig_map.items():
        shutil.copyfile(F[k][0], os.path.join(OUT_DIR, fn))
    shutil.copyfile(F["F5"][0], os.path.join(OUT_DIR, "Figure_S1.png"))
    bst = os.path.join(HERE, "elsarticle", "elsarticle-num.bst")
    if os.path.exists(bst):
        shutil.copyfile(bst, os.path.join(OUT_DIR, "elsarticle-num.bst"))

    EQ_2COL = {
        "(1)": (r"\begin{aligned}"
                r"\frac{dX}{dt} &= (\mu - k_d)X, \\"
                r"\mu &= \mu_{\max}\, f_I(I_{\mathrm{avg}})\, f_T(T)\, \frac{N}{K_N + N}"
                r"\, \frac{K_{iA}}{K_{iA} + \varphi N}\, \exp\!\big(\tanh(\mathrm{NN})\big)"
                r"\end{aligned}"),
        "(2)": (r"\begin{aligned}"
                r"\frac{dS}{dt} &= -r_S, \quad "
                r"r_S = k_S\, \frac{S}{K_S + S}\, \frac{O}{K_O + O}"
                r"\end{aligned}"),
        "(4)": (r"\begin{aligned}"
                r"\frac{dO}{dt} &= Y_O \mu X - k_r X - Y_{OS} r_S \\"
                r"&\quad + \left(k_{La0} + k_{La,a}\frac{Q}{Q_{\mathrm{ref}}}\right)(O_{\mathrm{sat}} - O)"
                r"\end{aligned}"),
        "(5)": (r"\begin{aligned}"
                r"\frac{dX}{dt} &= \left(\frac{\mu_{\max} S}{K_s + S} - k_d\right) X, \quad "
                r"\frac{dS}{dt} = -\frac{\mu_{\max}}{Y}\frac{S}{K_s + S} X, \\"
                r"\mathrm{COD} &= S + f\,\mathrm{COD}_0"
                r"\end{aligned}"),
    }

    body: list[str] = []
    in_bullets = False

    for kind, raw in J.BAGIAN:
        if kind != "B" and in_bullets:
            body.append(r"\end{itemize}")
            in_bullets = False

        if kind == "H1":
            title = re.sub(r"^\d+\.\s*", "", J.isi(raw))
            body.append(r"\section{" + esc(title) + r"}")
        elif kind == "H2":
            title = re.sub(r"^\d+\.\d+\.\s*", "", J.isi(raw))
            body.append(r"\subsection{" + esc(title) + r"}")
        elif kind == "H3":
            title = re.sub(r"^\d+\.\d+\.\d+\.\s*", "", J.isi(raw))
            body.append(r"\subsubsection{" + esc(title) + r"}")
        elif kind == "P":
            body.append(format_citations(J.isi(raw), ref_keys, order) + "\n")
        elif kind == "B":
            if not in_bullets:
                body.append(r"\begin{itemize}")
                in_bullets = True
            txt = re.sub(r"^\(\d+\)\s*", "", J.isi(raw))
            body.append(r"\item " + format_citations(txt, ref_keys, order))
        elif kind == "EQ":
            m = re.search(r"\((\d+)\)\s*$", raw)
            eq_tag = f"({m.group(1)})" if m else ""
            if twocol and eq_tag in EQ_2COL:
                body.append("\\begin{equation}\n" + EQ_2COL[eq_tag] + f"\n\\label{{eq:{m.group(1)}}}\n\\end{{equation}}")
            elif eq_tag in EQ_LATEX:
                body.append("\\begin{equation}\n" + EQ_LATEX[eq_tag] + f"\n\\label{{eq:{m.group(1)}}}\n\\end{{equation}}")
            else:
                body.append("\\begin{equation}\n" + esc(raw) + "\n\\end{equation}")
        elif kind == "TAB":
            if raw in J.KE_SUPLEMEN:
                continue
            cap, head, rows, note = T[raw]
            body.append(render_table(J.nomor_ulang(cap), head, rows, J.nomor_ulang(note), f"tab:{raw.lower()}", twocol=twocol))
        elif kind == "FIG":
            if raw == "F5":
                continue
            _, cap = F[raw]
            body.append(render_figure(fig_map[raw], J.nomor_ulang(cap), f"fig:{raw.lower()}", twocol=twocol))

    if in_bullets:
        body.append(r"\end{itemize}")

    # Deklarasi (CRediT, competing interest, data availability, AI, funding)
    for jud, tx in J.DEKLARASI:
        body.append(r"\section*{" + esc(jud) + r"}")
        body.append(esc(tx) + "\n")

    # Daftar pustaka bernomor sesuai urutan kemunculan (elsarticle-num)
    bib_lines = ([r"{\footnotesize\raggedright", r"\begin{thebibliography}{99}"] if twocol
                 else [r"\begin{thebibliography}{99}"])
    for k, _ in sorted(order.items(), key=lambda x: x[1]):
        bib_lines.append(r"\bibitem{" + k + "} " + esc(J.REF[k]))
    bib_lines.append(r"\end{thebibliography}")
    if twocol:
        bib_lines.append(r"}")

    hl_lines = "\n".join(r"\item " + esc(J.isi(h)) for h in J.HIGHLIGHTS)
    kw_line = r" \sep ".join(esc(k) for k in J.KATA_KUNCI)

    if twocol:
        # Gaya terbitan JWPE Elsevier (5p, times, twocolumn) + blok ARTICLE INFO | ABSTRACT seperti contoh PDF
        kw_stack = r" \\ ".join(esc(k) for k in J.KATA_KUNCI)
        docclass = r"\documentclass[final,5p,times,twocolumn]{elsarticle}"
        pkgs = [
            r"\usepackage[utf8]{inputenc}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage{amsmath,amssymb}",
            r"\usepackage{booktabs}",
            r"\usepackage{graphicx}",
            r"\usepackage{xcolor}",
            r"\usepackage{caption}",
            r"\captionsetup{font=small,labelfont=bf,labelsep=newline,justification=raggedright,singlelinecheck=false}",
            r"\usepackage[colorlinks=true,citecolor=blue!65!black,linkcolor=blue!65!black,urlcolor=blue!65!black]{hyperref}",
            r"\biboptions{sort&compress}",
        ]
        front_extra = [
            r"\begin{abstract}",
            r"\noindent",
            r"\begin{minipage}[t]{0.26\textwidth}",
            r"\vspace{0pt}\footnotesize",
            r"\textbf{\textsc{Article Info}}\\[4pt]",
            r"\rule{\linewidth}{0.4pt}\\[4pt]",
            r"\textit{Keywords:}\\[2pt]",
            kw_stack,
            r"\end{minipage}\hfill",
            r"\begin{minipage}[t]{0.70\textwidth}",
            r"\vspace{0pt}\small",
            esc(J.isi(J.ABSTRAK)),
            r"\end{minipage}",
            r"\end{abstract}",
        ]
        after_front = r""
        out_name = "JWPE_Manuscript_5p_2col.tex"
    else:
        docclass = r"\documentclass[preprint,review,12pt]{elsarticle}"
        pkgs = [
            r"\usepackage[utf8]{inputenc}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage{amsmath,amssymb}",
            r"\usepackage{booktabs}",
            r"\usepackage{graphicx}",
            r"\usepackage{lineno}",
            r"\usepackage[hidelinks]{hyperref}",
            r"\biboptions{sort&compress}",
        ]
        front_extra = [
            r"\begin{abstract}",
            esc(J.isi(J.ABSTRAK)),
            r"\end{abstract}",
            r"",
            r"\begin{highlights}",
            hl_lines,
            r"\end{highlights}",
            r"",
            r"\begin{keyword}",
            kw_line,
            r"\end{keyword}",
        ]
        after_front = r"\linenumbers"
        out_name = "JWPE_Manuscript.tex"

    tex = "\n".join([
        docclass,
        r"",
        *pkgs,
        r"",
        r"\journal{Journal of Water Process Engineering}",
        r"",
        r"\begin{document}",
        r"",
        r"\begin{frontmatter}",
        r"",
        r"\title{" + esc(J.JUDUL) + r"}",
        r"",
        r"\author[its]{Raymond Julius Pardosi\corref{cor1}}",
        r"\cortext[cor1]{Corresponding author. E-mail address: [corresponding e-mail to be agreed]}",
        r"% Add co-authors here as agreed",
        r"\affiliation[its]{organization={Department of Informatics, Institut Teknologi Sepuluh Nopember},",
        r"                  city={Surabaya},",
        r"                  postcode={60111},",
        r"                  country={Indonesia}}",
        r"",
        *front_extra,
        r"",
        r"\end{frontmatter}",
        r"",
        after_front,
        r"",
        "\n\n".join(body),
        r"",
        "\n".join(bib_lines),
        r"",
        r"\end{document}",
        "",
    ])

    out_tex = os.path.join(OUT_DIR, out_name)
    with open(out_tex, "w", encoding="utf-8") as fh:
        fh.write(tex)
    print(f"-> {out_tex} ({len(order)} referensi dikutip)")


def build_supplementary(J) -> None:
    root_gb = os.path.join(HERE, "..", "..", "generative_baseline")
    if root_gb not in sys.path:
        sys.path.insert(0, root_gb)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    from src.hybrid_ode import PARAMS  # noqa: E402
    import numpy as np  # noqa: E402

    sumber = {"mu_max": "data (95th pct OD680 rate + k_d)", "k_d": "data (median negative OD680 rate)",
              "k_S": "data (first-order COD rate × K_S)", "K_S": "data (> 95th pct COD)", "kLa_a": "data (DO response to "
              "aerator)", "kLa0": "screening run", "T_min": "fixed (CTMI)", "T_opt": "fixed (CTMI)", "T_max": "fixed (CTMI)",
              "X_max": "above max. training OD680"}
    unit = {"mu_max": "h⁻¹", "I_opt": "lux", "k_par": "–", "T_min": "°C", "T_opt": "°C", "T_max": "°C", "K_N": "mg N/L",
            "K_iA": "mg NH₃-N/L", "k_d": "h⁻¹", "Y_N": "mg N/L per AU", "Y_O": "mg O₂/L per AU", "k_r": "mg O₂/L/h per AU",
            "k_S": "mg/L/h", "K_S": "mg/L", "K_O": "mg/L", "Y_OS": "g O₂/g COD", "k_amm": "g N/g COD", "kLa0": "h⁻¹",
            "kLa_a": "h⁻¹", "k_strip": "h⁻¹", "X_max": "AU"}
    rows1 = [[k, unit.get(k, ""), f"{v[0]:g}", f"{v[1]:g}–{v[2]:g}" if v[1] != v[2] else "fixed",
              sumber.get(k, "assumed (literature-order guess)")] for k, v in PARAMS.items() if k != "X_max"]
    rows2 = [["Copula + First-Order TimeVAE ensemble (50/50)",
              "Gaussian copula and First-Order TimeVAE trained and sampled independently per LOCO fold; synthetic samples pooled 50/50 (total size = 1 generator)",
              "Inherited from each component"],
             ["First-Order TimeVAE", "First-order COD trend (Eq. 6) + conditional TimeVAE residual; W = 96, hidden 64, latent 8, "
              "200 epochs, training stride 8, latent scale 0.3, Hann blending (stride 48), 1-day residual block resampling",
              "Row filter (negative, pH ∉ [6, 10.5]); run filter (COD rising)"],
             ["Ablation (no trend)", "As above with median regime trend for COD", "Same"],
             ["Ablation (no resampling)", "First-Order TimeVAE without residual block resampling (seed 0)", "Same"],
             ["VAR", "VAR(2), ridge, exogenous actions and run day; detrended robust-scaled data", "Clip to training range"],
             ["Gaussian copula", "Empirical marginals, Gaussian copula, AR(1) on normal scores", "Clip to training range"],
             ["Plain TimeVAE", "W = 96, stride 24, latent scale 0.1, conditioned on window-mean actions", "Clip to training range"],
             ["TimeGAN", "W = 96, stride 24", "Clip to training range"],
             ["Diffusion", "Conditional DDPM, 100 steps, 80 epochs, W = 96, stride 24", "Clip to training range"]]
    rows3 = [[f"K{int(r.kultur)}", f"{r.durasi_hari:.1f}", f"{r.jam_lampu_ekuiv_penuh:.0f}", f"{r.jam_aerasi:.0f}",
              f"{r.g_cod_tersisih:.2f}", f"{r.jam_lampu_per_g_cod:.0f}", f"{r.jam_aerasi_per_g_cod:.0f}"]
             for r in J.ops.sort_values("kultur").itertuples()]
    pp = J.csv(J.O, "kepatuhan_pola_dosis_2026-11-29_v2_pembanding_5rep_Per_pola.csv")
    pn = J.csv(J.O, "kepatuhan_pola_dosis_2026-11-29_v2_Per_pola.csv"); pn = pn[pn.versi == "nyata_bootstrap"]
    rows4 = []
    for _, q in pn.sort_values(["pola_nyata", "fitur"]).iterrows():
        sel = pp[(pp.fitur == q.fitur) & (pp.kejadian == q.kejadian)].set_index("versi").akurasi_pct
        rows4.append([f"{q.fitur.upper()} after {q.kejadian} ({'effect' if q.pola_nyata == 'ada efek' else 'none'})",
                      f"{q.akurasi_pct:.0f}"] + [f"{sel.get(k, np.nan):.0f}" for k in
                                                 ["monodk", "v5k5", "var", "copula", "timevae_polos", "timegan", "difusi"]])
    nm_m = {"linear": "Linear / logistic", "ridge": "Ridge", "bayes": "Bayesian ridge / Gaussian NB",
            "xgboost": "XGBoost", "lightgbm": "LightGBM", "tebakan_patokan": "Zero or median guess"}
    nm_t = {"nahco3": "NaHCO₃ dose", "alga": "Algae dose", "molase": "Molasses dose", "sesi": "Any dose (session)",
            "aerasi_mati": "Aeration off", "lampu_mati": "Lamp off", "aerasi": "Aeration (L/s)", "lampu": "Lamp PWM (%)"}
    urut_m = ["linear", "ridge", "bayes", "xgboost", "lightgbm"]
    nm_r = {"linear": "Linear", "ridge": "Ridge", "bayes": "Bayesian ridge", "xgboost": "XGBoost",
            "lightgbm": "LightGBM", "tebakan_patokan": "Zero or median guess"}
    kl = J.TP[J.TP.tugas == "klasifikasi"].set_index(["target", "model", "generator"])
    rows8 = []
    for t in ["nahco3", "alga", "molase", "sesi", "aerasi_mati", "lampu_mati"]:
        rows8.append([nm_t[t], f"{kl.loc[(t, urut_m[0], 'nyata')].median_prevalensi_uji * 100:.1f}"] +
                     [f"{kl.loc[(t, m, 'nyata')].median_auc:.2f} / {kl.loc[(t, m, 'campur_copula')].median_auc:.2f} / {kl.loc[(t, m, 'monodk')].median_auc:.2f}"
                      for m in urut_m])
    rg = J.TP[J.TP.tugas == "regresi"].set_index(["target", "model", "generator"])
    rows9 = []
    for t in ["nahco3", "alga", "molase", "aerasi", "lampu"]:
        for m in urut_m + ["tebakan_patokan"]:
            a, b, c = rg.loc[(t, m, "nyata")], rg.loc[(t, m, "campur_copula")], rg.loc[(t, m, "monodk")]
            rows9.append([nm_t.get(t, t).replace(" dose", " volume (mL)"), nm_r[m],
                          f"{a.median_rmse:.3g} / {b.median_rmse:.3g} / {c.median_rmse:.3g}",
                          f"{a.median_mae:.3g} / {b.median_mae:.3g} / {c.median_mae:.3g}",
                          f"{a.median_r2:.2f} / {b.median_r2:.2f} / {c.median_r2:.2f}",
                          f"{a.median_mape:.0f} / {b.median_mape:.0f} / {c.median_mape:.0f}"])

    T = J.tabel()
    tabs = [
        ("Table S1. Hybrid ODE parameters (Eqs. 1–4): initial value, bounds and source.",
         ["Parameter", "Unit", "Initial", "Bounds", "Source"], rows1,
         "Parameters are trained in log space through a sigmoid between the bounds. 'Assumed' values have no "
         "identifiable signal in the data and are reported for reproducibility only."),
        ("Table S2. Generator settings.", ["Generator", "Configuration", "Post-processing"], rows2,
         "All generators retrained per LOCO fold (13 training runs) for seeds 0–4; 3 synthetic runs per training run."),
        ("Table S3. Operating intensity per run.", ["Run", "Duration (d)", "Lamp full-power h", "Aeration h",
                                                    "COD removed (g)", "Lamp h/g COD", "Aeration h/g COD"], rows3,
         "COD removed = 2.5 L × (COD₀ − COD_min). Energy = hours × rated power (ratings not recorded)."),
        ("Table S4. Agreement (%) with 10 post-dose patterns of the real data (5 LOCO replicates).",
         ["Pattern", "Real (bootstrap)", "First-Order TimeVAE", "Ablation", "VAR", "Copula", "Plain TimeVAE", "TimeGAN",
          "Diffusion"], rows4,
         "Reported for completeness only. The reference patterns come from a descriptive analysis without placebo "
         "matching that the event study does not confirm, and the 100% agreement of First-Order TimeVAE on 'COD after any dose "
         "(none)' holds by construction, because its COD trend has no dose term."),
    ] + [tuple(J.nomor_ulang(x) if isinstance(x, str) else x for x in T[k]) for k in J.KE_SUPLEMEN] + [
        ("Table S8. Treatment prediction from the sensors: median ROC-AUC over LOCO folds (seed 0), real data alone / "
         "Copula + First-Order TimeVAE ensemble / First-Order TimeVAE.", ["Target", "Positive bins (%)"] + [nm_m[m] for m in urut_m], rows8,
         "Input: 12 states 1 h before to 6 h after the 15-min bin, without action columns. Five standard models with "
         "default settings; the first name is the regressor, the second the classifier counterpart. All augmented runs "
         "use seed 0 (1:1 ratio). 0.5 = chance. Summary across all eight generators is in Table 4 (main text). PR-AUC is in the result files."),
        ("Table S9. Treatment prediction, continuous targets: median over LOCO folds (seed 0), real data alone / "
         "Copula + First-Order TimeVAE ensemble / First-Order TimeVAE.", ["Target", "Model", "RMSE", "MAE", "R²", "MAPE (%)"], rows9,
         "MSE = RMSE² and is in the result files. MAPE only on bins with a non-zero true value. The zero or median "
         "guess predicts no dose for volumes and the training median for aeration and lamp. Dose volumes come from the "
         "pump log, which does not match the laboratory sheets (Section 2.2). Summary across all eight generators is in Table 4 (main text)."),
    ]

    blocks = []
    for i, (cap, head, rows, note) in enumerate(tabs, 1):
        blocks.append(render_table(cap, head, rows, note, f"tab:s{i}"))
        blocks.append(r"\clearpage")

    _, cap5 = J.figures()["F5"]
    blocks.append(render_figure("Figure_S1.png", J.nomor_ulang(cap5), "fig:s1"))

    tex = "\n".join([
        r"\documentclass[preprint,12pt]{elsarticle}",
        r"",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{booktabs}",
        r"\usepackage{graphicx}",
        r"\usepackage[hidelinks]{hyperref}",
        r"",
        r"\renewcommand{\thetable}{S\arabic{table}}",
        r"\renewcommand{\thefigure}{S\arabic{figure}}",
        r"\journal{Journal of Water Process Engineering}",
        r"",
        r"\begin{document}",
        r"",
        r"\section*{Supplementary Material}",
        r"\noindent\textbf{" + esc(J.JUDUL) + r"}",
        r"\vspace{1em}",
        r"",
        "\n\n".join(blocks),
        r"",
        r"\end{document}",
        "",
    ])

    out_tex = os.path.join(OUT_DIR, "JWPE_Supplementary.tex")
    with open(out_tex, "w", encoding="utf-8") as fh:
        fh.write(tex)
    print(f"-> {out_tex} ({len(tabs)} tabel + 1 gambar)")


def main() -> int:
    J = _load_jwpe()
    build_manuscript(J, twocol=False)
    build_manuscript(J, twocol=True)
    build_supplementary(J)
    return 0


if __name__ == "__main__":
    sys.exit(main())

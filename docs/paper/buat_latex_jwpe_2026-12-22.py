"""LaTeX Elsevier (elsarticle, preprint 12pt, nomor baris) untuk naskah JWPE revisi 22 Des 2026.

Teks, angka, tabel, gambar dan pustaka diambil dari buat_paper_jwpe_2026-12-22.py.
Beda dengan buat_latex_jwpe.py (19 Des):
  - esc() sadar matematika: $...$ diteruskan apa adanya, *x* -> \\textit{x}, «x» -> ``x''
  - tabel tanpa resizebox: lebar kolom dari panjang isi, huruf \\footnotesize/\\scriptsize (>= 8 pt pada kelas 12pt),
    tabel lebar sebagai sidewaystable
  - \\raggedbottom dan \\needspace sebelum judul bagian (judul tidak jatuh di dasar halaman)
  - dua keluaran naskah: JWPE_Manuscript.tex (preprint 12pt, nomor baris) dan JWPE_Manuscript_5p_2col.tex\n    (gaya terbitan dua kolom seperti 5025241268_Raymond Julius Pardosi.pdf); highlights juga sebagai berkas terpisah

    python buat_latex_jwpe_2026-12-22.py [--pdf]
"""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "jwpe_latex_2026-12-22")

_spec = importlib.util.spec_from_file_location("jwpe_1222", os.path.join(HERE, "buat_paper_jwpe_2026-12-22.py"))
J = importlib.util.module_from_spec(_spec)
sys.modules["jwpe_1222"] = J
_spec.loader.exec_module(J)
B = J.B

UNI = [("−", "$-$"), ("–", "--"), ("≤", r"$\le$"), ("≥", r"$\ge$"), ("±", r"$\pm$"), ("×", r"$\times$"),
       ("·", r"$\cdot$"), ("≈", r"$\approx$"), ("→", r"$\rightarrow$"), ("∉", r"$\notin$"), ("∝", r"$\propto$"),
       ("°", r"$^\circ$"), ("μ", r"$\mu$"), ("µ", r"$\mu$"), ("Δ", r"$\Delta$"), ("α", r"$\alpha$"),
       ("φ", r"$\varphi$"), ("ä", r"\"a"), ("ö", r"\"o"), ("ü", r"\"u"), ("í", r"\'i"), ("é", r"\'e"), ("Ò", r"\`O"),
       ("⁻¹", "$^{-1}$"), ("⁻²", "$^{-2}$"), ("²⁺", "$^{2+}$"), ("⁺", "$^{+}$"), ("²", "$^2$"),
       ("₆₈₀", "$_{680}$"), ("₀", "$_0$"), ("₂", "$_2$"), ("₃", "$_3$"), ("₄", "$_4$"), ("₅", "$_5$"), ("“", "``"), ("”", "''"), ("‘", "`"), ("’", "'"), ("«", "``"), ("»", "''")]
MATH_UNI = [("−", "-"), ("–", "-"), ("×", r"\times "), ("≤", r"\le "), ("≥", r"\ge "), ("±", r"\pm "),
            ("⁻¹", "^{-1}"), ("²", "^2"), ("₆₈₀", "_{680}"), ("₀", "_0")]


def _esc_teks(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    for ch, rep in [("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                    ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(ch, rep)
    s = re.sub(r"\*([^*]+)\*", r"\\textit{\1}", s)
    for u, rep in UNI:
        s = s.replace(u, rep)
    return s


def esc(text: str) -> str:
    """Escape LaTeX di luar $...$; URL dibungkus \\url{}; matematika diteruskan."""
    out = []
    for bag in re.split(r"(\$[^$]*\$|https?://\S+?(?=[.,;)]?(?:\s|$)))", str(text)):
        if not bag:
            continue
        if bag.startswith("$") and bag.endswith("$") and len(bag) > 1:
            m = bag
            for u, rep in MATH_UNI:
                m = m.replace(u, rep)
            out.append(m)
        elif bag.startswith("http"):
            out.append(r"\url{" + bag + "}")
        else:
            out.append(_esc_teks(bag))
    return "".join(out)


def cite(text: str, order: dict) -> str:
    tok = {}

    def repl(m):
        ks = [x.strip() for x in m.group(1).split(",")]
        if not all(k in J.REF for k in ks):
            return m.group(0)
        for k in ks:
            order.setdefault(k, len(order) + 1)
        t = f"CITEPH{len(tok)}X"
        tok[t] = r"\cite{" + ",".join(ks) + "}"
        return t

    s = esc(re.sub(r"\[([a-z0-9, ]+)\]", repl, text))
    for t, c in tok.items():
        s = s.replace(t, c)
    return s


EQ = {
    "(1)": r"\begin{aligned}\frac{dX}{dt} &= (\mu - k_d)X, \\ \mu &= \mu_{\max}\, f_I(I_{\mathrm{avg}})\, f_T(T)\, "
           r"\frac{N}{K_N + N}\, \frac{K_{iA}}{K_{iA} + \varphi N}\, \exp\!\big(\tanh(\mathrm{NN})\big)\end{aligned}",
    "(2)": r"\frac{dS}{dt} = -r_S, \quad r_S = k_S\, \frac{S}{K_S + S}\, \frac{O}{K_O + O}",
    "(3)": r"\frac{dN}{dt} = -Y_N \mu X - k_{\mathrm{strip}} \varphi N",
    "(4)": r"\begin{aligned}\frac{dO}{dt} = {} & Y_O \mu X - k_r X - Y_{OS} r_S \\ & + \left(k_{La0} + "
           r"k_{La,a}\frac{Q}{Q_{\mathrm{ref}}}\right)(O_{\mathrm{sat}} - O)\end{aligned}",
    "(5)": r"\begin{aligned}\frac{dX}{dt} &= \left(\frac{\mu_{\max} S}{K_s + S} - k_d\right) X, \qquad \frac{dS}{dt} = "
           r"-\frac{\mu_{\max}}{Y}\frac{S}{K_s + S} X, \\ \mathrm{COD} &= S + f\,\mathrm{COD}_0\end{aligned}",
    "(6)": r"\mathrm{COD}(t) = \mathrm{COD}_0 \left[f + (1 - f)\exp(-k t)\right]",
}

# kolom sempit (dua kolom): pecah persamaan panjang menjadi beberapa baris
EQ_2KOL = {
    "(1)": (r"\begin{aligned}\frac{dX}{dt} &= (\mu - k_d)X, \\ \mu &= \mu_{\max}\, f_I(I_{\mathrm{avg}})\, f_T(T)\, "
            r"\frac{N}{K_N + N} \\ &\quad \times \frac{K_{iA}}{K_{iA} + \varphi N}\, \exp\!\big(\tanh(\mathrm{NN})\big)"
            r"\end{aligned}"),
    "(4)": (r"\begin{aligned}\frac{dO}{dt} = {} & Y_O \mu X - k_r X - Y_{OS} r_S \\ & + \left(k_{La0} + "
            r"k_{La,a}\frac{Q}{Q_{\mathrm{ref}}}\right)(O_{\mathrm{sat}} - O)\end{aligned}"),
    "(5)": (r"\begin{aligned}\frac{dX}{dt} &= \left(\frac{\mu_{\max} S}{K_s + S} - k_d\right) X, \\ \frac{dS}{dt} &= "
            r"-\frac{\mu_{\max}}{Y}\frac{S}{K_s + S} X, \\ \mathrm{COD} &= S + f\,\mathrm{COD}_0\end{aligned}"),
}


def _lebar(head, rows):
    """per kolom: (lebar minimum dalam em = kata terpanjang, bobot sisa = panjang rata-rata sel)."""
    out = []
    for j in range(len(head)):
        isi = [str(r[j]) for r in rows if j < len(r) and not all(str(x) == "" for x in r[1:])]
        kata = max([len(x) * 0.52 for s in isi for x in (s.split() or [""])] +
                   [len(x) * 0.60 for x in str(head[j]).split()] + [1.5])
        rata = sum(len(s) for s in isi) / max(len(isi), 1)
        out.append((kata + 0.3, max(rata - kata / 0.52, 0) + 1))
    return out


def tabel_tex(cap, head, rows, note, label, kecil=False, putar=None, dua=False):
    cap = re.sub(r"^Table\s+S?\d+\.\s*", "", cap)
    n = len(head)
    putar = (n >= 8) if putar is None else putar
    env = ("sidewaystable" if putar else "table") + ("*" if dua else "")
    size = r"\scriptsize" if (kecil or n >= 7) else r"\footnotesize"
    lb = _lebar(head, rows)
    em_min = sum(m for m, _ in lb)
    tot = sum(w for _, w in lb)
    sisa = r"\dimexpr\linewidth-" + f"{em_min:.2f}em-{2 * n}" + r"\tabcolsep\relax"
    spec = "".join(r">{\raggedright\arraybackslash}p{\dimexpr" + f"{m:.2f}em+{w / tot:.4f}" + sisa + r"\relax}"
                   for m, w in lb)
    L = [r"\begin{" + env + "}" + ("" if putar else "[tbp]"), r"\centering", size,
         r"\caption{" + esc(cap) + "}", r"\label{" + label + "}", r"\begin{tabular}{" + spec + "}", r"\toprule",
         " & ".join(r"\textbf{" + esc(h) + "}" for h in head) + r" \\", r"\midrule"]
    for r in rows:
        if r and all(str(x) == "" for x in r[1:]):       # baris judul kelompok
            L.append(r"\multicolumn{" + str(n) + r"}{l}{\textit{" + esc(r[0]) + r"}} \\")
        else:
            L.append(" & ".join(esc(v) for v in r) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip", r"\begin{minipage}{\linewidth}" + size + r" " +
          esc(note) + r"\end{minipage}", r"\end{" + env + "}"]
    return "\n".join(L)


def gambar_tex(fn, cap, label, lebar=r"\textwidth", dua=False):
    cap = re.sub(r"^Fig\.\s+S?\d+\.\s*", "", cap)
    env = "figure*" if dua else "figure"
    return "\n".join([r"\begin{" + env + "}[tbp]", r"\centering", r"\includegraphics[width=" + lebar + "]{" + fn + "}",
                      r"\caption{" + esc(cap) + "}", r"\label{" + label + "}", r"\end{" + env + "}"])


PRE = [r"\usepackage[utf8]{inputenc}", r"\usepackage[T1]{fontenc}", r"\usepackage{lmodern}",
       r"\usepackage{amsmath,amssymb}", r"\usepackage{booktabs,array,rotating}", r"\usepackage{graphicx}",
       r"\usepackage{needspace}", r"\usepackage{url}", r"\usepackage[hidelinks]{hyperref}", r"\biboptions{sort&compress}",
       r"\raggedbottom", r"\setlength{\emergencystretch}{3em}", r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.15}"]


def istilah(s: str) -> str:
    """seragamkan istilah di tabel/teks lama dari modul 12-13."""
    for a, b in [("Copula + First-Order TimeVAE ensemble", "Copula and first-order TimeVAE ensemble"),
                 ("Copula + First-Order TimeVAE", "Ensemble"), ("First-Order TimeVAE", "First-order TimeVAE"),
                 ("Treatment prediction", "Detection of operating inputs"), ("treatment prediction", "detection of "
                 "operating inputs"), ("Ablation (no trend)", "TimeVAE without kinetic trend"),
                 ("Seeds FO-TimeVAE higher", "Seeds with first-order TimeVAE higher"), ("FO-TimeVAE", "first-order TimeVAE"),
                 ("Ablation: no kinetic trend", "TimeVAE without kinetic trend"),
                 ("Ablation: no residual resampling", "First-order TimeVAE without residual resampling"), ("modelled", "modeled"),
                 ("labelled", "labeled"), ("Chlorella vulgaris", "*Chlorella vulgaris*")]:
        s = s.replace(a, b)
    return s


OPSI = {"T1": dict(kecil=True), "T2": dict(kecil=True, putar=True), "T3": dict(putar=True)}
# dua kolom: tabel melintang selebar halaman (table*); hanya T2 dan T4 yang tetap diputar
OPSI_2KOL = {"T1": dict(kecil=True), "T2": dict(kecil=True, putar=True), "T3": dict(kecil=True, putar=False),
             "T4": dict(kecil=True, putar=True), "T5": dict(kecil=True, putar=False), "T6": dict(kecil=True)}


def naskah(fmap, F, dua=False):
    """dua=True: gaya terbitan JWPE (final, 5p, times, dua kolom, blok ARTICLE INFO | ABSTRACT) seperti
    5025241268_Raymond Julius Pardosi.pdf; dua=False: preprint 12pt bernomor baris untuk submit."""
    T = J.tabel()
    order: dict = {}
    body = []
    for jenis, raw in J.BAGIAN:
        t = J.isi(raw)
        if jenis == "H1":
            body.append(r"\needspace{6\baselineskip}" + "\n" + r"\section{" + esc(re.sub(r"^\d+\.\s*", "", t)) + "}")
        elif jenis == "H2":
            body.append(r"\needspace{6\baselineskip}" + "\n" + r"\subsection{" + esc(re.sub(r"^\d+\.\d+\.\s*", "", t))
                        + "}")
        elif jenis == "P":
            body.append(cite(t, order) + "\n")
        elif jenis == "EQ":
            k = raw.strip("()")
            eq = EQ_2KOL.get(raw, EQ[raw]) if dua else EQ[raw]
            body.append("\\begin{equation}\n" + eq + f"\n\\label{{eq:{k}}}\n\\end{{equation}}")
        elif jenis == "TAB":
            if raw in T:
                cap, h, rows, note = T[raw]
                body.append(tabel_tex(cap, h, rows, note, "tab:" + raw.lower(), dua=dua,
                                      **(OPSI_2KOL if dua else OPSI).get(raw, {})))
        elif jenis == "FIG":
            body.append(gambar_tex(fmap[raw], F[raw][1], "fig:" + raw.lower(),
                                   lebar=r"0.92\textwidth" if dua else r"\textwidth", dua=dua))
    for jud, tx in J.DEKLARASI:
        body.append(r"\section*{" + esc(jud) + "}\n" + esc(tx) + "\n")
    # sitasi di catatan tabel/caption juga harus masuk daftar pustaka
    teks_semua = "\n".join(body)
    for k in re.findall(r"\[([a-z0-9, ]+)\]", teks_semua):
        for kk in [x.strip() for x in k.split(",")]:
            if kk in J.REF:
                order.setdefault(kk, len(order) + 1)
    teks_semua = re.sub(r"\[([a-z0-9, ]+)\]", lambda m: r"\cite{" + ",".join(x.strip() for x in m.group(1).split(","))
                        + "}" if all(x.strip() in J.REF for x in m.group(1).split(",")) else m.group(0), teks_semua)
    bib = [r"\begin{thebibliography}{99}"] + [r"\bibitem{" + k + "} " + esc(J.REF[k])
                                              for k, _ in sorted(order.items(), key=lambda x: x[1])] + [
        r"\end{thebibliography}"]
    hl = "\n".join(r"\item " + esc(J.isi(h)) for h in J.HIGHLIGHTS)
    kw = [esc(k) for k in J.KATA_KUNCI]
    abstrak = esc(J.isi(J.ABSTRAK))
    if dua:
        kelas = r"\documentclass[final,5p,times,twocolumn]{elsarticle}"
        pre = [x for x in PRE if "lmodern" not in x and "hyperref" not in x] + [
            r"\usepackage{xcolor}", r"\usepackage{caption}",
            r"\captionsetup{font=small,labelfont=bf,labelsep=newline,justification=raggedright,singlelinecheck=false}",
            r"\usepackage[colorlinks=true,citecolor=blue!65!black,linkcolor=blue!65!black,"
            r"urlcolor=blue!65!black]{hyperref}"]
        depan = [r"\begin{abstract}", r"\noindent", r"\begin{minipage}[t]{0.26\textwidth}", r"\vspace{0pt}\footnotesize",
                 r"\textbf{\textsc{Article Info}}\\[4pt]", r"\rule{\linewidth}{0.4pt}\\[4pt]",
                 r"\textit{Keywords:}\\[2pt]", r" \\ ".join(kw), r"\end{minipage}\hfill",
                 r"\begin{minipage}[t]{0.70\textwidth}", r"\vspace{0pt}\small", abstrak, r"\end{minipage}",
                 r"\end{abstract}"]
        sesudah = ""
        bib = [r"{\footnotesize\raggedright"] + bib + ["}"]
    else:
        kelas = r"\documentclass[preprint,review,12pt]{elsarticle}"
        pre = PRE + [r"\usepackage{lineno}"]
        depan = [r"\begin{abstract}", abstrak, r"\end{abstract}", r"\begin{highlights}", hl, r"\end{highlights}",
                 r"\begin{keyword}", r" \sep ".join(kw), r"\end{keyword}"]
        sesudah = r"\linenumbers"
    tex = "\n".join([
        kelas, *pre,
        r"\journal{Journal of Water Process Engineering}", r"\begin{document}", r"\begin{frontmatter}",
        r"\title{" + esc(J.JUDUL) + "}",
        r"\author[its]{Raymond Julius Pardosi\corref{cor1}}",
        r"\author[its]{Irfan Mirda}",
        r"\cortext[cor1]{Corresponding author. E-mail address: 5025241268@student.its.ac.id}",
        r"\affiliation[its]{organization={Department of Informatics, Institut Teknologi Sepuluh Nopember},"
        r" city={Surabaya}, postcode={60111}, country={Indonesia}}",
        *depan, r"\end{frontmatter}", sesudah, "", teks_semua, "", *bib, r"\end{document}", ""])
    return tex, order


def suplemen(F):
    root_gb = os.path.join(HERE, "..", "..", "generative_baseline")
    sys.path.insert(0, root_gb)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    from src.hybrid_ode import PARAMS
    import numpy as np

    sym = {"mu_max": r"$\mu_{\max}$", "I_opt": r"$I_{\mathrm{opt}}$", "k_par": r"$k_{\mathrm{par}}$",
           "T_min": r"$T_{\min}$", "T_opt": r"$T_{\mathrm{opt}}$", "T_max": r"$T_{\max}$", "K_N": "$K_N$",
           "K_iA": "$K_{iA}$", "k_d": "$k_d$", "Y_N": "$Y_N$", "Y_O": "$Y_O$", "k_r": "$k_r$", "k_S": "$k_S$",
           "K_S": "$K_S$", "K_O": "$K_O$", "Y_OS": "$Y_{OS}$", "k_amm": r"$k_{\mathrm{amm}}$", "kLa0": "$k_{La0}$",
           "kLa_a": "$k_{La,a}$", "k_strip": r"$k_{\mathrm{strip}}$"}
    sumber = {"mu_max": "data (95th percentile of the OD₆₈₀ rate plus $k_d$)", "k_d": "data (median negative OD₆₈₀ rate)",
              "k_S": "data (first-order COD rate times $K_S$)", "K_S": "data (above the 95th percentile of COD)",
              "kLa_a": "data (DO response to the aerator)", "kLa0": "screening run", "T_min": "fixed (CTMI)",
              "T_opt": "fixed (CTMI)", "T_max": "fixed (CTMI)"}
    unit = {"mu_max": "h⁻¹", "I_opt": "lux", "k_par": "–", "T_min": "°C", "T_opt": "°C", "T_max": "°C", "K_N": "mg N/L",
            "K_iA": "mg NH₃-N/L", "k_d": "h⁻¹", "Y_N": "mg N/L per AU", "Y_O": "mg O₂/L per AU", "k_r": "mg O₂/L/h per AU",
            "k_S": "mg/L/h", "K_S": "mg/L", "K_O": "mg/L", "Y_OS": "g O₂/g COD", "k_amm": "g N/g COD", "kLa0": "h⁻¹",
            "kLa_a": "h⁻¹", "k_strip": "h⁻¹"}
    rows1 = [[sym.get(k, k), unit.get(k, ""), f"{v[0]:g}", f"{v[1]:g}–{v[2]:g}" if v[1] != v[2] else "fixed",
              sumber.get(k, "assumed (order of magnitude from the literature)")]
             for k, v in PARAMS.items() if k != "X_max"]
    rows1 += [[a, b, "–", "–", c] for a, b, c in [
        ("$X$, $S$, $N$, $O$", "AU, mg/L", "States of Eqs. (1)–(4). Biomass as OD₆₈₀, COD, total ammonia nitrogen, DO"),
        (r"$f_I$, $I_{\mathrm{avg}}$", "–, lux", "Steele light function of the depth-averaged irradiance"),
        ("$f_T$", "–", "Cardinal temperature model with inflection (CTMI)"),
        (r"$\varphi$", "–", "Free-ammonia fraction of total ammonia [emerson]"),
        ("NN", "–", "4–16–16–1 feed-forward network of light, temperature, ammonia and pH, output layer initialized at zero"),
        (r"$Q$, $Q_{\mathrm{ref}}$", "L/s", "Aeration rate and its reference value"),
        (r"$O_{\mathrm{sat}}$", "mg/L", "DO saturation at the logged water temperature"),
        ("$\\mathrm{COD}_0$, $k$, $f$, $t$", "mg/L, d⁻¹, –, d", "Initial COD, first-order rate constant, inert fraction "
         "and time of Eq. (6)"),
        ("$K_s$, $Y$", "mg/L, AU per mg/L", "Half-saturation constant and yield of the Monod model, Eq. (5)"),
        (r"$\mathrm{COD}_{\min}$", "mg/L", "Lowest daily COD of a run"),
        ("$P_L$, $P_A$", "W", "Electrical ratings of the lamp and the aerator"),
    ]]
    rows2 = [["Copula and first-order TimeVAE ensemble", "Gaussian copula and first-order TimeVAE trained and sampled "
              "independently per LOCO fold, synthetic runs pooled in equal shares (total size equal to one generator)",
              "Inherited from each component"],
             ["First-order TimeVAE", "First-order COD trend (Eq. 6) plus conditional TimeVAE residual. Window 96 steps, "
              "64 hidden units, latent dimension 8, 200 epochs, training stride 8, latent scale 0.3, Hann blending "
              "(stride 48), resampling of 1-day residual blocks", "Row filter (negative values, pH outside 6.0–10.5) and "
              "run filter (COD rising)"],
             ["TimeVAE without kinetic trend", "As above with the median regime trend for COD", "Same"],
             ["First-order TimeVAE without residual resampling", "As first-order TimeVAE without block resampling "
              "(seed 0)", "Same"],
             ["VAR(2) [lutkepohl]", "Order 2, ridge penalty, exogenous operating inputs and run day, detrended "
              "robust-scaled data, own NumPy implementation", "Clipping to the training range"],
             ["Gaussian copula [patki]", "Empirical marginals, Gaussian copula, first-order autoregression on normal "
              "scores, own NumPy implementation", "Clipping to the training range"],
             ["Plain TimeVAE [desai]", "Window 96, stride 24, latent scale 0.1, conditioned on window-mean operating "
              "inputs", "Clipping to the training range"],
             ["TimeGAN [yoon]", "Window 96, stride 24", "Clipping to the training range"],
             ["Conditional diffusion [ho]", "Denoising diffusion, 100 steps, 80 epochs, window 96, stride 24",
              "Clipping to the training range"]]
    rows3 = [[f"K{int(r.kultur)}", f"{r.durasi_hari:.1f}", f"{r.jam_lampu_ekuiv_penuh:.0f}", f"{r.jam_aerasi:.0f}",
              f"{r.g_cod_tersisih:.2f}", f"{r.jam_lampu_per_g_cod:.0f}", f"{r.jam_aerasi_per_g_cod:.0f}"]
             for r in B.ops.sort_values("kultur").itertuples()]
    pp = B.csv(B.O, "kepatuhan_pola_dosis_2026-11-29_v2_pembanding_5rep_Per_pola.csv")
    pn = B.csv(B.O, "kepatuhan_pola_dosis_2026-11-29_v2_Per_pola.csv"); pn = pn[pn.versi == "nyata_bootstrap"]
    rows4 = []
    for _, q in pn.sort_values(["pola_nyata", "fitur"]).iterrows():
        sel = pp[(pp.fitur == q.fitur) & (pp.kejadian == q.kejadian)].set_index("versi").akurasi_pct
        rows4.append([f"{q.fitur.upper()} after {q.kejadian} ({'effect' if q.pola_nyata == 'ada efek' else 'none'})",
                      f"{q.akurasi_pct:.0f}"] + [f"{sel.get(k, np.nan):.0f}" for k in
                                                 ["monodk", "v5k5", "var", "copula", "timevae_polos", "timegan", "difusi"]])
    nm_m = {"linear": "Linear / logistic", "ridge": "Ridge", "bayes": "Bayesian ridge / Gaussian NB",
            "xgboost": "XGBoost", "lightgbm": "LightGBM"}
    nm_t = {"nahco3": "NaHCO₃ dose", "alga": "Algae dose", "molase": "Molasses dose", "sesi": "Any dose (session)",
            "aerasi_mati": "Aeration off", "lampu_mati": "Lamp off", "aerasi": "Aeration (L/s)", "lampu": "Lamp PWM (%)"}
    um = ["linear", "ridge", "bayes", "xgboost", "lightgbm"]
    nm_r = {"linear": "Linear", "ridge": "Ridge", "bayes": "Bayesian ridge", "xgboost": "XGBoost",
            "lightgbm": "LightGBM", "tebakan_patokan": "Zero or median guess"}
    kl = B.TP[B.TP.tugas == "klasifikasi"].set_index(["target", "model", "generator"])
    rows8 = [[nm_t[t], f"{kl.loc[(t, um[0], 'nyata')].median_prevalensi_uji * 100:.1f}"] +
             [f"{kl.loc[(t, m, 'nyata')].median_auc:.2f} / {kl.loc[(t, m, 'campur_copula')].median_auc:.2f} / "
              f"{kl.loc[(t, m, 'monodk')].median_auc:.2f}" for m in um]
             for t in ["nahco3", "alga", "molase", "sesi", "aerasi_mati", "lampu_mati"]]
    rg = B.TP[B.TP.tugas == "regresi"].set_index(["target", "model", "generator"])
    rows9 = []
    for t in ["nahco3", "alga", "molase", "aerasi", "lampu"]:
        for m in um + ["tebakan_patokan"]:
            a, b, c = rg.loc[(t, m, "nyata")], rg.loc[(t, m, "campur_copula")], rg.loc[(t, m, "monodk")]
            rows9.append([nm_t.get(t, t).replace(" dose", " volume (mL)"), nm_r[m],
                          f"{a.median_rmse:.3g} / {b.median_rmse:.3g} / {c.median_rmse:.3g}",
                          f"{a.median_mae:.3g} / {b.median_mae:.3g} / {c.median_mae:.3g}",
                          J._min(f"{a.median_r2:.2f} / {b.median_r2:.2f} / {c.median_r2:.2f}"),
                          f"{a.median_mape:.0f} / {b.median_mape:.0f} / {c.median_mape:.0f}"])
    TB_ = B.tabel()
    lama = {k: tuple(istilah(J._min(B.nomor_ulang(x))) if isinstance(x, str) else
                     ([istilah(J._min(str(c))) for c in x] if isinstance(x, list) and x and not isinstance(x[0], list)
                      else [[istilah(J._min(str(c))) for c in r] for r in x]) for x in TB_[k]) for k in ["T4", "T6", "T9"]}
    T = J.tabel()
    tabs = [
        ("Table S1. Notation and hybrid ODE parameters (Eqs. 1–6). Initial value, bounds and source.",
         ["Symbol", "Unit", "Initial", "Bounds", "Meaning or source"], rows1,
         "Parameters are trained in log space through a sigmoid between the bounds. Assumed values have no "
         "identifiable signal in the data and are reported for reproducibility only."),
        ("Table S2. Generator settings.", ["Generator", "Configuration", "Post-processing"], rows2,
         "All generators were retrained per LOCO fold (13 training runs) for seeds 0–4, with three synthetic runs per "
         "training run. Rows marked with a reference use published methods."),
        ("Table S3. Operating intensity per run.", ["Run", "Duration (d)", "Lamp full-power h", "Aeration h",
                                                    "COD removed (g)", "Lamp h/g COD", "Aeration h/g COD"], rows3,
         "COD removed = 2.5 L × (COD₀ − COD minimum). Energy = hours × rated power, and the ratings were not recorded."),
        ("Table S4. Agreement (%) with 10 post-dose patterns of the real data (5 LOCO replicates).",
         ["Pattern", "Real (bootstrap)", "First-order TimeVAE", "TimeVAE without kinetic trend", "VAR", "Copula",
          "Plain TimeVAE", "TimeGAN", "Diffusion"], rows4,
         "Reported for completeness only. The reference patterns come from a descriptive analysis without placebo "
         "matching that the event study does not confirm. The 100% agreement of first-order TimeVAE on «COD after any "
         "dose (none)» holds by construction, because its COD trend has no dose term."),
        lama["T4"], lama["T6"], lama["T9"],
        ("Table S8. Retrospective dose and switch detection from the sensors. Median ROC-AUC over LOCO folds (seed 0), "
         "real data alone / ensemble / first-order TimeVAE.", ["Target", "Positive bins (%)"] + [nm_m[m] for m in um],
         rows8, "Input is the 12 states from 1 h before to 6 h after the 15-min bin, without operating inputs. Five "
         "standard models with default settings. The first name is the regressor and the second its classifier "
         "counterpart. Augmented arms use a 1:1 ratio. 0.5 is chance. Table 4 summarizes all generators over seeds 0–4."),
        ("Table S9. Regression of operating inputs. Median over LOCO folds (seed 0), real data alone / ensemble / "
         "first-order TimeVAE.", ["Target", "Model", "RMSE", "MAE", "R²", "MAPE (%)"], rows9,
         "MAPE (mean absolute percentage error) only on bins with a non-zero true value, not used in the counts. The "
         "zero or median guess predicts no dose for volumes and the training median for aeration and lamp. Dose volumes "
         "come from the pump log, which disagrees with the laboratory sheets (Section 2.2)."),
    ]
    for f in (J.tabel_wq_suplemen, J.tabel_auc_suplemen, J.tabel_fisik_suplemen):
        x = f()
        if x:
            tabs.append(x)
    tabs.append(T["T5_K10"])
    blok = []
    for i, (cap, h, rows, note) in enumerate(tabs, 1):
        nomor = re.match(r"Table S(\d+)", cap)
        if not (nomor and int(nomor.group(1)) == i):
            print(f"   PERINGATAN nomor tabel suplemen: posisi {i}, caption {cap[:30]}")
        blok.append(tabel_tex(cap, h, rows, note, f"tab:s{i}"))
        blok.append(r"\clearpage")
    for k, fn in [("S1", "Figure_S1.png"), ("S2", "Figure_S2.png")]:
        blok.append(gambar_tex(fn, F[k][1], "fig:" + k.lower()))
    tex = "\n".join([r"\documentclass[preprint,12pt]{elsarticle}", *PRE, r"\renewcommand{\thetable}{S\arabic{table}}",
                     r"\renewcommand{\thefigure}{S\arabic{figure}}", r"\journal{Journal of Water Process Engineering}",
                     r"\begin{document}", r"\section*{Supplementary material}", r"\noindent\textbf{" + esc(J.JUDUL) + "}",
                     r"\vspace{1em}", "", "\n\n".join(blok), r"\end{document}", ""])
    # sitasi di suplemen -> teks biasa (pustaka ada di naskah utama)
    tex = re.sub(r"\[([a-z0-9, ]+)\]", lambda m: "(" + ", ".join(
        J.REF[x.strip()].split(",")[0].split(".")[-1].strip() + " et al." for x in m.group(1).split(",")) + ")"
        if all(x.strip() in J.REF for x in m.group(1).split(",")) else m.group(0), tex)
    return tex, len(tabs)


def highlights_docx():
    from docx import Document
    d = Document()
    d.add_heading("Highlights", level=1)
    for h in J.HIGHLIGHTS:
        d.add_paragraph(J.isi(h), style="List Bullet")
    p = os.path.join(OUT, "Highlights.docx")
    d.save(p)
    return p


def kompilasi(nama):
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", nama], cwd=OUT, capture_output=True, text=True,
                           encoding="latin-1")
    log = open(os.path.join(OUT, nama.replace(".tex", ".log")), encoding="latin-1").read()
    err = re.findall(r"^! .*", log, re.M)
    und = re.findall(r"(?:Citation|Reference) `[^']+' .*undefined", log)
    over = re.findall(r"Overfull \\hbox \(([\d.]+)pt", log)
    print(f"   {nama}: error {len(err)} {err[:3]}, undefined {len(und)} {und[:3]}, overfull>5pt "
          f"{sum(float(x) > 5 for x in over)}")


def main():
    os.makedirs(OUT, exist_ok=True)
    F = J.figures()
    fmap = {}
    for i, k in enumerate(["F1", "F2", "F3", "F4"], 1):
        fmap[k] = f"Figure_{i}.png"
        shutil.copyfile(F[k][0], os.path.join(OUT, fmap[k]))
        pdf = os.path.splitext(F[k][0])[0] + ".pdf"
        if os.path.exists(pdf):
            shutil.copyfile(pdf, os.path.join(OUT, f"Figure_{i}.pdf"))
    for k in ["S1", "S2"]:
        shutil.copyfile(F[k][0], os.path.join(OUT, f"Figure_{k}.png"))
    tex, order = naskah(fmap, F)
    open(os.path.join(OUT, "JWPE_Manuscript.tex"), "w", encoding="utf-8").write(tex)
    print(f"-> JWPE_Manuscript.tex ({len(order)} referensi dikutip, belum dikutip: "
          f"{sorted(set(J.REF) - set(order))})")
    tex2, _ = naskah(fmap, F, dua=True)
    open(os.path.join(OUT, "JWPE_Manuscript_5p_2col.tex"), "w", encoding="utf-8").write(tex2)
    print("-> JWPE_Manuscript_5p_2col.tex (gaya terbitan, dua kolom)")
    stex, n = suplemen(F)
    open(os.path.join(OUT, "JWPE_Supplementary.tex"), "w", encoding="utf-8").write(stex)
    print(f"-> JWPE_Supplementary.tex ({n} tabel + 2 gambar)")
    print("->", highlights_docx())
    if "--pdf" in sys.argv:
        kompilasi("JWPE_Manuscript.tex")
        kompilasi("JWPE_Manuscript_5p_2col.tex")
        kompilasi("JWPE_Supplementary.tex")


if __name__ == "__main__":
    main()

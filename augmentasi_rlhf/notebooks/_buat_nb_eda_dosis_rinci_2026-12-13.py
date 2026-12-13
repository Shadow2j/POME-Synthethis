"""Bangun notebook EDA efek dosis RINCI (13 Des 2026). Jalankan dari augmentasi_rlhf/notebooks:
python _buat_nb_eda_dosis_rinci_2026-12-13.py eda_efek_dosis_rinci_2026-12-13.ipynb"""
import sys

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

md(r"""
# EDA efek dosis — versi rinci (jumlah, volume, dan waktu setiap dosis)

**Kenapa notebook ini dibuat.** Notebook `eda_pola_efek_dosis_2026-12-09.ipynb` sudah punya kurva efek dosis, tetapi kurvanya
tidak menunjukkan **berapa banyak** dosis yang diberikan, **berapa sesi** di belakang tiap garis, dan **apakah sesi itu
bercampur dengan dosis lain**. Notebook ini melengkapinya:

1. **Inventaris dosis**: jumlah sesi dan total volume per run dan per jenis dosis.
2. **Peta dosis**: kapan setiap dosis diberikan dan berapa volumenya.
3. **Log pompa vs lembar lab**: volume per hari menurut kolom pompa dataset vs kolom `...treatment` di lembar lab.
4. **Kurva efek rinci**: dipisah antara sesi *terisolasi* (tanpa dosis lain ±6 jam) dan *tercampur*, serta per kelompok
   volume (kecil/sedang/besar). Legenda menyebut jumlah sesi, jumlah run, dan volume median.
5. **Dosis–respons**: efek 6 jam tiap sesi terhadap volumenya.
6. **Per run**: kurva molase → COD dan NaHCO₃ → pH di setiap run, dengan jumlah sesi dan total volume di judul.
7. **Contoh kejadian**: jejak sensor mentah di sekitar dosis bervolume terbesar yang terisolasi.

**Sumber data: hanya folder data kultivasi nyata** (`Data Kultivasi Mikroalga K1-16/`):
`gabungan/GABUNGAN_sensor_menit.csv` (dirata-rata per 15 menit lewat pemuat yang sama dengan semua analisis paper) dan
`lab analog/Kultivasi N_Final Data.xlsx` (kolom treatment).

**Metode efek** sama dengan notebook 9 Des dan paper (Tabel 8): respons = nilai sesudah dosis − rata-rata 1 jam sebelum
dosis; pembanding plasebo = waktu tanpa dosis di run yang sama, jam ±1 jam, fase kultur ±2 hari; efek = respons sesi −
median respons plasebo yang cocok. Notebook ini **deskriptif**: kurva dirangkum per *sesi* agar jumlah dan volume dosis
terlihat. Uji formal (unit = run, koreksi Holm, local projection, MDE) ada di paper §3.6 dan
`outputs/revisi_jwpe_2026-12-13/`.

**Batasan yang perlu diingat:**
- COD, DO, TDS, pH, dan suhu air sama dengan nilai lembar lab pada jam sampling, dan interpolasi lab harian menjelaskan
  97–99,8% variasinya (`provenans_data_kultivasi_2026-12-13.py`). Dinamika per jam kanal ini lemah sebagai bukti.
- Volume di log pompa tidak cocok dengan lembar lab (bagian 3), jadi "volume" di bawah adalah **volume menurut log pompa**.
- K3 (overdosis molase) dan K15 (terlalu pendek) tidak termasuk 14 run analisis.
""")

md("## 1. Konfigurasi")
code(r"""
import os, sys, json
from pathlib import Path

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")

SEED = 0
TANGGAL = "2026-12-13"
OUT = ROOT / "outputs" / f"eda_efek_dosis_rinci_{TANGGAL}"
FIG = OUT / "gambar"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(exist_ok=True)

BIN_PER_JAM = 4                      # 15 menit
BASE_BIN = 4                         # garis dasar = rata-rata 1 jam sebelum dosis
H_BIN = 48                           # kurva sampai 12 jam
GAP_SESI_BIN = 2                     # bin dosis berjarak <= 30 menit = satu sesi
ISOLASI_BIN = 24                     # terisolasi = tidak ada dosis lain (jenis apa pun) +-6 jam
PLASEBO_HARI, PLASEBO_JAM = 2.0, 1.0
H_RINGKAS = 6                        # horizon untuk dosis-respons

DOSIS = {"nahco3": "nahco3_dose", "alga": "algae_dose", "molase": "molasses_dose"}
LAB_NAMA = {"nahco3": "NaHCO3", "alga": "alga", "molase": "molase"}   # nama kolom keluaran cek_log_dosis.baca_lab
NAMA_DOSIS = {"nahco3": "NaHCO₃", "alga": "Alga", "molase": "Molase"}
SENSOR = ["cod", "bod", "toc", "tss", "ph", "do", "tds", "nh3", "water_temp", "air_temp", "humidity", "solar_radiation"]
NAMA = {"cod": "COD", "bod": "BOD", "toc": "TOC", "tss": "TSS", "ph": "pH", "do": "DO", "tds": "TDS", "nh3": "NH₃",
        "water_temp": "Suhu air", "air_temp": "Suhu udara", "humidity": "Kelembapan", "solar_radiation": "Cahaya di air"}
SATUAN = {"cod": "mg/L", "bod": "mg/L", "toc": "mg/L", "tss": "mg/L", "ph": "", "do": "mg/L", "tds": "mg/L", "nh3": "mg/L",
          "water_temp": "°C", "air_temp": "°C", "humidity": "%", "solar_radiation": "W/m²"}
# pasangan yang punya harapan arah fisika + dua pola yang muncul di semua dosis (suhu air, TDS)
PASANGAN = [("molase", "cod"), ("molase", "bod"), ("molase", "toc"), ("nahco3", "ph"), ("nahco3", "tds"), ("alga", "tss")]
POLA_UMUM = [("molase", "water_temp"), ("nahco3", "water_temp"), ("alga", "water_temp"), ("alga", "tds")]

json.dump({k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, list, dict))},
          open(OUT / "config.json", "w"), indent=1, default=str)
print("hasil ->", OUT)
""")

md("## 2. Impor dan gaya gambar")
code(r"""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import spearmanr
from timevae_similar import DATASET_PATH, load_cultures
from cek_log_dosis import baca_lab

np.random.seed(SEED)
WARNA = {"nahco3": "#3A6EA5", "alga": "#3B8B4A", "molase": "#C8763A"}
WARNA_KELAS = {"semua": "#444444", "terisolasi": "#2D6A4F", "tercampur": "#B5483A",
               "kecil": "#9CC3E6", "sedang": "#4A86C5", "besar": "#173F73"}
mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 250, "font.size": 10, "axes.titlesize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

def simpan(fig, nama):
    fig.savefig(FIG / f"{nama}.png", bbox_inches="tight")
    plt.show()
""")

md("## 3. Memuat data, membentuk sesi dosis, dan menghitung efek tiap sesi\n"
   "Semua angka dihitung sekali di sini dan disimpan; sel gambar hanya membaca berkas.")
code(r"""
cu = load_cultures(DATASET_PATH)
KULTUR = sorted(cu)
assert len(KULTUR) == 14 and 3 not in KULTUR and 15 not in KULTUR

def respons_semua(x):
    n = len(x); R = np.full((n, H_BIN + 1), np.nan)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    j = np.arange(BASE_BIN, n - H_BIN)
    base = (cs[j] - cs[j - BASE_BIN]) / BASE_BIN
    R[j] = sliding_window_view(x, H_BIN + 1)[j] - base[:, None]
    return R

def sesi_dari(mask):
    idx = np.flatnonzero(mask); out = []
    for i in idx:
        if out and i - out[-1][1] <= GAP_SESI_BIN: out[-1][1] = i
        else: out.append([i, i])
    return out

sesi_rows, kurva_rows = [], []
for k, d in cu.items():
    n = len(d)
    t0 = d.timestamp.iloc[0]
    hari = (d.timestamp - t0).dt.total_seconds().to_numpy() / 86400
    jam = (d.timestamp.dt.hour + d.timestamp.dt.minute / 60).to_numpy()
    ada = {t: (d[c].to_numpy() > 0).astype(int) for t, c in DOSIS.items()}
    cs = {t: np.concatenate([[0], np.cumsum(a)]) for t, a in ada.items()}
    ada_semua = np.clip(sum(ada.values()), 0, 1)
    css = np.concatenate([[0], np.cumsum(ada_semua)])
    jj = np.arange(n)
    bersih = (css[np.clip(jj + H_BIN + 1, 0, n)] - css[np.clip(jj - BASE_BIN, 0, n)] == 0) & (jj >= BASE_BIN) & (jj < n - H_BIN)
    kand = np.flatnonzero(bersih)
    R = {f: respons_semua(d[f].to_numpy(float)) for f in SENSOR}
    for jenis, col in DOSIS.items():
        for a, b in sesi_dari(ada[jenis] == 1):
            nb = b - a + 1
            def lain(lo, hi):   # bin dosis lain (jenis apa pun, di luar sesi ini) dalam [lo, hi)
                lo, hi = max(lo, 0), min(hi, n)
                tot = sum(cs[t][hi] - cs[t][lo] for t in DOSIS)
                sendiri = cs[jenis][min(max(a + nb, lo), hi)] - cs[jenis][max(min(a, hi), lo)]
                return int(tot - sendiri)
            r = {"sesi_id": f"K{k}_{jenis}_{a}", "kultur": k, "jenis": jenis, "i_mulai": a, "n_bin": nb,
                 "waktu": d.timestamp.iloc[a], "hari": hari[a], "jam": jam[a], "volume_log_mL": float(d[col].iloc[a:b + 1].sum()),
                 "dosis_lain_sebelum_6j": lain(a - ISOLASI_BIN, a) > 0, "dosis_lain_sesudah_6j": lain(a + nb, a + nb + ISOLASI_BIN) > 0}
            r["terisolasi"] = not (r["dosis_lain_sebelum_6j"] or r["dosis_lain_sesudah_6j"])
            if not (BASE_BIN <= a < n - H_BIN):
                r["status"] = "terpotong ujung data"; sesi_rows.append(r); continue
            dj = np.abs(jam[kand] - jam[a]); dj = np.minimum(dj, 24 - dj)
            cocok = kand[(np.abs(hari[kand] - hari[a]) <= PLASEBO_HARI) & (dj <= PLASEBO_JAM)]
            if not len(cocok):
                r["status"] = "tanpa plasebo cocok"; sesi_rows.append(r); continue
            r["status"] = "dipakai"; r["n_plasebo"] = len(cocok); sesi_rows.append(r)
            for f in SENSOR:
                pl = R[f][cocok]
                kurva_rows.append(pd.DataFrame({"sesi_id": r["sesi_id"], "sensor": f, "jam": np.arange(H_BIN + 1) / BIN_PER_JAM,
                                                "efek": R[f][a] - np.median(pl, axis=0),
                                                "respons_mentah": R[f][a],
                                                "plasebo_q25": np.percentile(pl, 25, axis=0),
                                                "plasebo_q75": np.percentile(pl, 75, axis=0)}))
sesi = pd.DataFrame(sesi_rows).sort_values(["kultur", "i_mulai", "jenis"]).reset_index(drop=True)
pakai = sesi.status == "dipakai"
sesi["kelas_volume"] = np.nan
for jenis in DOSIS:
    m = pakai & (sesi.jenis == jenis) & (sesi.volume_log_mL > 0)
    sesi.loc[m, "kelas_volume"] = pd.qcut(sesi.loc[m, "volume_log_mL"].rank(method="first"), 3,
                                          labels=["kecil", "sedang", "besar"]).astype(str)
kurva = pd.concat(kurva_rows, ignore_index=True)
assert np.isfinite(kurva.efek).all()
sesi.to_csv(OUT / "sesi_dosis_rinci.csv", index=False)
kurva.to_csv(OUT / "efek_per_sesi.csv.gz", index=False, compression="gzip")
print(sesi.groupby(["jenis", "status"]).size().unstack(fill_value=0))
print("total sesi:", len(sesi), "| dipakai:", int(pakai.sum()), "| terisolasi (dari yg dipakai):", int(sesi[pakai].terisolasi.sum()))
""")

md("## 4. Inventaris dosis per run\n"
   "Jumlah sesi, total volume (log pompa), volume median per sesi, dan bagian sesi yang bercampur dengan dosis lain.")
code(r"""
inv = (sesi.groupby(["kultur", "jenis"])
           .agg(n_sesi=("sesi_id", "size"), total_mL=("volume_log_mL", "sum"), median_mL_per_sesi=("volume_log_mL", "median"),
                min_mL=("volume_log_mL", "min"), max_mL=("volume_log_mL", "max"),
                pct_ada_dosis_lain_6j=("terisolasi", lambda x: 100 * (1 - x.mean())), n_terisolasi=("terisolasi", "sum"))
           .reset_index())
inv.to_csv(OUT / "inventaris_dosis_per_run.csv", index=False)
per_jenis = (sesi.groupby("jenis")
                 .agg(n_sesi=("sesi_id", "size"), n_run=("kultur", "nunique"), total_mL=("volume_log_mL", "sum"),
                      median_mL_per_sesi=("volume_log_mL", "median"), n_terisolasi=("terisolasi", "sum"),
                      pct_ada_dosis_lain_6j=("terisolasi", lambda x: 100 * (1 - x.mean()))).reset_index())
per_jenis.to_csv(OUT / "inventaris_dosis_per_jenis.csv", index=False)
harian_dosis = (sesi.assign(hari_ke=sesi.hari.astype(int))
                    .groupby(["kultur", "hari_ke", "jenis"])
                    .agg(n_sesi=("sesi_id", "size"), total_mL=("volume_log_mL", "sum"), n_terisolasi=("terisolasi", "sum"))
                    .reset_index())
harian_dosis.to_csv(OUT / "dosis_harian_per_run.csv", index=False)   # rincian input per run per hari kultur
# berapa jenis dosis yang diberikan pada bin yang sama (waktu dosis = bin mulai sesi)
bersama = sesi.groupby(["kultur", "i_mulai"]).jenis.nunique().rename("n_jenis").reset_index()
bersama_run = bersama.groupby("kultur").n_jenis.agg(n_waktu_dosis="size",
                                                    pct_2_jenis_atau_lebih=lambda x: 100 * (x >= 2).mean(),
                                                    pct_3_jenis=lambda x: 100 * (x == 3).mean()).reset_index()
bersama_run.to_csv(OUT / "dosis_bersamaan_per_run.csv", index=False)
print(f"Waktu dosis: {len(bersama)}; >= 2 jenis bersamaan: {(bersama.n_jenis >= 2).mean():.0%}; 3 jenis: {(bersama.n_jenis == 3).mean():.0%}")
display(bersama_run.round(0).set_index("kultur").T)
display(per_jenis.round(1))
display(inv.pivot(index="kultur", columns="jenis", values=["n_sesi", "total_mL"]).fillna(0).round(0).astype(int))
""")

md("## 5. Log pompa vs lembar lab (volume per hari)\n"
   "Lembar lab (`lab analog/`) mencatat volume treatment per hari sampling. Di sini dibandingkan dengan jumlah kolom pompa "
   "pada tanggal yang sama. Lembar K9–K16 berisi teks (bukan volume), jadi hanya run yang lembarnya berisi angka yang ikut.")
code(r"""
lab = baca_lab()
rows = []
for k in KULTUR:
    if k not in lab: continue
    L = lab[k].dropna(subset=["tanggal"])
    d = cu[k].assign(tanggal=cu[k].timestamp.dt.normalize())
    pompa = d.groupby("tanggal")[list(DOSIS.values())].sum()
    for jenis, col in DOSIS.items():
        lv = pd.to_numeric(L[LAB_NAMA[jenis]], errors="coerce")
        if lv.notna().sum() == 0: continue
        for tgl, v in zip(L.tanggal, lv):
            p = pompa[col].get(tgl, 0.0)
            if (pd.notna(v) and v > 0) or p > 0:
                rows.append({"kultur": k, "jenis": jenis, "tanggal": tgl, "lab_mL": v, "pompa_mL": p})
bd = pd.DataFrame(rows)
bd.to_csv(OUT / "volume_harian_pompa_vs_lab.csv", index=False)
lt = []
for k in KULTUR:
    if k not in lab: continue
    L = lab[k].dropna(subset=["tanggal"])
    jamlab = pd.to_timedelta(L.waktu.astype(str).str.extract(r"(\d{1,2}:\d{2}:\d{2})")[0], errors="coerce").fillna(pd.Timedelta(hours=12))
    for jenis in DOSIS:
        lv = pd.to_numeric(L[LAB_NAMA[jenis]], errors="coerce")
        for t, v in zip(L.tanggal + jamlab, lv):
            if pd.notna(v) and v > 0:
                lt.append({"kultur": k, "jenis": jenis, "waktu": t, "lab_mL": v})
pd.DataFrame(lt).to_csv(OUT / "treatment_lembar_lab.csv", index=False)
tot = bd.groupby(["kultur", "jenis"])[["pompa_mL", "lab_mL"]].sum().round(1)
tot["rasio"] = (tot.pompa_mL / tot.lab_mL.where(tot.lab_mL > 0)).round(1)
display(tot.unstack("jenis"))
""")

md("## 6. Gambar")
md("### 6.1 Inventaris: berapa sesi dan berapa mL per run\n"
   "Angka di sel = jumlah sesi (atas) dan total volume log pompa dalam mL (bawah). Batang kanan = persen sesi yang ada dosis "
   "lain dalam ±6 jam.")
code(r"""
inv = pd.read_csv(OUT / "inventaris_dosis_per_run.csv")
sesi = pd.read_csv(OUT / "sesi_dosis_rinci.csv", parse_dates=["waktu"])
ns = inv.pivot(index="kultur", columns="jenis", values="n_sesi").reindex(KULTUR).reindex(columns=list(DOSIS)).fillna(0)
tv = inv.pivot(index="kultur", columns="jenis", values="total_mL").reindex(KULTUR).reindex(columns=list(DOSIS)).fillna(0)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 6.2), gridspec_kw={"width_ratios": [3, 1.3]})
im = a1.imshow(np.log10(ns.to_numpy() + 1), cmap="YlOrBr", aspect="auto")
for i in range(ns.shape[0]):
    for j in range(ns.shape[1]):
        a1.text(j, i, f"{int(ns.iat[i, j])} sesi\n{tv.iat[i, j]:,.0f} mL", ha="center", va="center", fontsize=8)
a1.set_xticks(range(3), [NAMA_DOSIS[c] for c in ns.columns]); a1.set_yticks(range(len(KULTUR)), [f"K{k}" for k in KULTUR])
a1.set_title("Jumlah sesi dan total volume (log pompa) per run")
camp = sesi.groupby("kultur").terisolasi.apply(lambda x: 100 * (1 - x.mean())).reindex(KULTUR)
a2.barh(range(len(KULTUR)), camp, color="#B5483A"); a2.set_yticks(range(len(KULTUR)), [f"K{k}" for k in KULTUR])
a2.invert_yaxis(); a2.set_xlim(0, 100); a2.set_xlabel("% sesi dengan dosis lain ±6 j")
for i, v in enumerate(camp): a2.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8)
a2.set_title("Tercampur")
fig.tight_layout(); simpan(fig, "g1_inventaris_dosis")
""")

md("### 6.2 Peta dosis: kapan dan seberapa banyak\n"
   "Tiap titik = satu sesi. Posisi = hari kultur; ukuran = volume log pompa; warna = jenis dosis. Lingkaran kosong = sesi "
   "terisolasi (tanpa dosis lain ±6 jam).")
code(r"""
fig, ax = plt.subplots(figsize=(12, 6.5))
for off, jenis in zip([-0.25, 0, 0.25], DOSIS):
    s = sesi[sesi.jenis == jenis]
    y = s.kultur.map({k: i for i, k in enumerate(KULTUR)}) + off
    ukuran = 8 + 60 * np.sqrt(s.volume_log_mL / sesi.volume_log_mL.max())
    ax.scatter(s.hari, y, s=ukuran, color=WARNA[jenis], alpha=0.75, lw=0, label=f"{NAMA_DOSIS[jenis]} ({len(s)} sesi)")
    iso = s[s.terisolasi]
    ax.scatter(iso.hari, iso.kultur.map({k: i for i, k in enumerate(KULTUR)}) + off, s=70, facecolor="none",
               edgecolor="black", lw=0.8)
ax.scatter([], [], s=70, facecolor="none", edgecolor="black", label="terisolasi (±6 j)")
for v in [10, 100, 500]:
    ax.scatter([], [], s=8 + 60 * np.sqrt(v / sesi.volume_log_mL.max()), color="grey", alpha=0.6, label=f"{v} mL")
ax.set_yticks(range(len(KULTUR)), [f"K{k}" for k in KULTUR]); ax.invert_yaxis()
ax.set_xlabel("Hari kultur"); ax.set_title("Peta sesi dosis per run (ukuran = volume log pompa)")
ax.legend(ncol=2, loc="lower right", fontsize=8)
fig.tight_layout(); simpan(fig, "g2_peta_dosis")
""")

md("### 6.3 Log pompa vs lembar lab\n"
   "Tiap titik = volume satu jenis dosis pada satu hari sampling. Garis putus = sama persis. Titik jauh di atas garis = log "
   "pompa mencatat jauh lebih banyak daripada lembar lab.")
code(r"""
bd = pd.read_csv(OUT / "volume_harian_pompa_vs_lab.csv")
b = bd[(bd.lab_mL > 0) | (bd.pompa_mL > 0)].copy()
eps = 0.3
fig, ax = plt.subplots(figsize=(6.2, 5.6))
for jenis in DOSIS:
    s = b[b.jenis == jenis]
    ax.scatter(s.lab_mL.fillna(0) + eps, s.pompa_mL + eps, color=WARNA[jenis], alpha=0.8, label=NAMA_DOSIS[jenis])
for r in b[(b.pompa_mL > 5 * b.lab_mL.fillna(0) + 20)].itertuples():
    ax.annotate(f"K{r.kultur}", (r.lab_mL + eps if pd.notna(r.lab_mL) else eps, r.pompa_mL + eps), fontsize=7, xytext=(3, 2),
                textcoords="offset points")
lim = [eps * 0.8, max(b.pompa_mL.max(), b.lab_mL.max()) * 2]
ax.plot(lim, lim, "k--", lw=0.8); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Lembar lab (mL per hari, +0,3)"); ax.set_ylabel("Log pompa (mL per hari, +0,3)")
ax.set_title(f"Volume harian: {b.kultur.nunique()} run dengan lembar lab berisi angka"); ax.legend()
fig.tight_layout(); simpan(fig, "g3_pompa_vs_lab")
""")

md("### 6.4 Sebaran volume per sesi\n"
   "Tiap titik = satu sesi (log pompa, skala log). Angka di bawah = jumlah sesi di run itu.")
code(r"""
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, jenis in zip(axs, DOSIS):
    s = sesi[(sesi.jenis == jenis) & (sesi.volume_log_mL > 0)]
    for i, k in enumerate(KULTUR):
        v = s[s.kultur == k].volume_log_mL
        ax.scatter(np.full(len(v), i) + np.random.uniform(-0.2, 0.2, len(v)), v, s=10, color=WARNA[jenis], alpha=0.6)
        ax.text(i, 0.25, str(len(v)), ha="center", fontsize=7)
    ax.set_yscale("log"); ax.set_ylim(0.2, None); ax.set_xticks(range(len(KULTUR)), [f"K{k}" for k in KULTUR], rotation=90)
    ax.set_title(f"{NAMA_DOSIS[jenis]}: median {s.volume_log_mL.median():.1f} mL/sesi")
axs[0].set_ylabel("Volume per sesi (mL, log pompa)")
fig.tight_layout(); simpan(fig, "g4_sebaran_volume")
""")

md("### 6.5 Kurva efek: terisolasi vs tercampur\n"
   "Garis = median efek antar sesi; pita = rentang antar-kuartil sesi. Legenda: jumlah sesi, jumlah run, dan volume median. "
   "Garis 0 = tidak beda dari waktu tanpa dosis.")
code(r"""
ef = pd.read_csv(OUT / "efek_per_sesi.csv.gz")
sp = sesi[sesi.status == "dipakai"].set_index("sesi_id")

def kurva_kelompok(ax, jenis, f, kelompok):
    for nama, ids in kelompok:
        e = ef[(ef.sensor == f) & ef.sesi_id.isin(ids)]
        if not len(ids): continue
        g = e.groupby("jam").efek
        med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
        info = sp.loc[list(ids)]
        ax.plot(med.index, med, color=WARNA_KELAS[nama], lw=2,
                label=f"{nama}: {len(ids)} sesi, {info.kultur.nunique()} run, med {info.volume_log_mL.median():.0f} mL")
        ax.fill_between(med.index, q1, q3, color=WARNA_KELAS[nama], alpha=0.15, lw=0)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_title(f"{NAMA_DOSIS[jenis]} → {NAMA[f]}"); ax.set_xlabel("Jam sesudah dosis")
    ax.set_ylabel(f"Efek ({SATUAN[f]})" if SATUAN[f] else "Efek"); ax.legend(fontsize=7, loc="best")

def gambar_kurva(daftar, pemisah, nama_file, judul):
    nc = 3; nr = int(np.ceil(len(daftar) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(15, 3.9 * nr)); axs = np.atleast_1d(axs).ravel()
    for ax, (jenis, f) in zip(axs, daftar):
        s = sp[sp.jenis == jenis]
        kurva_kelompok(ax, jenis, f, pemisah(s))
    for ax in axs[len(daftar):]: ax.axis("off")
    fig.suptitle(judul, y=1.0); fig.tight_layout(); simpan(fig, nama_file)

iso_vs = lambda s: [("terisolasi", s.index[s.terisolasi]), ("tercampur", s.index[~s.terisolasi])]
gambar_kurva(PASANGAN, iso_vs, "g5_kurva_terisolasi_vs_tercampur", "Pasangan yang diharapkan fisika: terisolasi vs tercampur")
gambar_kurva(POLA_UMUM, iso_vs, "g5b_kurva_pola_umum", "Pola yang muncul sesudah semua jenis dosis (suhu air, TDS)")
""")

md("### 6.6 Kurva efek per kelompok volume (log pompa)\n"
   "Sesi tiap jenis dibagi tiga sama banyak menurut volume. Kalau dosis berpengaruh dan volumenya benar, garis 'besar' "
   "seharusnya paling jauh dari 0.")
code(r"""
vol = lambda s: [(c, s.index[s.kelas_volume == c]) for c in ["kecil", "sedang", "besar"]]
gambar_kurva(PASANGAN, vol, "g6_kurva_per_volume", "Kurva efek per kelompok volume (tertil per jenis dosis)")
""")

md("### 6.7 Dosis–respons: efek 6 jam terhadap volume\n"
   "Tiap titik = satu sesi. Isi penuh = terisolasi. ρ = korelasi Spearman antara volume dan efek (semua sesi).")
code(r"""
e6 = ef[np.isclose(ef.jam, H_RINGKAS)].set_index("sesi_id")
dr = []
fig, axs = plt.subplots(2, 3, figsize=(14, 7.5)); axs = axs.ravel()
for ax, (jenis, f) in zip(axs, PASANGAN):
    s = sp[(sp.jenis == jenis) & (sp.volume_log_mL > 0)]
    y = e6[e6.sensor == f].efek.reindex(s.index)
    rho, p = spearmanr(s.volume_log_mL, y)
    dr.append({"jenis": jenis, "sensor": f, "n_sesi": len(s), "rho": rho, "p": p,
               "rho_terisolasi": spearmanr(s.volume_log_mL[s.terisolasi], y[s.terisolasi])[0] if s.terisolasi.sum() > 4 else np.nan,
               "n_terisolasi": int(s.terisolasi.sum())})
    ax.scatter(s.volume_log_mL[~s.terisolasi], y[~s.terisolasi], s=12, facecolor="none", edgecolor=WARNA[jenis], alpha=0.6, label="tercampur")
    ax.scatter(s.volume_log_mL[s.terisolasi], y[s.terisolasi], s=18, color=WARNA[jenis], label="terisolasi")
    ax.axhline(0, color="k", lw=0.7); ax.set_xscale("log")
    ax.set_title(f"{NAMA_DOSIS[jenis]} → {NAMA[f]}: ρ = {rho:.2f} (p = {p:.2f}, n = {len(s)})")
    ax.set_xlabel("Volume sesi (mL, log pompa)"); ax.set_ylabel(f"Efek {H_RINGKAS} j ({SATUAN[f]})" if SATUAN[f] else f"Efek {H_RINGKAS} j")
axs[0].legend(fontsize=8)
fig.tight_layout(); simpan(fig, "g7_dosis_respons")
dr = pd.DataFrame(dr); dr.to_csv(OUT / "dosis_respons_spearman.csv", index=False); display(dr.round(3))
""")

md("### 6.8 Per run: molase → COD dan NaHCO₃ → pH\n"
   "Garis tipis = tiap sesi; garis tebal = median sesi di run itu. Judul panel = jumlah sesi dan total volume log pompa.")
code(r"""
for jenis, f in [("molase", "cod"), ("nahco3", "ph")]:
    s_all = sp[sp.jenis == jenis]
    runs = [k for k in KULTUR if (s_all.kultur == k).any()]
    nc = 5; nr = int(np.ceil(len(runs) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(15, 2.9 * nr), sharex=True, sharey=True); axs = axs.ravel()
    e = ef[ef.sensor == f]
    lim = np.nanpercentile(np.abs(e[e.sesi_id.isin(s_all.index)].efek), 97)
    for ax, k in zip(axs, runs):
        ids = s_all.index[s_all.kultur == k]
        ek = e[e.sesi_id.isin(ids)]
        for _, g in ek.groupby("sesi_id"): ax.plot(g.jam, g.efek, color=WARNA[jenis], lw=0.5, alpha=0.35)
        m = ek.groupby("jam").efek.median(); ax.plot(m.index, m, color="black", lw=1.8)
        ax.axhline(0, color="grey", lw=0.6); ax.set_ylim(-lim, lim)
        tot = s_all.loc[ids].volume_log_mL.sum()
        ax.set_title(f"K{k}: {len(ids)} sesi, {tot:,.0f} mL\n({int(s_all.loc[ids].terisolasi.sum())} terisolasi)", fontsize=9)
    for ax in axs[len(runs):]: ax.axis("off")
    fig.supxlabel("Jam sesudah dosis"); fig.supylabel(f"Efek {NAMA[f]} ({SATUAN[f]})" if SATUAN[f] else f"Efek {NAMA[f]}")
    fig.suptitle(f"{NAMA_DOSIS[jenis]} → {NAMA[f]} per run", y=1.0); fig.tight_layout(); simpan(fig, f"g8_per_run_{jenis}_{f}")
""")

md("### 6.9 Contoh kejadian: dosis terisolasi bervolume terbesar\n"
   "Untuk tiap jenis, 4 sesi terisolasi dengan volume log pompa terbesar. Garis = perubahan sensor dari rata-rata 1 jam "
   "sebelum dosis; pita abu = rentang antar-kuartil perubahan pada waktu plasebo yang cocok (tanpa dosis).")
code(r"""
SENSOR_HARAP = {"molase": "cod", "nahco3": "ph", "alga": "tss"}
fig, axs = plt.subplots(3, 4, figsize=(15, 9))
contoh = []
for baris, jenis in zip(axs, DOSIS):
    f = SENSOR_HARAP[jenis]
    top = sp[(sp.jenis == jenis) & sp.terisolasi].sort_values("volume_log_mL", ascending=False).head(4)
    for ax, (sid, r) in zip(baris, top.iterrows()):
        g = ef[(ef.sesi_id == sid) & (ef.sensor == f)]
        ax.fill_between(g.jam, g.plasebo_q25, g.plasebo_q75, color="grey", alpha=0.25, lw=0, label="plasebo (IQR)")
        ax.plot(g.jam, g.respons_mentah, color=WARNA[jenis], lw=2, label="sesudah dosis")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"K{int(r.kultur)} hari {r.hari:.1f}, {r.volume_log_mL:.0f} mL", fontsize=9)
        ax.set_ylabel(f"Δ{NAMA[f]} ({SATUAN[f]})" if SATUAN[f] else f"Δ{NAMA[f]}")
        contoh.append({"sesi_id": sid, "jenis": jenis, "sensor": f, "kultur": int(r.kultur), "hari": r.hari,
                       "volume_log_mL": r.volume_log_mL, "efek_6j": g.efek[np.isclose(g.jam, 6)].iloc[0]})
    for ax in baris[len(top):]: ax.axis("off")
axs[0, 0].legend(fontsize=7)
for ax in axs[-1]: ax.set_xlabel("Jam sesudah dosis")
fig.tight_layout(); simpan(fig, "g9_contoh_kejadian")
pd.DataFrame(contoh).to_csv(OUT / "contoh_kejadian.csv", index=False)
display(pd.DataFrame(contoh).round(2))
""")

md("""### 6.10 Tren tiap sensor per run, dengan rincian dosis
Satu gambar per sensor, 14 panel (satu per run). Di tiap panel:
- **Atas:** garis tipis = nilai sensor per 15 menit; garis tebal bertitik = rata-rata harian; abu-abu = rata-rata harian 13
  run lain (skala sumbu-Y sama di semua panel).
- **Bawah:** setiap sesi dosis sebagai batang vertikal setinggi **volumenya** (mL, log pompa, skala log), warna = jenis
  dosis. Belah ketupat kosong = volume yang tercatat di **lembar lab** pada hari sampling itu (hanya run yang lembarnya
  berisi angka). Sesi terisolasi (tanpa dosis lain ±6 jam) diberi titik hitam di ujung batang.
- **Judul panel:** jumlah sesi dan total volume log pompa per jenis (N = NaHCO₃, A = alga, M = molase).""")
code(r"""
import matplotlib.gridspec as gridspec
lt = pd.read_csv(OUT / "treatment_lembar_lab.csv", parse_dates=["waktu"])
harian = {k: d.assign(hari_i=((d.timestamp - d.timestamp.iloc[0]).dt.total_seconds() // 86400).astype(int))
          for k, d in cu.items()}
HURUF = {"nahco3": "N", "alga": "A", "molase": "M"}
OFFSET = {"nahco3": -0.12, "alga": 0.0, "molase": 0.12}
vmax = sesi.volume_log_mL.max() * 1.5

def tren_dengan_dosis(f):
    fig = plt.figure(figsize=(21, 14.5))
    luar = gridspec.GridSpec(3, 5, figure=fig, hspace=0.32, wspace=0.18, top=0.94, bottom=0.05, left=0.04, right=0.99)
    y_all = pd.concat([d[f] for d in cu.values()])
    ylim = (np.nanpercentile(y_all, 0.5), np.nanpercentile(y_all, 99.5))
    xmax = max((d.timestamp.iloc[-1] - d.timestamp.iloc[0]).total_seconds() / 86400 for d in cu.values()) + 0.5
    for n_panel, k in enumerate(KULTUR):
        dalam = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=luar[n_panel], height_ratios=[3, 1.3], hspace=0.05)
        a = fig.add_subplot(dalam[0]); b = fig.add_subplot(dalam[1], sharex=a)
        d = cu[k]; t0 = d.timestamp.iloc[0]
        x = (d.timestamp - t0).dt.total_seconds() / 86400
        for k2, h2 in harian.items():
            if k2 != k:
                m2 = h2.groupby("hari_i")[f].mean(); a.plot(m2.index + 0.5, m2, color="#CCCCCC", lw=0.7)
        a.plot(x, d[f], color="#7A9CC6" if k >= 10 else "#D98C8C", lw=0.5, alpha=0.8)
        m = harian[k].groupby("hari_i")[f].mean()
        a.plot(m.index + 0.5, m, "o-", color="#173F73" if k >= 10 else "#9E2A2A", lw=1.8, ms=3)
        a.set_ylim(ylim); a.set_xlim(-0.3, xmax); a.tick_params(labelbottom=False)
        ss = sesi[sesi.kultur == k]
        judul = " ".join(f"{HURUF[j]}:{(ss.jenis == j).sum()}/{ss[ss.jenis == j].volume_log_mL.sum():,.0f}mL" for j in DOSIS)
        a.set_title(f"K{k}  ({judul})", fontsize=8.5, color="#173F73" if k >= 10 else "#9E2A2A")
        if n_panel % 5 == 0: a.set_ylabel(f"{NAMA[f]} {('(' + SATUAN[f] + ')') if SATUAN[f] else ''}")
        for j in DOSIS:
            sj = ss[(ss.jenis == j) & (ss.volume_log_mL > 0)]
            xs = sj.hari + OFFSET[j] * 0.3
            b.vlines(xs, 0.1, sj.volume_log_mL, color=WARNA[j], lw=1.0, alpha=0.85)
            iso = sj[sj.terisolasi]
            b.scatter(iso.hari + OFFSET[j] * 0.3, iso.volume_log_mL, s=9, color="black", zorder=3)
            lj = lt[(lt.kultur == k) & (lt.jenis == j)]
            b.scatter((lj.waktu - t0).dt.total_seconds() / 86400, lj.lab_mL, marker="D", s=22, facecolor="none",
                      edgecolor=WARNA[j], lw=1.1, zorder=4)
        b.set_yscale("log"); b.set_ylim(0.1, vmax); b.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        b.tick_params(labelsize=7); b.grid(axis="y", color="#EEEEEE", lw=0.5)
        if n_panel % 5 == 0: b.set_ylabel("mL", fontsize=8)
        if n_panel >= 9: b.set_xlabel("Hari kultur")
    ax_l = fig.add_subplot(luar[14]); ax_l.axis("off")
    h = [mpl.lines.Line2D([], [], color="#9E2A2A", marker="o", ms=3, lw=1.8, label="rata-rata harian K1–K9 (awal)"),
         mpl.lines.Line2D([], [], color="#173F73", marker="o", ms=3, lw=1.8, label="rata-rata harian K10–K16 (akhir)"),
         mpl.lines.Line2D([], [], color="#7A9CC6", lw=0.8, label="nilai per 15 menit"),
         mpl.lines.Line2D([], [], color="#CCCCCC", lw=0.8, label="run lain (harian)")]
    h += [mpl.lines.Line2D([], [], color=WARNA[j], lw=2, label=f"dosis {NAMA_DOSIS[j]} (tinggi = mL, log pompa)") for j in DOSIS]
    h += [mpl.lines.Line2D([], [], color="black", marker="o", ls="", ms=3, label="sesi terisolasi (±6 j)"),
          mpl.lines.Line2D([], [], color="grey", marker="D", ls="", mfc="none", ms=5, label="volume di lembar lab")]
    ax_l.legend(handles=h, loc="center", fontsize=8.5)
    fig.suptitle(f"Tren {NAMA[f]} per run dengan rincian dosis (volume per sesi, log pompa vs lembar lab)", y=0.985, fontsize=13)
    simpan(fig, f"g10_tren_{f}_dengan_dosis")

for f in SENSOR:
    tren_dengan_dosis(f)
""")

md("## 7. Angka kunci\nDibaca dari berkas hasil; pembahasan di bawah harus sesuai dengan angka ini.")
code(r"""
pj = pd.read_csv(OUT / "inventaris_dosis_per_jenis.csv")
inv = pd.read_csv(OUT / "inventaris_dosis_per_run.csv")
dr = pd.read_csv(OUT / "dosis_respons_spearman.csv")
bd = pd.read_csv(OUT / "volume_harian_pompa_vs_lab.csv")
sp6 = sesi[sesi.status == "dipakai"]
print("Sesi total:", len(sesi), "| dipakai:", len(sp6), "| terisolasi:", int(sp6.terisolasi.sum()),
      f"({100 * sp6.terisolasi.mean():.0f}%)")
print(pj.round(1).to_string(index=False))
top4 = inv.groupby("kultur").n_sesi.sum().sort_values(ascending=False)
print("Run dengan sesi terbanyak:", top4.head(4).to_dict(), f"= {100 * top4.head(4).sum() / top4.sum():.0f}% sesi")
print("Dosis-respons (Spearman volume vs efek 6 j):"); print(dr.round(3).to_string(index=False))
iso = sp6[sp6.terisolasi]
print("Sesi terisolasi per run:", iso.kultur.value_counts().sort_index().to_dict())
ef = pd.read_csv(OUT / "efek_per_sesi.csv.gz")
e6 = ef[np.isclose(ef.jam, 6)].merge(sp6[["sesi_id", "jenis", "terisolasi", "kelas_volume"]], on="sesi_id")
for jenis, f in PASANGAN:
    g = e6[(e6.jenis == jenis) & (e6.sensor == f)]
    print(f"{jenis:>7} -> {f:<4} efek 6 j median: terisolasi {g[g.terisolasi].efek.median():+.3g} (n={g.terisolasi.sum()}), "
          f"tercampur {g[~g.terisolasi].efek.median():+.3g} (n={(~g.terisolasi).sum()}); per volume "
          + ", ".join(f"{c} {g[g.kelas_volume == c].efek.median():+.3g}" for c in ["kecil", "sedang", "besar"]))
kv = sp6.groupby(["jenis", "kelas_volume"]).kultur.agg(lambda x: sorted(x.unique()))
print("Run di tiap kelas volume:"); print(kv.to_string())
t = bd.groupby("jenis")[["pompa_mL", "lab_mL"]].sum()
print("Total volume pada hari lab (run dgn lembar berisi angka):"); print(t.round(1))
""")

md(r"""
## 8. Pembahasan (cara menjelaskannya)

**1. Berapa banyak dosis yang diberikan?** (bagian 4, Gambar 6.1, 6.4)
- Ada **1.382 sesi dosis** di 14 run: NaHCO₃ 615 sesi (6.073 mL menurut log pompa), molase 532 sesi (4.203 mL), alga 235
  sesi (3.736 mL).
- Volume per sesi kecil: median 0,7 mL (NaHCO₃), 0,8 mL (molase), dan 4,7 mL (alga).
- Pembagiannya sangat timpang. K11, K14, K12, dan K10 memegang 74% sesi. K11 dan K14 diberi ratusan sesi kecil (K14: 255
  sesi NaHCO₃, total hanya 166 mL), sedangkan K10 menerima volume total terbesar (±1,4–1,7 L per jenis).

**2. Dosis hampir selalu bertumpuk.** (Gambar 6.1, 6.2)
- Dari 793 waktu pemberian dosis, **55% berisi dua jenis dosis atau lebih pada saat yang sama**, dan 19% berisi ketiganya.
  Di K16 ketiga jenis selalu diberikan bersamaan.
- Dari 538 sesi yang punya plasebo cocok, **hanya 70 (13%) yang terisolasi** (tidak ada dosis lain ±6 jam). Hampir
  semuanya ada di run awal (K9: 25, K5: 13, K8: 8, K4: 7, K1: 6).
- Artinya, efek molase tidak bisa dipisahkan dari efek NaHCO₃ dan alga yang diberikan pada waktu yang sama.

**3. Volumenya sendiri tidak pasti.** (bagian 5, Gambar 6.3)
- Pada hari-hari yang tercatat di lembar lab, log pompa mencatat molase 1.464 mL vs 378 mL di lembar lab, dan NaHCO₃
  3.650 mL vs 416 mL. Alga paling dekat (1.079 vs 820 mL).
- Banyak hari dengan dosis di log pompa tetapi 0 di lembar lab (titik di sumbu kiri Gambar 6.3). Titik yang tepat di
  garis 1:1 hampir semuanya K4.

**4. Kurva efek: tidak ada respons yang searah fisika.** (Gambar 6.5)
- Molase → COD, 6 jam: sesi terisolasi **−4,9 mg/L** (25 sesi, median 54 mL) dan sesi tercampur +2,3 mg/L (189 sesi).
  Keduanya jauh dari kenaikan yang diharapkan bila log pompa benar.
- NaHCO₃ → pH, 6 jam: terisolasi −0,036, tercampur +0,027. **Tandanya berlawanan**, jadi tidak konsisten.
- Alga → TSS: terisolasi −4,8 mg/L, tercampur +25 mg/L. Lagi-lagi tidak konsisten.

**5. Tidak ada hubungan dosis–respons.** (Gambar 6.6, 6.7)
- Kalau dosis berpengaruh, sesi bervolume besar seharusnya memberi efek terbesar. Yang terjadi: molase → COD 6 jam
  kecil +4,4, sedang +6,1, besar **−23 mg/L**. Korelasi volume–efek ρ = 0,04 (p = 0,60).
- NaHCO₃ → pH justru berkorelasi **negatif** dengan volume (ρ = −0,42), berlawanan dengan harapan. Ini bukan efek
  dosis. Kelompok "kecil" hampir seluruhnya berasal dari K12, K14, dan K16, sedangkan kelompok "besar" dari run awal,
  sehingga perbandingan volume sebenarnya membandingkan run yang berbeda. Di antara sesi terisolasi saja, korelasinya
  hilang (ρ = −0,09).

**6. Contoh kejadian.** (Gambar 6.9)
- Dosis molase terisolasi terbesar menurut log pompa (K1 hari 12, 280 mL; K9 hari 10,9, 108 mL) tidak menaikkan COD.
  COD terus turun mengikuti tren, sama seperti waktu plasebo.
- Kalau 280 mL molase benar-benar masuk, COD seharusnya naik ratusan mg/L. Ini konsisten dengan lembar lab K1, yang
  mencatat hanya 3,5 mL.

**Kesimpulan untuk presentasi.** Data kultivasi memberi 1.382 sesi dosis. Tetapi (a) dosis sering diberikan bersamaan
dan berdekatan, sehingga hanya 13% yang bisa diamati sendiri, (b) volume di log pompa tidak cocok dengan lembar lab, dan
(c) baik kurva efek, kelompok volume, maupun contoh kejadian tidak menunjukkan respons yang searah fisika atau sebanding
dengan volume. Karena itu efek dosis belum bisa dipelajari dari data ini. Percobaan berikutnya perlu dosis satu jenis per
waktu, jeda ≥ 6–12 jam, dan volume yang dicatat serta diverifikasi.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("->", sys.argv[1])

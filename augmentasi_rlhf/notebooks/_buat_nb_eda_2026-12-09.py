"""Bangun notebook EDA pola & efek dosis (9 Des 2026). Jalankan: python buat_nb_eda.py <path .ipynb>"""
import sys

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# EDA pola data dan efek dosis — 14 kultur mikroalga POME

**Tujuan.** Melihat (1) pola data sensor 14 kultur: tren per hari, pola harian (siang–malam), hubungan antar sensor, dan beda antar kultur; (2) pola pemberian dosis (NaHCO3, alga, molase): kapan, seberapa sering, di kultur mana; (3) apakah sensor berubah sesudah dosis, dibanding waktu tanpa dosis yang sebanding.

**Metode efek dosis (event study + plasebo).** Untuk tiap sesi dosis: perubahan sensor = nilai sesudah dosis dikurangi rata-rata 1 jam sebelum dosis. Pembandingnya adalah *plasebo*: waktu-waktu tanpa dosis di kultur yang sama, pada jam yang mirip (±1 jam, mengontrol siklus siang–malam) dan fase kultur yang mirip (±2 hari). Efek = perubahan sesudah dosis − median perubahan plasebo. Unit uji = **kultur** (bukan baris): efek per kultur diuji dengan Wilcoxon lintas kultur, lalu koreksi Holm lintas 12 sensor.

**Batasan data yang perlu diingat** (dihitung dari folder data kultivasi saja, `augmentasi_rlhf/provenans_data_kultivasi_2026-12-13.py`):
- COD, DO, TDS, pH, dan suhu air sama persis dengan nilai lembar lab/analog pada jam sampling di 14 run, dan interpolasi linear titik lab harian menjelaskan 97–99,8% variasinya. Dinamika di bawah 1 hari untuk sensor-sensor ini sebaiknya tidak dianggap bukti fisik.
- K1–K9 dan K10–K16 di notebook ini hanya dibedakan sebagai **kultur awal** dan **kultur akhir** (urutan waktu). Tidak ada bukti bahwa alat sensornya berganti di antara keduanya.
- Volume dosis di log pompa tidak cocok dengan lembar lab (mis. K1 280 mL vs 3,5 mL), jadi notebook ini memakai **ada/tidaknya** dosis, bukan besarnya.
- Dosis yang sering (mis. tiap ±2 jam) membuat jendela sesudah dosis tercampur dosis berikutnya; jumlah sesi yang tercampur dilaporkan.

Notebook ini hanya analisis eksploratif data nyata (tidak ada model yang dilatih, jadi tidak ada split latih/validasi). Semua hasil hitungan disimpan ke disk lebih dulu; sel gambar hanya membaca berkas.
""")

md("## 1. Konfigurasi dan reproduksibilitas\nSemua parameter analisis, jalur berkas, dan palet warna ditetapkan di sini.")
code(r"""
import os, sys, json
from pathlib import Path

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
os.chdir(ROOT)                       # DATASET_PATH di timevae_similar relatif ke augmentasi_rlhf/
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TIMEVAE_PAKAI_K5", "1")   # 14 kultur (K5 ikut), sama dgn analisis LOCO

SEED = 0
TANGGAL = "2026-12-09"
OUT = ROOT / "outputs" / f"eda_pola_dosis_{TANGGAL}"
FIG = OUT / "gambar"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(exist_ok=True)

BIN_MENIT = 15
BIN_PER_JAM = 60 // BIN_MENIT
BASE_BIN = 1 * BIN_PER_JAM           # garis dasar = rata-rata 1 jam sebelum dosis
H_BIN = 12 * BIN_PER_JAM             # kurva respons sampai 12 jam sesudah dosis
HORIZON_JAM = [1, 3, 6, 12]          # horizon yang diuji
GAP_SESI_BIN = 2                     # bin dosis berjarak <= 30 menit = satu sesi
PLASEBO_HARI, PLASEBO_JAM = 2.0, 1.0 # pencocokan plasebo: fase kultur +-2 hari, jam +-1 jam
MIN_KULTUR_UJI = 5                   # Wilcoxon hanya bila >= 5 kultur punya efek

DOSIS = {"nahco3": "nahco3_dose", "alga": "algae_dose", "molase": "molasses_dose"}
SENSOR = ["cod", "bod", "toc", "tss", "ph", "do", "tds", "nh3", "water_temp", "air_temp", "humidity", "solar_radiation"]
NAMA = {"cod": "COD", "bod": "BOD", "toc": "TOC", "tss": "TSS", "ph": "pH", "do": "DO", "tds": "TDS", "nh3": "NH3",
        "water_temp": "Suhu air", "air_temp": "Suhu udara", "humidity": "Kelembapan", "solar_radiation": "Cahaya di air"}
SATUAN = {"cod": "mg/L", "bod": "mg/L", "toc": "mg/L", "tss": "mg/L", "ph": "", "do": "mg/L", "tds": "mg/L", "nh3": "mg/L",
          "water_temp": "°C", "air_temp": "°C", "humidity": "%", "solar_radiation": "W/m²"}
CUACA = ["air_temp", "humidity"]     # kontrol negatif: udara di luar reaktor, tidak mungkin dipengaruhi dosis
# Catatan: solar_radiation = 1_irradiance = cahaya yang sampai ke sensor AIR (dipengaruhi lampu & kekeruhan, mis. dosis alga),
# dan suhu air bisa sedikit berubah krn cairan dosis -> keduanya BUKAN kontrol negatif.
# Arah yang diharapkan secara fisika (+1 = naik sesudah dosis)
HARAPAN = {("molase", "cod"): 1, ("molase", "bod"): 1, ("molase", "toc"): 1,
           ("nahco3", "ph"): 1, ("nahco3", "tds"): 1, ("alga", "tss"): 1}
KULTUR_AWAL = set(range(1, 10))      # K1-K9 = kultur awal, K10-K16 = kultur akhir (urutan waktu saja)

CONFIG = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, list, dict, set))}
CONFIG = {k: (sorted(v) if isinstance(v, set) else v) for k, v in CONFIG.items()}
CONFIG["HARAPAN"] = {f"{a}->{b}": s for (a, b), s in HARAPAN.items()}
CONFIG["ROOT"], CONFIG["OUT"] = str(ROOT), str(OUT)
json.dump({k: v for k, v in CONFIG.items() if k not in ("FIG",)}, open(OUT / "config.json", "w"), indent=1, default=str)
print("hasil ->", OUT)
""")

md("## 2. Impor dan palet warna\nSatu palet (Rainbow Pastels) untuk semua gambar: warna pastel untuk isian, versi yang dipertajam untuk garis, penanda, dan teks.")
code(r"""
import colorsys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, spearmanr
from timevae_similar import DATASET_PATH, load_cultures

np.random.seed(SEED)

PASTEL = ["#FFADAD", "#FFD6A5", "#FDFFB6", "#CAFFBF", "#9BF6FF", "#A0C4FF", "#BDB2FF", "#FFC6FF"]

def tajamkan(hex_, batas=0.6, l_baru=0.42):
    # Warna terlalu terang -> gelapkan & jenuhkan agar terbaca di latar putih
    r, g, b = mpl.colors.to_rgb(hex_)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    if l > batas:
        l, s = l_baru, min(1.0, s * 1.1 + 0.15)
    return mpl.colors.to_hex(colorsys.hls_to_rgb(h, l, s))

TAJAM = [tajamkan(c) for c in PASTEL]
WARNA_DOSIS = {"nahco3": TAJAM[5], "alga": TAJAM[3], "molase": TAJAM[1]}
ISIAN_DOSIS = {"nahco3": PASTEL[5], "alga": PASTEL[3], "molase": PASTEL[1]}
WARNA_PERIODE = {"K1–K9 (awal)": TAJAM[0], "K10–K16 (akhir)": TAJAM[6]}
CMAP_DIV = mpl.colors.LinearSegmentedColormap.from_list("pastel_div", [TAJAM[5], "#FFFFFF", TAJAM[0]])

mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
                     "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.prop_cycle": mpl.cycler(color=TAJAM)})

def simpan_gambar(fig, nama):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{nama}.{ext}", bbox_inches="tight")
    print("gambar ->", FIG / f"{nama}.png")

def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = ~np.isnan(p)
    q = p[ok]; o = np.argsort(q); m = len(q)
    adj = np.maximum.accumulate((m - np.arange(m)) * q[o]).clip(max=1.0)
    tmp = np.empty(m); tmp[o] = adj; out[ok] = tmp
    return out

fig, ax = plt.subplots(figsize=(6, 0.9))
for i, (p, t) in enumerate(zip(PASTEL, TAJAM)):
    ax.add_patch(plt.Rectangle((i, 0.5), 1, 0.5, color=p)); ax.add_patch(plt.Rectangle((i, 0), 1, 0.5, color=t))
ax.set_xlim(0, 8); ax.set_ylim(0, 1); ax.axis("off"); ax.set_title("Palet: atas = isian pastel, bawah = garis/teks (dipertajam)")
plt.show()
""")

md("## 3. Memuat data dan cek kewajaran\nData nyata 14 kultur (bin 15 menit) lewat pemuat yang sama dengan semua analisis LOCO. Dicek: jumlah kultur, urutan waktu, tidak ada celah atau nilai kosong, dan rentang tiap sensor.")
code(r"""
cu = load_cultures(DATASET_PATH)
KULTUR = sorted(cu)
assert len(KULTUR) == 14 and 3 not in KULTUR and 15 not in KULTUR, KULTUR
for k, d in cu.items():
    assert d["timestamp"].is_monotonic_increasing, k
    assert (d["timestamp"].diff().dropna() == pd.Timedelta(minutes=BIN_MENIT)).all(), f"celah waktu di K{k}"
    assert d[SENSOR + list(DOSIS.values())].notna().all().all(), f"NaN di K{k}"
    assert (d[list(DOSIS.values())] >= 0).all().all(), f"dosis negatif di K{k}"

def periode(k):
    return "K1–K9 (awal)" if k in KULTUR_AWAL else "K10–K16 (akhir)"

info = pd.DataFrame([{"kultur": k, "periode": periode(k), "mulai": d.timestamp.iloc[0], "n_bin": len(d),
                      "durasi_hari": (d.timestamp.iloc[-1] - d.timestamp.iloc[0]).total_seconds() / 86400}
                     for k, d in cu.items()])
info.to_csv(OUT / "info_kultur.csv", index=False)
display(info)
semua = pd.concat([d.assign(kultur=k) for k, d in cu.items()], ignore_index=True)
display(semua[SENSOR].describe(percentiles=[0.05, 0.5, 0.95]).T.round(2))
display(semua[semua.kultur == KULTUR[0]].head(3))
""")

md("## 4. Hitung pola data\nSemua ringkasan pola dihitung sekali dan disimpan:\n- **harian**: rata-rata tiap sensor per hari kultur (hari ke-0 = awal kultur, bukan tanggal kalender);\n- **siang–malam**: simpangan dari rata-rata bergerak 24 jam, dikelompokkan per jam;\n- **korelasi**: korelasi Spearman antar perubahan per jam (dipakai perubahan, bukan nilai, agar tren tidak membuat korelasi palsu);\n- **beda antar kultur**: sd rata-rata antar kultur dibanding sd di dalam kultur.")
code(r"""
harian, diurnal, ubah_jam, var_rows = [], [], [], []
for k, d in cu.items():
    d = d.set_index("timestamp")
    hari = ((d.index - d.index[0]).total_seconds() // 86400).astype(int)
    harian.append(d[SENSOR].groupby(hari).mean().rename_axis("hari").reset_index().assign(kultur=k, periode=periode(k)))
    tren = d[SENSOR].rolling(24 * BIN_PER_JAM, center=True, min_periods=12 * BIN_PER_JAM).mean()
    dev = (d[SENSOR] - tren).groupby(d.index.hour).mean()
    diurnal.append(dev.rename_axis("jam").reset_index().assign(kultur=k))
    ubah_jam.append(d[SENSOR].resample("1h").mean().diff().dropna().assign(kultur=k))
harian = pd.concat(harian, ignore_index=True)
diurnal = pd.concat(diurnal, ignore_index=True)
ubah_jam = pd.concat(ubah_jam, ignore_index=True)
assert harian.kultur.nunique() == diurnal.kultur.nunique() == 14

kor = ubah_jam[SENSOR].corr(method="spearman")
rata_kultur = semua.groupby("kultur")[SENSOR].mean()
sd_dalam = semua.groupby("kultur")[SENSOR].std().median()
variabilitas = pd.DataFrame({"sd_antar_kultur": rata_kultur.std(), "sd_dalam_kultur_median": sd_dalam})
variabilitas["rasio_antar_dalam"] = variabilitas.sd_antar_kultur / variabilitas.sd_dalam_kultur_median
amplitudo = (diurnal.groupby("kultur")[SENSOR].agg(lambda s: s.max() - s.min()).median()
             / semua.groupby("kultur")[SENSOR].std().median()).rename("amplitudo_harian_per_sd")
variabilitas = variabilitas.join(amplitudo).rename_axis("sensor").reset_index()

harian.to_csv(OUT / "pola_harian.csv", index=False)
diurnal.to_csv(OUT / "pola_siang_malam.csv", index=False)
kor.rename_axis("sensor").to_csv(OUT / "korelasi_perubahan_per_jam.csv")
variabilitas.to_csv(OUT / "variabilitas_sensor.csv", index=False)
display(variabilitas.round(2))
""")

md("## 5. Hitung pola dosis (sesi)\nBin dosis yang berjarak ≤ 30 menit digabung menjadi satu **sesi**. Per sesi dicatat: kultur, jenis, waktu mulai, hari kultur, jam, dan jumlah bin. Volume dicatat tetapi tidak dipakai (log pompa tidak andal).")
code(r"""
def sesi(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    pecah = np.flatnonzero(np.diff(idx) > GAP_SESI_BIN) + 1
    return [(g[0], g[-1]) for g in np.split(idx, pecah)]

rows = []
for k, d in cu.items():
    t0 = d.timestamp.iloc[0]
    for jenis, col in DOSIS.items():
        for a, b in sesi(d[col].to_numpy() > 0):
            t = d.timestamp.iloc[a]
            rows.append({"kultur": k, "periode": periode(k), "jenis": jenis, "i_mulai": a, "n_bin": b - a + 1,
                         "waktu": t, "hari": (t - t0).total_seconds() / 86400, "jam": t.hour + t.minute / 60,
                         "volume_log": d[col].iloc[a:b + 1].sum()})
sesi_df = pd.DataFrame(rows).sort_values(["kultur", "i_mulai"]).reset_index(drop=True)
assert sesi_df.groupby(["kultur", "jenis"]).i_mulai.is_monotonic_increasing.all()
sesi_df.to_csv(OUT / "sesi_dosis.csv", index=False)
jumlah = sesi_df.pivot_table(index="kultur", columns="jenis", values="i_mulai", aggfunc="count", fill_value=0).reindex(KULTUR, fill_value=0)
display(jumlah.T)
print("Total sesi:", len(sesi_df), "| per jenis:", sesi_df.jenis.value_counts().to_dict())
""")

md(r"""
## 6. Hitung efek dosis (event study + plasebo)
Untuk tiap kultur dan sensor:
1. Respons di setiap titik waktu j: `R[j, h] = x[j+h] − rata-rata(x[j−4 … j−1])`, h = 0 … 12 jam.
2. **Kandidat plasebo** = titik j tanpa dosis jenis apa pun dari 1 jam sebelum sampai 12 jam sesudah.
3. Untuk tiap sesi dosis: plasebo yang cocok = kandidat dengan selisih fase ≤ 2 hari dan selisih jam ≤ 1 jam. Efek sesi = respons sesi − median respons plasebo yang cocok. Sesi tanpa plasebo cocok dibuang (dicatat).
4. Efek per kultur = median efek sesi. Uji: Wilcoxon atas kultur (≥ 5 kultur), Holm lintas 12 sensor per (jenis dosis, horizon).

**Dua metrik tambahan** (dihitung di bawah, penjelasan di bagian 7):
- *efek baku*: median efek lintas kultur dibagi sebaran respons plasebo (IQR/1,349), agar efek antar sensor yang satuannya berbeda bisa dibandingkan;
- *kesepakatan arah*: bagian kultur yang efeknya searah fisika (mis. molase → COD naik).
""")
code(r"""
from numpy.lib.stride_tricks import sliding_window_view

def respons_semua(x: np.ndarray) -> np.ndarray:
    # R[j, h] utk j = BASE_BIN .. n-H_BIN-1 (baris lain NaN)
    n = len(x); R = np.full((n, H_BIN + 1), np.nan)
    base = sliding_window_view(x, BASE_BIN).mean(axis=1)          # base[i] = mean x[i:i+BASE_BIN]
    maju = sliding_window_view(x, H_BIN + 1)                       # maju[j] = x[j:j+H_BIN+1]
    j = np.arange(BASE_BIN, n - H_BIN)
    R[j] = maju[j] - base[j - BASE_BIN][:, None]
    return R

kurva, sesi_log = [], []
for k, d in cu.items():
    n = len(d)
    hari = (d.timestamp - d.timestamp.iloc[0]).dt.total_seconds().to_numpy() / 86400
    jam = (d.timestamp.dt.hour + d.timestamp.dt.minute / 60).to_numpy()
    ada_dosis = (d[list(DOSIS.values())] > 0).any(axis=1).to_numpy().astype(int)
    cs = np.concatenate([[0], np.cumsum(ada_dosis)])
    j = np.arange(n)
    lo, hi = np.clip(j - BASE_BIN, 0, n), np.clip(j + H_BIN + 1, 0, n)
    bersih = (cs[hi] - cs[lo] == 0) & (j >= BASE_BIN) & (j < n - H_BIN)
    kand = np.flatnonzero(bersih)
    R = {f: respons_semua(d[f].to_numpy(float)) for f in SENSOR}
    sebaran = {f: np.nanpercentile(R[f][kand], 75, axis=0) - np.nanpercentile(R[f][kand], 25, axis=0) for f in SENSOR}
    ss = sesi_df[sesi_df.kultur == k]
    for jenis in DOSIS:
        efek = {f: [] for f in SENSOR}
        for r in ss[ss.jenis == jenis].itertuples():
            i = r.i_mulai
            if not (BASE_BIN <= i < n - H_BIN):
                sesi_log.append({"kultur": k, "jenis": jenis, "i_mulai": i, "status": "terpotong ujung data"}); continue
            dj = np.abs(jam[kand] - jam[i]); dj = np.minimum(dj, 24 - dj)
            cocok = kand[(np.abs(hari[kand] - hari[i]) <= PLASEBO_HARI) & (dj <= PLASEBO_JAM)]
            lain = (cs[min(i + 6 * BIN_PER_JAM + 1, n)] - cs[i + r.n_bin]) > 0   # dosis lain dlm 6 jam sesudah sesi
            if not len(cocok):
                sesi_log.append({"kultur": k, "jenis": jenis, "i_mulai": i, "status": "tanpa plasebo cocok"}); continue
            sesi_log.append({"kultur": k, "jenis": jenis, "i_mulai": i, "status": "dipakai", "n_plasebo": len(cocok),
                             "dosis_lain_6j": bool(lain)})
            for f in SENSOR:
                efek[f].append(R[f][i] - np.median(R[f][cocok], axis=0))
        for f in SENSOR:
            if efek[f]:
                E = np.vstack(efek[f])
                kurva.append(pd.DataFrame({"kultur": k, "periode": periode(k), "jenis": jenis, "sensor": f,
                                           "jam": np.arange(H_BIN + 1) / BIN_PER_JAM, "efek": np.median(E, axis=0),
                                           "sebaran_plasebo": sebaran[f] / 1.349, "n_sesi": len(E)}))
kurva = pd.concat(kurva, ignore_index=True)
sesi_log = pd.DataFrame(sesi_log)
assert np.isfinite(kurva.efek).all()
kurva.to_csv(OUT / "efek_dosis_kurva_per_kultur.csv", index=False)
sesi_log.to_csv(OUT / "efek_dosis_log_sesi.csv", index=False)
print(sesi_log.groupby(["jenis", "status"]).size().unstack(fill_value=0))
pakai = sesi_log[sesi_log.status == "dipakai"]
print("Sesi dipakai yg diikuti dosis lain <= 6 j:", f"{pakai.dosis_lain_6j.mean():.0%}")
""")

code(r"""
# Uji per (jenis, sensor, horizon): unit = kultur
uji = []
for (jenis, f), g in kurva.groupby(["jenis", "sensor"], sort=False):
    for H in HORIZON_JAM:
        t = g[np.isclose(g.jam, H)]
        e = t.efek.to_numpy(); n_k = len(e)
        p = wilcoxon(e).pvalue if n_k >= MIN_KULTUR_UJI and np.any(e != 0) else np.nan
        arah = HARAPAN.get((jenis, f))
        uji.append({"jenis": jenis, "sensor": f, "horizon_jam": H, "n_kultur": n_k, "median_efek": np.median(e),
                    "efek_baku": np.median(e) / np.median(t.sebaran_plasebo) if np.median(t.sebaran_plasebo) > 0 else np.nan,
                    "frac_kultur_naik": float(np.mean(e > 0)),
                    "arah_harapan": arah if arah else 0,
                    "kesepakatan_arah": float(np.mean(np.sign(e) == arah)) if arah else np.nan,
                    "p_wilcoxon": p})
uji = pd.DataFrame(uji)
uji["p_holm"] = np.nan
for _, idx in uji.groupby(["jenis", "horizon_jam"]).groups.items():
    uji.loc[idx, "p_holm"] = holm(uji.loc[idx, "p_wilcoxon"])
uji["bermakna"] = uji.p_holm < 0.05
uji.to_csv(OUT / "efek_dosis_ringkasan.csv", index=False)
display(uji[uji.bermakna].round(3))
display(uji[uji.arah_harapan != 0].round(3))
""")

md(r"""
## 7. Mengapa dua metrik tambahan

**Efek baku (median efek ÷ sebaran plasebo).** COD (ratusan mg/L) dan pH (satuan kecil) tidak bisa dibandingkan langsung. Membagi efek dengan sebaran perubahan wajar di waktu tanpa dosis memberi ukuran "seberapa besar efek dibanding derau biasa di kultur itu". Nilai sekitar 0,1 berarti efek tenggelam dalam derau; nilai ≥ 0,5 berarti efek terlihat jelas di atas derau.

**Kesepakatan arah fisika.** Uji Wilcoxon hanya melihat apakah median ≠ 0. Untuk pasangan yang punya harapan fisika (molase → COD/BOD/TOC naik, NaHCO3 → pH/TDS naik, alga → TSS naik), metrik ini menghitung bagian kultur yang efeknya searah. Ini menunjukkan apakah efek **konsisten antar kultur**, hal yang penting bagi world model yang harus bekerja di kultur baru (LOCO).

**Kontrol negatif.** Suhu udara dan kelembapan diukur di luar reaktor, jadi tidak mungkin dipengaruhi dosis. (Cahaya di air bukan kontrol: nilainya ikut lampu dan kekeruhan.) Bila sensor ini ikut "berefek", berarti waktu dosis berkaitan dengan cuaca atau rutinitas, bukan dengan dosis itu sendiri.
""")

md("## 8. Gambar\nSemua sel di bawah hanya membaca berkas di folder hasil, jadi gambar bisa diubah tanpa menghitung ulang.")
code(r"""
info = pd.read_csv(OUT / "info_kultur.csv")
harian = pd.read_csv(OUT / "pola_harian.csv")
diurnal = pd.read_csv(OUT / "pola_siang_malam.csv")
kor = pd.read_csv(OUT / "korelasi_perubahan_per_jam.csv", index_col=0)
variabilitas = pd.read_csv(OUT / "variabilitas_sensor.csv")
sesi_df = pd.read_csv(OUT / "sesi_dosis.csv")
kurva = pd.read_csv(OUT / "efek_dosis_kurva_per_kultur.csv")
uji = pd.read_csv(OUT / "efek_dosis_ringkasan.csv")
KULTUR = sorted(info.kultur)
""")

md("### 8.1 Tren harian sensor utama\nTiap garis = satu kultur; warna = kultur awal (K1–K9) atau akhir (K10–K16).")
code(r"""
UTAMA = ["cod", "tss", "ph", "do", "tds", "nh3"]
fig, axs = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
for ax, f in zip(axs.flat, UTAMA):
    for k, g in harian.groupby("kultur"):
        ax.plot(g.hari, g[f], color=WARNA_PERIODE[g.periode.iloc[0]], lw=1.1, alpha=0.8)
        ax.text(g.hari.iloc[-1], g[f].iloc[-1], f" K{k}", fontsize=6.5, color=WARNA_PERIODE[g.periode.iloc[0]], va="center")
    ax.set_title(NAMA[f]); ax.set_ylabel(f"{NAMA[f]} ({SATUAN[f]})" if SATUAN[f] else NAMA[f])
for ax in axs[1]: ax.set_xlabel("Hari kultur")
fig.legend([plt.Line2D([], [], color=c, lw=2) for c in WARNA_PERIODE.values()], WARNA_PERIODE.keys(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Rata-rata harian per kultur", y=1.01)
fig.tight_layout(); simpan_gambar(fig, "01_tren_harian"); plt.show()
""")

md("### 8.1b Rincian tren harian tiap fitur per kultivasi (dengan waktu dosis)\nSatu gambar per sensor (12 fitur), masing-masing berisi 14 panel (satu per kultivasi) dengan skala sumbu-Y yang sama agar mudah dibandingkan. Garis abu-abu = 13 kultur lain sebagai pembanding; garis berwarna = kultur pada panel tersebut. Pita di bagian atas tiap panel menandai waktu sesi dosis (`N` = NaHCO3, `A` = alga, `M` = molase; jumlah sesi tiap jenis ditulis di judul panel).")
code(r"""
FIG_RINCI = FIG / "tren_harian_per_kultur"
FIG_RINCI.mkdir(exist_ok=True)
per_k = {k: g.sort_values("hari") for k, g in harian.groupby("kultur")}
sesi_k = {k: g for k, g in sesi_df.groupby("kultur")}
Y_DOSIS = {"nahco3": 0.955, "alga": 0.91, "molase": 0.865}
KODE_DOSIS = {"nahco3": "N", "alga": "A", "molase": "M"}

leg_handles = [plt.Line2D([], [], color=c, lw=2, label=lbl) for lbl, c in WARNA_PERIODE.items()]
leg_handles.append(plt.Line2D([], [], color="0.80", lw=1.2, label="Kultur lain"))
for jenis, label_d in [("nahco3", "Dosis NaHCO3 (N)"), ("alga", "Dosis alga (A)"), ("molase", "Dosis molase (M)")]:
    leg_handles.append(plt.Line2D([], [], color=WARNA_DOSIS[jenis], marker="|", linestyle="None", ms=8, mew=1.8, label=label_d))

for idx, f in enumerate(SENSOR, 1):
    ymin, ymax = float(harian[f].min()), float(harian[f].max())
    span = max(ymax - ymin, 1e-6)
    ylo = max(0.0, ymin - 0.05 * span) if ymin >= 0 else ymin - 0.05 * span
    yhi = ymax + 0.28 * span

    fig, axs = plt.subplots(3, 5, figsize=(14.5, 7.6), sharex=True, sharey=True)
    for ax, k in zip(axs.flat, KULTUR):
        for k2, g2 in per_k.items():
            if k2 != k:
                ax.plot(g2.hari, g2[f], color="0.86", lw=0.65, zorder=1)
        g = per_k[k]
        c = WARNA_PERIODE[g.periode.iloc[0]]
        ax.plot(g.hari, g[f], color=c, lw=1.8, marker="o", ms=2.0, zorder=3)
        ax.plot([0, 1], [0.83, 0.83], transform=ax.transAxes, color="0.90", lw=0.6, zorder=2)

        sk = sesi_k.get(k)
        cnt = {j: 0 for j in DOSIS}
        if sk is not None:
            for jenis, y_pos in Y_DOSIS.items():
                sj = sk[sk.jenis == jenis]
                cnt[jenis] = len(sj)
                if len(sj):
                    ax.scatter(sj.hari, np.full(len(sj), y_pos), transform=ax.get_xaxis_transform(),
                               s=22, marker="|", color=WARNA_DOSIS[jenis], linewidths=1.1, alpha=0.85, zorder=4)

        ringkas_d = " ".join(f"{KODE_DOSIS[j]}:{cnt[j]}" for j in DOSIS)
        ax.set_title(f"K{k} ({ringkas_d})", color=c, fontweight="bold", fontsize=8.8)
        ax.set_ylim(ylo, yhi)
        ax.grid(axis="y", color="0.92", lw=0.6)
        ax.set_xticks([0, 5, 10, 15, 20, 25])

    ax_leg = axs.flat[-1]
    ax_leg.axis("off")
    ax_leg.legend(handles=leg_handles, loc="center", fontsize=8.8)
    ylab = f"{NAMA[f]} ({SATUAN[f]})" if SATUAN[f] else NAMA[f]
    for ax in axs[:, 0]:
        ax.set_ylabel(ylab)
    for ax in axs[2, :4]:
        ax.set_xlabel("Hari kultur")
    axs[1, 4].set_xlabel("Hari kultur")
    axs[1, 4].tick_params(labelbottom=True)
    ket = " (kontrol udara)" if f in CUACA else ""
    fig.suptitle(f"Tren harian {NAMA[f]}{ket} per kultivasi + sesi dosis", y=1.01, fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_RINCI / f"{idx:02d}_{f}.{ext}", bbox_inches="tight")
    print("gambar ->", FIG_RINCI / f"{idx:02d}_{f}.png")
    plt.show()
    plt.close(fig)
""")

md("### 8.2 Pola siang–malam\nSimpangan dari rata-rata 24 jam, per jam. Garis = median 14 kultur, pita = rentang antar-kuartil.")
code(r"""
fig, axs = plt.subplots(3, 4, figsize=(14, 8), sharex=True)
for ax, f in zip(axs.flat, SENSOR):
    q = diurnal.groupby("jam")[f].quantile([0.25, 0.5, 0.75]).unstack()
    warna = TAJAM[7] if f in CUACA else TAJAM[5]
    ax.fill_between(q.index, q[0.25], q[0.75], color=PASTEL[7] if f in CUACA else PASTEL[5], alpha=0.8, lw=0)
    ax.plot(q.index, q[0.5], color=warna, lw=1.8); ax.axhline(0, color="0.6", lw=0.7)
    ax.set_title(NAMA[f] + (" (kontrol)" if f in CUACA else "")); ax.set_ylabel(SATUAN[f] or "satuan pH")
for ax in axs[-1]: ax.set_xlabel("Jam"); ax.set_xticks([0, 6, 12, 18, 24])
fig.suptitle("Pola siang–malam: simpangan dari rata-rata bergerak 24 jam", y=1.01)
fig.tight_layout(); simpan_gambar(fig, "02_pola_siang_malam"); plt.show()
""")

md("### 8.3 Hubungan antar sensor dan beda antar kultur")
code(r"""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.15, 1]})
lab = [NAMA[s] for s in kor.index]
im = a1.imshow(kor.values, cmap=CMAP_DIV, vmin=-1, vmax=1)
a1.set_xticks(range(len(lab)), lab, rotation=60, ha="right"); a1.set_yticks(range(len(lab)), lab)
for i in range(len(lab)):
    for j in range(len(lab)):
        a1.text(j, i, f"{kor.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
a1.set_title("Korelasi Spearman perubahan per jam (gabungan 14 kultur)")
fig.colorbar(im, ax=a1, shrink=0.8, label="ρ")
v = variabilitas.set_index("sensor").loc[SENSOR]
y = np.arange(len(SENSOR))
a2.barh(y - 0.2, v.rasio_antar_dalam, 0.4, color=PASTEL[0], edgecolor=TAJAM[0], label="sd antar kultur ÷ sd dalam kultur")
a2.barh(y + 0.2, v.amplitudo_harian_per_sd, 0.4, color=PASTEL[4], edgecolor=TAJAM[4], label="amplitudo siang–malam ÷ sd dalam kultur")
a2.set_yticks(y, [NAMA[s] for s in SENSOR]); a2.invert_yaxis(); a2.axvline(1, color="0.6", lw=0.7)
a2.set_xlabel("Rasio (tanpa satuan)"); a2.legend(loc="lower right", fontsize=8); a2.set_title("Sumber variasi per sensor")
fig.tight_layout(); simpan_gambar(fig, "03_korelasi_variabilitas"); plt.show()
""")

md("### 8.4 Pola pemberian dosis\nKiri: kapan tiap sesi dosis terjadi (hari kultur). Kanan atas: jam pemberian. Kanan bawah: jumlah sesi per kultur.")
code(r"""
fig = plt.figure(figsize=(14, 6.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1])
a1 = fig.add_subplot(gs[:, 0]); a2 = fig.add_subplot(gs[0, 1]); a3 = fig.add_subplot(gs[1, 1])
geser = {"nahco3": -0.22, "alga": 0.0, "molase": 0.22}
for jenis, g in sesi_df.groupby("jenis"):
    yy = g.kultur.map({k: i for i, k in enumerate(KULTUR)}) + geser[jenis]
    a1.scatter(g.hari, yy, s=9, marker="|", color=WARNA_DOSIS[jenis], label=jenis, linewidths=1.2)
a1.set_yticks(range(len(KULTUR)), [f"K{k}" for k in KULTUR]); a1.invert_yaxis()
a1.set_xlabel("Hari kultur"); a1.set_title("Waktu sesi dosis per kultur"); a1.legend(loc="lower right", markerscale=2)
bins = np.arange(0, 25, 1)
for jenis in DOSIS:
    a2.hist(sesi_df[sesi_df.jenis == jenis].jam, bins=bins, histtype="step", lw=1.6, color=WARNA_DOSIS[jenis], label=jenis)
a2.set_xlabel("Jam"); a2.set_ylabel("Jumlah sesi"); a2.set_title("Jam pemberian dosis"); a2.set_xticks([0, 6, 12, 18, 24])
jm = sesi_df.pivot_table(index="kultur", columns="jenis", values="hari", aggfunc="count", fill_value=0).reindex(KULTUR, fill_value=0)
bawah = np.zeros(len(KULTUR))
for jenis in DOSIS:
    vals = jm.get(jenis, pd.Series(0, index=KULTUR)).to_numpy()
    a3.bar(range(len(KULTUR)), vals, bottom=bawah, color=ISIAN_DOSIS[jenis], edgecolor=WARNA_DOSIS[jenis], label=jenis); bawah += vals
a3.set_xticks(range(len(KULTUR)), [f"K{k}" for k in KULTUR], rotation=60); a3.set_ylabel("Jumlah sesi"); a3.set_title("Sesi per kultur")
fig.tight_layout(); simpan_gambar(fig, "04_pola_dosis"); plt.show()
""")

md("### 8.5 Kurva efek dosis\nEfek = perubahan sesudah dosis − perubahan plasebo. Garis = median antar kultur, pita = rentang antar-kuartil kultur, garis tipis = tiap kultur. Nilai 0 = tidak beda dari waktu tanpa dosis.")
code(r"""
PILIH = ["cod", "tss", "ph", "do", "tds", "nh3", "air_temp"]
fig, axs = plt.subplots(len(DOSIS), len(PILIH), figsize=(17, 7.5), sharex=True)
for r, jenis in enumerate(DOSIS):
    for c, f in enumerate(PILIH):
        ax = axs[r, c]; g = kurva[(kurva.jenis == jenis) & (kurva.sensor == f)]
        if g.empty:
            ax.text(0.5, 0.5, "tidak ada sesi", transform=ax.transAxes, ha="center"); continue
        for _, gk in g.groupby("kultur"):
            ax.plot(gk.jam, gk.efek, color=ISIAN_DOSIS[jenis], lw=0.6, alpha=0.9)
        q = g.groupby("jam").efek.quantile([0.25, 0.5, 0.75]).unstack()
        ax.fill_between(q.index, q[0.25], q[0.75], color=ISIAN_DOSIS[jenis], alpha=0.6, lw=0)
        ax.plot(q.index, q[0.5], color=WARNA_DOSIS[jenis], lw=2); ax.axhline(0, color="0.4", lw=0.8)
        lim = np.nanpercentile(np.abs(g.efek), 95) * 1.2
        ax.set_ylim(-lim, lim)
        if r == 0: ax.set_title(NAMA[f] + (" (kontrol)" if f in CUACA else ""))
        if c == 0: ax.set_ylabel(f"{jenis}\nefek ({SATUAN[f] or 'pH'})")
        else: ax.set_ylabel(SATUAN[f] or "pH")
        ax.text(0.98, 0.04, f"n={g.kultur.nunique()} kultur", transform=ax.transAxes, ha="right", fontsize=7, color="0.35")
for ax in axs[-1]: ax.set_xlabel("Jam sesudah dosis")
fig.suptitle("Efek dosis vs plasebo (median per kultur)", y=1.01)
fig.tight_layout(); simpan_gambar(fig, "05_kurva_efek_dosis"); plt.show()
""")

md("### 8.6 Ringkasan efek: efek baku per sensor dan jenis dosis\nWarna = efek baku (median efek ÷ sebaran plasebo); `*` = bermakna setelah Holm (p < 0,05); kotak tebal = pasangan yang punya harapan arah fisika.")
code(r"""
fig, axs = plt.subplots(2, 2, figsize=(16, 7.5), sharey=True)
for ax, H in zip(axs.flat, HORIZON_JAM):
    t = uji[uji.horizon_jam == H].pivot(index="jenis", columns="sensor", values="efek_baku").reindex(index=list(DOSIS), columns=SENSOR)
    s = uji[uji.horizon_jam == H].pivot(index="jenis", columns="sensor", values="bermakna").reindex(index=list(DOSIS), columns=SENSOR)
    im = ax.imshow(t.values, cmap=CMAP_DIV, vmin=-1, vmax=1, aspect="auto")
    for i, jenis in enumerate(DOSIS):
        for j, f in enumerate(SENSOR):
            val = t.values[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}" + ("*" if s.values[i, j] == True else ""), ha="center", va="center", fontsize=8)
            if (jenis, f) in HARAPAN:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="0.15", lw=1.6))
    ax.set_xticks(range(len(SENSOR)), [NAMA[f] for f in SENSOR], rotation=45, ha="right")
    ax.set_yticks(range(len(DOSIS)), list(DOSIS)); ax.set_title(f"{H} jam sesudah dosis")
fig.tight_layout(); fig.colorbar(im, ax=axs, shrink=0.7, label="efek baku")
simpan_gambar(fig, "06_ringkasan_efek_baku"); plt.show()
""")

md("### 8.7 Kesepakatan arah fisika per kultur (6 jam)\nTiap titik = efek satu kultur (efek baku); segitiga = kultur di luar ±6. Garis 0 = tidak ada efek; arah yang diharapkan fisika = ke kanan.")
code(r"""
H = 6
BATAS_X = 6   # titik di luar batas digambar sbg segitiga di tepi (sebaran plasebo kultur itu sangat kecil)
pas = list(HARAPAN)
fig, ax = plt.subplots(figsize=(8, 4.2))
for y, (jenis, f) in enumerate(pas):
    g = kurva[(kurva.jenis == jenis) & (kurva.sensor == f) & np.isclose(kurva.jam, H)]
    if g.empty: continue
    eb = g.efek / g.sebaran_plasebo.replace(0, np.nan)
    jit = np.full(len(eb), y) + np.random.default_rng(y).uniform(-0.15, 0.15, len(eb))
    luar = eb.abs() > BATAS_X
    ax.scatter(eb[~luar], jit[~luar], s=28, color=ISIAN_DOSIS[jenis], edgecolor=WARNA_DOSIS[jenis], zorder=3)
    ax.scatter(np.sign(eb[luar]) * BATAS_X * 0.97, jit[luar], s=40, marker=">", color=WARNA_DOSIS[jenis], zorder=3)
    ax.plot([eb.median()] * 2, [y - 0.3, y + 0.3], color=WARNA_DOSIS[jenis], lw=2.5)
    u = uji[(uji.jenis == jenis) & (uji.sensor == f) & (uji.horizon_jam == H)].iloc[0]
    ax.text(1.02, y, f"searah {u.kesepakatan_arah:.0%}, p_holm {u.p_holm:.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8)
ax.axvline(0, color="0.4", lw=0.8); ax.set_xlim(-BATAS_X, BATAS_X)
ax.set_yticks(range(len(pas)), [f"{a} → {NAMA[b]}" for a, b in pas]); ax.invert_yaxis()
ax.set_xlabel("Efek baku per kultur (efek ÷ sebaran plasebo)"); ax.set_title(f"Efek {H} jam sesudah dosis, pasangan dengan harapan fisika")
fig.tight_layout(); simpan_gambar(fig, "07_kesepakatan_arah"); plt.show()
""")

md("## 9. Angka kunci untuk pembahasan\nDibaca dari berkas hasil; teks pembahasan di bawah harus sesuai dengan angka ini.")
code(r"""
log = pd.read_csv(OUT / "efek_dosis_log_sesi.csv")
pk = log[log.status == "dipakai"]
print("Sesi dosis:", len(sesi_df), "| dipakai:", len(pk), "| dibuang:", log.status.value_counts().to_dict())
print(f"Sesi dipakai yang diikuti dosis lain dalam 6 jam: {pk.dosis_lain_6j.mean():.0%}")
print("\nSel bermakna (Holm) per horizon:")
print(uji.groupby("horizon_jam").bermakna.sum().to_string())
print("\nSel bermakna, rinci:")
print(uji[uji.bermakna][["jenis", "sensor", "horizon_jam", "n_kultur", "median_efek", "efek_baku", "p_holm"]].round(3).to_string(index=False))
print("\nPasangan berharapan fisika:")
print(uji[uji.arah_harapan != 0][["jenis", "sensor", "horizon_jam", "n_kultur", "efek_baku", "kesepakatan_arah", "p_holm"]].round(3).to_string(index=False))
print("\n|efek baku| median per kelompok sensor (semua jenis & horizon):")
print(uji.assign(kel=np.where(uji.sensor.isin(CUACA), "udara (kontrol)", "di dalam reaktor")).groupby("kel").efek_baku.apply(lambda s: s.abs().median()).round(3).to_string())
print("\nVariabilitas:"); print(variabilitas.round(2).to_string(index=False))
""")

md(r"""
## 10. Pembahasan
Angka di bawah berasal dari bagian 9 (berkas di `outputs/eda_pola_dosis_2026-12-09/`).

**Pola data.**
- COD turun tajam di semua kultur, dari median ±3.360 mg/L di hari 0 ke < 500 mg/L sekitar hari ke-8; DO dan pH cenderung naik. Karena tren ini, variasi COD/BOD/TOC di dalam satu kultur lebih besar daripada beda antar kultur (rasio antar/dalam 0,51).
- Sebaliknya, NH3 (rasio 5,66), TDS (4,01), dan pH (1,76) jauh lebih berbeda **antar kultur** daripada di dalam kultur: tiap kultur punya "level" sendiri yang stabil. pH K1–K7 umumnya lebih tinggi (±9,3–10) daripada K8–K16 (±8,5–9,3). Ini sesuai temuan sebelumnya bahwa generator perlu pengkondisian per kultur.
- Pola siang–malam kecil dibanding sebaran di dalam kultur (amplitudo ≤ 0,3 sd), kecuali cahaya di air (0,50). COD/BOD/TOC memuncak sekitar pukul 18. Perlu diingat, COD K1–K9 adalah interpolasi lab, sehingga pola di bawah 1 hari tidak bisa dianggap fisik.
- Perubahan per jam hampir tidak berkorelasi antar sensor, kecuali COD–TOC (ρ 0,99) dan COD/TOC–BOD (ρ ≈ 0,69). TOC kemungkinan besar turunan dari COD, jadi bukan informasi baru.

**Pola dosis.**
- Ada 1.382 sesi dosis (NaHCO3 615, molase 532, alga 235), tetapi sangat tidak merata: K11 (355), K14 (339), K12 (206), dan K10 (116) menyumbang ±74 %, sementara K1, K2, K4 hanya beberapa sesi.
- Di banyak kultur, ketiga jenis dosis diberikan bersamaan atau berdekatan (gambar 8.4), sehingga efek satu jenis dosis sulit dipisahkan dari jenis lain.

**Efek dosis.**
- Hanya 538 dari 1.382 sesi yang punya plasebo cocok (827 tanpa plasebo, 17 terpotong ujung data). Dari yang dipakai, 79 % diikuti dosis lain dalam 6 jam, jadi jendela respons hampir selalu tercampur.
- Setelah koreksi Holm, hanya **1 dari 144 uji** yang bermakna: alga → TDS pada 1 jam (+23,7 mg/L, efek baku 0,59, 13 kultur). Pasangan ini bukan harapan fisika utama.
- Pasangan yang punya harapan fisika **tidak ada yang bermakna**. Kesepakatan arah antar kultur 38–77 %, umumnya dekat 50 % (seperti lempar koin). Molase → COD/BOD/TOC bahkan cenderung negatif pada 3–12 jam (efek baku −0,03 sampai −0,26). Yang paling konsisten adalah NaHCO3 → TDS (searah di 62–77 % kultur), tetapi tetap tidak bermakna.
- Kontrol negatif menunjukkan sumber bias. Suhu udara dan kelembapan (di luar reaktor) punya |efek baku| median 0,078, sedangkan sensor di dalam reaktor 0,128: hanya ±1,6 kali "derau" kontrol. Suhu air dan TDS naik pada 6–12 jam sesudah **semua** jenis dosis dengan besar yang hampir sama (efek baku suhu air 0,51–0,67; TDS 12 jam 0,89). Efek yang sama untuk dosis yang berbeda lebih cocok dijelaskan oleh **waktu/rutinitas pemberian dosis** (mis. diberikan saat reaktor sedang menghangat), bukan oleh isi dosisnya.

**Keterbatasan analisis ini.** Plasebo dicocokkan per jam dan fase, tetapi syarat "tanpa dosis 12 jam" membuat plasebo condong ke periode yang jarang didosis. Volume dosis tidak dipakai karena log pompa tidak andal. Unit uji adalah kultur (n = 13), sehingga efek kecil sulit terdeteksi.
""")
md(r"""
## 11. Kesimpulan dan langkah berikutnya
- **Pola data:** tren COD turun adalah pola terkuat di dalam kultur; NH3, TDS, dan pH terutama berbeda **antar kultur**. Pola siang–malam kecil.
- **Pola dosis:** sangat tidak merata antar kultur, dan jenis dosis sering diberikan bersamaan.
- **Efek dosis:** di data nyata tidak terlihat efek dosis yang searah fisika dan konsisten antar kultur. Hampir semua sesi tercampur dosis berikutnya, dan pola sesudah dosis yang tampak (suhu air, TDS) muncul sama untuk semua jenis dosis, jadi lebih mungkin berasal dari waktu pemberian. Ini sejalan dengan temuan 14 Nov dan 26–27 Nov, serta dengan hasil bahwa world model tidak bisa memanfaatkan informasi dosis.
- **Implikasi untuk augmentasi/RLHF:** data sintetis yang meniru data nyata tidak akan membawa efek dosis yang kuat, karena data nyatanya sendiri tidak memuatnya. Efek dosis untuk RLHF perlu sumber lain (percobaan terkontrol, data lab per dosis, atau pengetahuan fisika yang eksplisit).
- **Langkah berikut:** (1) ulangi analisis khusus K10–K16 (kultur akhir, dosis paling banyak); (2) uji sesi "bersih" (tanpa dosis lain 6 jam) dengan plasebo yang lebih longgar; (3) cocokkan dengan lembar treatment lab untuk volume dosis yang benar.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("->", sys.argv[1])

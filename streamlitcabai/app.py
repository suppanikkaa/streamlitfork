"""
Prediksi Harga Cabai Rawit Merah (SDG 2) - aplikasi Streamlit
Data dibaca dari folder data/ di samping file ini.
Angka yang tidak bisa dihitung dari file (tuning, parameter, hari raya, waktu inferensi)
disalin dari output notebook 03/05/06 dan diberi keterangan sumber.

Jalankan:  streamlit run app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

st.set_page_config(page_title="Prediksi Harga Cabai Rawit (SDG 2)", page_icon="🌶️", layout="wide")

def find_data_dir():
    """Cari folder data tanpa konfigurasi: env SDG2_DATA, lalu beberapa lokasi umum di sekitar app.py."""
    import os
    env = os.environ.get("SDG2_DATA")
    if env and Path(env).is_dir():
        return Path(env)
    here = Path(__file__).resolve().parent
    bases = [here, here.parent, Path.cwd(), Path.cwd().parent]
    cands = []
    for b in bases:
        cands += [b / "data", b / "files" / "data", b]
    for c in cands:
        if c.is_dir() and ((c / "pred_test_all_models.csv").exists() or (c / "harga_harian.csv").exists() or (c / "train.csv").exists()):
            return c
    return here / "data"


DATA = find_data_dir()

# --- Varian deploy tanpa data di repo: unduh CSV dari Google Drive saat start ---
import urllib.request
DRIVE_FILES = {
    "pred_test_all_models.csv": "14HF3IURrRjJ4NE6OedKdCBecQA1sPN-1",
    "train.csv": "1e6BV_t9o0tO6dJmwlycHjyCtXjWEtwy1",
    "val.csv": "1PY0Rhnu0YY1m1K0xwRZD144QFBPnwmM6",
    "test.csv": "1P4rKeHS6ZTOnv8sLexF5i7W23AnsSUrC",
    "pred_val_model1.csv": "118MdizNnCGCNpLhfk8PYSeO1rpxPS0hS",
    "pred_val_model2_tuned.csv": "1kYOXDfx8R7eTxNOCE9lPFZXxOZN0wUML",
    "pred_val_model3_v0.csv": "1_EHX8xIwOIpb2CAWDgBtgeCIvvO69Z05",
    "pred_val_model3_final.csv": "1682tX8LZMb28s_D3GOR-RQ0w1xyDqJ64",
    "feature_importance_xgb.csv": "1dUeA52j6-5sKhgTBlpye13L8Wh9igezi",
    "ridge_alpha_sweep.csv": "1JKm0RNRusjbQJYS8DS-JC9qhNmhkZH5z",
}
def ensure_data():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, fid in DRIVE_FILES.items():
        p = DATA / name
        if p.exists():
            continue
        url = f"https://drive.google.com/uc?export=download&id={fid}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(p, "wb") as f:
                f.write(r.read())
            print(f"downloaded {name} ({p.stat().st_size} bytes)")
        except Exception as exc:
            print(f"FAILED {name}: {exc}")
ensure_data()

# --- Model terlatih: unduh dari Google Drive saat start (tidak masuk repo) ---
MODEL_FILES = {
    "model1_baseline.joblib": "1ZaoYLLHg5q_ttzdtQsNgRCJha5eW_8FL",
    "x_scaler.joblib": "1soha2HGyCO6xwoovio4RORybVfSyC3Ld",
    "model2_advanced_tuned.joblib": "1rrA9Yemkbm9wdERh7vqYgiPRiV5T-yci",
    "model3_lstm_best.keras": "1mRup4FL1b6hKsQ5lmtxLvCHKKYLDlgvm",
    "y_scaler.joblib": "1yYCbAVGyCbO-OQw_XRC9CO9EBrr7jPIS",
}
def ensure_models():
    import shutil
    model_dir = REPO_ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, fid in MODEL_FILES.items():
        p = model_dir / name
        if p.exists():
            continue
        url = f"https://drive.google.com/uc?export=download&id={fid}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(p, "wb") as f:
                f.write(r.read())
            print(f"downloaded model {name} ({p.stat().st_size} bytes)")
        except Exception as exc:
            print(f"FAILED model {name}: {exc}")
    # train.csv untuk LSTM (h_scaler): salin dari data/ ke data/processed/
    processed_dir = REPO_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    src_train = DATA / "train.csv"
    dst_train = processed_dir / "train.csv"
    if src_train.exists() and not dst_train.exists():
        shutil.copy2(src_train, dst_train)
        print(f"copied train.csv to {dst_train}")
ensure_models()

KOMODITAS = "cabai rawit merah"
SATUAN = "Rp/kg"

# ---------------------------------------------------------------------
# Angka dari output notebook (tidak bisa dihitung ulang dari file di data/)
# ---------------------------------------------------------------------
RIDGE_VAL = {"sebelum": 1305.11, "sesudah": 1119.23}           # notebook 05, VALIDATION
XGB_RASIO = {"sebelum": 2.74, "sesudah": 1.71}                 # Val MAE / Train MAE
XGB_LEVEL_VAL = 1322.02                                        # XGBoost target level (tuned), VALIDATION
LSTM_PARAM = {"v0": 4897, "final": 10401}
N_JENDELA_LATIH_LSTM = 1026                                    # X_train (1026, 14, 1)
# Notebook 06 sel 13, TEST. dekat_hari_raya = 1 jika <= 7 hari dari hari raya terdekat.
HARI_RAYA = pd.DataFrame(
    {
        "Naif": [712.97, 1132.43],
        "Ridge": [717.02, 1128.68],
        "XGBoost": [649.87, 1046.15],
        "LSTM": [1427.36, 2722.29],
    },
    index=["Hari biasa", "Dekat hari raya"],
)
# Notebook 06 sel 9: waktu satu kali predict() pada SELURUH test set (225 sampel), sekali ukur.
INFERENSI_MS_TOTAL = {"Naif": 0.09, "Ridge": 0.60, "XGBoost": 9.76, "LSTM": 522.46}

MODEL_TEST_COL = {
    "Naif": "y_pred_naif",
    "Ridge": "y_pred_model1_ridge",
    "XGBoost": "y_pred_model2_xgboost",
    "LSTM": "y_pred_model3_lstm",
}
TEST_MAE_NOTEBOOK = {"Naif": 753.99, "Ridge": 757.27, "XGBoost": 688.62, "LSTM": 1553.97}

LSTM_PENYEBAB = [
    {
        "judul": "Target level, bukan selisih (penyebab terbesar)",
        "isi": "Ridge dan XGBoost memprediksi perubahan harian lalu menambahkannya ke harga kemarin; LSTM memprediksi harga absolut "
        "lalu dikembalikan lewat inverse_transform (notebook 05 sel 16).",
        "bukti": "Dua model selisih menempel di Naif, satu-satunya model level meleset jauh. XGBoost mode level yang sudah di-tuning pun "
        f"tetap buruk (Val {1322.02:,.2f} vs {1076.79:,.2f} untuk mode selisih).".replace(",", "§").replace(".", ",").replace("§", "."),
    },
    {
        "judul": "Input univariat tanpa fitur kalender dan volatilitas",
        "isi": "LSTM_EXTRA_COLS kosong, sehingga jendela input hanya (14, 1): 14 hari harga. XGBoost memakai 14 fitur termasuk dekat_hari_raya dan roll_std.",
        "bukti": "Dekat hari raya MAE LSTM 2.722,29 vs XGBoost 1.046,15 (2,6x). Di hari biasa pun LSTM 2,2x lebih buruk, jadi ini penyebab nomor dua.",
    },
    {
        "judul": "Sampel kecil untuk deep learning",
        "isi": f"Sekitar {N_JENDELA_LATIH_LSTM:,} jendela latih lawan 10.401 parameter pada model final (4.897 pada v0).".replace(",", "."),
        "bukti": "Regularisasi tanpa tambahan kapasitas memperburuk hasil (Exp_2 paling buruk, Val 2.843,24); regularisasi baru membantu saat kapasitas ikut naik (Exp_3).",
    },
    {
        "judul": "Sensitivitas MinMaxScaler terhadap pergeseran distribusi",
        "isi": "y_scaler di-fit hanya pada train (2022-2024). Bila distribusi harga di test bergeser, prediksi level lebih mudah meleset dibanding prediksi selisih.",
        "bukti": "Desember 2025 (bulan paling volatil): MAE LSTM 3.624,30 vs XGBoost 1.553,08. Galat terbesar terjadi saat harga melonjak mendadak. "
        "Catatan: Dropout hanya aktif saat training; argumen yang tepat adalah regularisasi berat pada data kecil.",
    },
]


# ---------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------
def idn(x, d=2):
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


LBL = {"val": "🟦 VALIDATION", "test": "🟧 TEST", "cv": "🟩 CV (train)"}


@st.cache_data(show_spinner=False)
def load(name, dates=()):
    p = DATA / name
    if not p.exists():
        return None
    return pd.read_csv(p, parse_dates=list(dates))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


@st.cache_data(show_spinner=False)
def block_bootstrap_ci(d, L=7, n=3000, seed=1):
    d = np.asarray(d)
    rng = np.random.default_rng(seed)
    N = len(d)
    nb = int(np.ceil(N / L))
    out = []
    for _ in range(n):
        st_ = rng.integers(0, N - L + 1, nb)
        idx = np.concatenate([np.arange(s, s + L) for s in st_])[:N]
        out.append(d[idx].mean())
    return np.percentile(out, [2.5, 97.5])


@st.cache_data(show_spinner=False)
def load_harga():
    h = load("harga_harian.csv", ("tanggal",))
    if h is not None:
        return h
    parts = []
    for sp in ("train", "val", "test"):
        d = load(f"{sp}.csv", ("tanggal",))
        if d is None or "harga" not in d.columns:
            return None
        parts.append(d[["tanggal", "harga"]].assign(split=sp))
    return pd.concat(parts, ignore_index=True)


harga = load_harga()
test = load("pred_test_all_models.csv", ("target_date",))


@st.cache_data(show_spinner=False)
def load_val():
    """Gabungkan file prediksi validation yang ADA. Hanya pred_val_model1.csv yang wajib."""
    D = ("target_date",)
    base = load("pred_val_model1.csv", D)
    if base is None:
        return None
    v = base.rename(columns={"y_pred_model1": "Ridge (model 1)", "y_pred_naif": "Naif"})

    def add(fname, mapping):
        nonlocal v
        x = load(fname, D)
        if x is None:
            return False
        m = {k: n for k, n in mapping.items() if k in x.columns}
        v = v.merge(x[["target_date", *m]].rename(columns=m), on="target_date", how="left")
        return True

    if not add("pred_val_model2_tuned.csv", {"y_pred_model2_before": "XGBoost sebelum tuning", "y_pred_model2_tuned": "XGBoost tuned"}):
        add("pred_val_model2.csv", {"y_pred_model2": "XGBoost sebelum tuning"})
    add("pred_val_model3_final.csv", {"y_pred_lstm_final": "LSTM final"})
    add("pred_val_model3_v0.csv", {"y_pred_lstm_v0": "LSTM v0"})
    return v


val = load_val()

if test is not None:
    TEST_MAE = {m: mae(test["y_true"], test[c]) for m, c in MODEL_TEST_COL.items()}
else:
    TEST_MAE = dict(TEST_MAE_NOTEBOOK)


# Validation MAE dari notebook 05; dipakai bila file prediksi validation yang bersangkutan tidak ada.
VAL_NB = {"Naif": 1114.01, "XGB_before": 1131.01, "XGB_tuned": 1076.79, "LSTM_v0": 2981.81, "LSTM_final": 2264.66}


def val_mae(key, col):
    if val is not None and col in val.columns and val[col].notna().all():
        return mae(val.y_true, val[col])
    return VAL_NB[key]


def val_plot_cols(cols):
    return [c for c in cols if val is not None and c in val.columns]


def pct_vs_naif(v):
    return (v - TEST_MAE["Naif"]) / TEST_MAE["Naif"] * 100


def need(name):
    st.error(f"File `data/{name}` tidak ditemukan. Letakkan di folder data/ di samping app.py.")
    st.stop()


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
SECTIONS = [
    "1. Ringkasan eksekutif",
    "2. EDA (Bab 4)",
    "3. Tren harga",
    "4. Fitur & persiapan data",
    "5. Ridge",
    "6. XGBoost",
    "7. LSTM",
    "8. Prediksi vs aktual",
    "9. Evaluasi test set (Bab 9.2)",
    "10. Diagnosis & rencana lanjutan",
    "11. Prediksi Live (API PIHPS)",
]
st.sidebar.title("🌶️ SDG 2 · Harga Cabai Rawit")
page = st.sidebar.radio("Navigasi", SECTIONS, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown(
    "**Status proyek**\n\n- Test set: **sudah dibuka** (notebook 06)\n- API Live: **aktif** (`/harga/historis`)\n- Model tersimpan: cek `models/`"
)
with st.sidebar.expander("📂 Status data"):
    st.caption(f"Folder: `{DATA}`")
    cek = [
        ("pred_test_all_models.csv", ["pred_test_all_models.csv"]),
        ("harga (harga_harian / train+val+test)", ["harga_harian.csv", "train.csv"]),
        ("pred_val_model1.csv", ["pred_val_model1.csv"]),
        ("pred_val_model2(_tuned).csv", ["pred_val_model2_tuned.csv", "pred_val_model2.csv"]),
        ("pred_val_model3_v0.csv", ["pred_val_model3_v0.csv"]),
        ("pred_val_model3_final.csv", ["pred_val_model3_final.csv"]),
        ("feature_importance_xgb.csv", ["feature_importance_xgb.csv"]),
        ("ridge_alpha_sweep.csv", ["ridge_alpha_sweep.csv"]),
    ]
    for nama, alts in cek:
        st.write(("✅ " if any((DATA / a).exists() for a in alts) else "⚪ ") + nama)
    st.caption("⚪ = tidak ada; app memakai angka notebook atau menyembunyikan grafik terkait.")

st.sidebar.caption(
    "Label warna: 🟦 validation · 🟧 test · 🟩 CV pada data latih. Angka dari split berbeda tidak pernah dicampur."
)


# ---------------------------------------------------------------------
# 1. Ringkasan
# ---------------------------------------------------------------------
def page_ringkasan():
    if test is None:
        need("pred_test_all_models.csv")
    st.title("Ringkasan eksekutif")
    st.caption(f"Prediksi harga harian {KOMODITAS} ({SATUAN}), agregat 6 provinsi Jawa · test set {len(test)} hari ({test.target_date.min():%d %b %Y} - {test.target_date.max():%d %b %Y})")

    gain = -pct_vs_naif(TEST_MAE["XGBoost"])
    st.success(
        f"**Vonis ({LBL['test']}):** XGBoost menang di test set. MAE {idn(TEST_MAE['XGBoost'])} vs Naif {idn(TEST_MAE['Naif'])}, "
        f"lebih baik {idn(gain)}%."
    )
    cols = st.columns(4)
    for c, (m, v) in zip(cols, TEST_MAE.items()):
        delta = None if m == "Naif" else f"{pct_vs_naif(v):+.2f}% vs Naif".replace(".", ",")
        c.metric(f"{m} · Test MAE", idn(v), delta, delta_color="inverse")

    df = pd.DataFrame({"Model": list(TEST_MAE), "Test MAE": list(TEST_MAE.values())})
    fig = px.bar(df, x="Model", y="Test MAE", text="Test MAE", title=f"Test MAE ({SATUAN}), makin rendah makin baik")
    fig.update_traces(texttemplate="%{text:,.2f}", textposition="outside")
    st.plotly_chart(fig, width="stretch")

    d = (test.y_true - test.y_pred_naif).abs() - (test.y_true - test.y_pred_model2_xgboost).abs()
    lo, hi = block_bootstrap_ci(d.values)
    win = float((d > 0).mean())
    st.markdown("#### Cara membaca hasil ini dengan jujur")
    st.markdown(
        f"- **XGBoost** unggul {idn(gain)}% atas Naif. Selisih rata-rata {idn(d.mean(), 1)} Rp/kg per hari, dengan selang 95% "
        f"(block bootstrap, blok 7 hari) {idn(lo,1)} sampai {idn(hi,1)}, sehingga tidak mencakup nol. "
        f"Tetapi XGBoost hanya lebih akurat daripada Naif pada **{win*100:.0f}% hari**: keunggulannya datang dari galat besar yang lebih kecil, bukan dari menang setiap hari.\n"
        f"- **Ridge** ({idn(TEST_MAE['Ridge'])}) praktis sama dengan Naif, bahkan {idn(pct_vs_naif(TEST_MAE['Ridge']))}% lebih buruk. Ridge tidak mengalahkan baseline.\n"
        f"- **LSTM** ({idn(TEST_MAE['LSTM'])}) memiliki galat {idn(TEST_MAE['LSTM']/TEST_MAE['Naif'],1)}x Naif.\n"
        "- Semua model punya MAE test **lebih rendah** daripada validation. Periode test lebih tenang, jadi angka test dan validation tidak boleh dibandingkan langsung antarsplit; yang adil adalah membandingkan model dalam split yang sama."
    )
    v = {
        "Naif": val_mae("Naif", "Naif"),
        "Ridge (tuned)": RIDGE_VAL["sesudah"],
        "XGBoost (tuned)": val_mae("XGB_tuned", "XGBoost tuned"),
        "LSTM (final)": val_mae("LSTM_final", "LSTM final"),
    }
    t = {"Naif": TEST_MAE["Naif"], "Ridge (tuned)": TEST_MAE["Ridge"], "XGBoost (tuned)": TEST_MAE["XGBoost"], "LSTM (final)": TEST_MAE["LSTM"]}
    tab = pd.DataFrame({"Validation MAE": v, "Test MAE": t})
    st.markdown("**Validation vs test, tiap model** (validation: dihitung dari file bila ada, selain itu dari notebook 05)")
    st.dataframe(tab.style.format(lambda x: idn(x)), width="stretch")


# ---------------------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------------------
def page_eda():
    if harga is None:
        need("harga_harian.csv")
    st.title("EDA (Bab 4)")
    d = harga.copy()
    st.caption(f"{len(d):,} hari, {d.tanggal.min():%d %b %Y} - {d.tanggal.max():%d %b %Y}, tanpa hari yang hilang.".replace(",", "."))
    g = d.groupby("split").agg(hari=("harga", "size"), rata2=("harga", "mean"), std=("harga", "std"), minimum=("harga", "min"), maksimum=("harga", "max"))
    d["abs_diff"] = d.groupby("split")["harga"].diff().abs()
    g["rata2 |perubahan harian|"] = d.groupby("split")["abs_diff"].mean()
    g = g.loc[["train", "val", "test"]]
    st.dataframe(g.style.format(lambda x: idn(x, 0) if x > 100 else idn(x, 0)), width="stretch")
    st.caption("Validation paling volatil (rata-rata perubahan harian terbesar) dan test paling tenang. Ini menjelaskan mengapa MAE test lebih rendah dari validation untuk semua model.")

    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(d, x="harga", color="split", nbins=50, barmode="overlay", opacity=0.6, title=f"Distribusi harga ({SATUAN})"), width="stretch")
    d["hari"] = d.tanggal.dt.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    c2.plotly_chart(px.box(d, x="hari", y="harga", category_orders={"hari": order}, title="Harga per hari dalam seminggu"), width="stretch")
    d["bulan"] = d.tanggal.dt.month
    m = d.groupby("bulan")["harga"].mean().reset_index()
    st.plotly_chart(px.line(m, x="bulan", y="harga", markers=True, title="Rata-rata harga per bulan kalender (semua tahun)"), width="stretch")


# ---------------------------------------------------------------------
# 3. Tren
# ---------------------------------------------------------------------
def page_tren():
    if harga is None:
        need("harga_harian.csv")
    st.title("Tren harga")
    d = harga.copy()
    d["MA7"] = d.harga.rolling(7).mean()
    d["MA30"] = d.harga.rolling(30).mean()
    fig = go.Figure()
    fig.add_scatter(x=d.tanggal, y=d.harga, name="Harga harian", line=dict(width=1))
    fig.add_scatter(x=d.tanggal, y=d.MA7, name="MA 7 hari")
    fig.add_scatter(x=d.tanggal, y=d.MA30, name="MA 30 hari")
    colors = {"train": "#888888", "val": "#1f77b4", "test": "#ff7f0e"}
    for s, g in d.groupby("split"):
        fig.add_vrect(x0=g.tanggal.min(), x1=g.tanggal.max(), fillcolor=colors[s], opacity=0.10, line_width=0, annotation_text=s.upper(), annotation_position="top left")
    fig.update_layout(title=f"Harga {KOMODITAS} ({SATUAN})", yaxis_title=SATUAN, height=480)
    st.plotly_chart(fig, width="stretch")
    st.caption("Split kronologis: train 2022-01-01 s.d. 2024-11-18, validation 2024-11-19 s.d. 2025-07-02, test 2025-07-03 s.d. 2026-02-12.")


# ---------------------------------------------------------------------
# 4. Fitur
# ---------------------------------------------------------------------
def page_fitur():
    st.title("Fitur & persiapan data")
    imp = load("feature_importance_xgb.csv")
    if imp is None:
        need("feature_importance_xgb.csv")
    imp = imp.sort_values("gain")
    fig = px.bar(imp, x="gain", y="fitur", orientation="h", title="Feature importance (gain), model AWAL sebelum tuning")
    fig.update_layout(height=480)
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "- Distribusi **datar** (0,036 sampai 0,100): tidak ada fitur dominan.\n"
        "- `lag_7` tertinggi dan `dow` kedua: konsisten dengan **pola mingguan**.\n"
        "- `lag_1` justru rendah (0,0464) karena informasinya sudah tercakup di `selisih_1` dan `harga_t`.\n"
        "- Ini importance model **awal**; ranking pada model tuned belum diperiksa. Gain bukan ukuran sebab-akibat, dan fitur yang berkorelasi berbagi kredit."
    )
    st.markdown("#### Persiapan data")
    if harga is not None:
        g = harga.groupby("split").agg(mulai=("tanggal", "min"), selesai=("tanggal", "max"), hari=("harga", "size")).loc[["train", "val", "test"]]
        g["mulai"] = g["mulai"].dt.strftime("%Y-%m-%d")
        g["selesai"] = g["selesai"].dt.strftime("%Y-%m-%d")
        st.dataframe(g, width="stretch")
    st.markdown(
        "- Ridge dan XGBoost memprediksi **selisih** harga lalu menambahkannya ke harga kemarin; LSTM memprediksi **level**.\n"
        "- LSTM memakai jendela (14, 1): 14 hari harga saja, tanpa fitur kalender.\n"
        "- `dekat_hari_raya = 1` jika tanggal berjarak ≤ 7 hari dari hari raya terdekat (Idul Fitri, 1 Januari, 25 Desember)."
    )


# ---------------------------------------------------------------------
# 5. Ridge
# ---------------------------------------------------------------------
def page_ridge():
    st.title("Ridge")
    b, a = RIDGE_VAL["sebelum"], RIDGE_VAL["sesudah"]
    c = st.columns(3)
    c[0].metric(f"{LBL['val']} sebelum tuning", idn(b))
    c[1].metric(f"{LBL['val']} sesudah tuning", idn(a), f"{(a-b)/b*100:.1f}%".replace(".", ","), delta_color="inverse")
    c[2].metric(f"{LBL['test']} MAE final", idn(TEST_MAE["Ridge"]), f"{pct_vs_naif(TEST_MAE['Ridge']):+.2f}% vs Naif".replace(".", ","), delta_color="inverse")
    st.warning("Tuning memperbaiki Ridge 14,2% pada validation, tetapi Ridge **tetap tidak mengalahkan Naif**. Ini temuan yang sah dan ditampilkan apa adanya.")

    sw = load("ridge_alpha_sweep.csv")
    if sw is None:
        need("ridge_alpha_sweep.csv")
    long = sw.melt(id_vars="alpha", value_vars=["cv_MAE_selisih", "cv_MAE_level"], var_name="Target", value_name="MAE")
    long["Target"] = long["Target"].map({"cv_MAE_selisih": "Target selisih", "cv_MAE_level": "Target level"})
    fig = px.line(long, x="alpha", y="MAE", color="Target", markers=True, log_x=True, title=f"Sweep alpha Ridge ({LBL['cv']}, bukan validation)")
    st.plotly_chart(fig, width="stretch")
    last = sw.iloc[-1]
    best_l = sw.loc[sw.cv_MAE_level.idxmin()]
    st.markdown(
        f"- Kurva **selisih** turun terus mengikuti alpha ({idn(sw.cv_MAE_selisih.iloc[0],0)} → {idn(sw.cv_MAE_selisih.min(),2)}).\n"
        f"- Kurva **level** berbentuk U: terbaik {idn(best_l.cv_MAE_level,2)} di alpha {idn(best_l.alpha,1)}, lalu meledak sampai {idn(last.cv_MAE_level,0)} di alpha {idn(last.alpha,0)}.\n"
        f"- Di alpha {idn(last.alpha,0)}, target selisih {idn(last.cv_MAE_level/last.cv_MAE_selisih,0)}x lebih baik daripada level. "
        "**Pilihan target jauh lebih penting daripada nilai alpha.**"
    )


# ---------------------------------------------------------------------
# 6. XGBoost
# ---------------------------------------------------------------------
def page_xgb():
    st.title("XGBoost")
    b = val_mae("XGB_before", "XGBoost sebelum tuning")
    a = val_mae("XGB_tuned", "XGBoost tuned")
    c = st.columns(4)
    c[0].metric(f"{LBL['val']} sebelum", idn(b))
    c[1].metric(f"{LBL['val']} sesudah", idn(a), f"{(a-b)/b*100:.1f}%".replace(".", ","), delta_color="inverse")
    c[2].metric("Rasio Val/Train sebelum", f"{idn(XGB_RASIO['sebelum'])}x")
    c[3].metric("Rasio Val/Train sesudah", f"{idn(XGB_RASIO['sesudah'])}x")
    r = pd.DataFrame({"Tahap": ["Sebelum tuning", "Sesudah tuning"], "Rasio Val/Train": [XGB_RASIO["sebelum"], XGB_RASIO["sesudah"]]})
    fig = px.bar(r, x="Tahap", y="Rasio Val/Train", text="Rasio Val/Train", title="Rasio Val/Train MAE (1,0 = tidak overfit)")
    fig.update_traces(texttemplate="%{text:.2f}x", textposition="outside")
    fig.add_hline(y=1.0, line_dash="dash")
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "- Rasio 2,74x sebelum tuning menandakan overfitting; sesudah tuning turun ke 1,71x. Masih di atas 1, jadi sisa overfitting ada.\n"
        f"- Target level (bukan selisih) memberi Val {idn(XGB_LEVEL_VAL)} setelah tuning, jauh lebih buruk dari {idn(a)} untuk target selisih: lagi-lagi pilihan target menentukan.\n"
        f"- Hasil akhir {LBL['test']}: MAE **{idn(TEST_MAE['XGBoost'])}**, unggul {idn(-pct_vs_naif(TEST_MAE['XGBoost']))}% atas Naif."
    )
    cols = val_plot_cols(["XGBoost sebelum tuning", "XGBoost tuned"])
    if cols:
        fig2 = go.Figure()
        fig2.add_scatter(x=val.target_date, y=val.y_true, name="Aktual", line=dict(color="black", width=2))
        for c in cols:
            fig2.add_scatter(x=val.target_date, y=val[c], name=c, line=dict(width=1))
        fig2.update_layout(title=f"Prediksi XGBoost pada {LBL['val']}", yaxis_title=SATUAN)
        st.plotly_chart(fig2, width="stretch")
    if "XGBoost tuned" not in cols:
        st.caption("File pred_val_model2_tuned.csv tidak ada; angka sesudah tuning diambil dari notebook 05 dan grafik hanya menampilkan model sebelum tuning.")


# ---------------------------------------------------------------------
# 7. LSTM
# ---------------------------------------------------------------------
def page_lstm():
    st.title("LSTM")
    v0, vf = val_mae("LSTM_v0", "LSTM v0"), val_mae("LSTM_final", "LSTM final")
    c = st.columns(4)
    c[0].metric(f"{LBL['val']} v0", idn(v0))
    c[1].metric(f"{LBL['val']} final", idn(vf), f"{(vf-v0)/v0*100:.1f}%".replace(".", ","), delta_color="inverse")
    c[2].metric("Parameter v0 → final", f"{idn(LSTM_PARAM['v0'],0)} → {idn(LSTM_PARAM['final'],0)}")
    c[3].metric(f"{LBL['test']} MAE final", idn(TEST_MAE["LSTM"]))
    st.markdown(
        f"- Model final lebih besar ({idn(LSTM_PARAM['final']/LSTM_PARAM['v0'],1)}x parameter) dan lebih akurat dari v0 di validation, "
        f"tetapi tetap jauh di belakang Naif ({idn(val_mae('Naif', 'Naif'))} di validation yang sama).\n"
        "- v0 hanya dievaluasi di validation, tidak pernah di test."
    )
    cols = val_plot_cols(["LSTM v0", "LSTM final", "Naif"])
    if cols:
        fig = go.Figure()
        fig.add_scatter(x=val.target_date, y=val.y_true, name="Aktual", line=dict(color="black", width=2))
        for c in cols:
            fig.add_scatter(x=val.target_date, y=val[c], name=c, line=dict(width=1, dash="dot" if c == "Naif" else "solid"))
        fig.update_layout(title=f"LSTM pada {LBL['val']}", yaxis_title=SATUAN)
        st.plotly_chart(fig, width="stretch")
    if "LSTM final" not in cols:
        st.caption("File pred_val_model3_final.csv tidak ada; MAE LSTM final diambil dari notebook 05 dan grafik hanya menampilkan file yang tersedia.")


# ---------------------------------------------------------------------
# 8. Prediksi vs aktual
# ---------------------------------------------------------------------
def page_pred():
    if test is None:
        need("pred_test_all_models.csv")
    st.title("Prediksi vs aktual")
    split = st.radio("Pilih split", ["Test", "Validation"] if val is not None else ["Test"], horizontal=True)
    if split == "Test":
        d = test.rename(columns={v: k for k, v in MODEL_TEST_COL.items()})
        models = list(MODEL_TEST_COL)
        default = ["Naif", "XGBoost"]
        tag = LBL["test"]
    else:
        d = val
        models = [c for c in val.columns if c not in ("target_date", "y_true")]
        default = [m for m in ["Naif", "XGBoost tuned", "XGBoost sebelum tuning"] if m in models][:2]
        tag = LBL["val"]
    d = d.sort_values("target_date")
    sel = st.multiselect("Model", models, default=default)
    lo, hi = d.target_date.min().date(), d.target_date.max().date()
    r = st.slider("Rentang tanggal", min_value=lo, max_value=hi, value=(lo, hi))
    dd = d[(d.target_date.dt.date >= r[0]) & (d.target_date.dt.date <= r[1])]
    fig = go.Figure()
    fig.add_scatter(x=dd.target_date, y=dd.y_true, name="Aktual", line=dict(color="black", width=2))
    for m in sel:
        fig.add_scatter(x=dd.target_date, y=dd[m], name=m, line=dict(width=1))
    fig.update_layout(title=f"Prediksi vs aktual · {tag}", yaxis_title=SATUAN, height=450)
    st.plotly_chart(fig, width="stretch")
    if sel:
        st.dataframe(pd.DataFrame({"Model": sel, f"MAE pada rentang ({split})": [idn(mae(dd.y_true, dd[m])) for m in sel]}), hide_index=True)
        m = st.selectbox("Galat terbesar untuk model", sel)
        t = dd.assign(galat=(dd.y_true - dd[m]).abs()).nlargest(10, "galat")[["target_date", "y_true", "Naif", m, "galat"]] if m != "Naif" else dd.assign(galat=(dd.y_true - dd[m]).abs()).nlargest(10, "galat")[["target_date", "y_true", m, "galat"]]
        t["target_date"] = t["target_date"].dt.strftime("%Y-%m-%d")
        st.markdown(f"**10 galat terbesar, {m} ({split})**")
        st.dataframe(t.style.format({c: (lambda x: idn(x, 0)) for c in t.columns if c != "target_date"}), hide_index=True)
        st.caption("Galat terbesar muncul saat harga melonjak mendadak (mis. 1 Des 2025): semua model berjangkar pada harga kemarin, sehingga gagal di momen yang sama.")
    naif_sim()


def naif_sim():
    st.divider()
    st.subheader("Prediksi Naif dari harga terakhir (otomatis dari API PIHPS)")
    st.caption("Bukan prediksi model terlatih. Naif: harga besok = harga hari ini. Pita galat memakai persentil 10 sampai 90 dari galat Naif historis (validation + test, yang tersedia).")
    err = pd.concat(([val.y_true - val["Naif"]] if val is not None else []) + [test.y_true - test.y_pred_naif])
    lo, hi = float(err.quantile(0.10)), float(err.quantile(0.90))

    if st.button("Refresh harga dari API PIHPS", key="refresh_naif_api"):
        cached_fetch_live.clear()

    api_source_msg = None
    try:
        df_live, meta = cached_fetch_live(hari=30)
        df_live_sorted = df_live.sort_values("tanggal")
        last_price = float(df_live_sorted["harga"].iloc[-1])
        last_tgl = pd.to_datetime(df_live_sorted["tanggal"].iloc[-1]).strftime("%Y-%m-%d")
        api_source_msg = f"Harga otomatis dari API PIHPS ({last_tgl}, rata-rata {len(meta.get('provinces_found', []))} provinsi Jawa)."
        help_txt = f"Diambil otomatis dari API PIHPS ({last_tgl}). Tetap dapat diubah manual."
    except Exception as exc:
        last_price = 0.0
        api_source_msg = f"API PIHPS gagal mengembalikan data ({exc}); nilai default diatur ke 0."
        help_txt = "Gagal mengambil data dari API PIHPS; nilai default 0 (dapat diisi manual)."

    st.caption(api_source_msg)
    last = st.number_input(f"Harga terakhir ({SATUAN})", min_value=0.0, value=float(round(last_price)), step=500.0, help=help_txt)
    if last > 0:
        c = st.columns(3)
        c[0].metric("Prediksi Naif besok", f"{idn(last,0)} {SATUAN}")
        c[1].metric("Batas bawah (P10)", idn(last + lo, 0))
        c[2].metric("Batas atas (P90)", idn(last + hi, 0))
        st.caption(
            f"Pita 80% dari {len(err)} hari galat Naif: {idn(lo,0)} sampai {idn(hi,0)} Rp/kg. "
            "Galat Naif membesar saat volatil/hari raya, jadi pita ini bisa terlalu sempit pada periode seperti itu."
        )


# ---------------------------------------------------------------------
# 9. Evaluasi test
# ---------------------------------------------------------------------
def page_test():
    if test is None:
        need("pred_test_all_models.csv")
    st.title("Evaluasi test set (Bab 9.2)")
    st.caption(f"{LBL['test']} · {len(test)} hari · dihitung ulang dari data/pred_test_all_models.csv")
    t = pd.DataFrame({"Model": list(TEST_MAE), "Test MAE": list(TEST_MAE.values())})
    t["vs Naif (%)"] = t["Test MAE"].map(pct_vs_naif)
    ok = all(abs(TEST_MAE[m] - TEST_MAE_NOTEBOOK[m]) < 0.01 for m in TEST_MAE)
    st.dataframe(t.style.format({"Test MAE": lambda v: idn(v), "vs Naif (%)": lambda v: f"{v:+.2f}".replace(".", ",")}), hide_index=True, width="stretch")
    st.caption("✅ Cocok dengan notebook 06." if ok else "⚠️ Ada selisih dengan angka notebook 06; periksa file.")

    d = (test.y_true - test.y_pred_naif).abs() - (test.y_true - test.y_pred_model2_xgboost).abs()
    lo, hi = block_bootstrap_ci(d.values)
    st.markdown(
        f"**Seberapa kokoh keunggulan XGBoost atas Naif?** Selisih MAE {idn(d.mean(),1)} Rp/kg; selang 95% block bootstrap (blok 7 hari) "
        f"[{idn(lo,1)}; {idn(hi,1)}]. XGBoost lebih akurat pada {float((d>0).mean())*100:.0f}% hari. Satu split, 225 hari, hanya satu periode."
    )

    st.markdown("#### MAE per bulan")
    b = test.assign(bulan=test.target_date.dt.to_period("M").astype(str))
    res = pd.DataFrame({m: b.groupby("bulan").apply(lambda g, c=c: mae(g.y_true, g[c]), include_groups=False) for m, c in MODEL_TEST_COL.items()})
    n = b.groupby("bulan").size()
    fig = px.line(res.reset_index(), x="bulan", y=list(MODEL_TEST_COL), markers=True, title=f"MAE per bulan · {LBL['test']}")
    st.plotly_chart(fig, width="stretch")
    show = res.copy()
    show.insert(0, "hari", n)
    st.dataframe(show.style.format({m: (lambda v: idn(v)) for m in MODEL_TEST_COL}), width="stretch")
    st.markdown(
        f"Bulan paling brutal: **Desember 2025**. LSTM {idn(res.loc['2025-12','LSTM'])} vs XGBoost {idn(res.loc['2025-12','XGBoost'])} "
        f"({idn(res.loc['2025-12','LSTM']/res.loc['2025-12','XGBoost'],1)}x). Februari 2026 hanya berisi {n['2026-02']} hari."
    )

    st.markdown("#### Dekat hari raya vs hari biasa")
    hr = HARI_RAYA.reset_index().melt(id_vars="index", var_name="Model", value_name="MAE").rename(columns={"index": "Kondisi"})
    fig = px.bar(hr, x="Model", y="MAE", color="Kondisi", barmode="group", title=f"MAE menurut kondisi · {LBL['test']}")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(HARI_RAYA.style.format(lambda v: idn(v)), width="stretch")
    st.caption(
        f"Angka dari notebook 06 sel 13 (file prediksi tidak memuat kolom penanda hari raya, jadi tidak dihitung ulang). "
        f"LSTM {idn(HARI_RAYA.loc['Dekat hari raya','LSTM']/HARI_RAYA.loc['Dekat hari raya','XGBoost'],1)}x XGBoost dekat hari raya, "
        f"dan {idn(HARI_RAYA.loc['Hari biasa','LSTM']/HARI_RAYA.loc['Hari biasa','XGBoost'],1)}x di hari biasa: LSTM kalah di kedua kondisi."
    )

    st.markdown("#### Waktu inferensi")
    n_te = len(test)
    inf = pd.DataFrame({"Model": list(INFERENSI_MS_TOTAL), "Total, 225 sampel (ms)": list(INFERENSI_MS_TOTAL.values())})
    inf["Per sampel (ms)"] = inf["Total, 225 sampel (ms)"] / n_te
    st.dataframe(inf.style.format({"Total, 225 sampel (ms)": lambda v: idn(v), "Per sampel (ms)": lambda v: idn(v, 3)}), hide_index=True, width="stretch")
    st.caption(
        f"LSTM ≈ {idn(INFERENSI_MS_TOTAL['LSTM']/INFERENSI_MS_TOTAL['XGBoost'],0)}x lebih lambat dari XGBoost secara total, tetapi untuk prediksi harian "
        f"(1 sampel) hanya sekitar {idn(INFERENSI_MS_TOTAL['LSTM']/n_te,1)} ms. Kecepatan bukan pembeda praktis di proyek ini; akurasi yang menentukan. "
        "Pengukuran sekali jalan (bukan rata-rata berulang); untuk LSTM sudah termasuk inverse_transform."
    )


# ---------------------------------------------------------------------
# 10. Diagnosis
# ---------------------------------------------------------------------
def page_diag():
    st.title("Diagnosis & rencana lanjutan")
    st.subheader("Empat penyebab LSTM kalah")
    for i, c in enumerate(LSTM_PENYEBAB, 1):
        with st.container(border=True):
            st.markdown(f"**{i}. {c['judul']}**")
            st.write(c["isi"])
            st.caption(f"Bukti: {c['bukti']}")
    if test is not None:
        pct = TEST_MAE["LSTM"] / test.y_true.mean() * 100
        st.caption(f"Skala: MAE LSTM {idn(TEST_MAE['LSTM'])} ≈ {idn(pct,1)}% dari harga rata-rata test ({idn(test.y_true.mean(),0)} {SATUAN}).")
    st.caption("Penyebab 1 dan 2 bisa diuji langsung: LSTM dengan target selisih dan fitur kalender. Belum dikerjakan, jadi urutan kontribusi masih dugaan terverifikasi sebagian.")

    st.subheader("Rencana lanjutan")
    st.markdown(
        "1. **Simpan model ke `models/` dan commit file prediksi** agar app bisa menjalankan inferensi dan hasil bisa direproduksi.\n"
        "2. **LSTM target selisih + fitur kalender** (`dekat_hari_raya`, `dow`, `roll_std`) untuk menguji penyebab 1 dan 2 secara eksperimen.\n"
        "3. **Walk-forward / rolling-origin validation**: validation (volatil) dan test (tenang) sangat berbeda, satu split tidak cukup untuk menyimpulkan stabilitas.\n"
        "4. **Fitur lonjakan harga mendadak**: galat terbesar semua model terjadi pada lonjakan mendadak (mis. 1 Des 2025).\n"
        "5. **Importance pada model tuned** dan uji fitur dengan permutation importance.\n"
        "6. **Baseline tambahan**: baseline t-7 murni sudah dicoba dan jauh lebih buruk dari Naif, jadi baseline pembanding yang lebih bermakna perlu memakai selisih, bukan level mingguan."
    )


# ---------------------------------------------------------------------
# 11. Prediksi Live (API PIHPS)
# ---------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def cached_fetch_live(hari=30):
    from src.api_pihps import fetch_java_historis
    return fetch_java_historis(hari=hari)


def page_live():
    from src.config import API_BASE_URL, COMMODITY_ID, JAVA_PROVINCES
    from src.predict import log_live_prediction, predict_next_day

    st.title("Prediksi Live Harga Cabai Rawit Merah (API PIHPS)")
    st.caption(
        f"Sumber data live: `{API_BASE_URL}/harga/historis` · Komoditas: `{COMMODITY_ID}` · "
        "Agregasi rata-rata 6 provinsi Jawa (konsisten dari satu endpoint historis)."
    )

    hari = st.slider("Rentang historis API (hari)", min_value=14, max_value=90, value=30, step=1)
    if st.button("Ambil Data Terbaru & Prediksi Besok", type="primary"):
        cached_fetch_live.clear()

    try:
        with st.spinner("Mengambil data historis 6 provinsi dari API PIHPS..."):
            df_live, meta = cached_fetch_live(hari=hari)
    except Exception as exc:
        st.error(f"Gagal mengambil data dari API PIHPS: {exc}")
        st.info("Pastikan koneksi internet aktif atau jalankan fallback prediksi Naif pada menu 8 (Prediksi vs aktual).")
        return

    st.info(
        f"**Sumber:** {meta.get('sumber', 'PIHPS Bank Indonesia')} | "
        f"**Update terakhir API:** `{meta.get('tanggal_update') or '-'}` | "
        f"**Provinsi terbaca:** {len(meta.get('provinces_found', []))}/6\n\n"
        f"_{meta.get('disclaimer', '')}_"
    )

    # Grafik harga rata-rata Jawa 30 hari terakhir
    fig = px.line(
        df_live,
        x="tanggal",
        y="harga",
        markers=True,
        title=f"Harga Rata-Rata 6 Provinsi Jawa ({len(df_live)} Hari Terakhir)",
        labels={"tanggal": "Tanggal", "harga": f"Harga ({SATUAN})"},
    )
    st.plotly_chart(fig, width="stretch")

    # Prediksi t+1
    try:
        res = predict_next_day(df_live)
        log_path = log_live_prediction(res)
        st.subheader(f"Prediksi Harga Besok ({res['tanggal_prediksi']})")
        st.caption(f"Berdasarkan harga terakhir ({res['tanggal_terakhir']}): **{idn(res['harga_terakhir'], 0)} {SATUAN}**")

        cols = st.columns(len(res["prediksi"]))
        for col, (nama_m, val_p) in zip(cols, res["prediksi"].items()):
            delta = val_p - res["harga_terakhir"]
            col.metric(nama_m, f"{idn(val_p, 0)} {SATUAN}", delta=f"{delta:+,.0f} Rp/kg")

        if res["catatan"]:
            with st.expander("Catatan ketersediaan model terlatih"):
                for n in res["catatan"]:
                    st.write("- " + n)
        st.caption(f"Riwayat prediksi tersimpan otomatis ke `{log_path}`.")
    except Exception as exc:
        st.warning(f"Prediksi model tidak dapat dihitung: {exc}")

    with st.expander("Lihat tabel data historis per provinsi"):
        prov_cols = [p for p in JAVA_PROVINCES if p in df_live.columns]
        st.dataframe(df_live[["tanggal", "harga"] + prov_cols].sort_values("tanggal", ascending=False), hide_index=True, width="stretch")


dict(zip(SECTIONS, [page_ringkasan, page_eda, page_tren, page_fitur, page_ridge, page_xgb, page_lstm, page_pred, page_test, page_diag, page_live]))[page]()

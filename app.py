import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from scipy.stats import gaussian_kde
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

from selector import CorrelationSelector
from clusterers import ClusterClassifier

from sklearn.preprocessing import StandardScaler

# ============================================================
# Konfigurasi & tema
# ============================================================
st.set_page_config(
    page_title="Breast Cancer Diagnosis",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "breast-cancer.csv"
MODEL_PATH = BASE_DIR / "breast_cancer_model.pkl"
RESULTS_PATH = BASE_DIR / "model_results.pkl"
RANDOM_STATE = 42

PINK = "#E75480"
PINK_DARK = "#AD1457"
PINK_LIGHT = "#F8BBD0"
PINK_BG = "#FFF7FA"
TEXT = "#4A2C3A"
MUTED = "#8C6A7A"
CLASS_COLORS = {"Benign": "#F48FB1", "Malignant": "#AD1457"}
INPUT_COLOR = "#A14152"
MODEL_COLORS = ["#5C0A2E", "#FF80AB", "#D81B60", "#FFB6C9", "#FF6F61", "#9C4A78"]


st.markdown(
    f"""
<style>
/* ============================================================
   GLOBAL FONT
   ============================================================ */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, .stText,
button, input, select, textarea {{
    font-family: 'Poppins', sans-serif;
}}

/* ============================================================
   ANIMATION
   ============================================================ */
@keyframes fadeUp {{
    from {{
        opacity: 0;
        transform: translateY(14px);
    }}
    to {{
        opacity: 1;
        transform: translateY(0);
    }}
}}

/* ============================================================
   MAIN PAGE - HERO
   ============================================================ */
.hero {{
    background: linear-gradient(
        120deg,
        #FCE4EC 0%,
        #F8BBD0 55%,
        #F48FB1 100%
    );
    border-radius: 20px;
    padding: 26px 30px;
    margin-bottom: 18px;
    animation: fadeUp .6s ease-out both;
    box-shadow: 0 6px 20px rgba(173, 20, 87, .12);
}}

.hero h1 {{
    color: {PINK_DARK};
    font-size: 2rem;
    margin: 0 0 4px 0;
    font-weight: 700;
}}

.hero p {{
    color: {TEXT};
    margin: 0;
    font-size: 1rem;
}}

/* ============================================================
   STATISTIC CARDS
   ============================================================ */
.card {{
    background: white;
    border-radius: 16px;
    padding: 16px 18px;
    border: 1px solid #F8BBD0;
    box-shadow: 0 4px 14px rgba(231, 84, 128, .08);
    animation: fadeUp .6s ease-out both;
    height: 100%;
}}

.card .label {{
    color: {MUTED};
    font-size: .85rem;
    margin-bottom: 2px;
}}

.card .value {{
    color: {PINK_DARK};
    font-size: 1.7rem;
    font-weight: 700;
    line-height: 1.2;
}}

.card .sub {{
    color: {MUTED};
    font-size: .78rem;
}}

/* ============================================================
   PREDICTION RESULT
   ============================================================ */
.result {{
    border-radius: 18px;
    padding: 18px 22px;
    color: white;
    animation: fadeUp .5s ease-out both;
    margin-bottom: 10px;
}}

.result h2 {{
    margin: 0;
    font-size: 1.8rem;
    color: white;
}}

.result p {{
    margin: 4px 0 0 0;
    color: white;
    opacity: .95;
}}

/* ============================================================
   NOTE / INTERPRETATION BOX
   ============================================================ */
.note {{
    background: #FCE4EC;
    border-left: 5px solid {PINK};
    border-radius: 10px;
    padding: 12px 16px;
    color: {TEXT};
    animation: fadeUp .6s ease-out both;
}}

/* ============================================================
   SECTION TITLE
   ============================================================ */
.section-title {{
    color: {PINK_DARK};
    font-weight: 700;
    font-size: 1.2rem;
    margin: 10px 0 4px 0;
}}

/* ============================================================
   SIDEBAR - BURGUNDY THEME
   ============================================================ */
[data-testid="stSidebar"] {{
    background: #762F4B;
}}

[data-testid="stSidebar"] .block-container {{
    padding-top: 2rem;
    padding-bottom: 2rem;
}}

/* Sidebar text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {{
    color: #FFFFFF;
}}

/* ============================================================
   SIDEBAR BRAND
   ============================================================ */
.sidebar-brand {{
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 8px 4px 30px 4px;
}}

.sidebar-brand .logo {{
    min-width: 58px;
    width: 58px;
    height: 58px;
    border-radius: 18px;
    background: linear-gradient(135deg, #F4C1D2, #C56B8C);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
    box-shadow: 0 5px 15px rgba(0, 0, 0, .15);
}}

.sidebar-brand .brand-text {{
    flex: 1;
}}

.sidebar-brand .brand-text h3 {{
    color: #FFFFFF;
    font-size: 1.22rem;
    font-weight: 700;
    margin: 0;
    line-height: 1.3;
}}

.sidebar-brand .brand-text p {{
    color: #E9C8D5;
    font-size: .83rem;
    margin: 0;
    line-height: 1.4;
}}

/* ============================================================
   SIDEBAR NAVIGATION HEADING
   ============================================================ */
.nav-heading {{
    color: #DDB5C5;
    font-weight: 700;
    font-size: .9rem;
    letter-spacing: 1.2px;
    margin: 0 0 12px 0;
}}

/* Navigasi sidebar (tombol) */
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {{
    width: 100%;
    justify-content: flex-start;
    text-align: left;
    border: none;
    border-left: 4px solid transparent;
    border-radius: 15px;
    padding: .65rem .9rem;
    box-shadow: none;
    transition: background-color .25s ease, border-color .25s ease, transform .25s ease;
}}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{
    background: transparent;
}}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {{
    background: rgba(255, 255, 255, .12);
    transform: translateX(4px);
}}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {{
    background: #96536D;
    border-left-color: #F4B7CC;
}}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover {{
    background: #96536D;
}}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p,
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {{
    color: #FFFFFF;
    font-size: 1rem;
    margin: 0;
}}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {{
    font-weight: 800;
}}

/* ============================================================
   SIDEBAR DIVIDER
   ============================================================ */
[data-testid="stSidebar"] hr {{
    border-color: rgba(255, 255, 255, .2);
}}

/* Sidebar captions */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
    color: #E9C8D5;
    font-size: .78rem;
}}

/* ============================================================
   TABS
   ============================================================ */
.stTabs [data-baseweb="tab"] {{
    font-weight: 600;
}}

</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# Helper: grafik ECharts beranimasi
# ============================================================
def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def base_option(**kwargs):
    """Pengaturan dasar semua grafik: font, animasi, latar transparan."""
    opt = {
        "backgroundColor": "transparent",
        "color": MODEL_COLORS,
        "textStyle": {"fontFamily": "Poppins, sans-serif", "color": TEXT},
        "animation": True,
        "animationDuration": 1400,
        "animationEasing": "cubicOut",
        "animationDurationUpdate": 900,
        "tooltip": {"trigger": "item", "backgroundColor": "rgba(255,255,255,.96)",
                    "borderColor": PINK_LIGHT, "textStyle": {"color": TEXT}},
    }
    opt.update(kwargs)
    return opt


def echart(option, height=400, js=""):
    """Render grafik ECharts (animasi bawaan) di dalam Streamlit.
    `js` = kode JavaScript tambahan untuk memodifikasi `option` (mis. formatter)."""
    opt_json = json.dumps(option, default=_json_default)
    html = f"""
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600&display=swap" rel="stylesheet">
<div id="chart" style="width:100%;height:{height}px;"></div>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"></script>
<script>
  const el = document.getElementById('chart');
  const option = {opt_json};
  {js}
  let chart = null;
  // Grafik baru dibuat saat benar-benar terlihat (mis. tab dibuka), supaya animasinya ikut terlihat
  function render() {{
    if (el.clientWidth === 0) return;
    if (!chart) {{
      chart = echarts.init(el, null, {{renderer: 'canvas'}});
      chart.setOption(option);
    }} else {{
      chart.resize();
    }}
  }}
  new ResizeObserver(render).observe(el);
  render();
</script>
"""
    components.html(html, height=height + 8)


def card(label, value, sub=""):
    st.markdown(
        f'<div class="card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def pretty(feat):
    """'concave points_worst' -> 'concave points (worst)'"""
    for suffix in ("_mean", "_se", "_worst"):
        if feat.endswith(suffix):
            return f"{feat[: -len(suffix)].replace('_', ' ')} ({suffix[1:]})"
    return feat


# ============================================================
# Load data & model
# ============================================================
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    raw = df.copy()
    df = df.drop(columns="id")
    df["diagnosis"] = (df["diagnosis"] == "M").astype(int)
    X = df.drop(columns="diagnosis")
    y = df["diagnosis"]
    # split yang sama persis dengan notebook
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    return raw, df, X, y, X_train, X_test, y_train, y_test


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_results():
    return joblib.load(RESULTS_PATH) if RESULTS_PATH.exists() else None


missing = [p.name for p in (DATA_PATH, MODEL_PATH) if not p.exists()]
if missing:
    st.error(f"File berikut tidak ditemukan di folder aplikasi: {', '.join(missing)}")
    st.stop()

raw_df, df, X, y, X_train, X_test, y_train, y_test = load_data()
artifact = load_artifact()
results = load_results()

# Toleran terhadap file .pkl versi lama:
# - berisi Pipeline saja (bukan dict)
# - dict tanpa 'threshold' / 'features' / 'feature_stats'
if not isinstance(artifact, dict):
    artifact = {"model": artifact}
model = artifact["model"]
model_name = artifact.get("model_name")
if not model_name:
    final_est = model.steps[-1][1] if hasattr(model, "steps") else model
    model_name = type(final_est).__name__
threshold = float(artifact.get("threshold", 0.5))

if artifact.get("features") is not None:
    features = list(artifact["features"])
elif hasattr(model, "named_steps") and "selector" in model.named_steps:
    features = list(model.named_steps["selector"].selected_features_)
elif hasattr(model, "feature_names_in_"):
    features = list(model.feature_names_in_)
else:
    features = X.columns.tolist()

feat_stats = artifact.get("feature_stats")
if feat_stats is None or not set(features).issubset(feat_stats.index):
    feat_stats = X_train[features].describe().T[["min", "mean", "max"]]

OLD_ARTIFACT = "threshold" not in artifact
HAS_SELECTOR = hasattr(model, "named_steps") and "selector" in model.named_steps


def predict_malignant(data):
    """Probabilitas Malignant. Pipeline dengan selector menerima 30 kolom;
    model versi lama (tanpa selector) hanya menerima kolom fitur terpilih."""
    return model.predict_proba(data if HAS_SELECTOR else data[features])[:, 1]
df_viz = df.assign(diagnosis=df["diagnosis"].map({0: "Benign", 1: "Malignant"}))

# ============================================================
# Sidebar & Navigasi
# ============================================================
NAV = {
    "Dataset": ":material/table_chart:",
    "Visualisasi": ":material/bar_chart:",
    "Model & Prediksi": ":material/model_training:",
}

if "page" not in st.session_state:
    st.session_state.page = "Dataset"

def set_page(key):
    st.session_state.page = key

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand"><div class="logo">🎀</div><div class="brand-text">'
        '<h3>BreastCare Analytics</h3>'
        '<p>Interactive Breast Cancer Classification Dashboard</p></div></div>'
        '<div class="nav-heading">NAVIGASI</div>',
        unsafe_allow_html=True,
    )
    for key, icon in NAV.items():
        st.button(
            key, icon=icon, key=f"nav_{key}", width="stretch",
            type="primary" if st.session_state.page == key else "secondary",
            on_click=set_page, args=(key,),
        )

    st.divider()
    st.caption("Final Project Data Mining")
    st.caption("Untuk edukasi dan penelitian, bukan diagnosis medis.")

page = st.session_state.page



# ============================================================
# Halaman 1: Dataset
# ============================================================
def page_dataset():
    hero("📁 Dataset",
         "Breast Cancer Wisconsin (Diagnostic): 569 sampel, 30 fitur morfologi inti sel "
         "dari citra FNA (fine needle aspirate).")

    n_b, n_m = int((y == 0).sum()), int((y == 1).sum())
    cols = st.columns(6)
    with cols[0]: card("Jumlah data", f"{len(df)}", "baris")
    with cols[1]: card("Fitur", f"{X.shape[1]}", "numerik")
    with cols[2]: card("Benign", f"{n_b}", f"{n_b / len(df):.1%}")
    with cols[3]: card("Malignant", f"{n_m}", f"{n_m / len(df):.1%}")
    with cols[4]: card("Missing value", f"{int(raw_df.isnull().sum().sum())}", "tidak perlu imputasi")
    with cols[5]: card("Duplikat", f"{int(raw_df.duplicated().sum())}", "baris")

    st.write("")
    tab1, tab2, tab3= st.tabs(
        ["🗂️ Data", "🧮 Statistik Deskriptif", "🧹 Preprocessing"]
    )

    with tab1:
        c1, c2 = st.columns([1, 2])
        with c1:
            diag = st.multiselect("Filter diagnosis", ["B", "M"], default=["B", "M"],
                                  format_func=lambda v: "Benign (B)" if v == "B" else "Malignant (M)")
        with c2:
            group = st.radio("Kelompok kolom", ["Semua", "_mean", "_se", "_worst"], horizontal=True)
        shown = raw_df[raw_df["diagnosis"].isin(diag)]
        if group != "Semua":
            shown = shown[["id", "diagnosis"] + [c for c in X.columns if c.endswith(group)]]
        st.dataframe(shown, height=420)
        st.caption(f"Menampilkan {len(shown)} baris × {shown.shape[1]} kolom")
        st.download_button("⬇️ Unduh data (CSV)", shown.to_csv(index=False).encode(),
                           "breast-cancer-filtered.csv", "text/csv")

    with tab2:
        by_class = st.toggle("Pisahkan per diagnosis", value=False)
        if by_class:
            desc = df_viz.groupby("diagnosis")[X.columns].agg(["mean", "std"]).T.unstack()
            desc.columns = [f"{a} {b}" for a, b in desc.columns]
            st.dataframe(desc.round(4), height=520)
        else:
            st.dataframe(X.describe().T.round(4), height=520)

    with tab3:
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.markdown('<div class="section-title">Langkah preprocessing</div>', unsafe_allow_html=True)
            st.markdown(
                "1. **Cek kualitas data**: tidak ada missing value maupun duplikat.\n"
                "2. **Hapus kolom `id`**: hanya identitas pasien, tidak informatif.\n"
                "3. **Encode label**: `M` → 1 (Malignant), `B` → 0 (Benign).\n"
                "4. **Split train–test 80:20** (*stratified*, `random_state=42`) "
                "sebelum seleksi fitur dan scaling agar tidak terjadi *data leakage*.\n"
                "5. **Feature selection & StandardScaler** dilakukan di dalam `Pipeline`, "
                "sehingga hanya di-*fit* pada data train."
            )
        with c2:
            split = pd.DataFrame({
                "Train": [int((y_train == 0).sum()), int((y_train == 1).sum())],
                "Test": [int((y_test == 0).sum()), int((y_test == 1).sum())],
            }, index=["Benign", "Malignant"])
            opt = base_option(
                title={"text": "Pembagian Data Train–Test", "left": "center",
                       "textStyle": {"color": PINK_DARK, "fontSize": 15}},
                tooltip={"trigger": "axis"},
                legend={"bottom": 0},
                xAxis={"type": "category", "data": ["Train (80%)", "Test (20%)"]},
                yAxis={"type": "value", "name": "Jumlah"},
                series=[{"name": cls, "type": "bar", "stack": "total", "barWidth": "45%",
                         "itemStyle": {"color": CLASS_COLORS[cls], "borderRadius": 4},
                         "label": {"show": True, "color": "white" if cls == "Malignant" else TEXT},
                         "data": split.loc[cls].tolist()} for cls in ["Benign", "Malignant"]],
            )
            echart(opt, height=330)

# ============================================================
# Halaman 2: Visualisasi
# ============================================================
def boxplot_stats(values):
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    lo = values[values >= q1 - 1.5 * iqr].min()
    hi = values[values <= q3 + 1.5 * iqr].max()
    outliers = values[(values < lo) | (values > hi)]
    return [float(lo), float(q1), float(med), float(q3), float(hi)], outliers


def page_visualisasi():
    hero("📊 Summary Statistics & Visualisasi",
         "Eksplorasi distribusi kelas, perbedaan fitur antar diagnosis, dan hubungan antar fitur.")

    tabs = st.tabs(["🍩 Distribusi Diagnosis", "📏 Rata-rata Fitur", "🔔 Distribusi Fitur",
                    "🔥 Korelasi", "✨ Scatter"])

    # --- Donut
    with tabs[0]:
        c1, c2 = st.columns([1.2, 1])
        counts = df_viz["diagnosis"].value_counts().reindex(["Benign", "Malignant"])
        with c1:
            opt = base_option(
                tooltip={"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
                legend={"bottom": 0},
                series=[{
                    "type": "pie", "radius": ["45%", "72%"], "center": ["50%", "46%"],
                    "itemStyle": {"borderColor": "#fff", "borderWidth": 3, "borderRadius": 8},
                    "label": {"formatter": "{b}\n{d}%", "fontSize": 14, "fontWeight": "bold"},
                    "animationType": "scale", "animationEasing": "elasticOut",
                    "data": [{"name": k, "value": int(v), "itemStyle": {"color": CLASS_COLORS[k]}}
                             for k, v in counts.items()],
                }],
            )
            echart(opt, height=380)
        with c2:
            st.write("")
            card("Benign", f"{counts['Benign']}", f"{counts['Benign'] / counts.sum():.1%} dari data")
            st.write("")
            card("Malignant", f"{counts['Malignant']}", f"{counts['Malignant'] / counts.sum():.1%} dari data")
            st.write("")
            st.markdown(
                '<div class="note">Data <b>sedikit tidak seimbang</b> (≈ 63 : 37). Karena itu evaluasi '
                "tidak cukup memakai accuracy saja, tetapi juga recall, F1-score, balanced accuracy, "
                "dan ROC-AUC.</div>", unsafe_allow_html=True)

    # --- Z-score bar
    with tabs[1]:
        grp = st.radio("Kelompok fitur", ["_mean", "_se", "_worst"], horizontal=True, key="zgrp")
        cols = [c for c in X.columns if c.endswith(grp)]
        z = (X[cols] - X[cols].mean()) / X[cols].std()
        zm = z.assign(diagnosis=df_viz["diagnosis"]).groupby("diagnosis").mean().T
        zm = zm.sort_values("Malignant")
        labels = [c.replace(grp, "").replace("_", " ") for c in zm.index]
        opt = base_option(
            title={"text": f'Rata-rata Fitur "{grp}" per Diagnosis (z-score)', "left": "center",
                   "textStyle": {"color": PINK_DARK, "fontSize": 15}},
            tooltip={"trigger": "axis", "axisPointer": {"type": "shadow"}},
            legend={"bottom": 0},
            grid={"left": 130, "right": 30, "top": 50, "bottom": 80},
            xAxis={"type": "value", "name": "z-score", "nameLocation": "middle", "nameGap": 28},
            yAxis={"type": "category", "data": labels},
            series=[{"name": cls, "type": "bar", "barGap": "10%",
                     "itemStyle": {"color": CLASS_COLORS[cls], "borderRadius": 4},
                     "data": zm[cls].round(3).tolist()} for cls in ["Benign", "Malignant"]],
        )
        echart(opt, height=460, js="option.animationDelay = (i) => i * 60;")
        top3 = zm["Malignant"].sort_values(ascending=False).index[:3]
        st.markdown(
            f'<div class="note">Fitur yang paling membedakan kelas pada kelompok <b>{grp}</b>: '
            f'{", ".join(f"<b>{t.replace(grp, "")}</b>" for t in top3)}. Nilai 0 = rata-rata keseluruhan; '
            "tumor Malignant cenderung berada jauh di atas rata-rata.</div>",
            unsafe_allow_html=True)

    # --- KDE + boxplot
    with tabs[2]:
        corr_t = X.corrwith(y).abs().sort_values(ascending=False)
        feat = st.selectbox("Pilih fitur (diurutkan dari korelasi tertinggi dengan diagnosis)",
                            corr_t.index.tolist(),
                            format_func=lambda f: f"{pretty(f)}  ·  |r| = {corr_t[f]:.2f}")
        c1, c2 = st.columns([1.5, 1])
        with c1:
            grid = np.linspace(X[feat].min(), X[feat].max(), 120)
            series = []
            for cls, code in [("Benign", 0), ("Malignant", 1)]:
                vals = X.loc[y == code, feat].values
                dens = gaussian_kde(vals)(grid)
                series.append({
                    "name": cls, "type": "line", "smooth": True, "symbol": "none",
                    "itemStyle": {"color": CLASS_COLORS[cls]},
                    "lineStyle": {"width": 2.5, "color": CLASS_COLORS[cls]},
                    "areaStyle": {"color": CLASS_COLORS[cls], "opacity": 0.35},
                    "data": [[float(g), float(d)] for g, d in zip(grid, dens)],
                })
            opt = base_option(
                title={"text": f"Distribusi (KDE): {pretty(feat)}", "left": "center",
                       "textStyle": {"color": PINK_DARK, "fontSize": 15}},
                tooltip={"trigger": "axis"},
                legend={"bottom": 0},
                grid={"left": 60, "right": 25, "top": 50, "bottom": 80},
                xAxis={"type": "value", "scale": True, "name": feat, "nameLocation": "middle", "nameGap": 28},
                yAxis={"type": "value", "name": "Density"},
                series=series,
            )
            echart(opt, height=380)
        with c2:
            boxes, outs = [], []
            for i, (cls, code) in enumerate([("Benign", 0), ("Malignant", 1)]):
                b, o = boxplot_stats(X.loc[y == code, feat].values)
                boxes.append({"value": b, "itemStyle": {"color": CLASS_COLORS[cls] + "88",
                                                        "borderColor": CLASS_COLORS[cls], "borderWidth": 2}})
                outs += [[i, float(v)] for v in o]
            opt = base_option(
                title={"text": "Boxplot", "left": "center", "textStyle": {"color": PINK_DARK, "fontSize": 15}},
                grid={"left": 60, "right": 20, "top": 50, "bottom": 40},
                xAxis={"type": "category", "data": ["Benign", "Malignant"]},
                yAxis={"type": "value", "scale": True},
                series=[{"type": "boxplot", "data": boxes, "boxWidth": [30, 60]},
                        {"type": "scatter", "data": outs, "symbolSize": 6,
                         "itemStyle": {"color": MUTED, "opacity": 0.6}}],
            )
            echart(opt, height=380)
        mb = X.loc[y == 0, feat].median()
        mm = X.loc[y == 1, feat].median()
        st.markdown(
            f'<div class="note">Median <b>{pretty(feat)}</b>: Benign = <b>{mb:.4g}</b>, '
            f"Malignant = <b>{mm:.4g}</b>. Semakin kecil tumpang tindih kedua kurva, "
            "semakin kuat fitur ini membedakan diagnosis.</div>", unsafe_allow_html=True)

    # --- Heatmap
    with tabs[3]:
        corr = df.corr().round(2)
        names = corr.columns.tolist()
        data = [[j, i, float(corr.iloc[i, j])] for i in range(len(names)) for j in range(len(names))]
        opt = base_option(
            tooltip={"position": "top"},
            grid={"left": 170, "right": 40, "top": 20, "bottom": 170},
            xAxis={"type": "category", "data": names, "axisLabel": {"rotate": 60, "fontSize": 10},
                   "splitArea": {"show": True}},
            yAxis={"type": "category", "data": names, "axisLabel": {"fontSize": 10},
                   "splitArea": {"show": True}, "inverse": True},
            visualMap={"min": -1, "max": 1, "calculable": True, "orient": "vertical",
                       "right": 0, "top": "center", "itemHeight": 300,
                       "inRange": {"color": ["#6A1B9A", "#E1BEE7", "#FFFFFF", "#F8BBD0", "#AD1457"]}},
            series=[{"type": "heatmap", "data": data,
                     "emphasis": {"itemStyle": {"borderColor": TEXT, "borderWidth": 1}}}],
        )
        js = """
option.tooltip.formatter = (p) => option.xAxis.data[p.value[0]] + ' × ' +
    option.yAxis.data[p.value[1]] + '<br/><b>r = ' + p.value[2] + '</b>';
option.series[0].animationDelay = (i) => (i % 31) * 25;
"""
        echart(opt, height=760, js=js)
        st.markdown(
            '<div class="note">Banyak fitur saling berkorelasi sangat tinggi (|r| > 0.9), misalnya '
            "<b>radius</b>, <b>perimeter</b>, dan <b>area</b>, yang menandakan <b>multikolinearitas</b>. "
            "Arahkan kursor ke kotak untuk melihat nilai korelasinya.</div>", unsafe_allow_html=True)

    # --- Scatter
    with tabs[4]:
        cols_all = X.columns.tolist()
        c1, c2 = st.columns(2)
        fx = c1.selectbox("Sumbu X", cols_all, index=cols_all.index("radius_mean"), format_func=pretty)
        fy = c2.selectbox("Sumbu Y", cols_all, index=cols_all.index("area_mean"), format_func=pretty)
        series = []
        for cls, code in [("Benign", 0), ("Malignant", 1)]:
            sub = X.loc[y == code, [fx, fy]]
            series.append({"name": cls, "type": "scatter", "symbolSize": 9,
                           "itemStyle": {"color": CLASS_COLORS[cls], "opacity": 0.75,
                                         "borderColor": "#fff", "borderWidth": 0.6},
                           "data": sub.values.round(5).tolist()})
        r = X[fx].corr(X[fy])
        opt = base_option(
            title={"text": f"{pretty(fx)} vs {pretty(fy)}  (r = {r:.2f})", "left": "center",
                   "textStyle": {"color": PINK_DARK, "fontSize": 15}},
            legend={"bottom": 0},
            grid={"left": 70, "right": 30, "top": 50, "bottom": 85},
            xAxis={"type": "value", "scale": True, "name": fx, "nameLocation": "middle", "nameGap": 28},
            yAxis={"type": "value", "scale": True, "name": fy},
            series=series,
        )
        echart(opt, height=460, js="option.series.forEach(s => s.animationDelay = (i) => i * 3);")


# ============================================================
# Halaman 3: Model & Prediksi
# ============================================================
def confusion_chart(cm, title, height=300):
    labels = ["Benign", "Malignant"]
    data = [[j, i, int(cm[i][j])] for i in range(2) for j in range(2)]
    opt = base_option(
        title={"text": title, "left": "center", "textStyle": {"color": PINK_DARK, "fontSize": 14}},
        grid={"left": 90, "right": 20, "top": 45, "bottom": 55},
        xAxis={"type": "category", "data": labels, "name": "Prediksi", "nameLocation": "middle", "nameGap": 30},
        yAxis={"type": "category", "data": labels, "name": "Aktual", "inverse": True},
        visualMap={"show": False, "min": 0, "max": max(max(r) for r in cm),
                   "inRange": {"color": ["#FFF0F5", "#F48FB1", "#AD1457"]}},
        series=[{"type": "heatmap", "data": data,
                 "label": {"show": True, "fontSize": 20, "fontWeight": "bold"},
                 "itemStyle": {"borderColor": "#fff", "borderWidth": 4, "borderRadius": 8}}],
    )
    echart(opt, height=height)


def section_performance():
    best_proba = predict_malignant(X_test)
    pred_tuned = (best_proba >= threshold).astype(int)
    cm_tuned = confusion_matrix(y_test, pred_tuned)
    tn, fp, fn, tp = cm_tuned.ravel()

    st.markdown(f'<div class="section-title">🏆 Model terbaik: {model_name} '
                f"(threshold {threshold:.2f})</div>", unsafe_allow_html=True)
    cols = st.columns(5)
    with cols[0]: card("Accuracy", f"{accuracy_score(y_test, pred_tuned):.3f}", "data test")
    with cols[1]: card("Recall (Malignant)", f"{recall_score(y_test, pred_tuned):.3f}", f"False negative: {fn}")
    with cols[2]: card("Precision", f"{precision_score(y_test, pred_tuned):.3f}", f"False positive: {fp}")
    with cols[3]: card("F1-Score", f"{f1_score(y_test, pred_tuned):.3f}", "data test")
    with cols[4]: card("ROC-AUC", f"{roc_auc_score(y_test, best_proba):.3f}", "data test")
    st.write("")

    if results is None:
        st.info("File `model_results.pkl` tidak ditemukan, sehingga perbandingan antar model tidak "
                "ditampilkan. Jalankan sel tambahan di notebook untuk membuatnya.")
        c1, c2 = st.columns(2)
        with c1:
            confusion_chart(cm_tuned.tolist(), f"Confusion Matrix (threshold {threshold:.2f})")
        with c2:
            fpr, tpr, _ = roc_curve(y_test, best_proba)
            opt = base_option(
                title={"text": "ROC Curve", "left": "center", "textStyle": {"color": PINK_DARK, "fontSize": 14}},
                xAxis={"type": "value", "min": 0, "max": 1, "name": "FPR"},
                yAxis={"type": "value", "min": 0, "max": 1, "name": "TPR"},
                series=[{"type": "line", "data": np.c_[fpr, tpr].round(4).tolist(), "symbol": "none",
                         "lineStyle": {"color": PINK_DARK, "width": 3}, "areaStyle": {"color": PINK_LIGHT}}],
            )
            echart(opt, height=300)
        return

    t1, t2, t3 = st.tabs(["📊 Perbandingan Model", "📈 ROC Curve", "🧩 Confusion Matrix"])

    with t1:
        metric_map = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                      "f1": "F1-Score", "roc_auc": "ROC-AUC"}
        src = st.radio("Sumber skor", ["Cross-validation (5-fold × 10)", "Data test"], horizontal=True)
        if src.startswith("Cross"):
            table = results["cv_mean"].rename(columns=metric_map)
            std = results["cv_std"].rename(columns=metric_map)
        else:
            table = results["test_metrics"][list(metric_map.values())]
            std = None
        model_names = table.index.tolist()
        metrics = list(metric_map.values())
        series = [{"name": m, "type": "bar",
                   "itemStyle": {"color": MODEL_COLORS[i % len(MODEL_COLORS)], "borderRadius": [4, 4, 0, 0]},
                   "data": table.loc[m, metrics].round(4).tolist()}
                  for i, m in enumerate(model_names)]
        opt = base_option(
            tooltip={"trigger": "axis", "axisPointer": {"type": "shadow"}},
            legend={"top": 0},
            grid={"left": 50, "right": 20, "top": 50, "bottom": 30},
            xAxis={"type": "category", "data": metrics},
            yAxis={"type": "value", "min": 0.5, "max": 1.0, "interval": 0.1},
            series=series,
        )
        echart(opt, height=400, js="option.series.forEach((s, k) => s.animationDelay = (i) => i * 120 + k * 60);")
        shown = table[metrics].round(4)
        if std is not None:
            shown = table[metrics].round(4).astype(str) + " ± " + std[metrics].round(4).astype(str)
        st.dataframe(shown)
        st.markdown(
            f'<div class="note">Model terbaik dipilih berdasarkan <b>F1 cross-validation</b> (bukan data test) '
            f"agar pemilihan model tidak bias. <b>{results.get('best_name', model_name)}</b> memberikan F1-CV tertinggi; "
            "data test hanya dipakai untuk melaporkan performa akhir.</div>", unsafe_allow_html=True)

    with t2:
        series = []
        for i, (name, r) in enumerate(results["roc"].items()):
            series.append({"name": f"{name} (AUC {r['auc']:.3f})", "type": "line", "symbol": "none",
                           "lineStyle": {"width": 3 if name == model_name else 2,
                                         "color": MODEL_COLORS[i % len(MODEL_COLORS)]},
                           "data": [[a, b] for a, b in zip(r["fpr"], r["tpr"])]})
        series.append({"name": "Random", "type": "line", "symbol": "none", "data": [[0, 0], [1, 1]],
                       "lineStyle": {"type": "dashed", "color": "#B0A0A8"}})
        opt = base_option(
            tooltip={"trigger": "axis"},
            legend={"right": 10, "bottom": 60, "orient": "vertical", "backgroundColor": "rgba(255,255,255,.8)"},
            grid={"left": 60, "right": 30, "top": 20, "bottom": 50},
            xAxis={"type": "value", "min": 0, "max": 1, "name": "False Positive Rate",
                   "nameLocation": "middle", "nameGap": 28},
            yAxis={"type": "value", "min": 0, "max": 1, "name": "True Positive Rate"},
            series=series,
            animationDuration=2200,
        )
        echart(opt, height=460)

    with t3:
        names = list(results["confusion"].keys())
        for start in range(0, len(names), 3):
            cols = st.columns(3)
            for col, name in zip(cols, names[start:start + 3]):
                with col:
                    title = ("🏆 " if name == model_name else "") + name
                    confusion_chart(results["confusion"][name], title, height=280)
        st.caption("Semua confusion matrix dihitung pada data test dengan threshold 0.50. "
                   "🏆 menandai model terbaik.")

# ---------- Prediksi ----------
def slider_conf(feat):
    lo, hi = float(feat_stats.loc[feat, "min"]), float(feat_stats.loc[feat, "max"])
    span = hi - lo
    if hi < 1:
        fmt = "%.4f"
    elif hi < 10:
        fmt = "%.3f"
    elif hi < 100:
        fmt = "%.2f"
    else:
        fmt = "%.1f"
    return lo, hi, span / 500, fmt


def set_inputs(values):
    for f in features:
        lo, hi, _, _ = slider_conf(f)
        st.session_state[f"in_{f}"] = float(np.clip(values[f], lo, hi))


def preset_mean():
    set_inputs(X_train[features].mean())


def preset_class(code):
    pool = X_test.loc[y_test == code, features]
    st.session_state["preset_note"] = (
        f"Contoh diambil acak dari data test (diagnosis aktual: "
        f"{'Malignant' if code == 1 else 'Benign'})."
    )
    set_inputs(pool.sample(1).iloc[0])


def explain_contributions(x_full):
    """Kontribusi tiap fitur terhadap log-odds Malignant.
    Logistic Regression: koefisien × nilai terstandardisasi (eksak).
    Model lain: perubahan logit bila fitur diganti nilai rata-rata train (occlusion)."""
    steps = getattr(model, "named_steps", {})
    est = steps.get("model", model)
    scaler = steps.get("scaler")
    sel = features
    if hasattr(est, "coef_") and scaler is not None and len(scaler.mean_) == len(sel):
        zvals = (x_full[sel].values[0] - scaler.mean_) / scaler.scale_
        return pd.Series(est.coef_[0] * zvals, index=sel), "Logistic Regression: koefisien × nilai terstandardisasi"

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    base = logit(predict_malignant(x_full)[0])
    contrib = {}
    for f in sel:
        x2 = x_full.copy()
        x2[f] = X_train[f].mean()
        contrib[f] = base - logit(predict_malignant(x2)[0])
    return pd.Series(contrib), "perubahan log-odds jika fitur diganti nilai rata-rata"


def section_prediction():
    if f"in_{features[0]}" not in st.session_state:
        preset_mean()

    st.markdown('<div class="section-title">🎚️ Atur nilai fitur</div>', unsafe_allow_html=True)
    st.caption(f"Slider hanya untuk {len(features)} fitur hasil feature selection. "
               "Rentang slider = nilai minimum–maksimum pada data train.")
    b1, b2, b3, _ = st.columns([1, 1, 1, 2])
    b1.button("↺ Rata-rata data", on_click=preset_mean)
    b2.button("🌸 Contoh Benign", on_click=preset_class, args=(0,))
    b3.button("🔴 Contoh Malignant", on_click=preset_class, args=(1,))
    if st.session_state.get("preset_note"):
        st.caption(st.session_state.pop("preset_note"))

    groups = {"Mean": "_mean", "Standard Error": "_se", "Worst": "_worst"}
    tabs = st.tabs([f"{g} ({sum(f.endswith(s) for f in features)})" for g, s in groups.items()])
    for tab, suffix in zip(tabs, groups.values()):
        with tab:
            feats = [f for f in features if f.endswith(suffix)]
            cols = st.columns(3)
            for i, f in enumerate(feats):
                lo, hi, step, fmt = slider_conf(f)
                cols[i % 3].slider(pretty(f), min_value=lo, max_value=hi, step=step,
                                   format=fmt, key=f"in_{f}")

    # ---- prediksi
    x_full = X_train.mean().to_frame().T  # fitur yang tidak terpilih diisi rata-rata (diabaikan model)
    for f in features:
        x_full[f] = st.session_state[f"in_{f}"]
    p_mal = float(predict_malignant(x_full)[0])
    label = "Malignant" if p_mal >= threshold else "Benign"

    st.divider()
    st.markdown('<div class="section-title">🔮 Hasil prediksi</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.35])

    with c1:
        color = CLASS_COLORS["Malignant"] if label == "Malignant" else PINK
        icon = "⚠️" if label == "Malignant" else "🌸"
        st.markdown(
            f'<div class="result" style="background: linear-gradient(120deg, {color}, {color}CC);">'
            f"<p>Prediksi diagnosis</p><h2>{icon} {label}</h2>"
            f"<p>P(Malignant) = <b>{p_mal:.1%}</b> · P(Benign) = <b>{1 - p_mal:.1%}</b></p></div>",
            unsafe_allow_html=True)
        gauge = base_option(
            series=[{
                "type": "gauge", "min": 0, "max": 100, "startAngle": 200, "endAngle": -20,
                "radius": "95%", "center": ["50%", "60%"], "splitNumber": 5,
                "axisLine": {"lineStyle": {"width": 22, "color": [[threshold, "#F8BBD0"], [1, PINK_DARK]]}},
                "pointer": {"length": "60%", "width": 7, "itemStyle": {"color": INPUT_COLOR}},
                "anchor": {"show": True, "size": 16, "itemStyle": {"color": INPUT_COLOR}},
                "axisTick": {"show": False},
                "splitLine": {"length": 22, "lineStyle": {"color": "#fff", "width": 3}},
                "axisLabel": {"distance": 28, "color": MUTED, "fontSize": 11},
                "title": {"offsetCenter": [0, "32%"], "fontSize": 13, "color": MUTED},
                "detail": {"valueAnimation": True, "offsetCenter": [0, "55%"], "fontSize": 30,
                           "fontWeight": "bold", "color": PINK_DARK, "formatter": "{value}%"},
                "data": [{"value": round(p_mal * 100, 1), "name": "Probabilitas Malignant"}],
            }],
            animationDuration=1800, animationEasing="elasticOut",
        )
        echart(gauge, height=300)
        st.caption(f"Bagian merah tua pada gauge = zona Malignant (≥ {threshold:.0%}, threshold hasil tuning).")

    with c2:
        radar_group = st.radio("Fitur pada radar", ["_mean", "_se", "_worst", "Semua"],
                               horizontal=True, key="radar_group")
        all_grouped = [f for s in ("_mean", "_se", "_worst") for f in features if f.endswith(s)]
        rfeats = [f for f in features if f.endswith(radar_group)] if radar_group != "Semua" else all_grouped
        if len(rfeats) < 3:  # radar butuh minimal 3 sumbu
            st.caption("Kelompok ini punya < 3 fitur, jadi radar menampilkan semua fitur.")
            rfeats, radar_group = all_grouped, "Semua"
        lo = feat_stats.loc[rfeats, "min"].astype(float)
        hi = feat_stats.loc[rfeats, "max"].astype(float)

        def norm(v):
            return ((v - lo) / (hi - lo)).clip(0, 1).round(3).tolist()

        vals_in = norm(x_full[rfeats].iloc[0])
        vals_b = norm(X_train.loc[y_train == 0, rfeats].mean())
        vals_m = norm(X_train.loc[y_train == 1, rfeats].mean())
        short = [pretty(f) if radar_group == "Semua" else pretty(f).split(" (")[0] for f in rfeats]
        radar = base_option(
            legend={"bottom": 0, "data": ["Input Anda", "Rata-rata Benign", "Rata-rata Malignant"]},
            tooltip={"trigger": "item"},
            radar={"indicator": [{"name": s, "max": 1} for s in short],
                   "radius": "62%", "center": ["50%", "48%"], "splitNumber": 4,
                   "axisName": {"color": TEXT, "fontSize": 10 if radar_group == "Semua" else 12},
                   "splitArea": {"areaStyle": {"color": ["#FFF7FA", "#FCE4EC"]}},
                   "axisLine": {"lineStyle": {"color": "#F3C1D3"}},
                   "splitLine": {"lineStyle": {"color": "#F3C1D3"}}},
            series=[{"type": "radar", "symbolSize": 4, "data": [
                {"name": "Rata-rata Benign", "value": vals_b,
                 "lineStyle": {"color": CLASS_COLORS["Benign"], "width": 2, "type": "dashed"},
                 "itemStyle": {"color": CLASS_COLORS["Benign"]}},
                {"name": "Rata-rata Malignant", "value": vals_m,
                 "lineStyle": {"color": CLASS_COLORS["Malignant"], "width": 2, "type": "dashed"},
                 "itemStyle": {"color": CLASS_COLORS["Malignant"]}},
                {"name": "Input Anda", "value": vals_in,
                 "lineStyle": {"color": INPUT_COLOR, "width": 3},
                 "itemStyle": {"color": INPUT_COLOR},
                 "areaStyle": {"color": INPUT_COLOR, "opacity": 0.25}},
            ]}],
            animationDuration=1600, animationEasing="backOut",
        )
        echart(radar, height=470)
        st.caption("Nilai dinormalisasi 0–1 (min–max data train) agar semua fitur sebanding.")

    # ---- interpretasi
    st.divider()
    st.markdown('<div class="section-title">💡 Interpretasi</div>', unsafe_allow_html=True)
    contrib, method = explain_contributions(x_full)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:10][::-1]

    # jarak profil input ke rata-rata tiap kelas (skala 0-1, semua fitur terpilih)
    f_min = feat_stats.loc[features, "min"].astype(float)
    f_rng = feat_stats.loc[features, "max"].astype(float) - f_min
    to_unit = lambda v: ((v - f_min) / f_rng).clip(0, 1).values  # noqa: E731
    all_in = to_unit(x_full[features].iloc[0])
    d_b = np.linalg.norm(all_in - to_unit(X_train.loc[y_train == 0, features].mean()))
    d_m = np.linalg.norm(all_in - to_unit(X_train.loc[y_train == 1, features].mean()))
    closer = "Malignant" if d_m < d_b else "Benign"

    c1, c2 = st.columns([1, 1.2])
    with c1:
        up = contrib[contrib > 0].sort_values(ascending=False).index[:3]
        down = contrib[contrib < 0].sort_values().index[:3]
        if label == "Malignant":
            verdict = (f"Probabilitas Malignant sebesar <b>{p_mal:.1%}</b> berada <b>di atas</b> threshold "
                       f"{threshold:.2f}, sehingga sampel diklasifikasikan sebagai <b>Malignant (ganas)</b>.")
        else:
            verdict = (f"Probabilitas Malignant sebesar <b>{p_mal:.1%}</b> berada <b>di bawah</b> threshold "
                       f"{threshold:.2f}, sehingga sampel diklasifikasikan sebagai <b>Benign (jinak)</b>.")
        if abs(p_mal - threshold) < 0.15:
            confidence = ("Probabilitasnya <b>dekat dengan threshold</b>, jadi prediksi ini kurang yakin "
                          "dan sebaiknya dikonfirmasi dengan pemeriksaan lanjutan.")
        else:
            confidence = "Probabilitasnya <b>jauh dari threshold</b>, jadi model cukup yakin dengan prediksi ini."
        up_txt = ", ".join(f"<b>{pretty(f)}</b>" for f in up) or "tidak ada"
        down_txt = ", ".join(f"<b>{pretty(f)}</b>" for f in down) or "tidak ada"
        st.markdown(
            f'<div class="note"><p>{verdict}</p><p>{confidence}</p>'
            f"<p>Pada radar, profil input <b>lebih mirip rata-rata {closer}</b> "
            f"(jarak ke Benign = {d_b:.2f}, ke Malignant = {d_m:.2f}).</p>"
            f"<p>Fitur yang paling <b>mendorong ke Malignant</b>: {up_txt}.<br>"
            f"Fitur yang paling <b>mendorong ke Benign</b>: {down_txt}.</p></div>",
            unsafe_allow_html=True)
        st.caption("⚕️ Aplikasi ini untuk tujuan edukasi, bukan pengganti diagnosis dokter.")
    with c2:
        opt = base_option(
            title={"text": "10 Kontribusi Fitur Terbesar", "left": "center",
                   "textStyle": {"color": PINK_DARK, "fontSize": 14}},
            tooltip={"trigger": "axis", "axisPointer": {"type": "shadow"}},
            grid={"left": 190, "right": 30, "top": 40, "bottom": 45},
            xAxis={"type": "value", "name": "← Benign   |   Malignant →", "nameLocation": "middle", "nameGap": 28},
            yAxis={"type": "category", "data": [pretty(f) for f in top.index]},
            series=[{"type": "bar", "barWidth": "60%",
                     "data": [{"value": round(float(v), 3),
                               "itemStyle": {"color": PINK_DARK if v > 0 else "#F48FB1",
                                             "borderRadius": [0, 4, 4, 0] if v > 0 else [4, 0, 0, 4]}}
                              for v in top.values]}],
        )
        echart(opt, height=400, js="option.animationDelay = (i) => i * 80;")
        st.caption(f"Kontribusi = {method}. Nilai positif menaikkan peluang Malignant.")


def section_clustering():
    st.markdown(
        '<div class="section-title">🔬 Clustering Classifier</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Perbandingan K-Means, K-Median, dan K-Medoids "
        "sebagai pendekatan klasifikasi diagnosis."
    )

    # Menggunakan fitur yang telah dipilih
    Xtr = X_train[features].copy()
    Xte = X_test[features].copy()

    # Scaling: fit hanya pada data training
    scaler = StandardScaler()

    Xtr_scaled = scaler.fit_transform(Xtr)
    Xte_scaled = scaler.transform(Xte)

    methods = ["kmeans", "kmedian", "kmedoids"]
    rows = []

    for method in methods:
        cluster_model = ClusterClassifier(
            method=method,
            n_clusters=2,
            n_init=10,
            max_iter=100,
            random_state=RANDOM_STATE
        )

        # Training clustering classifier
        cluster_model.fit(Xtr_scaled, y_train)

        # Prediksi data test
        y_pred = cluster_model.predict(Xte_scaled)
        y_proba = cluster_model.predict_proba(Xte_scaled)[:, 1]

        # Evaluasi
        rows.append({
            "Metode": method.upper(),
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_test, y_pred, zero_division=0
            ),
            "F1-Score": f1_score(
                y_test, y_pred, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, y_proba)
        })

    result_cluster = pd.DataFrame(rows).set_index("Metode")

    st.markdown("#### Hasil Perbandingan Clustering Classifier")

    st.dataframe(
        result_cluster.style.format("{:.4f}"),
        use_container_width=True
    )

    # Grafik perbandingan
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    series = []
    for i, metric in enumerate(metrics):
        series.append({
            "name": metric,
            "type": "bar",
            "itemStyle": {
                "color": MODEL_COLORS[i % len(MODEL_COLORS)],
                "borderRadius": [4, 4, 0, 0]
            },
            "data": result_cluster[metric].round(4).tolist()
        })

    opt = base_option(
        tooltip={"trigger": "axis"},
        legend={"bottom": 0},
        grid={"left": 50, "right": 20, "top": 30, "bottom": 70},
        xAxis={
            "type": "category",
            "data": result_cluster.index.tolist()
        },
        yAxis={
            "type": "value",
            "min": 0,
            "max": 1
        },
        series=series
    )

    echart(opt, height=420)

    st.info(
        "Clustering membentuk kelompok tanpa menggunakan label diagnosis. "
        "Label training hanya digunakan setelah clustering untuk "
        "menghitung proporsi Malignant pada masing-masing cluster."
    )

    return result_cluster


def page_model():
    hero(
        "🤖 Model & Prediksi",
        f"Model terbaik <b>{model_name}</b> dengan {len(features)} fitur terpilih "
        f"dan threshold {threshold:.2f}"
        + (" (default)." if OLD_ARTIFACT else
           " (dioptimalkan untuk recall kelas Malignant).")
    )

    tab_perf, tab_pred, tab_cluster = st.tabs([
        "📈 Performa Model",
        "🔮 Prediksi",
        "🔬 Clustering"
    ])

    with tab_perf:
        section_performance()

    with tab_pred:
        section_prediction()

    with tab_cluster:
        section_clustering()

# ============================================================
# Router
# ============================================================
if page.endswith("Dataset"):
    page_dataset()
elif page.endswith("Visualisasi"):
    page_visualisasi()
else:
    page_model()

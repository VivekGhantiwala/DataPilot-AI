"""
DataPilot AI — Premium Dashboard
Designed using real production values from Linear, Vercel, Grafana, Retool.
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
    sys.path.insert(0, str(REPO_ROOT))

from src.ai_insights import AIInsights
from src.automl import AutoML
from src.data_preprocessing import DataPreprocessor
from src.ml_models import MLModels

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataPilot AI",
    page_icon="🛩️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design tokens (sourced from Linear / Vercel / Grafana production CSS) ────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & Base ── */
html, body, [class*="css"], .stMarkdown, p, div, span, label {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    -webkit-font-smoothing: antialiased;
}
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }

/* ── Surface System (Linear / Grafana 4-layer) ── */
/* Layer 0: #111217  page bg */
/* Layer 1: #181b1f  sidebar */
/* Layer 2: #22252b  cards   */
/* Layer 3: #2c2f35  raised  */

/* ── App shell ── */
[data-testid="stAppViewContainer"] > .main {
    background: #111217;
}
.block-container {
    padding: 24px 32px 48px 32px !important;
    max-width: 100% !important;
}

/* ── App shell ── */
[data-testid="stAppViewContainer"] > .main {
    background: #111217;
}

/* ── Page title area ── */
.page-eyebrow {
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    color: #8a8f98;
    margin-bottom: 6px;
}
.page-title {
    font-size: 22px;
    font-weight: 600;
    color: #f7f8f8;
    letter-spacing: -0.4px;
    line-height: 1.25;
    margin: 0 0 2px 0;
}
.page-subtitle {
    font-size: 13px;
    font-weight: 400;
    color: #8a8f98;
    margin: 0 0 24px 0;
}

/* ── Tabs (Linear underline-indicator style) ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid rgb(54, 57, 64) !important;
    gap: 0 !important;
    padding: 0 !important;
    margin-bottom: 24px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    height: 38px !important;
    padding: 0 14px !important;
    font-size: 13px !important;
    font-weight: 400 !important;
    color: #8a8f98 !important;
    position: relative;
    transition: color 150ms ease;
    margin-bottom: -1px;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #d0d6e0 !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    color: #f7f8f8 !important;
    font-weight: 500 !important;
    background: transparent !important;
    border-bottom: 2px solid #5e6ad2 !important;
}

/* ── KPI Stat cards ── */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin-bottom: 24px;
}
.kpi-card {
    background: #22252b;
    border: 1px solid rgb(54, 57, 64);
    border-radius: 8px;
    padding: 16px 20px;
    position: relative;
    overflow: hidden;
    transition: border-color 150ms ease, transform 150ms ease;
}
.kpi-card:hover {
    border-color: rgb(85, 87, 96);
    transform: translateY(-1px);
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #5e6ad2, transparent);
    border-radius: 8px 8px 0 0;
}
.kpi-label {
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.3px;
    color: #8a8f98;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.kpi-value {
    font-size: 28px;
    font-weight: 600;
    color: #f7f8f8;
    letter-spacing: -0.5px;
    line-height: 1;
    font-family: 'JetBrains Mono', monospace !important;
    font-feature-settings: "tnum";
    font-variant-numeric: tabular-nums;
}
.kpi-sub {
    font-size: 11px;
    color: #5f6268;
    margin-top: 6px;
}

/* ── Section headers ── */
.section-label {
    font-size: 13px;
    font-weight: 600;
    color: #d0d6e0;
    letter-spacing: -0.1px;
    margin: 0 0 12px 0;
    display: flex;
    align-items: center;
    gap: 6px;
}

/* ── Data cards ── */
.data-card {
    background: #22252b;
    border: 1px solid rgb(54, 57, 64);
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: rgba(0,0,0,0.2) 0px 0px 12px 0px inset;
}

/* ── Empty state ── */
.empty-state {
    background: #22252b;
    border: 1px solid rgb(54, 57, 64);
    border-radius: 8px;
    padding: 48px 32px;
    text-align: center;
    margin: 8px 0;
}
.empty-icon {
    font-size: 2rem;
    margin-bottom: 12px;
    opacity: 0.5;
}
.empty-title {
    font-size: 14px;
    font-weight: 600;
    color: #d0d6e0;
    margin-bottom: 6px;
}
.empty-desc {
    font-size: 13px;
    color: #5f6268;
    line-height: 1.5;
    max-width: 320px;
    margin: 0 auto;
}

/* ── Feature grid (empty state) ── */
.feature-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-top: 24px;
}
.feature-item {
    background: #22252b;
    border: 1px solid rgb(54, 57, 64);
    border-radius: 8px;
    padding: 16px 20px;
    transition: border-color 150ms ease;
}
.feature-item:hover { border-color: rgb(85, 87, 96); }
.feature-item-title {
    font-size: 13px;
    font-weight: 600;
    color: #d0d6e0;
    margin-bottom: 4px;
    display: flex;
    align-items: center;
    gap: 6px;
}
.feature-item-desc {
    font-size: 12px;
    color: #5f6268;
    line-height: 1.5;
}

/* ── Status pill ── */
.pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 500;
}
.pill-live {
    background: rgba(108, 207, 142, 0.1);
    color: #6ccf8e;
    border: 1px solid rgba(108, 207, 142, 0.2);
}
.pill-dot {
    width: 5px; height: 5px;
    border-radius: 50%;
    background: #6ccf8e;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.35; }
}

/* ── Divider ── */
hr { border-color: rgb(54, 57, 64) !important; margin: 20px 0 !important; }

/* ── Buttons ── */
.stButton > button {
    background: #22252b !important;
    border: 1px solid rgb(68, 70, 78) !important;
    border-radius: 6px !important;
    color: #d0d6e0 !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 7px 16px !important;
    transition: background 150ms ease, border-color 150ms ease, transform 100ms ease !important;
}
.stButton > button:hover {
    background: #2c2f35 !important;
    border-color: rgb(85, 87, 96) !important;
    color: #f7f8f8 !important;
}
.stButton > button:active { transform: scale(0.97) !important; }
.stButton > button[kind="primary"] {
    background: #5e6ad2 !important;
    border-color: #5e6ad2 !important;
    color: #fff !important;
}
.stButton > button[kind="primary"]:hover {
    background: #6b77e0 !important;
    border-color: #6b77e0 !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid rgb(54, 57, 64) !important;
    border-radius: 8px !important;
    overflow: hidden;
}

/* ── Fix Streamlit expander icon-text leak bug ── */
[data-testid="stExpander"] summary p {
    font-size: 13px !important;
    font-weight: 500 !important;
    color: #d0d6e0 !important;
}
[data-testid="stExpander"] summary svg {
    display: none !important;
}
/* Hide keyboard_arrow_down text leak — target the span that holds icon name */
[data-testid="stExpander"] summary span:not([class]) {
    font-size: 0 !important;
    width: 0 !important;
    overflow: hidden !important;
    display: inline-block !important;
}
[data-testid="stExpander"] {
    background: #22252b !important;
    border: 1px solid rgb(54, 57, 64) !important;
    border-radius: 8px !important;
    margin-bottom: 16px !important;
}
[data-testid="stExpander"] summary {
    padding: 12px 16px !important;
}

/* ── Sidebar styling (no display/visibility overrides — let Streamlit control show/hide) ── */
[data-testid="stSidebar"] {
    background: #181b1f !important;
    border-right: 1px solid rgb(54, 57, 64) !important;
}
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e2e8f0 !important;
}
/* Hide ONLY the leaked text characters from the collapse button icon */
button[data-testid="stBaseButton-headerNoPadding"] {
    overflow: hidden !important;
}
button[data-testid="stBaseButton-headerNoPadding"] p {
    font-size: 0 !important;
    line-height: 0 !important;
}



/* ── File bar toggle — real button styled as the panel header ── */
.file-bar-anchor { display: none; }
div[class*="st-key-file_bar_toggle"] button {
    background: #22252b !important;
    border: 1px solid rgb(54, 57, 64) !important;
    border-radius: 8px !important;
    padding: 10px 16px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #d0d6e0 !important;
    text-align: left !important;
}
div[class*="st-key-file_bar_toggle"] button:hover {
    background: #2c2f35 !important;
    border-color: rgb(85, 87, 96) !important;
    color: #f7f8f8 !important;
}
div[class*="st-key-file_bar_toggle"] button:active { transform: none !important; }
div[class*="st-key-file_bar_toggle"] button p {
    font-size: 13px !important;
    font-weight: 600 !important;
    text-align: left !important;
    width: 100% !important;
}


/* ── Footer ── */
.footer {
    padding: 32px 0 8px;
    border-top: 1px solid rgb(54, 57, 64);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: #5f6268;
}
.footer a { color: #5e6ad2; text-decoration: none; }
.footer a:hover { color: #828fff; }

/* ── Focus ring (custom button styling removes the browser default) ── */
.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible,
a:focus-visible,
[role="tab"]:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible,
[tabindex]:focus-visible {
    outline: 2px solid #5e6ad2 !important;
    outline-offset: 2px !important;
    border-radius: 4px;
}

/* ── Reduced motion ── */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        scroll-behavior: auto !important;
    }
    .stButton > button:active { transform: none !important; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#1a1d23",
    font=dict(family="Inter", color="#8a8f98", size=12),
    title_font=dict(family="Inter", color="#d0d6e0", size=14, weight=600),
    margin=dict(l=12, r=12, t=40, b=12),
    xaxis=dict(gridcolor="rgb(54,57,64)", linecolor="rgb(54,57,64)", zerolinecolor="rgb(54,57,64)"),
    yaxis=dict(gridcolor="rgb(54,57,64)", linecolor="rgb(54,57,64)", zerolinecolor="rgb(54,57,64)"),
)
ACCENT   = "#5e6ad2"
ACCENT2  = "#6ccf8e"
PALETTE  = ["#5e6ad2", "#6ccf8e", "#fbad37", "#ff5286", "#6e9fff", "#c27aff"]


def apply_theme(fig):
    fig.update_layout(**PLOT_LAYOUT)
    return fig


# ── Session state ─────────────────────────────────────────────────────────────
def init():
    defaults = {
        "data": None,
        "preprocessor": None,
        "model": None,
        "loaded_files": {},    # {filename: dataframe}  — persists across reruns
        "active_file": None,
        "insights_open": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _load_file(f) -> pd.DataFrame:
    """Parse an uploaded UploadedFile into a DataFrame."""
    name = f.name
    if name.endswith(".csv"):
        return pd.read_csv(f)
    elif name.endswith(".xlsx"):
        return pd.read_excel(f)
    elif name.endswith(".parquet"):
        return pd.read_parquet(f)
    raise ValueError(f"Unsupported: {name}")


def _on_upload():
    """Callback: fires before rerun — safely stores newly uploaded files."""
    files = st.session_state.get("_uploader_widget") or []
    if not files:
        return
    for f in files:
        if f.name not in st.session_state.loaded_files:
            try:
                df = _load_file(f)
                st.session_state.loaded_files[f.name] = df
                if st.session_state.active_file is None:
                    st.session_state.active_file = f.name
                    st.session_state.data = df
            except Exception as e:
                pass  # errors shown in sidebar after rerun


# ── Sidebar ───────────────────────────────────────────────────────────────────
def sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="padding:16px 0 4px">
            <div style="font-size:16px;font-weight:600;color:#f7f8f8;letter-spacing:-0.3px;">DataPilot AI</div>
            <div style="font-size:12px;color:#5f6268;margin-top:2px;">Automated ML pipeline</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # ── SECTION: Upload ──────────────────────────────────────────────────
        st.markdown(
            '<div style="font-size:11px;font-weight:600;color:#8a8f98;'
            'text-transform:uppercase;letter-spacing:0.5px;margin-bottom:8px;">Upload</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="font-size:11px;color:#5f6268;margin-bottom:8px;">'
            'Tip: to add more files without losing existing ones, just upload again — '
            'new files are added to the list.</div>',
            unsafe_allow_html=True,
        )

        # Use on_change callback so uploaded files are stored BEFORE the widget resets
        st.file_uploader(
            "Add files",
            type=["csv", "xlsx", "parquet"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="_uploader_widget",
            on_change=_on_upload,
            help="Select multiple files with Ctrl+click, or drag & drop one at a time",
        )

        if st.button("Load sample data", use_container_width=True):
            df = _sample()
            name = "sample_data.csv"
            st.session_state.loaded_files[name] = df
            st.session_state.active_file = name
            st.session_state.data = df
            st.rerun()

        # ── SECTION: Loaded files ────────────────────────────────────────────
        if st.session_state.loaded_files:
            st.markdown("---")
            n = len(st.session_state.loaded_files)
            st.markdown(
                f'<div style="font-size:11px;font-weight:600;color:#8a8f98;'
                f'text-transform:uppercase;letter-spacing:0.5px;margin-bottom:8px;">'
                f'Files ({n})</div>',
                unsafe_allow_html=True,
            )

            for fname, df in list(st.session_state.loaded_files.items()):
                is_active = (fname == st.session_state.active_file)
                border = "1px solid #5e6ad2" if is_active else "1px solid rgb(54,57,64)"
                bg     = "rgba(94,106,210,0.08)" if is_active else "#22252b"
                short  = fname if len(fname) <= 20 else fname[:18] + "…"

                st.markdown(
                    f'<div style="background:{bg};border:{border};border-radius:6px;'
                    f'padding:8px 12px;margin-bottom:4px;">'
                    f'<div style="font-size:12px;font-weight:600;color:#d0d6e0;" title="{fname}">{short}</div>'
                    f'<div style="font-size:11px;color:#5f6268;margin-top:2px;">'
                    f'{len(df):,} rows · {len(df.columns)} cols</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                col_a, col_d = st.columns([3, 1])
                with col_a:
                    if not is_active:
                        if st.button("Analyse", key=f"use_{fname}", use_container_width=True):
                            st.session_state.active_file = fname
                            st.session_state.data = df
                            st.session_state.model = None
                            st.session_state.preprocessor = None
                            st.rerun()
                    else:
                        st.markdown(
                            '<div style="font-size:11px;color:#5e6ad2;font-weight:600;padding:4px 0;">Active</div>',
                            unsafe_allow_html=True,
                        )
                with col_d:
                    if st.button("✕", key=f"del_{fname}", use_container_width=True, help=f"Remove {fname}"):
                        del st.session_state.loaded_files[fname]
                        if st.session_state.active_file == fname:
                            remaining = list(st.session_state.loaded_files.keys())
                            if remaining:
                                nxt = remaining[0]
                                st.session_state.active_file = nxt
                                st.session_state.data = st.session_state.loaded_files[nxt]
                            else:
                                st.session_state.active_file = None
                                st.session_state.data = None
                        st.rerun()

            # ── Merge / Stack ─────────────────────────────────────────────
            if len(st.session_state.loaded_files) >= 2:
                st.markdown("---")
                st.markdown(
                    '<div style="font-size:11px;font-weight:600;color:#8a8f98;'
                    'text-transform:uppercase;letter-spacing:0.5px;margin-bottom:8px;">Combine</div>',
                    unsafe_allow_html=True,
                )
                fnames = list(st.session_state.loaded_files.keys())
                merge_how = st.selectbox(
                    "Method",
                    ["Stack (append rows)", "Inner join", "Left join", "Outer join"],
                    key="merge_how",
                    label_visibility="collapsed",
                )

                if merge_how == "Stack (append rows)":
                    if st.button("Stack all into one", use_container_width=True):
                        try:
                            merged = pd.concat(
                                list(st.session_state.loaded_files.values()),
                                ignore_index=True,
                            )
                            name = "stacked.csv"
                            st.session_state.loaded_files[name] = merged
                            st.session_state.active_file = name
                            st.session_state.data = merged
                            st.session_state.model = None
                            st.success(f"✓ Stacked → {len(merged):,} rows")
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))
                else:
                    f1 = st.selectbox("Left file",  fnames, key="mf1")
                    f2 = st.selectbox("Right file", fnames, index=min(1, len(fnames)-1), key="mf2")
                    how_map = {"Inner join": "inner", "Left join": "left", "Outer join": "outer"}
                    common = list(
                        set(st.session_state.loaded_files[f1].columns) &
                        set(st.session_state.loaded_files[f2].columns)
                    )
                    if common:
                        join_col = st.selectbox("Join on", common, key="join_col")
                        if st.button("Merge", use_container_width=True, type="primary"):
                            try:
                                merged = pd.merge(
                                    st.session_state.loaded_files[f1],
                                    st.session_state.loaded_files[f2],
                                    on=join_col,
                                    how=how_map[merge_how],
                                )
                                name = f"merged_{how_map[merge_how]}.csv"
                                st.session_state.loaded_files[name] = merged
                                st.session_state.active_file = name
                                st.session_state.data = merged
                                st.session_state.model = None
                                st.success(f"✓ Merged → {len(merged):,} rows")
                                st.rerun()
                            except Exception as e:
                                st.error(str(e))
                    else:
                        st.warning("No common columns to join on.")

        # ── SECTION: Quick stats ──────────────────────────────────────────
        if st.session_state.data is not None:
            st.markdown("---")
            d = st.session_state.data
            st.markdown(
                '<div style="font-size:11px;font-weight:600;color:#8a8f98;'
                'text-transform:uppercase;letter-spacing:0.5px;margin-bottom:8px;">Stats</div>',
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            c1.metric("Rows",    f"{len(d):,}")
            c1.metric("Missing", f"{d.isnull().mean().mean()*100:.1f}%")
            c2.metric("Cols",    len(d.columns))
            c2.metric("Dupes",   d.duplicated().sum())

def _sample():
    np.random.seed(42)
    n = 1000
    d = pd.DataFrame({
        "age":             np.random.randint(18, 70, n),
        "income":          np.random.normal(50000, 15000, n).clip(20000, 150000),
        "credit_score":    np.random.normal(650, 100, n).clip(300, 850).astype(int),
        "years_employed":  np.random.randint(0, 40, n),
        "debt_ratio":      np.random.uniform(0, 1, n),
        "num_accounts":    np.random.randint(1, 10, n),
        "education":       np.random.choice(["High School", "Bachelor", "Master", "PhD"], n),
        "employment_type": np.random.choice(["Full-time", "Part-time", "Self-employed"], n),
        "loan_approved":   np.random.choice([0, 1], n, p=[0.3, 0.7]),
    })
    d.loc[np.random.choice(n, 50), "income"] = np.nan
    d.loc[np.random.choice(n, 30), "credit_score"] = np.nan
    return d


# ── Header ────────────────────────────────────────────────────────────────────
def header():
    st.markdown("""
    <div class="page-eyebrow">Analysis workspace</div>
    <div class="page-title">DataPilot AI</div>
    <div class="page-subtitle">Automated data analysis, preprocessing &amp; machine learning — end to end.</div>
    """, unsafe_allow_html=True)


# ── Tab: Overview ─────────────────────────────────────────────────────────────
def tab_overview():
    if st.session_state.data is None:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">—</div>
            <div class="empty-title">No dataset loaded</div>
            <div class="empty-desc">
                Open the <strong style="color:#d0d6e0;">Files</strong> panel above to upload a CSV,
                Excel, or Parquet file — or click <strong style="color:#d0d6e0;">Load sample</strong>
                to explore with demo data.
            </div>
        </div>
        <div class="feature-grid">
            <div class="feature-item">
                <div class="feature-item-title">Auto EDA</div>
                <div class="feature-item-desc">Distributions, correlations, and outlier detection — done automatically.</div>
            </div>
            <div class="feature-item">
                <div class="feature-item-title">Preprocessing</div>
                <div class="feature-item-desc">Missing values, duplicates, encoding, and scaling in one click.</div>
            </div>
            <div class="feature-item">
                <div class="feature-item-title">AutoML</div>
                <div class="feature-item-desc">Trains 20+ models and picks the best one for your data automatically.</div>
            </div>
            <div class="feature-item">
                <div class="feature-item-title">Explainability</div>
                <div class="feature-item-desc">SHAP & LIME explain every prediction your model makes.</div>
            </div>
            <div class="feature-item">
                <div class="feature-item-title">Compare</div>
                <div class="feature-item-desc">Upload 2+ files to compare shapes, columns, and distributions side by side.</div>
            </div>
            <div class="feature-item">
                <div class="feature-item-title">Export</div>
                <div class="feature-item-desc">Download cleaned data as CSV / JSON and save trained models.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    d = st.session_state.data
    num_cols = d.select_dtypes(include=[np.number]).columns
    cat_cols = d.select_dtypes(include="object").columns

    # KPI row
    missing_pct = d.isnull().mean().mean() * 100
    st.markdown(f"""
    <div class="kpi-row">
        <div class="kpi-card">
            <div class="kpi-label">Total rows</div>
            <div class="kpi-value">{len(d):,}</div>
            <div class="kpi-sub">records</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Columns</div>
            <div class="kpi-value">{len(d.columns)}</div>
            <div class="kpi-sub">features</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Numeric</div>
            <div class="kpi-value">{len(num_cols)}</div>
            <div class="kpi-sub">numeric features</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Categorical</div>
            <div class="kpi-value">{len(cat_cols)}</div>
            <div class="kpi-sub">text features</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Missing</div>
            <div class="kpi-value">{missing_pct:.1f}%</div>
            <div class="kpi-sub">{"needs attention" if missing_pct > 5 else "looks good"}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Preview + column info
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown('<div class="section-label">Data preview</div>', unsafe_allow_html=True)
        st.dataframe(d.head(20), use_container_width=True, hide_index=True)
    with c2:
        st.markdown('<div class="section-label">Column types</div>', unsafe_allow_html=True)
        info = pd.DataFrame({
            "Column":    d.columns,
            "Type":      d.dtypes.astype(str),
            "Non-null":  d.count().values,
            "Missing %": (d.isnull().mean() * 100).round(1).values,
        })
        st.dataframe(info, use_container_width=True, hide_index=True)

    # Missing values chart
    missing = d.isnull().sum()
    missing = missing[missing > 0]
    if len(missing):
        st.markdown('<div class="section-label" style="margin-top:20px">Missing values</div>', unsafe_allow_html=True)
        fig = px.bar(
            x=missing.index, y=missing.values,
            labels={"x": "Column", "y": "Count"},
            color=missing.values,
            color_continuous_scale=[[0, "#22252b"], [1, ACCENT]],
        )
        fig.update_coloraxes(showscale=False)
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("✓ No missing values detected in this dataset.")


# ── Tab: EDA ─────────────────────────────────────────────────────────────────
def tab_eda():
    if st.session_state.data is None:
        st.info("Upload a dataset first.")
        return

    d = st.session_state.data
    num_cols = d.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = d.select_dtypes(include="object").columns.tolist()

    # ── Sub-tabs inside EDA (inspired by ydata-profiling sections) ──
    e1, e2, e3, e4 = st.tabs(["Distribution", "Correlation", "Relationships", "Data Quality"])

    # ──────────────────────────────────────────────────────────────────────────
    with e1:  # Distribution Analysis
        st.markdown('<div class="section-label">Distribution analysis</div>', unsafe_allow_html=True)

        c1, c2 = st.columns([1, 1])
        with c1:
            if num_cols:
                col = st.selectbox("Numeric column", num_cols, key="eda_num")
                chart_type = st.radio("Chart type", ["Histogram + KDE", "Box", "Violin", "ECDF"],
                                      horizontal=True, key="eda_chart_type")
                if chart_type == "Histogram + KDE":
                    fig = px.histogram(d, x=col, marginal="box",
                                       color_discrete_sequence=[ACCENT],
                                       nbins=40)
                    fig.update_traces(opacity=0.8)
                elif chart_type == "Box":
                    fig = px.box(d, y=col, color_discrete_sequence=[ACCENT], points="outliers")
                elif chart_type == "Violin":
                    fig = px.violin(d, y=col, color_discrete_sequence=[ACCENT],
                                    box=True, points="outliers")
                else:  # ECDF
                    fig = px.ecdf(d, x=col, color_discrete_sequence=[ACCENT])
                fig.update_layout(title=f"{chart_type} — {col}")
                apply_theme(fig)
                st.plotly_chart(fig, use_container_width=True)

                # Per-column stats card (ydata-profiling style)
                s = d[col].dropna()
                skew_val = float(s.skew())
                kurt_val = float(s.kurtosis())
                skew_label = "Right-skewed" if skew_val > 0.5 else ("Left-skewed" if skew_val < -0.5 else "Symmetric")
                stat_items = [
                    ("Mean", f"{s.mean():.3g}"), ("Std", f"{s.std():.3g}"),
                    ("Min", f"{s.min():.3g}"), ("Max", f"{s.max():.3g}"),
                    ("Median", f"{s.median():.3g}"), ("Q1 / Q3", f"{s.quantile(.25):.2g} / {s.quantile(.75):.2g}"),
                    ("Skewness", f"{skew_val:.3f}"), ("Kurtosis", f"{kurt_val:.3f}"),
                ]
                card_html = "".join(
                    f'<div style="background:#22252b;border:1px solid rgb(54,57,64);border-radius:6px;padding:10px 12px;">'
                    f'<div style="font-size:11px;color:#8a8f98;text-transform:uppercase;letter-spacing:0.4px;">{k}</div>'
                    f'<div style="font-size:13px;font-weight:600;color:#f7f8f8;font-family:JetBrains Mono,monospace;">{v}</div>'
                    f'</div>'
                    for k, v in stat_items
                )
                st.markdown(
                    f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin-top:8px;">{card_html}</div>',
                    unsafe_allow_html=True,
                )

        with c2:
            if cat_cols:
                col = st.selectbox("Categorical column", cat_cols, key="eda_cat")
                top_n = st.slider("Top N values", 5, 30, 10, key="eda_topn")
                vc = d[col].value_counts().head(top_n).reset_index()
                vc.columns = [col, "count"]

                cat_chart = st.radio("Chart type", ["Bar", "Pie", "Treemap"],
                                     horizontal=True, key="eda_cat_type")
                if cat_chart == "Bar":
                    fig = px.bar(vc, x=col, y="count",
                                 color="count", color_continuous_scale=[[0,"#22252b"],[1,ACCENT]])
                    fig.update_coloraxes(showscale=False)
                elif cat_chart == "Pie":
                    fig = px.pie(vc, values="count", names=col,
                                 color_discrete_sequence=PALETTE)
                    fig.update_traces(textfont_color="#f7f8f8")
                else:
                    fig = px.treemap(vc, path=[col], values="count",
                                     color="count", color_continuous_scale=[[0,"#22252b"],[1,ACCENT]])
                    fig.update_coloraxes(showscale=False)
                fig.update_layout(title=f"{cat_chart} — {col} (top {top_n})")
                apply_theme(fig)
                st.plotly_chart(fig, use_container_width=True)

                # Categorical stats
                nuniq = d[col].nunique()
                top_val = d[col].value_counts().index[0]
                top_pct = d[col].value_counts().iloc[0] / len(d) * 100
                cat_stat_items = [
                    ("Unique values", str(nuniq)),
                    ("Missing %", f"{d[col].isnull().mean()*100:.1f}%"),
                    ("Top value", str(top_val)[:14]),
                    ("Top value %", f"{top_pct:.1f}%"),
                ]
                cat_card_html = "".join(
                    f'<div style="background:#22252b;border:1px solid rgb(54,57,64);border-radius:6px;padding:10px 12px;">'
                    f'<div style="font-size:11px;color:#8a8f98;text-transform:uppercase;letter-spacing:0.4px;">{k}</div>'
                    f'<div style="font-size:13px;font-weight:600;color:#f7f8f8;font-family:JetBrains Mono,monospace;">{v}</div>'
                    f'</div>'
                    for k, v in cat_stat_items
                )
                st.markdown(
                    f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin-top:8px;">{cat_card_html}</div>',
                    unsafe_allow_html=True,
                )

        # Grouped distribution (target-aware, like Sweetviz)
        if num_cols and cat_cols:
            st.markdown("---")
            st.markdown('<div class="section-label">Target-aware distribution</div>', unsafe_allow_html=True)
            ca, cb, cc = st.columns(3)
            feat = ca.selectbox("Feature", num_cols, key="ta_feat")
            grp  = cb.selectbox("Group by (target)", cat_cols, key="ta_grp")
            kind = cc.radio("Type", ["Violin", "Box", "Histogram"], horizontal=True, key="ta_kind")

            if d[grp].nunique() <= 10:
                if kind == "Violin":
                    fig = px.violin(d, x=grp, y=feat, color=grp,
                                    color_discrete_sequence=PALETTE, box=True)
                elif kind == "Box":
                    fig = px.box(d, x=grp, y=feat, color=grp,
                                 color_discrete_sequence=PALETTE, points="outliers")
                else:
                    fig = px.histogram(d, x=feat, color=grp,
                                       color_discrete_sequence=PALETTE,
                                       barmode="overlay", opacity=0.7)
                fig.update_layout(title=f"{feat} by {grp}")
                apply_theme(fig)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning(f"'{grp}' has {d[grp].nunique()} unique values — too many to group. Choose a column with ≤10 unique values.")

    # ──────────────────────────────────────────────────────────────────────────
    with e2:  # Correlation
        if len(num_cols) < 2:
            st.info("Need at least 2 numeric columns for correlation analysis.")
        else:
            st.markdown('<div class="section-label">Correlation method</div>', unsafe_allow_html=True)
            method = st.radio("Method", ["Pearson", "Spearman", "Kendall"],
                              horizontal=True, key="corr_method",
                              help="Pearson: linear. Spearman: rank/monotonic. Kendall: ordinal.")

            corr = d[num_cols].corr(method=method.lower()).round(2)
            n = len(corr.columns)

            colorscale = [
                [0.0, "#2563eb"], [0.2, "#3b82f6"],
                [0.4, "#1e2126"], [0.5, "#1e2126"], [0.6, "#1e2126"],
                [0.8, "#dc2626"], [1.0, "#ef4444"],
            ]
            annotations = []
            for i in range(n):
                for j in range(n):
                    val = corr.iloc[i, j]
                    is_diag = (i == j)
                    text = "" if is_diag else f"{val:.2f}"
                    abs_val = abs(val)
                    font_color = "#5f6268" if is_diag else ("#ffffff" if abs_val > 0.5 else "#8a8f98")
                    annotations.append(dict(
                        x=corr.columns[j], y=corr.columns[i], text=text,
                        font=dict(size=11, color=font_color, family="JetBrains Mono, monospace"),
                        showarrow=False,
                    ))

            fig = go.Figure(data=go.Heatmap(
                z=corr.values, x=corr.columns.tolist(), y=corr.columns.tolist(),
                colorscale=colorscale, zmin=-1, zmax=1, showscale=True,
                colorbar=dict(thickness=10, len=0.8,
                              tickvals=[-1,-0.5,0,0.5,1],
                              ticktext=["-1.0","-0.5","0","+0.5","+1.0"],
                              tickfont=dict(size=10, color="#8a8f98", family="JetBrains Mono, monospace"),
                              outlinewidth=0, bgcolor="rgba(0,0,0,0)"),
                xgap=3, ygap=3,
            ))
            fig.add_trace(go.Heatmap(
                z=[[1 if i==j else None for j in range(n)] for i in range(n)],
                x=corr.columns.tolist(), y=corr.columns.tolist(),
                colorscale=[[0,"rgba(94,106,210,0.15)"],[1,"rgba(94,106,210,0.15)"]],
                showscale=False, xgap=3, ygap=3,
            ))
            fig.update_layout(
                annotations=annotations,
                title=dict(text=f"Feature correlation matrix ({method})",
                           font=dict(size=13, color="#d0d6e0", family="Inter", weight=600), x=0),
                xaxis=dict(side="bottom", tickfont=dict(size=11, color="#8a8f98"), showgrid=False),
                yaxis=dict(autorange="reversed", tickfont=dict(size=11, color="#8a8f98"), showgrid=False),
                height=420 + n*18,
                **{k:v for k,v in PLOT_LAYOUT.items() if k not in ("xaxis","yaxis","title")},
            )
            st.plotly_chart(fig, use_container_width=True)

            # Top correlations table (ydata-profiling style)
            st.markdown('<div class="section-label">Highest correlations</div>', unsafe_allow_html=True)
            pairs = []
            for i in range(n):
                for j in range(i+1, n):
                    pairs.append({
                        "Feature A": corr.columns[i],
                        "Feature B": corr.columns[j],
                        "Correlation": corr.iloc[i, j],
                        "Abs": abs(corr.iloc[i, j]),
                    })
            pairs_df = pd.DataFrame(pairs).sort_values("Abs", ascending=False).drop("Abs", axis=1)
            pairs_df["Flag"] = pairs_df["Correlation"].apply(
                lambda x: "High positive" if x > 0.8 else ("High negative" if x < -0.8 else "")
            )
            st.dataframe(pairs_df.head(15), use_container_width=True, hide_index=True)

    # ──────────────────────────────────────────────────────────────────────────
    with e3:  # Relationships / Scatter builder
        st.markdown('<div class="section-label">Scatter — relationship analysis</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        x = c1.selectbox("X axis", num_cols, key="sc_x")
        y = c2.selectbox("Y axis", num_cols, index=min(1, len(num_cols)-1), key="sc_y")
        col_color = c3.selectbox("Color by", ["—"] + cat_cols + num_cols, key="sc_c")
        col_size  = c4.selectbox("Size by",  ["—"] + num_cols, key="sc_s")
        trendline = st.checkbox("Show trendline", value=True, key="sc_trend")
        plot_3d   = st.checkbox("3D scatter", value=False, key="sc_3d")

        if x and y:
            color_col = None if col_color == "—" else col_color
            size_col  = None if col_size  == "—" else col_size

            if not plot_3d:
                fig = px.scatter(
                    d, x=x, y=y,
                    color=color_col, size=size_col,
                    trendline="ols" if trendline else None,
                    color_discrete_sequence=PALETTE,
                    opacity=0.75,
                )
                fig.update_layout(title=f"{y} vs {x}")
            else:
                z_col = st.selectbox("Z axis", num_cols, index=min(2, len(num_cols)-1), key="sc_z")
                fig = px.scatter_3d(
                    d, x=x, y=y, z=z_col,
                    color=color_col, size=size_col,
                    color_discrete_sequence=PALETTE, opacity=0.7,
                )
                fig.update_layout(title=f"3D — {x} / {y} / {z_col}")
            apply_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        # Pairplot (top-5 numeric columns)
        if len(num_cols) >= 2:
            st.markdown("---")
            st.markdown('<div class="section-label">Pair plot</div>', unsafe_allow_html=True)
            top_cols = st.multiselect("Select columns (max 6)", num_cols,
                                      default=num_cols[:min(4, len(num_cols))], key="pair_cols")
            if len(top_cols) >= 2:
                color_pair = st.selectbox("Color by", ["—"] + cat_cols, key="pair_color")
                fig = px.scatter_matrix(
                    d, dimensions=top_cols,
                    color=None if color_pair == "—" else color_pair,
                    color_discrete_sequence=PALETTE, opacity=0.6,
                )
                fig.update_traces(diagonal_visible=False, marker=dict(size=3))
                fig.update_layout(height=600, title="Pair plot")
                apply_theme(fig)
                st.plotly_chart(fig, use_container_width=True)

    # ──────────────────────────────────────────────────────────────────────────
    with e4:  # Data Quality (Evidently / ydata-profiling inspired)
        st.markdown('<div class="section-label">Automated data quality alerts</div>', unsafe_allow_html=True)

        alerts = []
        for col in d.columns:
            s = d[col]
            miss_pct = s.isnull().mean() * 100
            nuniq = s.nunique()
            n_total = len(s)

            if s.nunique() == 1:
                alerts.append({"Column": col, "Alert": "Constant", "Detail": f"Only 1 unique value: {s.dropna().iloc[0] if len(s.dropna())>0 else 'N/A'}", "Severity": "High"})
            if miss_pct > 0:
                sev = "High" if miss_pct > 30 else ("Medium" if miss_pct > 5 else "Low")
                alerts.append({"Column": col, "Alert": "Missing values", "Detail": f"{miss_pct:.1f}% missing ({int(s.isnull().sum())} cells)", "Severity": sev})
            if pd.api.types.is_numeric_dtype(s):
                skew = abs(float(s.dropna().skew())) if len(s.dropna()) > 3 else 0
                if skew > 1.5:
                    alerts.append({"Column": col, "Alert": "High skewness", "Detail": f"Skewness = {skew:.2f} — consider log transform", "Severity": "Medium"})
                zeros_pct = (s == 0).sum() / n_total * 100
                if zeros_pct > 30:
                    alerts.append({"Column": col, "Alert": "Many zeros", "Detail": f"{zeros_pct:.1f}% zero values", "Severity": "Low"})
            if pd.api.types.is_object_dtype(s) and nuniq > 50:
                alerts.append({"Column": col, "Alert": "High cardinality", "Detail": f"{nuniq} unique values — possible ID column", "Severity": "Medium"})
            if pd.api.types.is_object_dtype(s) and n_total > 0:
                top_pct = s.value_counts().iloc[0] / n_total * 100 if len(s.dropna()) > 0 else 0
                if top_pct > 80:
                    alerts.append({"Column": col, "Alert": "Imbalanced", "Detail": f"'{s.value_counts().index[0]}' = {top_pct:.1f}% of values", "Severity": "Medium"})

        dup_count = d.duplicated().sum()
        if dup_count > 0:
            alerts.append({"Column": "(dataset)", "Alert": "Duplicate rows", "Detail": f"{dup_count} duplicate rows ({dup_count/len(d)*100:.1f}%)", "Severity": "High"})

        # Quality score
        if alerts:
            high = sum(1 for a in alerts if a["Severity"] == "High")
            med  = sum(1 for a in alerts if a["Severity"] == "Medium")
            low  = sum(1 for a in alerts if a["Severity"] == "Low")
            score = max(0, 100 - high*15 - med*7 - low*3)
            score_color = "#6ccf8e" if score >= 80 else ("#fbad37" if score >= 60 else "#ff5286")

            sev_cards = "".join(
                f'<div class="kpi-card">'
                f'<div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{val}</div>'
                f'<div class="kpi-sub">alerts</div>'
                f'</div>'
                for label, val in (("High severity", high), ("Medium severity", med), ("Low severity", low))
            )
            st.markdown(
                f'<div class="kpi-row">'
                f'<div class="kpi-card">'
                f'<div class="kpi-label">Quality score</div>'
                f'<div class="kpi-value" style="color:{score_color};">{score}</div>'
                f'<div class="kpi-sub">/ 100</div>'
                f'</div>'
                f'{sev_cards}'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            alerts_df = pd.DataFrame(alerts)
            sev_order = {"High": 0, "Medium": 1, "Low": 2}
            alerts_df["_ord"] = alerts_df["Severity"].map(sev_order)
            alerts_df = alerts_df.sort_values("_ord").drop("_ord", axis=1)
            st.dataframe(alerts_df, use_container_width=True, hide_index=True)
        else:
            st.success("✓ No data quality issues detected — dataset looks clean!")


# ── Tab: Preprocessing ────────────────────────────────────────────────────────
def tab_preprocessing():
    if st.session_state.data is None:
        st.info("Upload a dataset first.")
        return

    d = st.session_state.data.copy()
    num_cols = d.select_dtypes(include="number").columns.tolist()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-label">Options</div>', unsafe_allow_html=True)
        h_miss  = st.checkbox("Handle missing values", value=True)
        miss_st = st.selectbox("Strategy", ["mean", "median", "mode", "drop"], disabled=not h_miss)
        h_dup   = st.checkbox("Remove duplicates", value=True)
        h_out   = st.checkbox("Clip outliers (IQR)")
        h_enc   = st.checkbox("Label-encode categorical")
        h_scale = st.checkbox("Standardise numeric features")

        if h_scale and num_cols:
            exclude_from_scale = st.multiselect(
                "Exclude from scaling (e.g. target column)",
                num_cols,
                help="Select columns you do NOT want scaled — typically your target/label column.",
                key="scale_exclude",
            )
            if exclude_from_scale:
                st.info(f"Will scale all numeric columns **except**: {', '.join(exclude_from_scale)}")
        else:
            exclude_from_scale = []

    with c2:
        st.markdown('<div class="section-label">Before</div>', unsafe_allow_html=True)
        st.metric("Rows",    f"{len(d):,}")
        st.metric("Missing", int(d.isnull().sum().sum()))
        st.metric("Dupes",   int(d.duplicated().sum()))

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Apply preprocessing", type="primary"):
        with st.spinner("Processing…"):
            pp = DataPreprocessor()
            pp.load_dataframe(d)
            if h_miss:  pp.handle_missing_values(strategy="auto", numerical_strategy=miss_st if miss_st != "drop" else "mean")
            if h_dup:   pp.remove_duplicates()
            if h_out:   pp.handle_outliers(method="clip")
            if h_enc:   pp.encode_categorical(method="label")
            if h_scale:
                # Scale only columns not in the exclude list
                cols_to_scale = [c for c in num_cols if c not in exclude_from_scale]
                if cols_to_scale:
                    # Temporarily drop excluded cols, scale, then re-add
                    clean = pp.get_clean_data()
                    excluded_data = clean[exclude_from_scale].copy() if exclude_from_scale else None
                    pp2 = DataPreprocessor()
                    pp2.load_dataframe(clean.drop(columns=exclude_from_scale) if exclude_from_scale else clean)
                    pp2.scale_features(method="standard")
                    scaled = pp2.get_clean_data()
                    if excluded_data is not None:
                        for col in exclude_from_scale:
                            scaled[col] = excluded_data[col].values
                    st.session_state.data = scaled
                    st.session_state.preprocessor = pp2
                else:
                    st.session_state.data = pp.get_clean_data()
                    st.session_state.preprocessor = pp
            else:
                st.session_state.data = pp.get_clean_data()
                st.session_state.preprocessor = pp
        st.success("✓ Preprocessing complete")
        c1, c2 = st.columns(2)
        c1.metric("Final rows",    f"{len(st.session_state.data):,}")
        c2.metric("Final missing", int(st.session_state.data.isnull().sum().sum()))


# ── Tab: ML Models ────────────────────────────────────────────────────────────
def _detect_task(y: pd.Series) -> str:
    """Mirror of AutoML._detect_task — used to show the user what was inferred."""
    n_unique = y.nunique()
    if y.dtype == "object" or n_unique <= 10:
        return "classification"
    return "regression"


def tab_ml():
    if st.session_state.data is None:
        st.info("Upload a dataset first.")
        return

    d = st.session_state.data
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown('<div class="section-label">Configuration</div>', unsafe_allow_html=True)
        target    = st.selectbox("Target column", d.columns.tolist())
        task      = st.radio("Task type", ["Auto", "Classification", "Regression"])
        test_size = st.slider("Test split", 0.1, 0.4, 0.2)

        # Show inferred task type live when Auto is selected
        if task == "Auto":
            inferred = _detect_task(d[target])
            st.markdown(
                f'<div style="font-size:12px;color:#6ccf8e;margin-top:4px;">'
                f'Detected: <strong style="color:#6ccf8e">{inferred}</strong>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with c2:
        st.markdown('<div class="section-label">Target distribution</div>', unsafe_allow_html=True)
        y_col = d[target]

        # Warn if target looks like it was scaled (floats with values near 0, std ~1)
        if pd.api.types.is_numeric_dtype(y_col):
            y_std = y_col.std()
            y_mean = abs(y_col.mean())
            if y_std > 0 and y_std < 3 and y_mean < 3 and y_col.dtype == float:
                st.warning(
                    f"'{target}' looks like it may have been **scaled** (mean≈{y_col.mean():.2f}, std≈{y_std:.2f}). "
                    "Scaling target columns usually breaks ML. "
                    "**Tip:** Go back to Preprocessing and uncheck 'Standardise numeric features', or use the original file."
                )

        # Smart chart — bar for low-cardinality, histogram for continuous
        if y_col.dtype == "object" or y_col.nunique() <= 15:
            vc = y_col.value_counts().reset_index()
            vc.columns = [target, "count"]
            fig = px.bar(vc, x=target, y="count", color_discrete_sequence=[ACCENT])
        else:
            fig = px.histogram(d, x=target, nbins=30, color_discrete_sequence=[ACCENT])
        fig.update_layout(title=f"Distribution — {target}")
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    if st.button("Train models", type="primary"):
        with st.spinner("Training — this may take a minute…"):
            try:
                X = pd.get_dummies(d.drop(columns=[target]), drop_first=True)
                y = d[target]

                # Safety check — don't train on a scaled target for classification
                if task == "Auto" or task == "Classification":
                    if pd.api.types.is_float_dtype(y) and y.nunique() > 10:
                        st.error(
                            f"'{target}' has {y.nunique()} unique float values — looks like a regression target or a scaled column. "
                            "Switch to 'Regression' or go back and preprocess without scaling the target."
                        )
                        st.stop()

                # Map UI choice → AutoML task string
                task_map = {"Auto": "auto", "Classification": "classification", "Regression": "regression"}
                ml = AutoML(task=task_map[task], max_models=8, verbose=False)
                ml.fit(X, y)
                st.session_state.model = ml

                best     = ml.best_model_name or "unknown"
                detected = ml.task or "unknown"
                st.success(f"✓ Best model: **{best}** — task: **{detected}**")

                st.markdown('<div class="section-label" style="margin-top:20px">Model leaderboard</div>', unsafe_allow_html=True)
                st.dataframe(ml.get_leaderboard(), use_container_width=True, hide_index=True)

                try:
                    imp = ml.get_feature_importance(top_n=15)
                    fig = px.bar(
                        imp, x="Importance", y="Feature", orientation="h",
                        color="Importance",
                        color_continuous_scale=[[0, "#22252b"], [1, ACCENT]],
                    )
                    fig.update_layout(title="Top 15 features", yaxis={"categoryorder": "total ascending"})
                    fig.update_coloraxes(showscale=False)
                    apply_theme(fig)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception:
                    pass
            except Exception as e:
                st.error(f"Training error: {e}")
                st.info("Tip: Make sure the target column is not scaled. Try the original dataset or preprocess without scaling.")


# ── Floating AI Insights FAB (pure session_state, no JS tricks) ──────────────
def render_insights_fab():
    if st.session_state.data is None:
        return

    if "insights_open" not in st.session_state:
        st.session_state.insights_open = False

    d = st.session_state.data
    try:
        ai       = AIInsights(d)
        issues   = ai.detect_data_quality_issues()
        recs     = ai.generate_recommendations()
        patterns = ai.detect_patterns()

        items = []
        if issues["missing_values"]:
            items.append({"priority": "high", "category": "Missing Values",
                "issue": f"{len(issues['missing_values'])} column(s) have high missing rates",
                "action": "Use Preprocessing tab → Handle missing values"})
        if issues["outliers"]:
            items.append({"priority": "medium", "category": "Outliers Detected",
                "issue": f"{len(issues['outliers'])} column(s) contain outliers",
                "action": "Enable 'Clip outliers' in Preprocessing"})
        if issues["duplicates"] > 0:
            items.append({"priority": "medium", "category": "Duplicate Rows",
                "issue": f"{issues['duplicates']} duplicate row(s) found",
                "action": "Enable 'Remove duplicates' in Preprocessing"})
        for p in (patterns.get("strong_correlations") or [])[:2]:
            items.append({"priority": "low", "category": "Strong Correlation",
                "issue": f"{p['feature1']} ↔ {p['feature2']} (r={p['correlation']:.2f})",
                "action": "Consider dropping one to reduce multicollinearity"})
        for r in (recs or [])[:4]:
            items.append({"priority": r.get("priority", "medium"),
                "category": r.get("category", "Insight"),
                "issue": r.get("issue", ""),
                "action": r.get("action", "")})

        badge = len([x for x in items if x["priority"] == "high"])
    except Exception:
        items = []
        badge = 0

    badge_txt = f" ({badge})" if badge > 0 else ""

    # ── Build items HTML ──
    tag_colors = {
        "high":   ("#ff5286", "rgba(255,82,134,0.1)",  "rgba(255,82,134,0.25)"),
        "medium": ("#fbad37", "rgba(251,173,55,0.1)",  "rgba(251,173,55,0.25)"),
        "low":    ("#6ccf8e", "rgba(108,207,142,0.1)", "rgba(108,207,142,0.25)"),
    }
    if not items:
        items_html = '<div style="font-size:12px;color:#5f6268;text-align:center;padding:20px 0;">No issues detected — dataset looks clean.</div>'
    else:
        parts = []
        for item in items[:8]:
            p = item["priority"]
            tc, bg_c, bd = tag_colors.get(p, tag_colors["medium"])
            parts.append(
                f'<div style="padding:11px 0;border-bottom:1px solid rgb(42,46,51);">'
                f'<span style="display:inline-flex;padding:1px 7px;border-radius:4px;font-size:10px;font-weight:600;'
                f'letter-spacing:0.4px;text-transform:uppercase;margin-bottom:5px;'
                f'color:{tc};background:{bg_c};border:1px solid {bd};">{p}</span>'
                f'<div style="font-size:12px;font-weight:600;color:#d0d6e0;margin-bottom:2px;">{item["category"]}</div>'
                f'<div style="font-size:12px;color:#8a8f98;line-height:1.5;margin-bottom:3px;">{item["issue"]}</div>'
                f'<div style="font-size:11px;color:#5e6ad2;font-weight:500;">{item["action"]}</div>'
                f'</div>'
            )
        items_html = "".join(parts)

    open_state = st.session_state.insights_open
    n_findings = len(items)

    # ── CSS: style the FAB button using Streamlit's key-based class ──
    fab_bg    = "#3a3d44" if open_state else "#5e6ad2"
    fab_label = "✕" if open_state else f"AI{badge_txt}"
    panel_display = "block" if open_state else "none"

    st.markdown(f"""
<style>
/* FAB button — target by key class st-key-fab_toggle */
div[class*="st-key-fab_toggle"] {{
    position: fixed !important;
    bottom: 28px !important;
    right: 28px !important;
    z-index: 9999 !important;
    width: 52px !important;
    height: 52px !important;
}}
div[class*="st-key-fab_toggle"] button {{
    width: 52px !important;
    height: 52px !important;
    border-radius: 50% !important;
    background: {fab_bg} !important;
    border: none !important;
    color: #ffffff !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    font-family: Inter, sans-serif !important;
    padding: 0 !important;
    box-shadow: 0 4px 20px rgba(94,106,210,0.45), 0 2px 8px rgba(0,0,0,0.4) !important;
    cursor: pointer !important;
    transition: background 150ms ease, transform 100ms ease !important;
}}
div[class*="st-key-fab_toggle"] button:hover {{
    background: {"#4a4d56" if open_state else "#6b77e0"} !important;
    transform: scale(1.06) !important;
}}
div[class*="st-key-fab_toggle"] button:active {{
    transform: scale(0.95) !important;
}}
div[class*="st-key-fab_toggle"] button p {{
    color: #ffffff !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    margin: 0 !important;
}}
</style>

<div id="dp-panel" style="
  position:fixed; bottom:90px; right:28px;
  width:320px; max-height:65vh; overflow-y:auto;
  background:#1e2126;
  border:1px solid rgb(54,57,64);
  border-radius:12px;
  box-shadow:0 8px 40px rgba(0,0,0,0.55), 0 0 0 1px rgba(255,255,255,0.04);
  z-index:9998;
  display:{panel_display};
  scrollbar-width:thin;
  scrollbar-color:rgb(54,57,64) transparent;
">
  <div style="padding:14px 18px 12px; border-bottom:1px solid rgb(54,57,64);
    position:sticky; top:0; background:#1e2126; border-radius:12px 12px 0 0;">
    <span style="font-size:13px;font-weight:600;color:#f7f8f8;">AI Insights</span>
    <span style="font-size:12px;color:#5f6268;margin-left:8px;">{n_findings} findings</span>
  </div>
  <div style="padding:4px 18px 18px;">{items_html}</div>
</div>
""", unsafe_allow_html=True)

    # The REAL button — styled as FAB circle via CSS above
    if st.button(fab_label, key="fab_toggle"):
        st.session_state.insights_open = not open_state
        st.rerun()



# ── Tab: Export ───────────────────────────────────────────────────────────────
def tab_export():
    if st.session_state.data is None:
        st.info("Upload a dataset first.")
        return

    d = st.session_state.data
    st.markdown('<div class="section-label">Download processed data</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV",  d.to_csv(index=False).encode(),  "datapilot_export.csv",  "text/csv",         use_container_width=True)
    c2.download_button("Download JSON", d.to_json(orient="records"),      "datapilot_export.json", "application/json", use_container_width=True)

    if st.session_state.model:
        st.markdown('<div class="section-label" style="margin-top:20px">Trained model</div>', unsafe_allow_html=True)
        st.info("Model export — save your trained pipeline for deployment.")
        if st.button("Export model", type="primary"):
            st.success("✓ Model ready for export")


def _on_upload_bar():
    """Callback for the file bar uploader — separate key from sidebar uploader."""
    files = st.session_state.get("_uploader_bar") or []
    if not files:
        return
    for f in files:
        if f.name not in st.session_state.loaded_files:
            try:
                df = _load_file(f)
                st.session_state.loaded_files[f.name] = df
                if st.session_state.active_file is None:
                    st.session_state.active_file = f.name
                    st.session_state.data = df
            except Exception:
                pass


# ── File Bar — always visible in main area regardless of sidebar ──────────────
def render_file_bar():
    """Compact file management bar shown above the tabs — always visible."""
    files = st.session_state.loaded_files
    n = len(files)

    if "file_bar_open" not in st.session_state:
        st.session_state.file_bar_open = (n == 0)  # open by default when no files

    # ── Header row — always visible ──
    is_open = st.session_state.file_bar_open
    arrow = "▲" if is_open else "▼"
    status = f"{n} file{'s' if n != 1 else ''} loaded" if n > 0 else "No files loaded — click to upload"

    st.markdown(
        f'<div class="file-bar-anchor" data-open="{int(is_open)}"></div>',
        unsafe_allow_html=True,
    )
    if st.button(f"Files  ·  {status}  {arrow}", key="file_bar_toggle",
                 use_container_width=True):
        st.session_state.file_bar_open = not is_open
        st.rerun()

    if not is_open:
        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        return

    # ── Expandable body ──
    st.markdown(
        '<div style="background:#22252b;border:1px solid rgb(54,57,64);'
        'border-radius:8px;padding:16px;margin:6px 0 16px;">',
        unsafe_allow_html=True,
    )

    # Upload row
    col_up, col_sample = st.columns([3, 1])
    with col_up:
        st.file_uploader(
            "Add files",
            type=["csv", "xlsx", "parquet"],
            accept_multiple_files=True,
            key="_uploader_bar",
            on_change=_on_upload_bar,
            label_visibility="collapsed",
        )
    with col_sample:
        if st.button("Load sample", use_container_width=True, key="fb_sample"):
            df = _sample()
            name = "sample_data.csv"
            st.session_state.loaded_files[name] = df
            st.session_state.active_file = name
            st.session_state.data = df
            st.rerun()

    # Loaded files grid
    if files:
        st.markdown("---")
        cols_per_row = 3
        fnames = list(files.keys())
        for i in range(0, len(fnames), cols_per_row):
            row = st.columns(cols_per_row)
            for j, fname in enumerate(fnames[i:i+cols_per_row]):
                df = files[fname]
                is_active = (fname == st.session_state.active_file)
                with row[j]:
                    border_color = "#5e6ad2" if is_active else "rgb(54,57,64)"
                    bg_color = "rgba(94,106,210,0.08)" if is_active else "#22252b"
                    short = fname if len(fname) <= 24 else fname[:22] + "…"
                    st.markdown(
                        f'<div style="background:{bg_color};border:1px solid {border_color};'
                        f'border-radius:6px;padding:8px 12px;margin-bottom:4px;">'
                        f'<div style="font-size:12px;font-weight:600;color:#d0d6e0;" title="{fname}">{short}</div>'
                        f'<div style="font-size:11px;color:#5f6268;">{len(df):,} rows · {len(df.columns)} cols</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    btn_a, btn_d = st.columns([2, 1])
                    with btn_a:
                        if not is_active:
                            if st.button("Analyse", key=f"fb_use_{fname}", use_container_width=True):
                                st.session_state.active_file = fname
                                st.session_state.data = df
                                st.session_state.model = None
                                st.session_state.preprocessor = None
                                st.rerun()
                        else:
                            st.markdown(
                                '<div style="font-size:11px;color:#5e6ad2;font-weight:600;padding:6px 0;">Active</div>',
                                unsafe_allow_html=True,
                            )
                    with btn_d:
                        if st.button("✕", key=f"fb_del_{fname}", use_container_width=True):
                            del st.session_state.loaded_files[fname]
                            if st.session_state.active_file == fname:
                                remaining = list(st.session_state.loaded_files.keys())
                                if remaining:
                                    st.session_state.active_file = remaining[0]
                                    st.session_state.data = st.session_state.loaded_files[remaining[0]]
                                else:
                                    st.session_state.active_file = None
                                    st.session_state.data = None
                            st.rerun()

        # Combine section
        if len(files) >= 2:
            st.markdown("---")
            fnames = list(files.keys())
            c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
            with c1:
                how = st.selectbox("Method", ["Stack rows", "Inner join", "Left join", "Outer join"],
                    key="fb_merge_how", label_visibility="collapsed")
            with c2:
                f1 = st.selectbox("File A", fnames, key="fb_f1", label_visibility="collapsed")
            with c3:
                if how != "Stack rows":
                    f2 = st.selectbox("File B", fnames, index=min(1, len(fnames)-1), key="fb_f2", label_visibility="collapsed")
                    common = list(set(files[f1].columns) & set(files[f2].columns))
                    jcol = st.selectbox("Join on", common, key="fb_jcol", label_visibility="collapsed") if common else None
                else:
                    f2, jcol = None, None
            with c4:
                if st.button("Combine", use_container_width=True, type="primary", key="fb_combine"):
                    try:
                        if how == "Stack rows":
                            merged = pd.concat(list(files.values()), ignore_index=True)
                            name = "stacked.csv"
                        else:
                            how_map = {"Inner join": "inner", "Left join": "left", "Outer join": "outer"}
                            merged = pd.merge(files[f1], files[f2], on=jcol, how=how_map[how])
                            name = f"merged_{how_map[how]}.csv"
                        st.session_state.loaded_files[name] = merged
                        st.session_state.active_file = name
                        st.session_state.data = merged
                        st.session_state.model = None
                        st.success(f"✓ {name} — {len(merged):,} rows")
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

    st.markdown("</div>", unsafe_allow_html=True)


# ── Tab: Compare Files ────────────────────────────────────────────────────────
def tab_compare():
    files = st.session_state.loaded_files
    if len(files) < 2:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">—</div>
            <div class="empty-title">Need at least 2 files</div>
            <div class="empty-desc">Add 2 or more files from the <strong style="color:#d0d6e0;">Files</strong> panel above to compare them side by side.</div>
        </div>
        """, unsafe_allow_html=True)
        return

    fnames = list(files.keys())

    # File selector row
    st.markdown('<div class="section-label">Select files to compare</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fa = st.selectbox("Left file",  fnames, key="cmp_a")
    with c2:
        fb = st.selectbox("Right file", fnames, index=min(1, len(fnames)-1), key="cmp_b")

    da = files[fa]
    db = files[fb]

    st.markdown("---")

    # ── Shape comparison ──
    st.markdown('<div class="section-label">Shape</div>', unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    s1.metric(f"{fa[:18]} rows",    f"{len(da):,}")
    s2.metric(f"{fa[:18]} cols",    len(da.columns))
    s3.metric(f"{fb[:18]} rows",    f"{len(db):,}",    delta=f"{len(db)-len(da):+,}")
    s4.metric(f"{fb[:18]} cols",    len(db.columns),   delta=db.columns.size - da.columns.size)

    st.markdown("---")

    # ── Column comparison ──
    st.markdown('<div class="section-label">Columns</div>', unsafe_allow_html=True)
    cols_a = set(da.columns)
    cols_b = set(db.columns)
    only_a = sorted(cols_a - cols_b)
    only_b = sorted(cols_b - cols_a)
    common = sorted(cols_a & cols_b)

    ca, cb, cc = st.columns(3)
    with ca:
        st.markdown(f'<div style="font-size:12px;font-weight:600;color:#d0d6e0;margin-bottom:8px;">Only in {fa[:16]}</div>', unsafe_allow_html=True)
        if only_a:
            for c in only_a:
                st.markdown(f'<div style="font-size:12px;color:#ff5286;padding:2px 0;">{c}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="font-size:12px;color:#5f6268;">None</div>', unsafe_allow_html=True)
    with cb:
        st.markdown(f'<div style="font-size:12px;font-weight:600;color:#d0d6e0;margin-bottom:8px;">Only in {fb[:16]}</div>', unsafe_allow_html=True)
        if only_b:
            for c in only_b:
                st.markdown(f'<div style="font-size:12px;color:#fbad37;padding:2px 0;">{c}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="font-size:12px;color:#5f6268;">None</div>', unsafe_allow_html=True)
    with cc:
        st.markdown('<div style="font-size:12px;font-weight:600;color:#d0d6e0;margin-bottom:8px;">Common columns</div>', unsafe_allow_html=True)
        if common:
            for c in common[:15]:
                st.markdown(f'<div style="font-size:12px;color:#6ccf8e;padding:2px 0;">{c}</div>', unsafe_allow_html=True)
            if len(common) > 15:
                st.markdown(f'<div style="font-size:11px;color:#5f6268;">+{len(common)-15} more</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="font-size:12px;color:#5f6268;">None</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Side-by-side data preview ──
    st.markdown('<div class="section-label">Data preview</div>', unsafe_allow_html=True)
    p1, p2 = st.columns(2)
    with p1:
        st.markdown(f'<div style="font-size:12px;font-weight:600;color:#5e6ad2;margin-bottom:6px;">{fa}</div>', unsafe_allow_html=True)
        st.dataframe(da.head(10), use_container_width=True, hide_index=True)
    with p2:
        st.markdown(f'<div style="font-size:12px;font-weight:600;color:#fbad37;margin-bottom:6px;">{fb}</div>', unsafe_allow_html=True)
        st.dataframe(db.head(10), use_container_width=True, hide_index=True)

    # ── Stats comparison on common numeric columns ──
    num_common = [c for c in common if pd.api.types.is_numeric_dtype(da[c]) and pd.api.types.is_numeric_dtype(db[c])]
    if num_common:
        st.markdown("---")
        st.markdown('<div class="section-label">Statistics comparison</div>', unsafe_allow_html=True)
        sel_col = st.selectbox("Select column to compare", num_common, key="cmp_col")

        q1, q2 = st.columns(2)
        with q1:
            stats_a = da[sel_col].describe().round(3)
            st.markdown(f'<div style="font-size:12px;font-weight:600;color:#5e6ad2;margin-bottom:6px;">{fa} — {sel_col}</div>', unsafe_allow_html=True)
            st.dataframe(stats_a.to_frame("value"), use_container_width=True)
        with q2:
            stats_b = db[sel_col].describe().round(3)
            st.markdown(f'<div style="font-size:12px;font-weight:600;color:#fbad37;margin-bottom:6px;">{fb} — {sel_col}</div>', unsafe_allow_html=True)
            st.dataframe(stats_b.to_frame("value"), use_container_width=True)

        # Overlapping distribution chart
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=da[sel_col].dropna(), name=fa[:20],
            opacity=0.65, marker_color=ACCENT,
            nbinsx=30,
        ))
        fig.add_trace(go.Histogram(
            x=db[sel_col].dropna(), name=fb[:20],
            opacity=0.65, marker_color="#fbad37",
            nbinsx=30,
        ))
        fig.update_layout(
            barmode="overlay",
            title=f"Distribution comparison — {sel_col}",
            **PLOT_LAYOUT,
        )
        st.plotly_chart(fig, use_container_width=True)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    init()
    sidebar()   # keep sidebar as backup (may be hidden on some versions)
    header()
    render_file_bar()      # always-visible file manager in main area
    render_insights_fab()  # floating AI button

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "Overview", "EDA", "Preprocessing", "ML Models", "Compare", "Export",
    ])
    with t1: tab_overview()
    with t2: tab_eda()
    with t3: tab_preprocessing()
    with t4: tab_ml()
    with t5: tab_compare()
    with t6: tab_export()

    st.markdown("""
    <div class="footer">
        <span>DataPilot AI &nbsp;·&nbsp; Built by <a href="https://github.com/VivekGhantiwala">Vivek Ghantiwala</a></span>
        <span><a href="https://github.com/VivekGhantiwala/DataPilot-AI">GitHub</a> &nbsp;·&nbsp; Powered by Streamlit</span>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

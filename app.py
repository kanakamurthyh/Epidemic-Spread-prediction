import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import mean_absolute_error

from model_pipeline import (
    load_data,
    build_time_series,
    clean_and_prepare_features,
    build_model_features,
    train_and_evaluate,
    forecast_next_7_days,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Epidemic Forecast",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global styles ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Sora:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
}

/* ── App background ── */
.stApp {
    background: #0b0f1a;
}

/* ── Hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 2.5rem !important;
    padding-bottom: 3rem !important;
    max-width: 1200px !important;
}

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #0f1729 0%, #12203a 50%, #0a1420 100%);
    border: 1px solid rgba(56, 189, 248, 0.15);
    border-radius: 16px;
    padding: 2.5rem 2.8rem 2rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(56,189,248,0.07) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}
.hero-tag {
    display: inline-block;
    background: rgba(56,189,248,0.1);
    color: #38bdf8;
    border: 1px solid rgba(56,189,248,0.25);
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-family: 'DM Mono', monospace;
    margin-bottom: 0.9rem;
}
.hero-title {
    font-size: 2.1rem;
    font-weight: 700;
    color: #f0f6ff;
    margin: 0 0 0.5rem;
    line-height: 1.2;
    letter-spacing: -0.02em;
}
.hero-title span {
    color: #38bdf8;
}
.hero-sub {
    font-size: 0.95rem;
    color: #6b8aad;
    font-weight: 300;
    margin: 0;
    line-height: 1.6;
}

/* ── Section headers ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 2rem 0 1rem;
}
.section-dot {
    width: 8px; height: 8px;
    background: #38bdf8;
    border-radius: 50%;
    flex-shrink: 0;
    box-shadow: 0 0 8px rgba(56,189,248,0.5);
}
.section-label {
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #38bdf8;
    font-family: 'DM Mono', monospace;
    font-weight: 500;
}

/* ── Control panel ── */
.control-panel {
    background: #111827;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.6rem 1.8rem;
    margin-bottom: 1.5rem;
}

/* ── Selectbox styling ── */
.stSelectbox > label {
    color: #8ba5c4 !important;
    font-size: 0.78rem !important;
    font-weight: 400 !important;
    letter-spacing: 0.04em !important;
    text-transform: uppercase !important;
    font-family: 'DM Mono', monospace !important;
    margin-bottom: 6px !important;
}
.stSelectbox > div > div {
    background: #0d1525 !important;
    border: 1px solid rgba(56,189,248,0.2) !important;
    border-radius: 10px !important;
    color: #e2eaf5 !important;
    font-family: 'Sora', sans-serif !important;
}
.stSelectbox > div > div:hover {
    border-color: rgba(56,189,248,0.45) !important;
}

/* ── Run button ── */
.stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #2563eb) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.65rem 2rem !important;
    font-family: 'Sora', sans-serif !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 20px rgba(14,165,233,0.25) !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 28px rgba(14,165,233,0.4) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #111827 !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 12px !important;
    padding: 1.1rem 1.3rem !important;
}
[data-testid="stMetricLabel"] {
    color: #6b8aad !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    font-family: 'DM Mono', monospace !important;
}
[data-testid="stMetricValue"] {
    color: #f0f6ff !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 1.6rem !important;
    font-weight: 500 !important;
}

/* ── Dataframe ── */
.stDataFrame {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
}

/* ── Result title ── */
.result-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #38bdf8;
    font-family: 'DM Mono', monospace;
    margin-bottom: 0.3rem;
}
.result-title {
    font-size: 1.25rem;
    font-weight: 600;
    color: #e2eaf5;
    margin-bottom: 1.5rem;
    letter-spacing: -0.01em;
}

/* ── Graph card wrapper ── */
.graph-card {
    background: #111827;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.4rem 1.6rem 1rem;
    margin-bottom: 1.4rem;
}
.graph-title {
    font-size: 0.82rem;
    font-weight: 600;
    color: #8ba5c4;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    font-family: 'DM Mono', monospace;
    margin-bottom: 0.8rem;
    padding-bottom: 0.7rem;
    border-bottom: 1px solid rgba(255,255,255,0.06);
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background: #111827 !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 10px !important;
    color: #8ba5c4 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.8rem !important;
}

/* ── Error / info ── */
.stAlert {
    border-radius: 10px !important;
    border-left: 3px solid !important;
}

/* ── Caption ── */
.stCaption {
    color: #3d5168 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
}

/* ── Divider ── */
hr {
    border-color: rgba(255,255,255,0.06) !important;
    margin: 2rem 0 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Matplotlib dark theme ─────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#111827",
    "axes.facecolor":    "#111827",
    "axes.edgecolor":    "#1e2d42",
    "axes.labelcolor":   "#6b8aad",
    "axes.titlecolor":   "#8ba5c4",
    "axes.titlesize":    11,
    "axes.titleweight":  "normal",
    "axes.labelsize":    10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.color":        "#1a2540",
    "grid.linewidth":    0.6,
    "grid.linestyle":    "--",
    "xtick.color":       "#3d5168",
    "ytick.color":       "#3d5168",
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.facecolor":  "#0d1525",
    "legend.edgecolor":  "#1e2d42",
    "legend.labelcolor": "#8ba5c4",
    "legend.fontsize":   9,
    "text.color":        "#8ba5c4",
    "font.family":       "monospace",
    "figure.dpi":        130,
})

ACCENT   = "#38bdf8"
ACCENT2  = "#818cf8"
WARM     = "#f97316"
GRID_CLR = "#1a2540"

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <div class="hero-tag">🦠 XGBoost · Province-Aware · 7-Day Horizon</div>
    <h1 class="hero-title">Epidemic <span>Spread</span> Prediction</h1>
    <p class="hero-sub">
        Select a country and region, then run the model to receive forecasts,
        performance metrics, and feature diagnostics.
    </p>
</div>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def get_data():
    return load_data("data/cleaned_data.csv")


def get_province_options(df_country):
    real_provinces = sorted([
        p for p in df_country["Province/State"].dropna().unique()
        if str(p).strip().lower() != "unknown"
    ])
    if len(real_provinces) > 1:
        return ["All provinces combined (national total)"] + real_provinces
    return ["National data only"]


def resolve_selection(country, province_choice):
    if province_choice in ["All provinces combined (national total)", "National data only"]:
        return None, f"{country} (national total)" if province_choice == "All provinces combined (national total)" else country
    return province_choice, f"{country} — {province_choice}"


def build_evaluation_outputs(model, X, y, feature_col_names):
    split = int(len(X) * 0.8)
    X_test = X[split:]
    y_test = y[split:]

    y_pred_log = np.maximum(0, model.predict(X_test))
    y_pred_actual = np.expm1(y_pred_log)
    y_test_actual = np.expm1(y_test)

    mae = mean_absolute_error(y_test_actual, y_pred_actual)
    mape = np.mean(np.abs((y_test_actual - y_pred_actual) /
                          np.where(y_test_actual == 0, 1, y_test_actual))) * 100

    feat_imp = pd.Series(model.feature_importances_, index=feature_col_names).sort_values(ascending=False)
    return y_test_actual, y_pred_actual, mae, mape, feat_imp


df = get_data()
all_countries = sorted(df["Country/Region"].dropna().unique())

# ── Controls ──────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header"><div class="section-dot"></div><span class="section-label">Configuration</span></div>', unsafe_allow_html=True)

st.markdown('<div class="control-panel">', unsafe_allow_html=True)

col1, col2, col3 = st.columns([2, 2, 1])
with col1:
    country = st.selectbox("Country / Region", all_countries)

df_country = df[df["Country/Region"] == country].copy()
province_options = get_province_options(df_country)

with col2:
    province_choice = st.selectbox("Province / State", province_options)

with col3:
    st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
    run_model = st.button("⚡ Run Prediction", type="primary")

st.markdown('</div>', unsafe_allow_html=True)


# ── Results ───────────────────────────────────────────────────────────────────
if run_model:
    try:
        selected_province, label = resolve_selection(country, province_choice)

        with st.spinner("Training model and generating forecast…"):
            df_series, context_cols = build_time_series(df_country, selected_province)
            df_series, available_features, is_sparse = clean_and_prepare_features(
                df_series, context_cols, country, label
            )
            df_series, df_model, X, y, feature_col_names = build_model_features(
                df_series, available_features
            )
            model = train_and_evaluate(X, y, is_sparse, label, feature_col_names)
            future_cases, last_date = forecast_next_7_days(
                model, df_series, df_model, feature_col_names
            )
            y_test_actual, y_pred_actual, mae, mape, feat_imp = build_evaluation_outputs(
                model, X, y, feature_col_names
            )

        forecast_df = pd.DataFrame({
            "Date": [last_date + pd.Timedelta(days=i) for i in range(1, 8)],
            "Predicted Cases": [round(x) for x in future_cases],
        })

        # ── Result header ──
        st.markdown('<div class="section-header"><div class="section-dot"></div><span class="section-label">Results</span></div>', unsafe_allow_html=True)
        st.markdown(f'<p class="result-label">Forecast target</p><p class="result-title">{label}</p>', unsafe_allow_html=True)

        # ── Metrics ──
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{mae:,.1f}")
        m2.metric("MAPE", f"{mape:.1f}%")
        m3.metric("Training rows", f"{len(df_model):,}")

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        # ── Forecast table + chart side by side ──
        col_tbl, col_chart = st.columns([1, 2])

        with col_tbl:
            st.markdown('<div class="graph-card"><div class="graph-title">7-Day Forecast</div>', unsafe_allow_html=True)
            styled_forecast = forecast_df.copy()
            styled_forecast["Date"] = styled_forecast["Date"].dt.strftime("%b %d")
            st.dataframe(styled_forecast, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_chart:
            st.markdown('<div class="graph-card"><div class="graph-title">Forecast Trajectory</div>', unsafe_allow_html=True)
            recent_n = min(60, len(df_series))
            recent_df = df_series[["Date", "Daily_Cases"]].tail(recent_n).copy()
            future_plot_df = forecast_df.copy()
            future_plot_df.rename(columns={"Predicted Cases": "Daily_Cases"}, inplace=True)

            fig1, ax1 = plt.subplots(figsize=(9, 4))
            ax1.fill_between(recent_df["Date"], recent_df["Daily_Cases"],
                             alpha=0.12, color=ACCENT)
            ax1.plot(recent_df["Date"], recent_df["Daily_Cases"],
                     color=ACCENT, linewidth=1.8, label="Recent actual")
            ax1.plot(future_plot_df["Date"], future_plot_df["Daily_Cases"],
                     color=WARM, linewidth=1.8, linestyle="--",
                     marker="o", markersize=4, label="7-day forecast")
            ax1.axvline(x=last_date, color="#2d4060", linewidth=1, linestyle=":")
            ax1.set_xlabel("Date")
            ax1.set_ylabel("Daily Cases")
            ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
            ax1.legend(framealpha=0.7)
            fig1.tight_layout(pad=0.5)
            st.pyplot(fig1)
            plt.close(fig1)
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Test performance ──
        st.markdown('<div class="graph-card"><div class="graph-title">Test Set — Actual vs Predicted</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(12, 4))
        ax2.fill_between(range(len(y_test_actual)), y_test_actual, alpha=0.10, color=ACCENT)
        ax2.plot(y_test_actual, color=ACCENT, linewidth=1.8, label="Actual")
        ax2.plot(y_pred_actual, color=ACCENT2, linewidth=1.5, linestyle="--",
                 alpha=0.85, label="Predicted")
        ax2.set_xlabel("Test day index")
        ax2.set_ylabel("Daily Cases")
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax2.legend(framealpha=0.7)
        fig2.tight_layout(pad=0.5)
        st.pyplot(fig2)
        plt.close(fig2)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Feature importance ──
        st.markdown('<div class="graph-card"><div class="graph-title">Top 15 Feature Importances</div>', unsafe_allow_html=True)
        top15 = feat_imp.head(15)

        fig3, ax3 = plt.subplots(figsize=(10, 5.5))
        colors = [ACCENT if i == 0 else "#1e3a52" for i in range(len(top15))]
        bars = ax3.barh(top15.index[::-1], top15.values[::-1],
                        color=colors[::-1], edgecolor="none", height=0.6)
        # Value labels
        for bar, val in zip(bars, top15.values[::-1]):
            ax3.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                     f"{val:.4f}", va="center", ha="left",
                     color="#4d7a9e", fontsize=8, fontfamily="monospace")
        ax3.set_xlabel("Importance score")
        ax3.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
        ax3.set_xlim(0, top15.values.max() * 1.18)
        fig3.tight_layout(pad=0.5)
        st.pyplot(fig3)
        plt.close(fig3)
        st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("Show raw feature importance values"):
            st.dataframe(
                feat_imp.head(15).reset_index().rename(
                    columns={"index": "Feature", 0: "Importance"}
                ),
                use_container_width=True,
                hide_index=True,
            )

    except Exception as e:
        st.error(f"⚠️  {e}")
        st.info("Make sure `data/cleaned_data.csv` exists and all dependencies are installed.")

st.markdown("---")
st.caption("Run with: streamlit run app.py  ·  Model: XGBoost · Province-Aware")
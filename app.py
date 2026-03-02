"""
FinFlock Quantitative Developer – Streamlit entrypoint.
Financial Data Extraction, Processing, and Analysis.
"""
import streamlit as st
import pandas as pd
from datetime import date

from src.config import DEFAULT_TICKERS, default_start_date, default_end_date
from src.data_fetcher import fetch_historical_data
from src.data_cleaner import build_returns_dataframe
from src.feature_engineer import add_features_all
from src.analytics import compute_all_analytics
from src.visualizer import (
    plot_price_history,
    plot_ma_vs_price,
    plot_correlation_heatmap,
    plot_cumulative_returns,
    plot_returns_distribution,
    plot_rolling_volatility,
    plot_volume,
    plot_daily_returns_ts,
    plot_strategy_cumulative,
)
from src.strategy import run_strategy

# Page config
st.set_page_config(
    page_title="FinFlock Quant – Financial Data & Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for cleaner UI
st.markdown("""
<style>
    .stMetric { background: linear-gradient(135deg, #1e3a5f 0%, #0d1b2a 100%); padding: 1rem; border-radius: 8px; }
    div[data-testid="stMetricValue"] { font-size: 1.2rem; }
    .main-header { font-size: 1.8rem; font-weight: 600; margin-bottom: 0.5rem; color: #0d1b2a; }
    .section-header { font-size: 1.2rem; font-weight: 600; margin-top: 1.5rem; margin-bottom: 0.5rem; color: #1e3a5f; }
    .sidebar .sidebar-content { background: #0d1b2a; }
</style>
""", unsafe_allow_html=True)

# Session state
if "processed" not in st.session_state:
    st.session_state.processed = False
if "cleaned" not in st.session_state:
    st.session_state.cleaned = None
if "with_features" not in st.session_state:
    st.session_state.with_features = None
if "stats" not in st.session_state:
    st.session_state.stats = None
if "corr_matrix" not in st.session_state:
    st.session_state.corr_matrix = None
if "raw_fetched" not in st.session_state:
    st.session_state.raw_fetched = None

# Sidebar
with st.sidebar:
    st.header("Parameters")
    tickers_input = st.multiselect(
        "Tickers",
        options=DEFAULT_TICKERS + ["GOOGL", "META", "NVDA", "TSLA"],
        default=DEFAULT_TICKERS,
    )
    # Allow custom ticker
    custom = st.text_input("Add another ticker (e.g. IBM)", "").strip().upper()
    if custom and custom not in tickers_input:
        tickers_input = list(tickers_input) + [custom]

    start = st.date_input("Start date", value=default_start_date(), max_value=date.today())
    end = st.date_input("End date", value=default_end_date(), min_value=start, max_value=date.today())

    if st.button("Fetch & process data", type="primary"):
        if not tickers_input:
            st.error("Select at least one ticker.")
        else:
            with st.spinner("Fetching and processing..."):
                raw = fetch_historical_data(tickers_input, start, end)
                valid = {k: v for k, v in raw.items() if v is not None and not v.empty}
                if not valid:
                    st.error("No data returned for the selected tickers/range.")
                    st.session_state.processed = False
                else:
                    cleaned = build_returns_dataframe(valid)
                    if cleaned is None or len(cleaned) == 0:
                        st.error("Could not align data to common date range.")
                        st.session_state.processed = False
                    else:
                        with_features = add_features_all(cleaned)
                        stats, corr = compute_all_analytics(with_features) if with_features else ({}, None)
                        st.session_state.raw_fetched = raw
                        st.session_state.cleaned = cleaned
                        st.session_state.with_features = with_features
                        st.session_state.stats = stats
                        st.session_state.corr_matrix = corr
                        st.session_state.processed = True
                        st.success(f"Loaded {len(cleaned)} tickers, {len(next(iter(cleaned.values()))) if cleaned else 0} rows.")

# Main
st.title("FinFlock – Financial Data Extraction & Analysis")
st.caption("Yahoo Finance data • Cleaning • Feature engineering • Analytics • Visualizations • MA strategy")

if not st.session_state.processed or st.session_state.with_features is None:
    st.info("Use the sidebar to select tickers and date range, then click **Fetch & process data**.")
    st.stop()

cleaned = st.session_state.cleaned
with_features = st.session_state.with_features
stats = st.session_state.stats
corr_matrix = st.session_state.corr_matrix
ticker_list = list(with_features.keys())
n_rows = len(with_features[ticker_list[0]]) if ticker_list else 0

# Tabs
tab_overview, tab_data, tab_features, tab_analytics, tab_charts, tab_strategy = st.tabs([
    "Overview", "Data", "Features", "Analytics", "Charts", "Strategy",
])

with tab_overview:
    st.markdown('<p class="main-header">Overview</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Tickers", len(ticker_list))
    with c2:
        st.metric("Date range rows", n_rows)
    with c3:
        st.metric("Common period", "Aligned")
    st.markdown('<p class="section-header">Missing values</p>', unsafe_allow_html=True)
    st.write("Missing values are handled by **forward-fill** then **back-fill**; any remaining NaN rows are dropped. "
             "Duplicate dates are removed (first occurrence kept). All tickers are aligned to the **common date range** (inner join).")

with tab_data:
    st.markdown('<p class="section-header">Cleaned data (aligned)</p>', unsafe_allow_html=True)
    pick = st.selectbox("Show DataFrame for", ticker_list, key="data_pick")
    if pick and pick in with_features:
        st.dataframe(with_features[pick], width='stretch')
    # Download CSV
    if ticker_list:
        import io
        combined = with_features[ticker_list[0]].copy()
        combined["Ticker"] = ticker_list[0]
        for t in ticker_list[1:]:
            df = with_features[t].copy()
            df["Ticker"] = t
            combined = pd.concat([combined, df], axis=0)
        buf = io.BytesIO()
        combined.to_csv(buf, index=True)
        st.download_button("Download cleaned + features (CSV)", buf.getvalue(), file_name="finflock_data.csv", mime="text/csv")

with tab_features:
    st.markdown('<p class="section-header">Feature columns</p>', unsafe_allow_html=True)
    st.write("For each stock: **daily_returns** (pct change), **log_returns**, **ma_20**, **ma_50**, **rolling_30d_vol** (30-day rolling std of returns).")
    pick_f = st.selectbox("Show features for", ticker_list, key="feat_pick")
    if pick_f and pick_f in with_features:
        cols = [c for c in with_features[pick_f].columns if c in ["daily_returns", "log_returns", "ma_20", "ma_50", "rolling_30d_vol"]]
        st.dataframe(with_features[pick_f][cols].tail(100), width='stretch')

with tab_analytics:
    st.markdown('<p class="section-header">Per-stock statistics</p>', unsafe_allow_html=True)
    for t in ticker_list:
        s = stats.get(t, {})
        if not s:
            continue
        with st.expander(t, expanded=True):
            st.metric("Mean daily return", f"{s.get('mean_daily_return', 0):.6f}")
            st.metric("Std of returns", f"{s.get('std_returns', 0):.6f}")
            st.metric("Annualized volatility", f"{s.get('annualized_volatility', 0):.4f}")
    st.markdown('<p class="section-header">Correlation matrix (daily returns)</p>', unsafe_allow_html=True)
    if corr_matrix is not None:
        st.dataframe(corr_matrix.round(4), width='stretch')
    else:
        st.write("Not available (need at least 2 tickers with returns).")

with tab_charts:
    st.markdown('<p class="section-header">Price history</p>', unsafe_allow_html=True)
    fig1 = plot_price_history(with_features)
    st.plotly_chart(fig1, use_container_width=True)

    st.markdown('<p class="section-header">Cumulative returns (normalized to 100)</p>', unsafe_allow_html=True)
    fig_cum = plot_cumulative_returns(with_features)
    st.plotly_chart(fig_cum, use_container_width=True)

    st.markdown('<p class="section-header">Moving averages vs price (one stock)</p>', unsafe_allow_html=True)
    ma_pick = st.selectbox("Stock for MA chart", ticker_list, key="ma_pick")
    if ma_pick:
        fig2 = plot_ma_vs_price(with_features[ma_pick], ma_pick)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<p class="section-header">Daily returns over time</p>', unsafe_allow_html=True)
    ret_ts_pick = st.selectbox("Stock for returns series (or All)", ["All"] + ticker_list, key="ret_ts_pick")
    ticker_for_ret_ts = None if ret_ts_pick == "All" else ret_ts_pick
    fig_ret_ts = plot_daily_returns_ts(with_features, ticker=ticker_for_ret_ts)
    st.plotly_chart(fig_ret_ts, use_container_width=True)

    st.markdown('<p class="section-header">Returns distribution</p>', unsafe_allow_html=True)
    dist_pick = st.selectbox("Stock for distribution (or All)", ["All"] + ticker_list, key="dist_pick")
    ticker_for_dist = None if dist_pick == "All" else dist_pick
    fig_dist = plot_returns_distribution(with_features, ticker=ticker_for_dist)
    st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown('<p class="section-header">Rolling 30-day volatility (annualized)</p>', unsafe_allow_html=True)
    vol_pick = st.selectbox("Stock for volatility (or All)", ["All"] + ticker_list, key="vol_pick")
    ticker_for_vol = None if vol_pick == "All" else vol_pick
    fig_vol = plot_rolling_volatility(with_features, ticker=ticker_for_vol)
    st.plotly_chart(fig_vol, use_container_width=True)

    st.markdown('<p class="section-header">Trading volume</p>', unsafe_allow_html=True)
    vol_chart_pick = st.selectbox("Stock for volume", ticker_list, key="vol_chart_pick")
    if vol_chart_pick and "Volume" in with_features.get(vol_chart_pick, pd.DataFrame()).columns:
        fig_volume = plot_volume(with_features[vol_chart_pick], vol_chart_pick)
        st.plotly_chart(fig_volume, use_container_width=True)
    else:
        st.caption("Volume data is shown when available from the data source.")

    st.markdown('<p class="section-header">Correlation heatmap</p>', unsafe_allow_html=True)
    if corr_matrix is not None:
        fig3 = plot_correlation_heatmap(corr_matrix)
        st.plotly_chart(fig3, use_container_width=True)

with tab_strategy:
    st.markdown('<p class="section-header">MA crossover strategy</p>', unsafe_allow_html=True)
    st.write("Buy when 20-day MA crosses above 50-day MA; sell when it crosses below. Strategy return = daily return when signal is long, else 0.")
    strat_pick = st.selectbox("Stock for strategy", ticker_list, key="strat_pick")
    if strat_pick:
        res = run_strategy(with_features, strat_pick)
        if res:
            c1, c2 = st.columns(2)
            with c1:
                st.metric("Strategy cumulative return", f"{(res['strategy_cumulative'] - 1) * 100:.2f}%")
            with c2:
                st.metric("Buy & hold cumulative return", f"{(res['buy_hold_cumulative'] - 1) * 100:.2f}%")
            fig_strat = plot_strategy_cumulative(
                res["dates"],
                res["strategy_cumulative_series"],
                res["buy_hold_cumulative_series"],
                strat_pick,
            )
            st.plotly_chart(fig_strat, use_container_width=True)
        else:
            st.warning("Strategy data not available for this ticker.")

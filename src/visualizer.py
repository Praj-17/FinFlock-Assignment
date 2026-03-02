"""Part 5 – Visualization: price history, MA vs price, correlation heatmap, and additional charts."""
import pandas as pd
import numpy as np
from typing import Optional
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Shared visual theme for all charts (dark background for visibility in dark UI)
CHART_THEME = {
    "layout": {
        "template": "plotly_dark",
        "font": {"family": "Segoe UI, system-ui, sans-serif", "size": 12, "color": "#e8eaed"},
        "title": {"font": {"size": 18, "color": "#f0f4f8"}, "xanchor": "center", "x": 0.5},
        "paper_bgcolor": "#0d1b2a",
        "plot_bgcolor": "#1e3a5f",
        "margin": {"t": 56, "r": 24, "b": 48, "l": 56},
        "hoverlabel": {"bgcolor": "#2d4a6f", "font_size": 12, "font_color": "#ffffff"},
        "xaxis_showgrid": True,
        "yaxis_showgrid": True,
        "xaxis_gridcolor": "rgba(232, 234, 237, 0.2)",
        "yaxis_gridcolor": "rgba(232, 234, 237, 0.2)",
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "bgcolor": "rgba(13, 27, 42, 0.95)",
            "bordercolor": "rgba(232, 234, 237, 0.3)",
            "font": {"color": "#e8eaed"},
        },
    },
    "color_sequence": [
        "#42a5f5", "#66bb6a", "#ab47bc", "#ef5350", "#ffca28",
        "#26c6da", "#7e57c2", "#ec407a", "#8d6e63", "#26a69a",
        "#5c6bc0", "#9ccc65", "#ff7043", "#42a5f5", "#78909c",
    ],
}


def _apply_theme(fig: go.Figure, height: Optional[int] = 420) -> go.Figure:
    """Apply shared theme to a Plotly figure."""
    fig.update_layout(
        template=CHART_THEME["layout"]["template"],
        font=CHART_THEME["layout"]["font"],
        title=CHART_THEME["layout"]["title"],
        paper_bgcolor=CHART_THEME["layout"]["paper_bgcolor"],
        plot_bgcolor=CHART_THEME["layout"]["plot_bgcolor"],
        margin=CHART_THEME["layout"]["margin"],
        hoverlabel=CHART_THEME["layout"]["hoverlabel"],
        legend=CHART_THEME["layout"]["legend"],
        xaxis=dict(showgrid=CHART_THEME["layout"]["xaxis_showgrid"], gridcolor=CHART_THEME["layout"]["xaxis_gridcolor"], zeroline=False),
        yaxis=dict(showgrid=CHART_THEME["layout"]["yaxis_showgrid"], gridcolor=CHART_THEME["layout"]["yaxis_gridcolor"], zeroline=False),
        hovermode="x unified",
    )
    if height is not None:
        fig.update_layout(height=height)
    return fig


def plot_price_history(per_ticker_dfs: dict[str, pd.DataFrame]):
    """Price history (closing price vs date) for each stock."""
    if not per_ticker_dfs:
        return go.Figure()
    fig = go.Figure()
    colors = CHART_THEME["color_sequence"]
    for i, (ticker, df) in enumerate(per_ticker_dfs.items()):
        if df.empty or "Close" not in df.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"],
                name=ticker,
                mode="lines",
                line=dict(width=2.2, color=colors[i % len(colors)]),
            )
        )
    fig.update_layout(
        title="Closing Price History",
        xaxis_title="Date",
        yaxis_title="Close Price (USD)",
        legend_title="Ticker",
    )
    return _apply_theme(fig)


def plot_ma_vs_price(df: pd.DataFrame, ticker: str):
    """Moving averages (20, 50) plotted against closing price for one stock."""
    if df.empty or "Close" not in df.columns:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Close"],
            name="Close",
            mode="lines",
            line=dict(width=2.5, color="#42a5f5"),
        )
    )
    if "ma_20" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["ma_20"],
                name="MA 20",
                mode="lines",
                line=dict(width=1.8, color="#66bb6a", dash="dot"),
            )
        )
    if "ma_50" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["ma_50"],
                name="MA 50",
                mode="lines",
                line=dict(width=1.8, color="#ef5350", dash="dash"),
            )
        )
    fig.update_layout(
        title=f"{ticker} – Price and Moving Averages",
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        legend_title="Series",
    )
    return _apply_theme(fig)


def plot_correlation_heatmap(corr: pd.DataFrame):
    """Correlation heatmap of daily returns."""
    if corr is None or corr.empty:
        return go.Figure()
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale=[[0, "#1565c0"], [0.5, "#5c6bc0"], [1, "#ef5350"]],
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont={"size": 11, "color": "#e8eaed"},
            hoverongaps=False,
        )
    )
    fig.update_layout(
        title="Correlation Matrix (Daily Returns)",
        xaxis_title="",
        yaxis_title="",
        xaxis=dict(side="bottom", tickangle=-45),
    )
    return _apply_theme(fig, height=380)


def plot_cumulative_returns(per_ticker_dfs: dict[str, pd.DataFrame]):
    """Cumulative returns (normalized to 100 at start) for all tickers."""
    if not per_ticker_dfs:
        return go.Figure()
    fig = go.Figure()
    colors = CHART_THEME["color_sequence"]
    for i, (ticker, df) in enumerate(per_ticker_dfs.items()):
        if df.empty or "daily_returns" not in df.columns:
            continue
        ret = df["daily_returns"].fillna(0)
        cum = (1 + ret).cumprod()
        norm = 100 * cum / cum.iloc[0] if cum.iloc[0] != 0 else cum * 100
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=norm,
                name=ticker,
                mode="lines",
                line=dict(width=2, color=colors[i % len(colors)]),
            )
        )
    fig.update_layout(
        title="Cumulative Returns (Normalized to 100)",
        xaxis_title="Date",
        yaxis_title="Index (Start = 100)",
        legend_title="Ticker",
    )
    return _apply_theme(fig)


def plot_returns_distribution(per_ticker_dfs: dict[str, pd.DataFrame], ticker: Optional[str] = None):
    """Histogram of daily returns. If ticker is None, show combined overlay for all tickers."""
    if not per_ticker_dfs:
        return go.Figure()
    fig = go.Figure()
    colors = CHART_THEME["color_sequence"]
    if ticker and ticker in per_ticker_dfs:
        df = per_ticker_dfs[ticker]
        if not df.empty and "daily_returns" in df.columns:
            ret = df["daily_returns"].dropna()
            if not ret.empty:
                fig.add_trace(
                    go.Histogram(
                        x=ret,
                        name=ticker,
                        nbinsx=50,
                        marker_color=colors[0],
                        opacity=0.85,
                    )
                )
    else:
        for i, (t, df) in enumerate(per_ticker_dfs.items()):
            if df.empty or "daily_returns" not in df.columns:
                continue
            ret = df["daily_returns"].dropna()
            if ret.empty:
                continue
            fig.add_trace(
                go.Histogram(
                    x=ret,
                    name=t,
                    nbinsx=40,
                    opacity=0.5,
                    marker_color=colors[i % len(colors)],
                )
            )
    fig.update_layout(
        title="Daily Returns Distribution" + (f" – {ticker}" if ticker else " (All Tickers)"),
        xaxis_title="Daily Return",
        yaxis_title="Frequency",
        barmode="overlay",
        bargap=0.05,
    )
    return _apply_theme(fig, height=380)


def plot_rolling_volatility(per_ticker_dfs: dict[str, pd.DataFrame], ticker: Optional[str] = None):
    """Rolling 30-day volatility (annualized) over time. Single ticker or all."""
    if not per_ticker_dfs:
        return go.Figure()
    ann_factor = np.sqrt(252)
    fig = go.Figure()
    colors = CHART_THEME["color_sequence"]
    if ticker and ticker in per_ticker_dfs:
        df = per_ticker_dfs[ticker]
        if not df.empty and "rolling_30d_vol" in df.columns:
            vol = df["rolling_30d_vol"].dropna()
            if not vol.empty:
                fig.add_trace(
                    go.Scatter(
                        x=vol.index,
                        y=vol * ann_factor * 100,
                        name=ticker,
                        mode="lines",
                        line=dict(width=2, color=colors[0]),
                        fill="tozeroy",
                        fillcolor="rgba(25, 118, 210, 0.2)",
                    )
                )
    else:
        for i, (t, df) in enumerate(per_ticker_dfs.items()):
            if df.empty or "rolling_30d_vol" not in df.columns:
                continue
            vol = df["rolling_30d_vol"].dropna()
            if vol.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=vol.index,
                    y=vol * ann_factor * 100,
                    name=t,
                    mode="lines",
                    line=dict(width=1.8, color=colors[i % len(colors)]),
                )
            )
    fig.update_layout(
        title="Rolling 30-Day Volatility (Annualized %)" + (f" – {ticker}" if ticker else ""),
        xaxis_title="Date",
        yaxis_title="Volatility (%)",
    )
    return _apply_theme(fig)


def plot_volume(df: pd.DataFrame, ticker: str):
    """Trading volume over time for one stock."""
    if df.empty or "Volume" not in df.columns:
        return go.Figure()
    vol = df["Volume"].dropna()
    if vol.empty:
        return go.Figure()
    fig = go.Figure(
        data=[
            go.Bar(
                x=df.index,
                y=df["Volume"],
                name="Volume",
                marker_color="#1e88e5",
                opacity=0.75,
            )
        ]
    )
    fig.update_layout(
        title=f"{ticker} – Trading Volume",
        xaxis_title="Date",
        yaxis_title="Volume",
        showlegend=False,
    )
    return _apply_theme(fig, height=340)


def plot_daily_returns_ts(per_ticker_dfs: dict[str, pd.DataFrame], ticker: Optional[str] = None):
    """Time series of daily returns. Single ticker or multiple."""
    if not per_ticker_dfs:
        return go.Figure()
    fig = go.Figure()
    colors = CHART_THEME["color_sequence"]
    if ticker and ticker in per_ticker_dfs:
        df = per_ticker_dfs[ticker]
        if not df.empty and "daily_returns" in df.columns:
            ret = df["daily_returns"].dropna() * 100
            if not ret.empty:
                fig.add_trace(
                    go.Bar(
                        x=ret.index,
                        y=ret,
                        name=ticker,
                        marker_color=colors[0],
                        opacity=0.8,
                    )
                )
    else:
        for i, (t, df) in enumerate(per_ticker_dfs.items()):
            if df.empty or "daily_returns" not in df.columns:
                continue
            ret = df["daily_returns"].dropna() * 100
            if ret.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=ret.index,
                    y=ret,
                    name=t,
                    mode="lines",
                    line=dict(width=1.5, color=colors[i % len(colors)]),
                )
            )
    fig.update_layout(
        title="Daily Returns Over Time" + (f" – {ticker}" if ticker else " (All Tickers)"),
        xaxis_title="Date",
        yaxis_title="Daily Return (%)",
    )
    return _apply_theme(fig)


def plot_strategy_cumulative(dates, strategy_series, buy_hold_series, ticker: str):
    """Cumulative returns: strategy vs buy & hold for MA crossover."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=strategy_series,
            name="Strategy",
            mode="lines",
            line=dict(width=2.2, color="#1565c0"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=buy_hold_series,
            name="Buy & hold",
            mode="lines",
            line=dict(width=2.2, color="#2e7d32"),
        )
    )
    fig.update_layout(
        title=f"{ticker} – Cumulative Returns (MA Crossover vs Buy & Hold)",
        xaxis_title="Date",
        yaxis_title="Cumulative return",
        legend_title="",
    )
    return _apply_theme(fig)

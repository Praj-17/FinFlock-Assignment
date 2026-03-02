"""Part 5 – Visualization: price history, MA vs price (one stock), correlation heatmap."""
import pandas as pd
import numpy as np
from typing import Optional
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_price_history(per_ticker_dfs: dict[str, pd.DataFrame]):
    """Price history (closing price vs date) for each stock."""
    if not per_ticker_dfs:
        return go.Figure()
    fig = go.Figure()
    for ticker, df in per_ticker_dfs.items():
        if df.empty or "Close" not in df.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"],
                name=ticker,
                mode="lines",
            )
        )
    fig.update_layout(
        title="Closing Price History",
        xaxis_title="Date",
        yaxis_title="Close Price",
        legend_title="Ticker",
        hovermode="x unified",
    )
    return fig


def plot_ma_vs_price(df: pd.DataFrame, ticker: str):
    """Moving averages (20, 50) plotted against closing price for one stock."""
    if df.empty or "Close" not in df.columns:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close", mode="lines"))
    if "ma_20" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["ma_20"], name="MA 20", mode="lines"))
    if "ma_50" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["ma_50"], name="MA 50", mode="lines"))
    fig.update_layout(
        title=f"{ticker} – Price and Moving Averages",
        xaxis_title="Date",
        yaxis_title="Price",
        legend_title="Series",
        hovermode="x unified",
    )
    return fig


def plot_correlation_heatmap(corr: pd.DataFrame):
    """Correlation heatmap of daily returns."""
    if corr is None or corr.empty:
        return go.Figure()
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="RdBu",
            zmid=0,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont={"size": 12},
        )
    )
    fig.update_layout(
        title="Correlation Matrix (Daily Returns)",
        xaxis_title="",
        yaxis_title="",
    )
    return fig

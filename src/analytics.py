"""Part 4 – Basic Analytics: mean return, std, annualized vol per stock; correlation matrix."""
import pandas as pd
import numpy as np
from typing import Optional

ANNUALIZATION_FACTOR = 252  # trading days per year


def stock_stats(df: pd.DataFrame) -> dict[str, float]:
    """Compute mean daily return, std of returns, annualized volatility for one stock."""
    if df.empty or "daily_returns" not in df.columns:
        return {}
    ret = df["daily_returns"].dropna()
    if ret.empty:
        return {}
    mean_ret = float(ret.mean())
    std_ret = float(ret.std())
    ann_vol = std_ret * np.sqrt(ANNUALIZATION_FACTOR) if std_ret and not np.isnan(std_ret) else 0.0
    return {"mean_daily_return": mean_ret, "std_returns": std_ret, "annualized_volatility": ann_vol}


def correlation_matrix(per_ticker_dfs: dict[str, pd.DataFrame]) -> Optional[pd.DataFrame]:
    """
    Build correlation matrix of daily returns across tickers.
    per_ticker_dfs must have 'daily_returns' and be aligned on index.
    """
    if not per_ticker_dfs:
        return None
    returns_df = pd.DataFrame(
        {ticker: df["daily_returns"] for ticker, df in per_ticker_dfs.items() if "daily_returns" in df.columns}
    )
    returns_df = returns_df.dropna(how="any")
    if returns_df.empty or len(returns_df) < 2:
        return None
    return returns_df.corr()


def compute_all_analytics(
    per_ticker_dfs: dict[str, pd.DataFrame],
) -> tuple[dict[str, dict[str, float]], Optional[pd.DataFrame]]:
    """Returns (per_stock_stats, correlation_matrix)."""
    stats = {ticker: stock_stats(df) for ticker, df in per_ticker_dfs.items()}
    corr = correlation_matrix(per_ticker_dfs)
    return stats, corr

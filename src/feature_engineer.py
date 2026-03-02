"""Part 3 – Feature Engineering: daily returns, log returns, MA 20/50, rolling 30d volatility."""
import pandas as pd
import numpy as np
from typing import Optional

MA_SHORT = 20
MA_LONG = 50
VOL_WINDOW = 30


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add to a single-ticker OHLCV DataFrame:
    - daily_returns (percent change)
    - log_returns
    - ma_20, ma_50
    - rolling_30d_vol (std of daily returns over 30 days)
    """
    out = df.copy()
    if "Close" not in out.columns:
        return out
    close = out["Close"]
    # Daily returns (percent change)
    out["daily_returns"] = close.pct_change()
    # Log returns
    out["log_returns"] = np.log(close / close.shift(1))
    # Moving averages
    out["ma_20"] = close.rolling(MA_SHORT, min_periods=1).mean()
    out["ma_50"] = close.rolling(MA_LONG, min_periods=1).mean()
    # Rolling 30-day volatility (std of daily returns). min_periods=30 so only full
    # 30-day windows are used; first 29 days are NaN (strict 30-day vol).
    out["rolling_30d_vol"] = out["daily_returns"].rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std()
    return out


def add_features_all(per_ticker_dfs: dict[str, pd.DataFrame]) -> Optional[dict[str, pd.DataFrame]]:
    """Add feature columns to each aligned per-ticker DataFrame."""
    if not per_ticker_dfs:
        return None
    return {ticker: add_features(df) for ticker, df in per_ticker_dfs.items()}

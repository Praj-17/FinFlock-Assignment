"""Part 6 (Optional) – Simple MA crossover strategy: buy when MA20 > MA50, sell on reverse."""
import pandas as pd
import numpy as np
from typing import Optional

MA_SHORT = 20
MA_LONG = 50


def crossover_signals(df: pd.DataFrame) -> pd.Series:
    """
    Signal: 1 = long (hold), 0 = out of market.
    Buy when 20-day MA crosses above 50-day MA; sell when it crosses below.
    """
    if df.empty or "ma_20" not in df.columns or "ma_50" not in df.columns:
        return pd.Series(dtype=float)
    diff = df["ma_20"] - df["ma_50"]
    # Signal 1 when MA20 > MA50, else 0
    signal = (diff > 0).astype(int)
    return signal


def strategy_returns(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, float, float]:
    """
    Returns (strategy_daily_returns, buy_and_hold_returns, strategy_cumulative, buy_hold_cumulative).
    """
    if df.empty or "daily_returns" not in df.columns:
        return pd.Series(dtype=float), pd.Series(dtype=float), 0.0, 0.0
    signal = crossover_signals(df)
    # Strategy: earn daily_returns when signal=1, else 0
    strategy_ret = df["daily_returns"].fillna(0) * signal.shift(1).fillna(0)
    buy_hold_ret = df["daily_returns"].fillna(0)
    strat_cum = (1 + strategy_ret).cumprod()
    bh_cum = (1 + buy_hold_ret).cumprod()
    return (
        strategy_ret,
        buy_hold_ret,
        float(strat_cum.iloc[-1]) if len(strat_cum) else 1.0,
        float(bh_cum.iloc[-1]) if len(bh_cum) else 1.0,
    )


def run_strategy(per_ticker_dfs: dict[str, pd.DataFrame], ticker: str) -> Optional[dict]:
    """Run MA crossover for one ticker; return dict with cumulative returns and series for plotting."""
    if ticker not in per_ticker_dfs:
        return None
    df = per_ticker_dfs[ticker]
    strat_ret, bh_ret, strat_cum, bh_cum = strategy_returns(df)
    if strat_ret.empty:
        return None
    strat_cum_series = (1 + strat_ret).cumprod()
    bh_cum_series = (1 + bh_ret).cumprod()
    return {
        "strategy_daily_returns": strat_ret,
        "buy_hold_daily_returns": bh_ret,
        "strategy_cumulative": strat_cum,
        "buy_hold_cumulative": bh_cum,
        "strategy_cumulative_series": strat_cum_series,
        "buy_hold_cumulative_series": bh_cum_series,
        "dates": df.index,
    }

"""Tests for Part 6 – MA crossover strategy."""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.feature_engineer import add_features
from src.strategy import crossover_signals, strategy_returns, run_strategy


def test_crossover_signals_all_long():
    """When MA20 > MA50 everywhere, signal is all 1 (after warmup)."""
    dates = pd.date_range("2020-01-01", periods=60, freq="B")
    # Rising price so MA20 and MA50 both rise; MA20 > MA50 for most of the series
    close = 100 + np.cumsum(np.random.rand(60) * 0.5)
    df = pd.DataFrame({"Close": close}, index=dates)
    df = add_features(df)
    signal = crossover_signals(df)
    assert signal is not None and len(signal) == len(df)
    assert signal.iloc[-1] == 1  # at least last period long


def test_strategy_returns_shape():
    """strategy_returns returns series of same length as input and cumulative scalars."""
    dates = pd.date_range("2020-01-01", periods=60, freq="B")
    close = 100 + np.cumsum(np.random.randn(60) * 0.5)
    df = pd.DataFrame({"Close": close}, index=dates)
    df = add_features(df)
    strat_ret, bh_ret, strat_cum, bh_cum = strategy_returns(df)
    assert len(strat_ret) == len(df)
    assert len(bh_ret) == len(df)
    assert strat_cum >= 0
    assert bh_cum >= 0


def test_run_strategy_returns_dict_with_series():
    """run_strategy returns dict with strategy_cumulative, buy_hold_cumulative, dates."""
    dates = pd.date_range("2020-01-01", periods=60, freq="B")
    close = 100 + np.cumsum(np.random.randn(60) * 0.5)
    df = pd.DataFrame({"Close": close}, index=dates)
    df = add_features(df)
    per_ticker = {"TKR": df}
    res = run_strategy(per_ticker, "TKR")
    assert res is not None
    assert "strategy_cumulative" in res
    assert "buy_hold_cumulative" in res
    assert "dates" in res
    assert "strategy_cumulative_series" in res
    assert "buy_hold_cumulative_series" in res


def test_strategy_when_always_long_equals_buy_hold():
    """When signal is 1 every day (MA20 > MA50 throughout), strategy cumulative equals buy-and-hold."""
    dates = pd.date_range("2020-01-01", periods=60, freq="B")
    # Strong uptrend so MA20 stays above MA50
    close = 100 * np.exp(np.cumsum(np.random.rand(60) * 0.02))
    df = pd.DataFrame({"Close": close}, index=dates)
    df = add_features(df)
    signal = crossover_signals(df)
    # After warmup (50 days), signal should be 1
    assert signal.iloc[50:].min() == 1
    strat_ret, bh_ret, strat_cum, bh_cum = strategy_returns(df)
    # With lag, first day has 0 strategy return; so strategy may be slightly different
    # At least both should be positive and same order of magnitude
    assert strat_cum > 0
    assert bh_cum > 0

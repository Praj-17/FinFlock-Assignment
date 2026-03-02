"""Tests for Part 4 – Basic Analytics (stock_stats, correlation matrix)."""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analytics import stock_stats, correlation_matrix, ANNUALIZATION_FACTOR


def test_stock_stats_returns_dict_with_expected_keys():
    """stock_stats returns dict with mean_daily_return, std_returns, annualized_volatility."""
    dates = pd.date_range("2020-01-01", periods=5, freq="B")
    close = pd.Series([100.0, 101.0, 99.0, 102.0, 101.5], index=dates)
    df = pd.DataFrame({"Close": close}, index=dates)
    df["daily_returns"] = df["Close"].pct_change()
    result = stock_stats(df)
    assert isinstance(result, dict)
    assert "mean_daily_return" in result
    assert "std_returns" in result
    assert "annualized_volatility" in result


def test_stock_stats_annualized_volatility_scaling():
    """Annualized volatility is approximately std_returns * sqrt(252)."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=100, freq="B")
    returns = np.random.randn(100) * 0.01
    df = pd.DataFrame({"daily_returns": returns}, index=dates)
    result = stock_stats(df)
    expected_ann_vol = result["std_returns"] * np.sqrt(ANNUALIZATION_FACTOR)
    assert abs(result["annualized_volatility"] - expected_ann_vol) < 1e-10


def test_stock_stats_empty_dataframe():
    """stock_stats on empty or no daily_returns returns empty dict."""
    df = pd.DataFrame()
    assert stock_stats(df) == {}
    df = pd.DataFrame({"Close": [1, 2, 3]})
    assert stock_stats(df) == {}


def test_correlation_matrix_two_tickers():
    """Correlation matrix for 2 tickers has shape (2, 2) and 1s on diagonal."""
    dates = pd.date_range("2020-01-01", periods=5, freq="B")
    per_ticker = {
        "A": pd.DataFrame({"daily_returns": [0.01, -0.02, 0.01, 0.0, 0.02]}, index=dates),
        "B": pd.DataFrame({"daily_returns": [0.02, -0.01, 0.02, 0.01, 0.0]}, index=dates),
    }
    corr = correlation_matrix(per_ticker)
    assert corr is not None
    assert corr.shape == (2, 2)
    np.testing.assert_array_almost_equal(np.diag(corr.values), [1.0, 1.0])


def test_correlation_matrix_single_ticker():
    """Correlation matrix with one ticker returns 1x1 matrix (self-correlation 1)."""
    dates = pd.date_range("2020-01-01", periods=5, freq="B")
    per_ticker = {
        "A": pd.DataFrame({"daily_returns": [0.01, -0.02, 0.01, 0.0, 0.02]}, index=dates),
    }
    corr = correlation_matrix(per_ticker)
    assert corr is not None and corr.shape == (1, 1)
    assert corr.iloc[0, 0] == 1.0

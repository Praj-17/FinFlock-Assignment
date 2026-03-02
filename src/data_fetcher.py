"""Part 1 – Data Extraction: fetch OHLCV from Yahoo Finance via yfinance."""
import pandas as pd
import yfinance as yf
from datetime import date
from typing import Optional


REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def fetch_historical_data(
    tickers: list[str],
    start_date: date,
    end_date: date,
) -> dict[str, pd.DataFrame]:
    """
    Download historical daily price data for each ticker.
    Returns dict mapping ticker -> DataFrame with Date index and Open, High, Low, Close, Volume.
    """
    result: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        t = ticker.strip().upper()
        if not t:
            continue
        data = yf.download(
            t,
            start=start_date.isoformat(),
            end=end_date.isoformat(),
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        if data.empty or len(data) == 0:
            result[t] = pd.DataFrame()
            continue
        # yfinance returns MultiIndex columns when multiple tickers; flatten for single ticker
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = data.loc[:, [c for c in REQUIRED_COLUMNS if c in data.columns]]
        data.index = pd.to_datetime(data.index).tz_localize(None)
        data.index.name = "Date"
        result[t] = data
    return result


def fetch_combined(
    tickers: list[str],
    start_date: date,
    end_date: date,
) -> Optional[pd.DataFrame]:
    """
    Fetch all tickers and return a single DataFrame with multi-level columns (ticker, OHLCV).
    Returns None if no valid data.
    """
    per_ticker = fetch_historical_data(tickers, start_date, end_date)
    valid = {k: v for k, v in per_ticker.items() if not v.empty}
    if not valid:
        return None
    # Keep per-ticker dict for cleaning/aligning in data_cleaner
    return per_ticker

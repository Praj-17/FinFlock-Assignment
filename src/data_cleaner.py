"""Part 2 – Data Cleaning and Preprocessing: datetime index, missing, duplicates, common range."""
import pandas as pd
from typing import Optional


def clean_and_align(
    per_ticker_dfs: dict[str, pd.DataFrame],
    missing_strategy: str = "ffill_drop",
) -> Optional[pd.DataFrame]:
    """
    Clean and align DataFrames:
    - Ensure datetime index
    - Handle missing: 'ffill_drop' = forward-fill then drop remaining NaN
    - Remove duplicates
    - Align to common date range (inner join)
    Returns a single DataFrame with columns (ticker, metric) or None if empty.
    """
    if not per_ticker_dfs:
        return None
    cleaned = {}
    for ticker, df in per_ticker_dfs.items():
        if df.empty or len(df) < 2:
            continue
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        if df.index.duplicated().any():
            df = df[~df.index.duplicated(keep="first")]
        # Missing: forward fill then drop remaining. Alternative: df.interpolate(method="time").
        if missing_strategy == "ffill_drop":
            df = df.ffill().bfill()
            df = df.dropna(how="any")
        else:
            df = df.dropna(how="any")
        if len(df) < 2:
            continue
        # Prefix columns with ticker for multi-stock DataFrame
        df = df.add_prefix(f"{ticker}_")
        df = df.rename(columns={f"{ticker}_Date": "Date"}) if "Date" in df.columns else df
        cleaned[ticker] = df
    if not cleaned:
        return None
    # Align to common dates (inner join)
    aligned = list(cleaned.values())[0]
    for df in list(cleaned.values())[1:]:
        aligned = aligned.join(df, how="inner", rsuffix="_r")
        aligned = aligned[[c for c in aligned.columns if not c.endswith("_r")]]
    return aligned


def build_returns_dataframe(per_ticker_dfs: dict[str, pd.DataFrame]) -> Optional[dict[str, pd.DataFrame]]:
    """
    After cleaning, we need per-ticker DataFrames with Close and Date index
    for feature engineering. Build a dict of ticker -> cleaned single-ticker df.
    """
    if not per_ticker_dfs:
        return None
    # First clean each separately (datetime, missing, dedup)
    cleaned_single: dict[str, pd.DataFrame] = {}
    for ticker, df in per_ticker_dfs.items():
        if df.empty or len(df) < 2:
            continue
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        df = df[~df.index.duplicated(keep="first")]
        df = df.ffill().bfill().dropna(how="any")
        if len(df) < 2:
            continue
        cleaned_single[ticker] = df
    if not cleaned_single:
        return None
    # Align to common index
    common_index = None
    for df in cleaned_single.values():
        if common_index is None:
            common_index = df.index
        else:
            common_index = common_index.intersection(df.index)
    if common_index is None or len(common_index) < 2:
        return None
    for t in list(cleaned_single.keys()):
        cleaned_single[t] = cleaned_single[t].loc[common_index].sort_index()
    return cleaned_single

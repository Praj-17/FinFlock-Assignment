"""
Part 1 – Data Extraction (standalone script).
Downloads historical OHLCV from Yahoo Finance and saves each ticker to CSV under data/raw/.
Run from project root: python scripts/download_data.py
"""
import sys
from pathlib import Path

# Allow imports from project root when running this script directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import date
from src.config import DEFAULT_TICKERS, default_start_date, default_end_date
from src.data_fetcher import fetch_historical_data


def main() -> None:
    """Download data for default tickers (3 years) and save to data/raw/{TICKER}.csv."""
    start = default_start_date()
    end = default_end_date()
    tickers = DEFAULT_TICKERS
    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching data for {tickers} from {start} to {end}...")
    data = fetch_historical_data(tickers, start, end)

    for ticker, df in data.items():
        if df is None or df.empty:
            print(f"  {ticker}: no data, skipping")
            continue
        out_path = raw_dir / f"{ticker}.csv"
        df.to_csv(out_path, index=True)
        print(f"  {ticker}: saved {len(df)} rows to {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()

"""Configuration: default tickers and date range (min 3 years)."""
from datetime import date, timedelta

DEFAULT_TICKERS = ["AAPL", "MSFT", "AMZN"]
MIN_YEARS_HISTORY = 3


def default_start_date() -> date:
    """Default start date: 3 years before today."""
    return date.today() - timedelta(days=365 * MIN_YEARS_HISTORY)


def default_end_date() -> date:
    """Default end date: today."""
    return date.today()

"""
Full pipeline: fetch → clean → features → analytics → report.
Prints Part 4 analytics and Part 6 strategy performance; writes report to reports/analytics_report.txt.
Run from project root: python scripts/run_full_pipeline.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.config import DEFAULT_TICKERS, default_start_date, default_end_date
from src.data_fetcher import fetch_historical_data
from src.data_cleaner import build_returns_dataframe
from src.feature_engineer import add_features_all
from src.analytics import compute_all_analytics, ANNUALIZATION_FACTOR
from src.strategy import run_strategy, crossover_signals


def _annualized_sharpe(returns: np.ndarray) -> float:
    """Annualized Sharpe ratio (excess return / vol); assumes zero risk-free for simplicity."""
    if returns is None or len(returns) == 0 or np.std(returns) == 0:
        return 0.0
    return float(np.mean(returns) / np.std(returns) * np.sqrt(ANNUALIZATION_FACTOR))


def _count_crossovers(signal_series) -> int:
    """Count number of signal changes (1->0 or 0->1) as proxy for trade count."""
    if signal_series is None or len(signal_series) < 2:
        return 0
    return int((signal_series.diff().fillna(0).abs() > 0).sum())


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    start = default_start_date()
    end = default_end_date()
    tickers = DEFAULT_TICKERS

    print("=== FinFlock Assignment – Full Pipeline ===\n")
    print(f"Tickers: {tickers}")
    print(f"Date range: {start} to {end}\n")

    # Fetch
    print("Fetching data...")
    raw = fetch_historical_data(tickers, start, end)
    valid = {k: v for k, v in raw.items() if v is not None and not v.empty}
    if not valid:
        print("No data returned. Exiting.")
        return
    print(f"  Fetched {len(valid)} tickers.\n")

    # Clean and align
    print("Cleaning and aligning to common date range...")
    cleaned = build_returns_dataframe(valid)
    if cleaned is None or len(cleaned) == 0:
        print("Could not align data. Exiting.")
        return
    n_rows = len(next(iter(cleaned.values())))
    print(f"  Aligned {len(cleaned)} tickers, {n_rows} rows.\n")

    # Features
    print("Adding features...")
    with_features = add_features_all(cleaned)
    if with_features is None:
        print("Feature engineering failed. Exiting.")
        return
    print("  Done.\n")

    # Analytics (Part 4)
    stats, corr_matrix = compute_all_analytics(with_features)

    lines = []
    lines.append("=== Part 4 – Basic Analytics ===\n")

    for t in with_features.keys():
        s = stats.get(t, {})
        if not s:
            continue
        lines.append(f"--- {t} ---")
        lines.append(f"  Mean daily return:    {s.get('mean_daily_return', 0):.6f}")
        lines.append(f"  Std of returns:       {s.get('std_returns', 0):.6f}")
        lines.append(f"  Annualized volatility: {s.get('annualized_volatility', 0):.4f}")
        lines.append("")
        print(f"  {t}: mean daily return = {s.get('mean_daily_return', 0):.6f}, "
              f"std = {s.get('std_returns', 0):.6f}, ann. vol = {s.get('annualized_volatility', 0):.4f}")

    lines.append("--- Correlation matrix (daily returns) ---")
    if corr_matrix is not None:
        lines.append(corr_matrix.round(4).to_string())
        lines.append("")
        print("\nCorrelation matrix (daily returns):")
        print(corr_matrix.round(4).to_string())
    else:
        lines.append("(Need at least 2 tickers with returns)")
        print("(Correlation: need at least 2 tickers)")

    # Strategy (Part 6)
    lines.append("\n=== Part 6 – MA Crossover Strategy ===\n")
    print("\n=== Part 6 – MA Crossover Strategy ===\n")

    for ticker in with_features.keys():
        res = run_strategy(with_features, ticker)
        if not res:
            continue
        df = with_features[ticker]
        signal = crossover_signals(df)
        signal_lagged = signal.shift(1).fillna(0)
        strat_ret = res["strategy_daily_returns"]
        n_trades = _count_crossovers(signal_lagged)
        sharpe = _annualized_sharpe(strat_ret.values)

        strat_cum = (res["strategy_cumulative"] - 1) * 100
        bh_cum = (res["buy_hold_cumulative"] - 1) * 100

        lines.append(f"--- {ticker} ---")
        lines.append(f"  Strategy cumulative return:  {(strat_cum):.2f}%")
        lines.append(f"  Buy & hold cumulative return: {(bh_cum):.2f}%")
        lines.append(f"  Number of signal changes:    {n_trades}")
        lines.append(f"  Annualized Sharpe (strategy): {sharpe:.4f}")
        lines.append("")

        print(f"  {ticker}: Strategy cum return = {strat_cum:.2f}%, Buy & hold = {bh_cum:.2f}%, "
              f"signal changes = {n_trades}, Sharpe = {sharpe:.4f}")

    # Write report
    report_path = reports_dir / "analytics_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {report_path}")

    # Save processed data (optional)
    for t, df in with_features.items():
        out_path = processed_dir / f"{t}_processed.csv"
        df.to_csv(out_path, index=True)
    print(f"Processed DataFrames saved to {processed_dir}")


if __name__ == "__main__":
    main()

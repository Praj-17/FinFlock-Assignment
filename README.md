# FinFlock – Quantitative Developer Assignment

Python project that fetches financial data from Yahoo Finance, cleans and preprocesses it, performs feature engineering, basic analytics, and visualizations. Includes an optional moving-average crossover strategy.

## Setup

### Local

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate   # Linux/Mac
pip install -r requirements.txt
```

### Docker

```bash
docker build -t finflock-quant .
docker run -p 8501:8501 finflock-quant
```

Then open http://localhost:8501

## Run

**Streamlit app (interactive):**
```bash
streamlit run app.py
```

**Standalone scripts (deliverables):**

From the project root:

1. **Download raw data to CSV** (Part 1 deliverable):
   ```bash
   python scripts/download_data.py
   ```
   Writes OHLCV to `data/raw/{TICKER}.csv` for each default ticker (AAPL, MSFT, AMZN; 3 years).

2. **Full pipeline** (fetch → clean → features → analytics → strategy report):
   ```bash
   python scripts/run_full_pipeline.py
   ```
   Prints Part 4 analytics (mean return, std, annualized volatility, correlation matrix) and Part 6 strategy performance (cumulative returns, trade count, Sharpe). Writes `reports/analytics_report.txt` and saves processed DataFrames to `data/processed/`.

3. **Generate and save charts** (optional):
   ```bash
   python scripts/generate_charts.py
   ```
   Saves price history, MA vs price, and correlation heatmap under `reports/figures/`.

## Usage

1. **Sidebar**: Choose tickers (defaults: AAPL, MSFT, AMZN). You can add more from the list or type a custom ticker. Set start and end date (default: 3 years of history).
2. Click **Fetch & process data** to download data, clean it, add features, and compute analytics.
3. **Tabs**:
   - **Overview**: Summary and missing-value handling explanation.
   - **Data**: View cleaned DataFrames and download CSV.
   - **Features**: Engineered columns (daily returns, log returns, MA 20/50, rolling 30d vol). Rolling 30-day volatility uses a full 30-day window (min_periods=30), so the first 29 days have NaN.
   - **Analytics**: Per-stock stats (mean return, std, annualized vol) and correlation matrix.
   - **Charts**: Price history, MA vs price for one stock, correlation heatmap.
   - **Strategy**: MA crossover strategy vs buy-and-hold for one stock.

## Missing Values

- **Method**: Forward-fill then back-fill; any remaining rows with NaN are dropped. (The assignment allows drop, fill, or interpolate; we chose ffill/bfill for time-series continuity and drop for any remaining NaNs. An alternative would be `interpolate(method='time')` for smoother gaps.)
- Duplicate dates are removed (first occurrence kept).
- All tickers are aligned to the **common date range** (inner join on index).

## Moving Average Crossover Strategy (Optional)

- **Rules**: Buy when the 20-day moving average crosses **above** the 50-day moving average; sell when it crosses **below**.
- Strategy return each day = daily return when long (MA20 > MA50), else 0. The position is **lagged by 1 day** (previous day’s day's signal) to avoid look-ahead bias.
- **Cumulative returns**: Product of (1 + daily strategy returns). Compared to buy-and-hold cumulative return (product of (1 + daily returns)).

## Assumptions

- **Annualization**: 252 trading days per year. Formula: σ_annual = σ_daily × √252.
- **Common period**: All tickers are aligned to the intersection of available dates.
- **No transaction costs** or slippage in the strategy backtest.
- Data source: Yahoo Finance via `yfinance`.

## Project Structure

```
├── app.py              # Streamlit entrypoint
├── requirements.txt
├── Dockerfile
├── README.md
├── assignment.txt
├── data/
│   ├── raw/            # CSVs from scripts/download_data.py
│   └── processed/      # From scripts/run_full_pipeline.py
├── reports/
│   ├── analytics_report.txt
│   └── figures/        # Charts from scripts/generate_charts.py
├── scripts/
│   ├── download_data.py    # Part 1: download and save OHLCV to CSV
│   ├── run_full_pipeline.py # Full pipeline + Part 4 & 6 report
│   └── generate_charts.py  # Save visualizations to reports/figures
├── src/
│   ├── config.py       # Default tickers, date range
│   ├── data_fetcher.py # Part 1: yfinance download
│   ├── data_cleaner.py  # Part 2: clean and align
│   ├── feature_engineer.py  # Part 3: returns, MA, vol
│   ├── analytics.py    # Part 4: stats, correlation
│   ├── visualizer.py   # Part 5: plots
│   └── strategy.py     # Part 6: MA crossover
└── tests/
    ├── test_analytics.py
    └── test_strategy.py
```

## Evaluation Criteria Addressed

- **Code correctness and structure**: Modular `src/` package and clear app flow.
- **Data extraction and handling**: yfinance, OHLCV, ≥3 years; cleaning and alignment.
- **Accuracy of calculations**: Standard formulas for returns, volatility, correlation.
- **Clarity of visualizations**: Plotly charts with titles and labels.
- **Documentation**: This README (setup, run, scripts, missing values, strategy, assumptions).

## Interpretation (depth of analysis)

- **Correlation matrix**: Shows how daily returns of the selected stocks move together; values near 1 indicate similar direction, near -1 opposite. Useful for diversification and risk.
- **Annualized volatility**: Enables comparison of risk across tickers on a common scale (252 trading days).

## Alternative backtesting

The same MA crossover logic could be implemented in frameworks such as Backtrader or QuantConnect for more realistic order execution, transaction costs, and slippage.

## Submission

Upload the project to a GitHub repository and submit the link. Ensure `.gitignore` includes `data/`, `reports/`, `.venv/` so generated outputs and environment are not committed.

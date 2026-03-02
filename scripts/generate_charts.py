"""
Generate and save visualizations to reports/figures/.
Run from project root: python scripts/generate_charts.py
Requires: pip install kaleido (for PNG export).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_TICKERS, default_start_date, default_end_date
from src.data_fetcher import fetch_historical_data
from src.data_cleaner import build_returns_dataframe
from src.feature_engineer import add_features_all
from src.analytics import compute_all_analytics
from src.visualizer import plot_price_history, plot_ma_vs_price, plot_correlation_heatmap


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    figures_dir = project_root / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    start = default_start_date()
    end = default_end_date()
    tickers = DEFAULT_TICKERS

    print("Fetching and processing data...")
    raw = fetch_historical_data(tickers, start, end)
    valid = {k: v for k, v in raw.items() if v is not None and not v.empty}
    if not valid:
        print("No data returned. Exiting.")
        return

    cleaned = build_returns_dataframe(valid)
    if cleaned is None or len(cleaned) == 0:
        print("Could not align data. Exiting.")
        return

    with_features = add_features_all(cleaned)
    if with_features is None:
        print("Feature engineering failed. Exiting.")
        return

    _, corr_matrix = compute_all_analytics(with_features)

    print("Generating charts...")
    fig1 = plot_price_history(with_features)
    fig2 = plot_ma_vs_price(with_features[tickers[0]], tickers[0])
    fig3 = plot_correlation_heatmap(corr_matrix)

    try:
        fig1.write_image(figures_dir / "price_history.png")
        print(f"  Saved {figures_dir / 'price_history.png'}")
        fig2.write_image(figures_dir / "ma_vs_price.png")
        print(f"  Saved {figures_dir / 'ma_vs_price.png'}")
        fig3.write_image(figures_dir / "correlation_heatmap.png")
        print(f"  Saved {figures_dir / 'correlation_heatmap.png'}")
    except Exception as e:
        print("  PNG export failed (install kaleido: pip install kaleido). Saving as HTML instead.")
        fig1.write_html(figures_dir / "price_history.html")
        fig2.write_html(figures_dir / "ma_vs_price.html")
        fig3.write_html(figures_dir / "correlation_heatmap.html")
        print(f"  Saved HTML charts under {figures_dir}")

    print("Done.")


if __name__ == "__main__":
    main()

"""
Script to fetch market index returns from Yahoo Finance.
Usage:
    python scripts/fetch_data.py --mode history   (Initialize N weeks history)
    python scripts/fetch_data.py --mode latest    (Update with latest week)
"""
import argparse
import logging
from src.preprocessing.fetch_market_data import fetch_returns, initialize_weekly_returns, update_weekly_returns, load_indices_list
from src.config.settings import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Fetch market returns")
    parser.add_argument("--mode", choices=["history", "latest"], required=True, help="Fetch mode")
    parser.add_argument("--weeks", type=int, default=settings.INDEX_HISTORY_WEEKS, help="Weeks of history (for history mode)")
    args = parser.parse_args()

    logger.info("Loading tickers...")
    base_df = load_indices_list()
    if base_df is None:
        logger.error("Failed to load indices list.")
        return

    tickers = base_df["ticker"].tolist()
    logger.info(f"Found {len(tickers)} tickers.")

    if args.mode == "history":
        logger.info(f"Fetching {args.weeks} weeks history...")
        data = fetch_returns(tickers, weeks=args.weeks, mode="history")
        initialize_weekly_returns(data, weeks=args.weeks)
    else:
        logger.info("Fetching latest week data...")
        data = fetch_returns(tickers, mode="latest")
        update_weekly_returns(data)

if __name__ == "__main__":
    main()

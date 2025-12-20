"""
Module for fetching market data (indices returns) from Yahoo Finance.
"""
import os
import logging
import pandas as pd
import numpy as np
import yfinance as yf
from typing import List, Dict, Optional, Union

from src.config.settings import settings

logger = logging.getLogger(__name__)

# ----------------------------
# Helper: Load basic indices list
# ----------------------------
def load_indices_list() -> Optional[pd.DataFrame]:
    """
    Reads INDICES_RAW and ensures columns: ticker, country, sector.
    - country = English country name
    - If ISO2/ISO3 exist, they are kept.
    - If country is missing but ISO2 exists, tries to map via COUNTRIES_FEATURES.
    """
    try:
        if not settings.INDICES_RAW.exists():
             logger.error(f"File not found: {settings.INDICES_RAW}")
             return None
        df = pd.read_csv(settings.INDICES_RAW)
    except Exception as e:
        logger.error(f"Error while reading {settings.INDICES_RAW}: {e}")
        return None

    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Normalize iso column names
    if "ISO2" in df.columns and "iso2" not in df.columns:
        df = df.rename(columns={"ISO2": "iso2"})
    if "ISO3" in df.columns and "iso3" not in df.columns:
        df = df.rename(columns={"ISO3": "iso3"})

    # Ensure 'country' exists
    if "country" not in df.columns:
        if "iso2" in df.columns:
            try:
                ctry = pd.read_csv(settings.COUNTRIES_FEATURES)
                if not {"country", "iso2"}.issubset(ctry.columns):
                     logger.warning("countries_features.csv missing country/iso2 columns")
                else:
                    ctry["iso2"] = ctry["iso2"].astype(str).str.upper()
                    df["iso2"] = df["iso2"].astype(str).str.upper()
                    df = df.merge(ctry[["country", "iso2", "iso3"]], on="iso2", how="left")
            except Exception as e:
                logger.error(f"Mapping iso2->country failed: {e}")
                return None
        else:
            logger.error(f"Necessary column 'country' is missing from {settings.INDICES_RAW}")
            return None

    needed = {"ticker", "country", "sector"}
    if not needed.issubset(set(df.columns)):
        logger.error(f"Necessary columns missing from {settings.INDICES_RAW}. Required: {needed}")
        return None

    # Type cleanup
    df["ticker"] = df["ticker"].astype(str).str.strip()
    df["country"] = df["country"].astype(str).str.strip()
    df["sector"] = df["sector"].astype(str).str.strip()
    if "iso2" in df.columns:
        df["iso2"] = df["iso2"].astype(str).str.strip().str.upper()
    if "iso3" in df.columns:
        df["iso3"] = df["iso3"].astype(str).str.strip().str.upper()

    return df


# ----------------------------
# Initialize with N weeks
# ----------------------------
def initialize_weekly_returns(returns_history_dict: Dict[str, List[float]],
                              weeks: Optional[int] = None,
                              save_path: Optional[str] = None) -> Optional[pd.DataFrame]:
    """
    Initializes a weekly returns file for N weeks based on INDICES_RAW list.
    returns_history_dict: {ticker: [r0..rN-1]} where r0 is the latest week.
    weeks: N. If None, uses settings.INDEX_HISTORY_WEEKS.
    """
    weeks = int(weeks or settings.INDEX_HISTORY_WEEKS)
    base_df = load_indices_list()
    if base_df is None:
        return None

    df = base_df.copy()
    return_cols = [f"week_{i+1}" for i in range(weeks)]
    for col in return_cols:
        df[col] = np.nan

    for idx, row in df.iterrows():
        ticker = row["ticker"]
        seq = returns_history_dict.get(ticker)
        if not isinstance(seq, (list, tuple)) or len(seq) != weeks:
            logger.warning(f"{ticker}: Expected {weeks} values, got {len(seq) if seq else 0}")
            continue
        try:
            for i in range(weeks):
                df.at[idx, f"week_{i+1}"] = float(seq[i])
        except Exception as e:
            logger.error(f"Error filling values for {ticker}: {e}")

    out_path = save_path or str(settings.WEEKLY_RETURNS_RAW)
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_csv(out_path, index=False)
        logger.info(f"Saved initialized returns to: {out_path}")
    except Exception as e:
        logger.error(f"Error saving to {out_path}: {e}")
        return None

    return df


# ----------------------------
# UPDATE (FIFO)
# ----------------------------
def update_weekly_returns(new_returns_dict: Dict[str, float],
                          save_path: Optional[str] = None) -> Optional[pd.DataFrame]:
    """
    Updates week_1 with latest data, shifting others (FIFO).
    FIFO: week_k <- week_{k-1}.
    """
    out_path = save_path or str(settings.WEEKLY_RETURNS_RAW)
    weeks = int(settings.INDEX_HISTORY_WEEKS)

    try:
        if not os.path.exists(out_path):
            logger.info(f"{out_path} not found. Initializing empty.")
            init_df = initialize_weekly_returns({}, weeks=weeks, save_path=out_path)
            if init_df is None:
                return None
            df = init_df.copy()
        else:
            df = pd.read_csv(out_path)
    except Exception as e:
        logger.error(f"Error reading {out_path}: {e}")
        return None

    # Align Schema
    desired_week_cols = [f"week_{i}" for i in range(1, weeks + 1)]
    for c in desired_week_cols:
        if c not in df.columns:
            df[c] = np.nan

    meta_base = ['ticker', 'country', 'sector']
    optional_ids = [c for c in ['iso2', 'iso3'] if c in df.columns]
    present_meta = [c for c in (meta_base + optional_ids) if c in df.columns]
    df = df[present_meta + desired_week_cols].copy()

    # FIFO Shift
    try:
        for i in range(len(desired_week_cols) - 1, 0, -1):
            df[desired_week_cols[i]] = df[desired_week_cols[i - 1]]
    except Exception as e:
        logger.error(f"Error during FIFO shift: {e}")

    # Write latest to week_1
    try:
        if 'ticker' in df.columns:
            for idx, row in df.iterrows():
                ticker = str(row.get("ticker", ""))
                val = new_returns_dict.get(ticker, np.nan)
                df.at[idx, desired_week_cols[0]] = float(val)
        else:
            # Fallback if no ticker col (unlikely)
            pass
    except Exception as e:
        logger.error(f"Error writing latest values: {e}")

    # Save
    try:
        df.to_csv(out_path, index=False)
        logger.info(f"Updated returns saved to: {out_path}")
    except Exception as e:
        logger.error(f"Error saving updated returns: {e}")
        return None

    return df


# ----------------------------
# YF Helpers
# ----------------------------
def _yf_weekly_or_daily_latest(ticker: str) -> Optional[float]:
    try:
        w = yf.Ticker(ticker).history(period="2wk", interval="1wk")
        if len(w) >= 2 and "Close" in w:
            prev, curr = float(w["Close"].iloc[-2]), float(w["Close"].iloc[-1])
            if prev and not np.isnan(prev) and not np.isnan(curr):
                return (curr - prev) / prev
    except Exception:
        pass
    
    # Fallback daily->weekly
    try:
        d = yf.Ticker(ticker).history(period="1mo", interval="1d")
        if d.empty or "Close" not in d:
            return None
        s = d["Close"].dropna()
        week_close = s.resample("W-FRI").last().dropna()
        if len(week_close) < 2:
            return None
        prev, curr = float(week_close.iloc[-2]), float(week_close.iloc[-1])
        if prev and not np.isnan(prev) and not np.isnan(curr):
            return (curr - prev) / prev
    except Exception:
        return None
    return None


def _yf_weekly_or_daily_history(ticker: str, weeks: int) -> Optional[List[float]]:
    try:
        if weeks <= 60:
            period = "1y"
        elif weeks <= 160:
            period = "3y"
        else:
            period = "5y"
        
        w = yf.Ticker(ticker).history(period=period, interval="1wk")
        if "Close" in w:
            closes = w["Close"].dropna().tolist()
            if len(closes) >= weeks + 1:
                rets = [(closes[j+1]-closes[j])/closes[j] for j in range(len(closes)-1)]
                # Return strictly the last 'weeks', reversed so index 0 is latest
                return list(map(float, rets[::-1][:weeks]))
    except Exception:
        pass
        
    try:
        d = yf.Ticker(ticker).history(period="5y", interval="1d")
        if d.empty or "Close" not in d:
            return None
        s = d["Close"].dropna()
        week_close = s.resample("W-FRI").last().dropna()
        if len(week_close) < weeks + 1:
            return None
        rets = week_close.pct_change().dropna()
        vals = rets.iloc[-weeks:][::-1].tolist()
        return list(map(float, vals)) if len(vals) == weeks else None
    except Exception:
        return None


def fetch_returns(tickers: List[str], weeks: Optional[int] = None, mode: str = "latest"):
    """
    Fetches returns from Yahoo Finance.
    mode: "latest" -> {ticker: float}
          "history" -> {ticker: List[float]}
    """
    results = {}
    weeks = int(weeks or settings.INDEX_HISTORY_WEEKS)
    
    for ticker in tickers:
        try:
            if mode == "latest":
                val = _yf_weekly_or_daily_latest(ticker)
                if val is None:
                    logger.warning(f"{ticker}: Not enough data")
                    results[ticker] = 0.0
                else:
                    results[ticker] = float(val)
            elif mode == "history":
                seq = _yf_weekly_or_daily_history(ticker, weeks=weeks)
                if seq is None or len(seq) != weeks:
                    logger.warning(f"{ticker}: Missing history data (need {weeks})")
                    results[ticker] = [0.0]*weeks
                else:
                    results[ticker] = seq
        except Exception as e:
            logger.error(f"{ticker}: YF fetch error: {e}")
            results[ticker] = 0.0 if mode == "latest" else [0.0]*weeks
            
    return results

# config/data_freshness.py

from enum import Enum
from datetime import timedelta

class Freq(str, Enum):
    WEEKLY  = "weekly"
    MONTHLY = "monthly"
    ONE_OFF = "one_off"   # פעם אחת/ידני

# מיפוי של “ישויות נתונים” לתדירות + TTL ברירת מחדל
FRESHNESS = {
    # RAW
    "countries_raw":      {"freq": Freq.ONE_OFF,  "ttl": None},
    "economic_freedom":   {"freq": Freq.MONTHLY,  "ttl": timedelta(days=30)},
    "credit_ratings":     {"freq": Freq.MONTHLY,  "ttl": timedelta(days=30)},
    "indices_list":       {"freq": Freq.ONE_OFF,  "ttl": None},
    "weekly_returns":     {"freq": Freq.WEEKLY,   "ttl": timedelta(days=7)},

    # PROCESSED
    "countries_features": {"freq": Freq.MONTHLY,  "ttl": timedelta(days=30)},
    "country_edges":      {"freq": Freq.MONTHLY,  "ttl": timedelta(days=30)},
    "indices_embeddings": {"freq": Freq.WEEKLY,   "ttl": timedelta(days=7)},
    "country_graph":      {"freq": Freq.MONTHLY,  "ttl": timedelta(days=30)},
}

# אופציונלי: חריגות/מקורות
SOURCES = {
    "economic_freedom": "Heritage Foundation CSV",
    "credit_ratings":   "S&P (CSV ידני/סקריפט)",
    "weekly_returns":   "Yahoo Finance (yfinance) – שבועי",
}

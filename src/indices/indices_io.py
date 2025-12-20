# src/indices/indices_io.py
# We should eliminate all code relevant to TE and INV and keep YF only!

import os
import pandas as pd
import numpy as np
from typing import List, Dict
from datetime import date, timedelta

import yfinance as yf

from src.config.settings import settings


# ----------------------------
# עזר: טעינת רשימת המדדים הבסיסית (ל־INIT)
# ----------------------------
def _load_indices_list() -> pd.DataFrame | None:
    """
    קורא את INDICES_RAW ומוודא שקיימות עמודות: ticker, country, sector.
    - country = שם המדינה (אנגלי)
    - אם קיימת עמודה ISO2/iso2 או ISO3/iso3 – נשאיר אותן, אך הן אינן חובה.
    - אם חסר country ויש ISO2 – ננסה למפות ל-country דרך COUNTRIES_FEATURES.
    """
    try:
        df = pd.read_csv(settings.INDICES_RAW)
    except FileNotFoundError:
        print(f"❌ File not found: {settings.INDICES_RAW}")
        return None
    except Exception as e:
        print(f"❌ Error while reading {settings.INDICES_RAW}: {e}")
        return None

    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # normalize potential iso column names
    has_iso2 = "ISO2" in df.columns or "iso2" in df.columns
    has_iso3 = "ISO3" in df.columns or "iso3" in df.columns
    if "ISO2" in df.columns and "iso2" not in df.columns:
        df = df.rename(columns={"ISO2": "iso2"})
    if "ISO3" in df.columns and "iso3" not in df.columns:
        df = df.rename(columns={"ISO3": "iso3"})

    # ensure 'country' (name) exists; if missing but iso2 exists, map via countries_features
    if "country" not in df.columns:
        if "iso2" in df.columns:
            try:
                ctry = pd.read_csv(settings.COUNTRIES_FEATURES)
                # COUNTRIES_FEATURES חייב להכיל country (שם), iso2, iso3
                assert {"country", "iso2", "iso3"}.issubset(ctry.columns), \
                    "countries_features.csv must include country, iso2, iso3"
                ctry["iso2"] = ctry["iso2"].astype(str).str.upper()
                df["iso2"] = df["iso2"].astype(str).str.upper()
                df = df.merge(ctry[["country", "iso2", "iso3"]], on="iso2", how="left")
                if "country" not in df.columns or df["country"].isna().any():
                    raise ValueError("Failed to map iso2→country for some rows")
            except Exception as e:
                print(f"❌ Missing 'country' in {settings.INDICES_RAW} and mapping by iso2 failed: {e}")
                return None
        else:
            print(f"❌ Necessary column 'country' is missing from {settings.INDICES_RAW}")
            return None

    needed = {"ticker", "country", "sector"}
    if not needed.issubset(set(df.columns)):
        print(f"❌ Necessary columns are missing from {settings.INDICES_RAW}. required: {needed}")
        return None

    # ניקוי טיפוסים
    df["ticker"] = df["ticker"].astype(str).str.strip()
    df["country"] = df["country"].astype(str).str.strip()
    df["sector"] = df["sector"].astype(str).str.strip()
    if "iso2" in df.columns:
        df["iso2"] = df["iso2"].astype(str).str.strip().str.upper()
    if "iso3" in df.columns:
        df["iso3"] = df["iso3"].astype(str).str.strip().str.upper()

    return df


# ----------------------------
# INIT לפי N שבועות
# ----------------------------
def initialize_weekly_returns(returns_history_dict: Dict[str, List[float]],
                              weeks: int | None = None,
                              save_path: str | None = None) -> pd.DataFrame | None:
    """
    מאתחל קובץ תשואות שבועיות ל-N שבועות על בסיס רשימת המדדים מ-INDICES_RAW.
    returns_history_dict: {ticker: [r0..rN-1]} כאשר r0 הוא השבוע האחרון.
    weeks: N. אם None – נשתמש ב-cfg.INDEX_HISTORY_WEEKS.
    """
    weeks = int(weeks or settings.INDEX_HISTORY_WEEKS)
    base_df = _load_indices_list()
    if base_df is None:
        return None

    # בונה עמודות week_1..week_N
    df = base_df.copy()
    return_cols = [f"week_{i+1}" for i in range(weeks)]
    for col in return_cols:
        df[col] = np.nan

    # מילוי מהמילון
    for idx, row in df.iterrows():
        ticker = row["ticker"]
        seq = returns_history_dict.get(ticker)
        if not isinstance(seq, (list, tuple)) or len(seq) != weeks:
            # לא עוצרים – רק מזהירים, ונשאיר NaN כדי שהפייפליין יוכל להמשיך
            print(f"⚠️ {ticker}: Expected a list of {weeks} values, got {None if seq is None else len(seq)}")
            continue
        try:
            for i in range(weeks):
                df.at[idx, f"week_{i+1}"] = float(seq[i])
        except Exception as e:
            print(f"❌ Error while filling values for {ticker}: {e}")

    # שמירה
    out_path = save_path or str(settings.WEEKLY_RETURNS_RAW)
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"✅ Saved at: {out_path}")
    except Exception as e:
        print(f"❌ Error saving at {out_path}: {e}")
        return None

    return df


# ----------------------------
# UPDATE לשבוע האחרון (FIFO)
# ----------------------------
def update_weekly_returns(new_returns_dict: Dict[str, float],
                          save_path: str | None = None) -> pd.DataFrame | None:
    """
    מעדכן את week_1 בנתוני השבוע האחרון, ודוחף FIFO (week_k ← week_{k-1}).
    קורא מ-WEEKLY_RETURNS_RAW; אם לא קיים – מבצע INIT ריק לפי N וממשיך לעדכן.
    מיישר סכמה: מטא ['ticker','country','sector', ('iso2','iso3' אם קיימים)] + בדיוק N עמודות שבוע.
    """
    out_path = save_path or str(settings.WEEKLY_RETURNS_RAW)
    weeks = int(getattr(cfg, "INDEX_HISTORY_WEEKS", 52))

    # 1) קריאה; אם אין קובץ – INIT ריק ואז קריאה מחדש
    try:
        df = pd.read_csv(settings.WEEKLY_RETURNS_RAW)
    except FileNotFoundError:
        print(f"ℹ️ {settings.WEEKLY_RETURNS_RAW} not found. Performing empty INIT with {weeks} weeks and continuing update.")
        init_df = initialize_weekly_returns({}, weeks=weeks, save_path=str(settings.WEEKLY_RETURNS_RAW))
        if init_df is None:
            return None
        df = init_df.copy()
    except Exception as e:
        print(f"❌ Error reading {settings.WEEKLY_RETURNS_RAW}: {e}")
        return None

    # 2) יישור סכמה: מטא + בדיוק N עמודות שבוע, בסדר הנכון
    desired_week_cols = [f"week_{i}" for i in range(1, weeks + 1)]
    # הוסף חסרות
    for c in desired_week_cols:
        if c not in df.columns:
            df[c] = np.nan

    # סדר עמודות: מטא ואז שבועות
    meta_base = ['ticker', 'country', 'sector']
    optional_ids = [c for c in ['iso2', 'iso3'] if c in df.columns]
    present_meta = [c for c in (meta_base + optional_ids) if c in df.columns]
    df = df[present_meta + desired_week_cols].copy()

    # 3) FIFO: דחיפה ימינה (week_k ← week_{k-1})
    try:
        for i in range(len(desired_week_cols) - 1, 0, -1):
            df[desired_week_cols[i]] = df[desired_week_cols[i - 1]]
    except Exception as e:
        print(f"❌ Error while doing FIFO: {e}")

    # 4) כתיבת השבוע האחרון ל-week_1
    try:
        if 'ticker' in df.columns:
            for idx, row in df.iterrows():
                ticker = str(row.get("ticker", ""))
                df.at[idx, desired_week_cols[0]] = float(new_returns_dict.get(ticker, np.nan))
        else:
            vals = list(new_returns_dict.values())
            for idx in range(len(df)):
                df.at[idx, desired_week_cols[0]] = float(vals[idx]) if idx < len(vals) else np.nan
    except Exception as e:
        print(f"❌ Error writing {desired_week_cols[0]}: {e}")

    # 5) שמירה
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"✅ Saved at: {out_path}")
    except Exception as e:
        print(f"❌ Error saving at {out_path}: {e}")
        return None

    return df


# ----------------------------
# YF helpers
# ----------------------------
def _yf_weekly_or_daily_latest(ticker: str) -> float | None:
    """
    מנסה תחילה weekly (2wk/1wk). אם אין מספיק:
    נופל ל-daily (1mo/1d) ומחשב ריסמפל ל-W-FRI → תשואת שבוע אחרון.
    """
    # ניסיון weekly
    try:
        w = yf.Ticker(ticker).history(period="2wk", interval="1wk")
        if len(w) >= 2 and "Close" in w:
            prev, curr = float(w["Close"].iloc[-2]), float(w["Close"].iloc[-1])
            if prev and not np.isnan(prev) and not np.isnan(curr):
                return (curr - prev) / prev
    except Exception:
        pass
    # Fallback: daily→weekly
    try:
        d = yf.Ticker(ticker).history(period="1mo", interval="1d")
        if d.empty or "Close" not in d:
            return None
        s = d["Close"].dropna()
        if s.empty:
            return None
        week_close = s.resample("W-FRI").last().dropna()
        if len(week_close) < 2:
            return None
        prev, curr = float(week_close.iloc[-2]), float(week_close.iloc[-1])
        if prev and not np.isnan(prev) and not np.isnan(curr):
            return (curr - prev) / prev
    except Exception:
        return None
    return None


def _yf_weekly_or_daily_history(ticker: str, weeks: int) -> list[float] | None:
    """
    מנסה weekly ל-1y/3y/5y. אם חסר, נופל ל-daily (עד 5y/1d) וריסמפל ל-W-FRI,
    מחשב pct_change ומחזיר רשימת N אחרונות [r0..] כשהרשומה הראשונה היא השבוע האחרון.
    """
    # ניסיון weekly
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
                return list(map(float, rets[::-1][:weeks]))
    except Exception:
        pass
    # Fallback: daily→weekly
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


# ----------------------------
# Fetch API
# ----------------------------
def fetch_returns(tickers: List[str], weeks: int | None = None, mode: str = "latest"):
    """
    עובד מול YF בלבד.
    tickers: list of tickers
    weeks: מספר שבועות היסטוריה (רלוונטי אם mode="history")
    mode: "latest" -> {ticker: r_last}
          "history" -> {ticker: [r0..rN-1]}
    """
    results = {}
    weeks = int(weeks or settings.INDEX_HISTORY_WEEKS)

    for ticker in tickers:
        try:
            if mode == "latest":
                val = _yf_weekly_or_daily_latest(ticker)
                if val is None:
                    print(f"⚠️ {ticker}: Not enough data from YF (after fallback)")
                    results[ticker] = 0.0
                else:
                    results[ticker] = float(val)
            elif mode == "history":
                seq = _yf_weekly_or_daily_history(ticker, weeks=weeks)
                if seq is None or len(seq) != weeks:
                    print(f"⚠️ {ticker}: Missing data, need {weeks} (after fallback)")
                    results[ticker] = [0.0]*weeks
                else:
                    results[ticker] = seq
        except Exception as e:
            print(f"❌ {ticker}: YF fetch error: {e}")
            results[ticker] = 0.0 if mode == "latest" else [0.0]*weeks
    return results


# ----------------------------
# MAIN לבדיקה מהירה
# ----------------------------
if __name__ == "__main__":
    print("=== בדיקת indices_io ===")

    # טוען את רשימת הטיקרים מהקובץ הגולמי
    df_list = _load_indices_list()
    if df_list is None:
        print("❌ cannot proceed – indices_list invalid/missing")
        raise SystemExit(1)

    weeks = int(getattr(cfg, "INDEX_HISTORY_WEEKS", 52))
    tickers = df_list["ticker"].tolist()

    print("\n--- Fetch latest (YF) ---")
    latest = fetch_returns(tickers, weeks=weeks, mode="latest")
    print({k: latest.get(k) for k in list(latest)[:5]})

    print(f"\n--- Fetch {weeks} weeks history (YF) ---")
    history = fetch_returns(tickers, weeks=weeks, mode="history")
    for t, seq in list(history.items())[:3]:
        print(f"{t}: {None if seq is None else seq[:5]} ... (len={0 if seq is None else len(seq)})")

    print("\n--- Initialize ---")
    initialize_weekly_returns(history, weeks=weeks, save_path=str(settings.WEEKLY_RETURNS_RAW))

    print("\n--- Update ---")
    update_weekly_returns(latest, save_path=str(settings.WEEKLY_RETURNS_RAW))

    print("\n=== End of indices_io check ===")

# file: src/indices/validate_tickers.py
# -*- coding: utf-8 -*-
import argparse
import os
import pandas as pd
import yfinance as yf
import re

from src.config.settings import settings

# תיקונים ידועים/ידניים (תוכל להרחיב בהמשך)
KNOWN_FIXES = {
    "^MERVAL": "^MERV",      # ארגנטינה
    "^TA35.TA": "TA35.TA",   # TASE – ללא '^'
    "^TA125.TA": "TA125.TA", # TASE – ללא '^'
    # דוגמאות להרחבה:
    # "DFMGI": "DFMGI.AE",
}

def _clean_non_ascii(sym: str) -> str:
    # מסיר תווים לא ASCII (לבעיות דומות ל-^?koDAX)
    return sym.encode("ascii", "ignore").decode()

def _proposals(sym: str):
    """מחזיר רשימת קנדידטים חלופיים לנסות עבור טיקר נתון."""
    cands = []
    # 1) תיקון ידני אם ידוע
    if sym in KNOWN_FIXES:
        cands.append(KNOWN_FIXES[sym])

    # 2) גרסאות עם/בלי '^'
    if sym.startswith("^"):
        cands.append(sym[1:])      # בלי '^'
    else:
        cands.append("^" + sym)    # עם '^'

    # 3) בורסה ת"א – לרוב ללא '^'
    if sym.startswith("^TA") and sym.endswith(".TA"):
        cands.append(sym[1:])  # הסרת '^'

    # 4) ניקוי תווים לא-ASCII
    ascii_sym = _clean_non_ascii(sym)
    if ascii_sym and ascii_sym != sym:
        cands.append(ascii_sym)

    # 5) הסרת כפילויות ושמירה על סדר
    seen = set()
    res = []
    for s in cands:
        if s not in seen and s != sym:
            res.append(s); seen.add(s)
    return res

def _is_valid(symbol: str, weeks: int) -> bool:
    """בודק אם ל-symbol יש מספיק נתונים שבועיים ב-Yahoo."""
    try:
        # לבדיקת זמינות: מספיק 2 שבועות; לאתחול N: צריך weeks+1
        period = "1y" if weeks > 8 else "3mo"
        data = yf.Ticker(symbol).history(period=period, interval="1wk")
        return len(data) >= max(2, weeks + 1)
    except Exception:
        return False

def main(argv=None):
    ap = argparse.ArgumentParser(description="Validate Yahoo Finance compatibility for indices_list tickers")
    ap.add_argument("--weeks", type=int, default=52, help="Minimal weekly points needed (weeks+1 for init)")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of tickers to check (0 = no limit)")
    args = ap.parse_args(argv)

    os.makedirs(settings.DATA_PROCESSED, exist_ok=True)

    # טעינת רשימת הטיקרים
    try:
        df = pd.read_csv(settings.INDICES_RAW)
    except Exception as e:
        print(f"❌ Failed to read INDICES_RAW ({settings.INDICES_RAW}): {e}")
        return 1

    if not {"ticker","country","sector"}.issubset(df.columns):
        print("❌ Required columns missing in indices_list.csv (need: ticker,country,sector).")
        return 1

    tickers = df["ticker"].astype(str).tolist()
    if args.limit and args.limit > 0:
        tickers = tickers[:args.limit]

    valid_rows = []
    invalid_rows = []
    suggestions_rows = []

    print(f"▶️ Scanning {len(tickers)} tickers against Yahoo… (need ≥ {args.weeks+1} weekly points for init)")

    for t in tickers:
        t = t.strip()
        if _is_valid(t, args.weeks):
            valid_rows.append(t)
            continue

        # ננסה הצעות
        fixed = None
        for cand in _proposals(t):
            if _is_valid(cand, args.weeks):
                fixed = cand
                break

        if fixed:
            suggestions_rows.append({"original": t, "suggested": fixed})
            valid_rows.append(fixed)  # אפשר להוסיף כרצונך; לא נוגעים בקובץ המקורי כאן
        else:
            invalid_rows.append(t)

    # פלטים
    out_valid = str(settings.DATA_PROCESSED / "indices_valid.csv")
    out_invalid = str(settings.DATA_PROCESSED / "indices_invalid.csv")
    out_suggest = str(settings.DATA_PROCESSED / "indices_suggestions.csv")

    pd.DataFrame({"ticker": valid_rows}).to_csv(out_valid, index=False)
    pd.DataFrame({"ticker": invalid_rows}).to_csv(out_invalid, index=False)
    pd.DataFrame(suggestions_rows).to_csv(out_suggest, index=False)

    print(f"✅ valid:   {len(valid_rows)}   → {out_valid}")
    print(f"⚠️ invalid: {len(invalid_rows)} → {out_invalid}")
    print(f"💡 suggestions (mapped): {len(suggestions_rows)} → {out_suggest}")

    # הצעה: אם תרצה, כאן אפשר גם להפיק קובץ indices_list_valid.csv מלא (עם country/sector)
    # df[df['ticker'].isin(valid_rows)].to_csv(str(settings.DATA_PROCESSED / 'indices_list_valid.csv'), index=False)

    return 0

if __name__ == "__main__":
    raise SystemExit(main())

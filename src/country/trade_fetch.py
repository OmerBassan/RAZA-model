# src/country/trade_fetch.py
from __future__ import annotations
import os
import time
import logging
from typing import List, Dict, Any, Tuple
import requests
import pandas as pd

from src.config.settings import settings
from src.utils.exceptions import DataFetchError

logger = logging.getLogger(__name__)

API_BASE = "https://wits.worldbank.org/API/V1/SDMX/V21/datasource/tradestats-trade"

# אינדיקטורים
IND_IMPORT_SHARE = "MPRT-PRTNR-SHR"
IND_EXPORT_SHARE = "XPRT-PRTNR-SHR"
IND_IMPORT_VALUE = "MPRT-TRD-VL"
IND_EXPORT_VALUE = "XPRT-TRD-VL"

# ------------------------------------------------
# Utilities
# ------------------------------------------------
def _chunked(seq: List[str], size: int = 1) -> List[List[str]]:
    """
    Split a sequence into chunks of specified size.
    
    Args:
        seq: Sequence to chunk
        size: Maximum size of each chunk
        
    Returns:
        List of chunks, each containing at most `size` elements
    """
    return [seq[i:i+size] for i in range(0, len(seq), size)]


def _build_url(reporters: List[str], indicator: str, year: str = "ALL") -> str:
    """
    Construct the WITS API URL for a given reporter list, indicator, and year.
    
    Args:
        reporters: List of reporter ISO3 codes
        indicator: WITS indicator code
        year: Year string (default "ALL")
        
    Returns:
        Formatted API URL string
    """
    reps = ";".join(reporters)
    prod = "999999" if indicator.endswith("-PRTNR-SHR") else "Total"
    return f"{API_BASE}/reporter/{reps}/year/{year}/partner/ALL/product/{prod}/indicator/{indicator}?format=JSON"



def _fetch_indicator(reporters: List[str], indicator: str, year: str = "ALL") -> List[Dict[str, Any]]:
    out = []
    MAX_RETRIES = 2
    BASE_BACKOFF = 0.6  # שניות

    for chunk in _chunked(reporters):  # אצלך size=1 => מדינה-מדינה
        url = _build_url(chunk, indicator, year)
        attempts = 0
        while attempts < MAX_RETRIES:
            try:
                r = requests.get(url, timeout=40)
                r.raise_for_status()
                out.append(r.json())
                break  # הצלחה -> צא מהלולאת ריטריי
            except requests.exceptions.RequestException as e:
                attempts += 1
                status = getattr(getattr(e, "response", None), "status_code", None)
                # אם זה 404 דרך החריג (למקרה ש-raise_for_status זרק כבר)
                if status == 404:
                    logger.info(f"Skipping {chunk} for {indicator}: 404 Not Found (no data available)")
                    break
                if attempts >= MAX_RETRIES:
                    logger.warning(f"Failed {indicator} for {chunk} after {attempts} attempts: {e}")
                    break
                # ריטריי לשגיאות זמניות (timeouts/5xx/רשת)
                time.sleep(BASE_BACKOFF * attempts)
        # מרווח קטן בין בקשות (כדי לא להציף)
        time.sleep(0.25)

    return out


def _parse_sdmx_json(j: Dict[str, Any]) -> pd.DataFrame:
    """
    מפרק SDMX JSON של WITS ל-DataFrame שטוח.
    """
    try:
        data_series = j["dataSets"][0]["series"]
        dims = j["structure"]["dimensions"]["series"]
        obs_dims = j["structure"]["dimensions"]["observation"]

        # מיפויי ממדים (index -> id)
        dim_maps = []
        for dim in dims:
            values = {str(i): v["id"] for i, v in enumerate(dim["values"])}
            dim_maps.append((dim["id"], values))

        # מיפוי זמן (תצפית -> שנה)
        time_map = {}
        for od in obs_dims:
            if od["id"] == "TIME_PERIOD":
                time_map = {str(i): v["id"] for i, v in enumerate(od["values"])}

        recs = []
        for key, content in data_series.items():
            parts = key.split(":")
            meta = {}
            for (dim_id, values), val in zip(dim_maps, parts):
                meta[dim_id] = values.get(val, val)
            for obs_key, arr in content.get("observations", {}).items():
                time_period = time_map.get(obs_key, obs_key)
                val = arr[0] if isinstance(arr, (list, tuple)) and arr else None
                try:
                    recs.append({
                        "REPORTER_ISO3": meta.get("REPORTER"),
                        "PARTNER_ISO3": meta.get("PARTNER"),
                        "TIME_PERIOD": int(time_period) if str(time_period).isdigit() else time_period,
                        "OBS_VALUE": float(val) if val is not None else None,
                        "INDICATOR": meta.get("INDICATOR"),
                    })
                except Exception:
                    continue
        return pd.DataFrame.from_records(recs)
    except (KeyError, IndexError, TypeError) as e:
        logger.error(f"Failed to parse SDMX JSON structure: {e}")
        return pd.DataFrame()
    except Exception as e:
        logger.error(f"Unexpected error parsing SDMX JSON: {e}", exc_info=True)
        return pd.DataFrame()


def _fetch_to_df(reporters: List[str], indicator: str, year: str="ALL") -> pd.DataFrame:
    payloads = _fetch_indicator(reporters, indicator, year)
    dfs = [_parse_sdmx_json(j) for j in payloads if j]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def _pick_latest(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    idx = df.groupby(["REPORTER_ISO3","PARTNER_ISO3"])["TIME_PERIOD"].idxmax()
    return df.loc[idx].reset_index(drop=True)


def _valid_iso3_set(countries_features_csv: str) -> Tuple[set, pd.DataFrame]:
    ctry = pd.read_csv(countries_features_csv)
    iso_col = "iso3" if "iso3" in ctry.columns else ("ISO3" if "ISO3" in ctry.columns else None)
    if iso_col is None:
        raise KeyError("Missing iso3/ISO3 in countries features")
    valid = set(ctry[iso_col].astype(str).str.upper())
    return valid, ctry


def _augment_reverse_edges(edges: pd.DataFrame, valid_iso3: set) -> pd.DataFrame:
    """
    מייצר קשתות הפוכות A<-B על בסיס מה שכבר יש (ללא קריאות API):
    - מחליף source/target (REPORTER_ISO3 ↔ PARTNER_ISO3)
    - מחליף import/export (shares + values)
    - לא יוצר כפילות אם כבר קיימת הקשת ההפוכה
    """
    if edges.empty:
        return edges

    # הכנה לרוורס
    rev = edges.copy()

    # החלפת זהויות
    rev = rev.rename(columns={
        "REPORTER_ISO3": "tmp_src",
        "PARTNER_ISO3": "tmp_tgt"
    })
    rev["REPORTER_ISO3"] = rev["tmp_tgt"]
    rev["PARTNER_ISO3"] = rev["tmp_src"]
    rev.drop(columns=["tmp_src", "tmp_tgt"], inplace=True)

    # החלפת שדות import/export אם קיימים
    def _swap_cols(df: pd.DataFrame, a: str, b: str):
        if a in df.columns or b in df.columns:
            a_vals = df.get(a)
            b_vals = df.get(b)
            df[a] = b_vals
            df[b] = a_vals

    _swap_cols(rev, "import_share_pct", "export_share_pct")
    _swap_cols(rev, "import_value_thousand", "export_value_thousand")
    _swap_cols(rev, "import_value_usd", "export_value_usd")

    # נשים NaN לשדות שיוחשבו מחדש בהמשך
    for col in ["trade_total", "trade_balance", "gdp_to_import_ratio", "trade_intensity_index"]:
        if col in rev.columns:
            rev[col] = pd.NA

    # השאר רק קשתות בין מדינות חוקיות
    rev = rev[rev["REPORTER_ISO3"].astype(str).str.upper().isin(valid_iso3) &
              rev["PARTNER_ISO3"].astype(str).str.upper().isin(valid_iso3)]

    # אנטי-join: השאר רק רוורס שלא קיים במקור
    key_cols = ["REPORTER_ISO3", "PARTNER_ISO3", "TIME_PERIOD"]
    orig_keys = set(edges[key_cols].astype(str).apply(tuple, axis=1))
    rev = rev[~rev[key_cols].astype(str).apply(tuple, axis=1).isin(orig_keys)]

    # החזר מאוחד
    return pd.concat([edges, rev], ignore_index=True)


# ------------------------------------------------
# Main builder
# ------------------------------------------------
def build_trade_edges_csv(
    reporters_iso3: List[str],
    share_threshold: float = 3.0,
    year: str = "ALL",
    out_csv: str = "data/raw/bilateral_trade.csv",
    countries_features_csv: str = str(settings.COUNTRIES_FEATURES)
) -> str:

    # עבדו רק עם המדינות שבמאגר (ונרמול ל-UPPER)
    if share_threshold < 0:
        raise ValueError(f"Share threshold must be non-negative, got {share_threshold}")

    valid_iso3, ctry = _valid_iso3_set(countries_features_csv)
    reporters_iso3 = [c.upper() for c in reporters_iso3 if str(c).upper() in valid_iso3]
    if not reporters_iso3:
        raise ValueError("No valid reporters provided (not in countries_features)")

    # הורדה (עדיין partner=ALL, נסנן אזורים אחרי הפרסינג)
    imp_share = _pick_latest(_fetch_to_df(reporters_iso3, IND_IMPORT_SHARE, year))
    exp_share = _pick_latest(_fetch_to_df(reporters_iso3, IND_EXPORT_SHARE, year))
    imp_val   = _pick_latest(_fetch_to_df(reporters_iso3, IND_IMPORT_VALUE, year))
    exp_val   = _pick_latest(_fetch_to_df(reporters_iso3, IND_EXPORT_VALUE, year))

    # שמות נקיים
    if not imp_share.empty: imp_share = imp_share.rename(columns={"OBS_VALUE":"import_share_pct"})
    if not exp_share.empty: exp_share = exp_share.rename(columns={"OBS_VALUE":"export_share_pct"})
    if not imp_val.empty:   imp_val   = imp_val.rename(columns={"OBS_VALUE":"import_value_thousand"})
    if not exp_val.empty:   exp_val   = exp_val.rename(columns={"OBS_VALUE":"export_value_thousand"})

    # איחוד בסיסי
    dfs = [df.drop(columns=["INDICATOR"], errors="ignore")
           for df in [imp_share, exp_share, imp_val, exp_val] if not df.empty]
    if not dfs:
        logger.warning("⚠️ No trade data available after fetch; skipping file write.")
        # Create empty CSV if it doesn't exist? Or just return?
        # For now, just return as per original logic but logging instead.
        return out_csv

    base = dfs[0]
    for d in dfs[1:]:
        base = base.merge(d, on=["REPORTER_ISO3","PARTNER_ISO3","TIME_PERIOD"], how="outer")

    # סינון אזורים/עולם – השאר רק זוגות שניהם במדינות המאגר
    base["REPORTER_ISO3"] = base["REPORTER_ISO3"].astype(str).str.upper()
    base["PARTNER_ISO3"]  = base["PARTNER_ISO3"].astype(str).str.upper()
    base = base[base["REPORTER_ISO3"].isin(valid_iso3) & base["PARTNER_ISO3"].isin(valid_iso3)]

    # המרות לדולר (גם לשימוש רוורס בהמשך)
    base["import_value_usd"] = pd.to_numeric(base.get("import_value_thousand", 0), errors="coerce") * 1000
    base["export_value_usd"] = pd.to_numeric(base.get("export_value_thousand", 0), errors="coerce") * 1000

    # סינון לפי share threshold לפני רוורס
    cond = (pd.to_numeric(base.get("import_share_pct", 0), errors="coerce").fillna(0) >= share_threshold) | \
           (pd.to_numeric(base.get("export_share_pct", 0), errors="coerce").fillna(0) >= share_threshold)
    edges = base[cond].copy()

    # הסרת self-loops
    edges = edges[edges["REPORTER_ISO3"] != edges["PARTNER_ISO3"]]

    # ✅ יצירת קשתות הפוכות על בסיס הנתונים הקיימים (ללא API) ואז איחוד
    edges = _augment_reverse_edges(edges, valid_iso3=valid_iso3)

    # חישובי ערכים נוספים (אחרי רוורס)
    edges["trade_total"]   = edges["import_value_usd"].fillna(0) + edges["export_value_usd"].fillna(0)
    edges["trade_balance"] = edges["export_value_usd"].fillna(0) - edges["import_value_usd"].fillna(0)

    # gdp_to_import_ratio — מיפוי לפי ISO3
    try:
        iso_col = "iso3" if "iso3" in ctry.columns else "ISO3"
        gmap = dict(zip(
            ctry[iso_col].astype(str).str.upper(),
            pd.to_numeric(ctry["gdp_estimate"], errors="coerce").fillna(0.0)
        ))
        rep_iso3_upper = edges["REPORTER_ISO3"].astype(str).str.upper()
        gdp_rep = rep_iso3_upper.map(gmap).fillna(0.0)
        imp_val_usd = pd.to_numeric(edges.get("import_value_usd", 0.0), errors="coerce").fillna(0.0)
        edges["gdp_to_import_ratio"] = (gdp_rep / imp_val_usd.replace(0, pd.NA)).astype(float)
    except (KeyError, ValueError, ZeroDivisionError) as e:
        logger.warning(f"Failed to attach GDP ratios: {e}")
        edges["gdp_to_import_ratio"] = pd.NA
    except Exception as e:
        logger.error(f"Unexpected error computing GDP ratios: {e}", exc_info=True)
        edges["gdp_to_import_ratio"] = pd.NA

    # TII
    try:
        X_i = edges.groupby("REPORTER_ISO3")["export_value_usd"].transform("sum")
        M_j = edges.groupby("PARTNER_ISO3")["import_value_usd"].transform("sum")
        M_W = edges["import_value_usd"].sum()
        edges["trade_intensity_index"] = (
            (edges["export_value_usd"] / X_i) /
            (M_j / M_W).replace(0, pd.NA)
        ).astype(float)
        edges["trade_intensity_index"] = edges["trade_intensity_index"].fillna(0)
    except (ValueError, ZeroDivisionError) as e:
        logger.warning(f"Failed to compute Trade Intensity Index: {e}")
        edges["trade_intensity_index"] = 0.0
    except Exception as e:
        logger.error(f"Unexpected error computing TII: {e}", exc_info=True)
        edges["trade_intensity_index"] = 0.0

    # שינוי שמות לעקביות עם שאר הפייפליין
    edges = edges.rename(columns={"REPORTER_ISO3":"source","PARTNER_ISO3":"target"})

    out = edges[[
        "source","target","TIME_PERIOD",
        "import_share_pct","export_share_pct",
        "import_value_usd","export_value_usd",
        "trade_total","trade_balance","gdp_to_import_ratio",
        "trade_intensity_index"
    ]]

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out_csv


# ------------------------------------------------
# Test
# ------------------------------------------------
if __name__ == "__main__":
    print("=== Running trade_fetch test ===")
    # רק מדינות מהמאגר!
    iso3_list = ["USA","CHN","DEU"]
    path = build_trade_edges_csv(iso3_list, share_threshold=3.0, year="2022")
    print("✅ saved to:", path)
    if os.path.exists(path):
        print(pd.read_csv(path).head())
    print("=== End of trade_fetch test ===")

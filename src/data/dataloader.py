# src/data/dataloader.py
from __future__ import annotations
from typing import Dict, List, Any, Optional, Iterable, Tuple
import os
import logging
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

from src.config.settings import settings

logger = logging.getLogger(__name__)

# =========================================================
# Purpose:
# 1) Load existing processed files (no embedding calculation here).
# 2) Perform consistent JOINS:
#    - index_embeddings <-> weekly_returns (by ticker)
#    - + country_embeddings <-> (by country name, fallback to iso3)
# 3) Return DataLoader with:
#    X = [idx_emb || cty_emb], y = week_{horizon}, meta = {ticker,country,sector,iso2,iso3}
# =========================================================


# ----------------------------
# Simple Fusion Dataset
# ----------------------------
class FusionDataset(Dataset):
    """
    Holds:
    - X: tuple(z_index, z_country)
         z_index: (N, d_idx)
         z_country: (N, d_cty)
    - y: Targets (N,)
    - meta: Dictionary of lists length N: {'ticker','country','sector','iso2','iso3'}
    """
    def __init__(self, X: Tuple[torch.Tensor, torch.Tensor], y: torch.Tensor, meta: Dict[str, List[Any]], return_meta: bool = True):
        self.z_index, self.z_country = X
        assert len(self.z_index) == len(self.z_country) == len(y)
        self.y, self.meta = y, meta
        self.return_meta = return_meta

    def __len__(self) -> int:
        return self.z_index.shape[0]

    def __getitem__(self, idx: int) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, Dict[str, Any]]:
        # Returns ((z_idx, z_cty), y, meta)
        x_item = (self.z_index[idx], self.z_country[idx])
        if self.return_meta:
            m = {k: v[idx] for k, v in self.meta.items()}
            return x_item, self.y[idx], m
        return x_item, self.y[idx], {}


# ----------------------------
# Helper: Load Tables
# ----------------------------
def _normalize_country_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Ensures: country=Name; iso2/iso3 are upper case if present."""
    if "country" in df.columns:
        df["country"] = df["country"].astype(str).str.strip()
    
    # Normalize aliases
    ren = {}
    if "ISO2" in df.columns and "iso2" not in df.columns:
        ren["ISO2"] = "iso2"
    if "ISO3" in df.columns and "iso3" not in df.columns:
        ren["ISO3"] = "iso3"
    if ren:
        df = df.rename(columns=ren)
    
    for c in ("iso2", "iso3"):
        if c in df.columns:
            df[c] = df[c].astype(str).str.upper().str.strip()
    return df


@lru_cache(maxsize=1)
def _read_weekly_returns() -> pd.DataFrame:
    """
    Reads weekly_returns.csv.
    Required columns: 'ticker','country','sector', week_1..week_N
    Aux columns (if present): iso2, iso3.
    If ISO codes missing, fills from Countries Features by 'country'.
    """
    path = settings.WEEKLY_RETURNS_RAW
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    
    df = pd.read_csv(path)
    df = _normalize_country_ids(df)

    need = {"ticker", "country", "sector"}
    if not need.issubset(df.columns):
        raise ValueError(f"{path} must include {need}")

    # Fill iso2/iso3 if missing
    if ("iso2" not in df.columns) or ("iso3" not in df.columns) or df["iso2"].isna().any() or df["iso3"].isna().any():
        ctry_path = settings.COUNTRIES_FEATURES
        if ctry_path.exists():
            ctry = pd.read_csv(ctry_path)
            ctry = _normalize_country_ids(ctry)
            if {"country", "iso2", "iso3"}.issubset(ctry.columns):
                 df = df.merge(ctry[["country", "iso2", "iso3"]], on="country", how="left", suffixes=("", "_ctry"))
                 # Coalesce
                 if "iso2_ctry" in df.columns:
                     if "iso2" not in df.columns: df["iso2"] = df["iso2_ctry"]
                     else: df["iso2"] = df["iso2"].fillna(df["iso2_ctry"])
                 if "iso3_ctry" in df.columns:
                     if "iso3" not in df.columns: df["iso3"] = df["iso3_ctry"]
                     else: df["iso3"] = df["iso3"].fillna(df["iso3_ctry"])
                 df = df.drop(columns=[c for c in ["iso2_ctry", "iso3_ctry"] if c in df.columns])

    # Ensure week columns exist
    weeks = settings.INDEX_HISTORY_WEEKS
    week_cols = [f"week_{i}" for i in range(1, weeks + 1)]
    for c in week_cols:
        if c not in df.columns:
            df[c] = np.nan

    cols = ["ticker", "country", "sector"] + [c for c in ["iso2", "iso3"] if c in df.columns] + week_cols
    return df[cols].copy()


@lru_cache(maxsize=1)
def _read_index_embeddings() -> pd.DataFrame:
    """
    Reads indices_embeddings.csv.
    Columns: 'ticker','country','sector','num_emb_*'
    Prefixes 'num_emb_*' with 'idx_' to avoid collision.
    """
    path = settings.INDICES_PROCESSED
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    
    df = pd.read_csv(path)
    df = _normalize_country_ids(df)
    need = {"ticker", "country"}
    if not need.issubset(df.columns):
        raise ValueError(f"{path} must include {need}")

    emb_cols = [c for c in df.columns if c.startswith("num_emb_")]
    df = df.rename(columns={c: f"idx_{c}" for c in emb_cols})
    
    keep = ["ticker", "country"] + (["sector"] if "sector" in df.columns else []) + [f"idx_{c}" for c in emb_cols]
    return df[keep].copy()


@lru_cache(maxsize=1)
def _read_country_embeddings(path_override: Optional[str] = None) -> pd.DataFrame:
    """
    Reads country_embeddings.csv (from CountryGNN).
    Columns: 'country','iso3','num_emb_*'
    Prefixes 'num_emb_*' with 'cty_'.
    """
    path = path_override if path_override else settings.COUNTRY_PROCESSED / "country_embeddings.csv"
    # Fallback to direct file if COUNTRY_PROCESSED is a dir, or maybe settings has specific file path
    # Actually settings.COUNTRY_PROCESSED is likely a dir? Let's check settings again. 
    # Settings say: COUNTRY_PROCESSED: Path = DATA_PROCESSED / "country_embeddings" (likely a dir)
    # But wait, logic in code says `os.path.join(DATA_PROCESSED, "country_embeddings.csv")` usually.
    # In settings, COUNTRY_PROCESSED might be the file path if I defined it so?
    # Checking settings: COUNTRY_PROCESSED = DATA_PROCESSED / "country_embeddings"
    # It seems to be a directory in my mind or file? Let's assume file or directory logic needs check.
    # In legacy code it was `DATA_PROCESSED / "country_embeddings.csv"`.
    # I'll rely on the path being a file or handle directory case.
    
    p = settings.DATA_PROCESSED / "country_embeddings.csv"
    if path_override:
        p = settings.PROJECT_ROOT / path_override # if absolute or relative handling needed
        if not os.path.exists(p):
             p = path_override # Try as absolute

    if not os.path.exists(p):
        # Retry with what settings has defined if different
        if settings.COUNTRY_PROCESSED.suffix == '.csv':
            p = settings.COUNTRY_PROCESSED
    
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing file: {p}")

    df = pd.read_csv(p)
    df = _normalize_country_ids(df)
    if "country" not in df.columns:
        raise ValueError(f"{p} must include 'country'")
    
    emb_cols = [c for c in df.columns if c.startswith("num_emb_")]
    df = df.rename(columns={c: f"cty_{c}" for c in emb_cols})
    keep = ["country"] + (["iso3"] if "iso3" in df.columns else []) + [f"cty_{c}" for c in emb_cols]
    return df[keep].copy()


# ----------------------------
# JOINS
# ----------------------------
def _merge_for_fusion(
    returns_df: pd.DataFrame,
    idx_emb_df: pd.DataFrame,
    cty_emb_df: pd.DataFrame,
    debug_save: Optional[str] = None,
) -> pd.DataFrame:
    """
    Join A: idx_emb <-> returns (inner on ticker)
    Join B: + cty_emb (left on country)
    """
    # A: Merge Index Embeddings with Returns
    base_cols = ["ticker", "country", "sector"]
    if "sector" not in idx_emb_df.columns and "sector" in returns_df.columns:
        idx_emb_df = idx_emb_df.merge(returns_df[["ticker", "sector"]].drop_duplicates(), on="ticker", how="left")

    merged = idx_emb_df.merge(
        returns_df,
        on="ticker",
        how="inner",
        suffixes=("_idx", "_ret"),
    )

    # Unify country, sector: prefer from returns
    if "country_ret" in merged.columns and "country_idx" in merged.columns:
        merged["country"] = merged["country_ret"].where(merged["country_ret"].notna(), merged["country_idx"])
    elif "country_ret" in merged.columns:
        merged["country"] = merged["country_ret"]
    elif "country_idx" in merged.columns:
        merged["country"] = merged["country_idx"]

    if "sector_ret" in merged.columns and "sector_idx" in merged.columns:
        merged["sector"] = merged["sector_ret"].where(merged["sector_ret"].notna(), merged["sector_idx"])
    elif "sector_ret" in merged.columns:
        merged["sector"] = merged["sector_ret"]
    elif "sector_idx" in merged.columns:
        merged["sector"] = merged["sector_idx"]

    # Clean aux columns
    drop_aux = [c for c in merged.columns if c.endswith("_idx") or c.endswith("_ret")]
    # Keep embeddings and weeks
    keep_prefixes = ("idx_num_emb_", "week_")
    drop_aux = [c for c in drop_aux if not any(c.startswith(p) for p in keep_prefixes)]
    merged.drop(columns=drop_aux, inplace=True, errors="ignore")

    # B: Merge Country Embeddings
    out = merged.merge(cty_emb_df, on="country", how="left")

    # Backup: try join on iso3 if country join failed (all NaNs in cty embeddings)
    cty_cols_check = [c for c in out.columns if c.startswith("cty_num_emb_")]
    if (not cty_cols_check or out[cty_cols_check].isna().all(axis=None)) and "iso3" in out.columns and "iso3" in cty_emb_df.columns:
        out = out.drop(columns=cty_cols_check, errors="ignore")
        out = out.merge(cty_emb_df.rename(columns={"iso3": "_iso3_cty"}), left_on="iso3", right_on="_iso3_cty", how="left")
        out.drop(columns=["_iso3_cty"], inplace=True, errors="ignore")

    # Debug save
    if debug_save:
        os.makedirs(os.path.dirname(debug_save), exist_ok=True)
        out.to_csv(debug_save, index=False)

    return out


# ----------------------------
# Build Dataset/Dataloader
# ----------------------------
def build_fusion_dataset(
    target_horizon: Optional[int] = None,
    debug_save_merged_csv: Optional[str] = None,
    country_embeddings_path: Optional[str] = None,
) -> FusionDataset:
    """
    Reads files, merges, returns FusionDataset.
    """
    ret_df = _read_weekly_returns()
    idx_df = _read_index_embeddings()
    cty_df = _read_country_embeddings(country_embeddings_path)

    merged = _merge_for_fusion(
        returns_df=ret_df,
        idx_emb_df=idx_df,
        cty_emb_df=cty_df,
        debug_save=debug_save_merged_csv,
    )

    # Target: week_{horizon}
    horizon = int(target_horizon or settings.INDEX_TARGET_HORIZON)
    target_col = f"week_{horizon}"
    if target_col not in merged.columns:
        raise ValueError(f"Target column '{target_col}' not found. Available: {[c for c in merged.columns if c.startswith('week_')]}")

    # Input features
    idx_cols = [c for c in merged.columns if c.startswith("idx_num_emb_")]
    cty_cols = [c for c in merged.columns if c.startswith("cty_num_emb_")]

    if not idx_cols:
        raise ValueError("No index embedding columns (idx_num_emb_*) found in merged frame.")
    if not cty_cols:
        logger.warning("Missing country embeddings — using zero vector as placeholder.")
        merged["cty_num_emb_1"] = 0.0
        cty_cols = ["cty_num_emb_1"]

    # Build Tensors
    z_idx_np = merged[idx_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    z_cty_np = merged[cty_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    y_vec = merged[target_col].apply(pd.to_numeric, errors="coerce").fillna(0.0).values

    z_index = torch.tensor(z_idx_np, dtype=torch.float)
    z_country = torch.tensor(z_cty_np, dtype=torch.float)
    y = torch.tensor(y_vec, dtype=torch.float)

    meta_cols = ["ticker", "country", "sector"]
    for add in ("iso2", "iso3"):
        if add in merged.columns:
            meta_cols.append(add)

    meta = {c: merged[c].tolist() for c in meta_cols}
    return FusionDataset(X=(z_index, z_country), y=y, meta=meta, return_meta=True)


def make_fusion_dataloader(
    batch_size: int = settings.TRAIN_BATCH_SIZE,
    shuffle: bool = True,
    sampler: Optional[Sampler[int]] = None,
    target_horizon: Optional[int] = None,
    debug_save_merged_csv: Optional[str] = None,
    country_embeddings_path: Optional[str] = None,
) -> DataLoader:
    """
    Creates metrics-ready DataLoader.
    """
    ds = build_fusion_dataset(
        target_horizon=target_horizon,
        debug_save_merged_csv=debug_save_merged_csv,
        country_embeddings_path=country_embeddings_path,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(sampler is None and shuffle),
        sampler=sampler,
        num_workers=settings.TRAIN_NUM_WORKERS,
        drop_last=False,
        pin_memory=False,
    )


# ----------------------------
# Subsetting
# ----------------------------
def build_subset_indices(
    meta: Dict[str, List[Any]],
    tickers: Optional[Iterable[str]] = None,
    countries: Optional[Iterable[str]] = None,
    sectors: Optional[Iterable[str]] = None,
    mask: Optional[List[bool]] = None,
) -> List[int]:
    """
    Builds index list for Subset/Sampler.
    """
    N = len(meta["ticker"])
    idxs = list(range(N))
    if tickers:
        allow = set(tickers)
        idxs = [i for i in idxs if meta["ticker"][i] in allow]
    if countries:
        allow = set(countries)
        idxs = [i for i in idxs if meta["country"][i] in allow]
    if sectors:
        allow = set(sectors)
        idxs = [i for i in idxs if meta["sector"][i] in allow]
    if mask is not None:
        idxs = [i for i in idxs if mask[i]]
    return idxs


# ----------------------------
# Main Test
# ----------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("=== dataloader fusion check ===")
    try:
        from src.config.settings import settings
        logger.info(f"Using returns: {settings.WEEKLY_RETURNS_RAW}")
        
        # Check if files exist to avoid crash
        if not settings.WEEKLY_RETURNS_RAW.exists():
             logger.warning("WEEKLY_RETURNS_RAW not found, skipping.")
             exit(0)

        loader = make_fusion_dataloader(
            batch_size=8,
            shuffle=False,
            target_horizon=None,
            debug_save_merged_csv=None,
        )
        batch = next(iter(loader))
        X, y, meta = batch
        # X is tuple (z_idx, z_cty)
        logger.info(f"X[0] shape: {X[0].shape}, X[1] shape: {X[1].shape}")
        logger.info(f"y shape: {y.shape}")
        logger.info(f"meta keys: {list(meta.keys())}")
        logger.info("✅ dataloader is ready for Fusion.")
    except Exception as e:
        logger.error(f"❌ dataloader test failed: {e}")

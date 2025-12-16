"""
בדיקות אינטגרציה לצינור RAZA Model
-----------------------------------
בודק שהקבצים המעובדים קיימים, עקביים ותקינים:
- מדינות, מדדים, וקשתות גרף
- אין NaN/inf
- אין self loops
- התאמה בין ISO3 ב-edges למדינות
- התאמה בין X ו-y ב-FusionDataset
"""

import os
import pandas as pd
import numpy as np
import torch

from config.paths import (
    DATA_PROCESSED,
    COUNTRY_PROCESSED,
    INDICES_PROCESSED,
)
from src.data.dataloader import build_fusion_dataset


def check_file_exists(path: str, desc: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Missing {desc} file: {path}")
    print(f"✅ {desc} file found: {path}")


def check_no_nan_inf(df: pd.DataFrame, desc: str):
    if df.isna().any().any():
        raise ValueError(f"❌ {desc} contains NaN values")
    if np.isinf(df.select_dtypes(include=[np.number])).any().any():
        raise ValueError(f"❌ {desc} contains ±inf values")
    print(f"✅ {desc} numeric values clean (no NaN/inf)")


def check_country_edges_integrity():
    edges_path = os.path.join(DATA_PROCESSED, "country_edges.csv")
    check_file_exists(edges_path, "country_edges")

    edges = pd.read_csv(edges_path)
    # columns expected: source, target, ...
    if "source" not in edges.columns or "target" not in edges.columns:
        raise ValueError("❌ country_edges missing 'source' or 'target' columns")

    # self loops
    self_loops = edges[edges["source"] == edges["target"]]
    if len(self_loops) > 0:
        raise ValueError(f"❌ found {len(self_loops)} self-loops in edges")

    # duplicates
    dups = edges.duplicated(subset=["source", "target"]).sum()
    if dups > 0:
        raise ValueError(f"❌ found {dups} duplicate edges")

    print(f"✅ country_edges OK — {len(edges)} edges, no self-loops or duplicates")
    return edges


def check_iso3_consistency(edges: pd.DataFrame):
    countries_path = os.path.join(DATA_PROCESSED, "countries_features.csv")
    check_file_exists(countries_path, "countries_features")

    countries = pd.read_csv(countries_path)
    if "iso3" not in countries.columns:
        raise ValueError("❌ countries_features missing iso3 column")

    valid_iso3 = set(countries["iso3"].unique())
    missing_src = [x for x in edges["source"].unique() if x not in valid_iso3]
    missing_tgt = [x for x in edges["target"].unique() if x not in valid_iso3]

    if missing_src or missing_tgt:
        raise ValueError(f"❌ edges contain unknown ISO3 codes: {set(missing_src + missing_tgt)}")

    print(f"✅ ISO3 consistency check passed — all edge nodes exist in countries_features")


def check_embeddings_files():
    cty_emb = os.path.join(DATA_PROCESSED, "country_embeddings.csv")
    idx_emb = os.path.join(DATA_PROCESSED, "indices_embeddings.csv")

    check_file_exists(cty_emb, "country_embeddings")
    check_file_exists(idx_emb, "indices_embeddings")

    df_c = pd.read_csv(cty_emb)
    df_i = pd.read_csv(idx_emb)

    check_no_nan_inf(df_c, "country_embeddings")
    check_no_nan_inf(df_i, "indices_embeddings")

    print(f"✅ embeddings files OK — {len(df_c)} countries, {len(df_i)} indices")


def check_fusion_dataset_shapes():
    ds = build_fusion_dataset()
    n_x, n_y = ds.X.shape[0], ds.y.shape[0]
    if n_x != n_y:
        raise ValueError(f"❌ X and y length mismatch: {n_x} vs {n_y}")
    print(f"✅ FusionDataset shapes OK — X:{ds.X.shape}, y:{ds.y.shape}")


def run_all_checks():
    print("🔍 Running RAZA integration checks...\n")

    # --- 1. קבצים בסיסיים ---
    check_file_exists(os.path.join(DATA_PROCESSED, "countries_features.csv"), "countries_features")
    check_file_exists(os.path.join(DATA_PROCESSED, "indices_embeddings.csv"), "indices_embeddings")
    check_file_exists(os.path.join(DATA_PROCESSED, "country_edges.csv"), "country_edges")

    # --- 2. גרף מדינות ---
    edges = check_country_edges_integrity()
    check_iso3_consistency(edges)

    # --- 3. אמבדינגים ---
    check_embeddings_files()

    # --- 4. דאטהסט מאוחד ---
    check_fusion_dataset_shapes()

    print("\n🎯 All integration checks passed successfully!")


if __name__ == "__main__":
    run_all_checks()

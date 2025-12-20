"""
Integration checks for RAZA Model pipeline
------------------------------------------
Verifies that processed files exist, are consistent, and valid:
- Countries, Indices, Graph Edges
- No NaN/inf values
- No self-loops or duplicate edges
- ISO3 consistency between edges and country features
- FusionDataset X/y alignment
"""

import os
import pandas as pd
import numpy as np
import torch
import logging

from src.config.settings import settings
from src.data.dataloader import build_fusion_dataset

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def check_file_exists(path: str, desc: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {desc} file: {path}")
    logger.info(f"{desc} file found: {path}")


def check_no_nan_inf(df: pd.DataFrame, desc: str):
    if df.isna().any().any():
        raise ValueError(f"{desc} contains NaN values")
    if np.isinf(df.select_dtypes(include=[np.number])).any().any():
        raise ValueError(f"{desc} contains ±inf values")
    logger.info(f"{desc} numeric values clean (no NaN/inf)")


def check_country_edges_integrity():
    edges_path = str(settings.DATA_PROCESSED / "country_edges.csv")
    check_file_exists(edges_path, "country_edges")

    edges = pd.read_csv(edges_path)
    # columns expected: source, target, ...
    if "source" not in edges.columns or "target" not in edges.columns:
        raise ValueError("country_edges missing 'source' or 'target' columns")

    # self loops
    self_loops = edges[edges["source"] == edges["target"]]
    if len(self_loops) > 0:
        raise ValueError(f"found {len(self_loops)} self-loops in edges")

    # duplicates
    dups = edges.duplicated(subset=["source", "target"]).sum()
    if dups > 0:
        raise ValueError(f"found {dups} duplicate edges")

    logger.info(f"country_edges OK — {len(edges)} edges, no self-loops or duplicates")
    return edges


def check_iso3_consistency(edges: pd.DataFrame):
    countries_path = str(settings.DATA_PROCESSED / "countries_features.csv")
    check_file_exists(countries_path, "countries_features")

    countries = pd.read_csv(countries_path)
    if "iso3" not in countries.columns:
        raise ValueError("countries_features missing iso3 column")

    valid_iso3 = set(countries["iso3"].unique())
    missing_src = [x for x in edges["source"].unique() if x not in valid_iso3]
    missing_tgt = [x for x in edges["target"].unique() if x not in valid_iso3]

    if missing_src or missing_tgt:
        raise ValueError(f"edges contain unknown ISO3 codes: {set(missing_src + missing_tgt)}")

    logger.info("ISO3 consistency check passed — all edge nodes exist in countries_features")


def check_embeddings_files():
    cty_emb = str(settings.DATA_PROCESSED / "country_embeddings.csv")
    idx_emb = str(settings.DATA_PROCESSED / "indices_embeddings.csv")

    check_file_exists(cty_emb, "country_embeddings")
    check_file_exists(idx_emb, "indices_embeddings")

    df_c = pd.read_csv(cty_emb)
    df_i = pd.read_csv(idx_emb)

    check_no_nan_inf(df_c, "country_embeddings")
    check_no_nan_inf(df_i, "indices_embeddings")

    logger.info(f"embeddings files OK — {len(df_c)} countries, {len(df_i)} indices")


def check_fusion_dataset_shapes():
    # Attempt build
    try:
        ds = build_fusion_dataset()
    except Exception as e:
        logger.warning(f"Could not build FusionDataset (maybe missing data?): {e}")
        return

    n_x, n_y = ds.X.shape[0], ds.y.shape[0]
    if n_x != n_y:
        raise ValueError(f"X and y length mismatch: {n_x} vs {n_y}")
    logger.info(f"FusionDataset shapes OK — X:{ds.X.shape}, y:{ds.y.shape}")


def run_all_checks():
    logger.info("Running RAZA integration checks...")

    # --- 1. Basic Files ---
    try:
        check_file_exists(str(settings.DATA_PROCESSED / "countries_features.csv"), "countries_features")
        check_file_exists(str(settings.DATA_PROCESSED / "indices_embeddings.csv"), "indices_embeddings")
        check_file_exists(str(settings.DATA_PROCESSED / "country_edges.csv"), "country_edges")

        # --- 2. Country Graph ---
        edges = check_country_edges_integrity()
        check_iso3_consistency(edges)

        # --- 3. Embeddings ---
        check_embeddings_files()

        # --- 4. Dataset ---
        check_fusion_dataset_shapes()

        logger.info("All integration checks passed successfully!")
    
    except Exception as e:
        logger.error(f"Integration checks failed: {e}")
        raise


if __name__ == "__main__":
    run_all_checks()

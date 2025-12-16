import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import logging
from torch_geometric.data import Data

from src.utils.gower import (
    compute_weighted_gower_by_columns,
    attach_gower_similarity_to_edges,
    _pairwise_shared_orgs,
)
from src.config.settings import settings
from src.country.geo_groups import GEO_GROUPS

logger = logging.getLogger(__name__)

# -----------------------------
# Build Edges from Country Table
# -----------------------------
def build_edges(countries_df: pd.DataFrame) -> pd.DataFrame:
    if "iso3" not in countries_df.columns:
        raise ValueError("Missing 'iso3' column in countries_df")
    names = countries_df["iso3"].astype(str).str.upper().tolist()

    src, tgt = [], []
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            src.append(names[i])
            tgt.append(names[j])

    return pd.DataFrame({"source": src, "target": tgt})


def save_edges(edges_df: pd.DataFrame, output_path) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    edges_df.to_csv(output_path, index=False)


# -----------------------------
# PyG Node Features
# -----------------------------
def build_node_features(countries_df: pd.DataFrame) -> pd.DataFrame:
    node_features = countries_df.filter(regex=r"^num_pca_").copy()
    if "importance_score" in countries_df.columns:
        node_features["importance_score"] = countries_df["importance_score"]
    return node_features


def _attach_fx_to_edges(edges_df: pd.DataFrame, countries_df: pd.DataFrame) -> pd.DataFrame:
    """
    fx_rate = fx_src_usd / fx_tgt_usd
    fx_change_pct = fx_change_src - fx_change_tgt
    """
    fx_map = countries_df.set_index("iso3")[["fx_usd", "fx_30d_change_pct"]].to_dict("index")

    fx_rates, fx_changes = [], []
    for s, t in zip(edges_df["source"], edges_df["target"]):
        src_info = fx_map.get(s, {"fx_usd": 0.0, "fx_30d_change_pct": 0.0})
        tgt_info = fx_map.get(t, {"fx_usd": 0.0, "fx_30d_change_pct": 0.0})
        fx_src, fx_tgt = src_info.get("fx_usd", 0.0), tgt_info.get("fx_usd", 0.0)
        fx_rate = (fx_src / fx_tgt) if (fx_src and fx_tgt) else 0.0
        fx_changes.append(src_info.get("fx_30d_change_pct", 0.0) - tgt_info.get("fx_30d_change_pct", 0.0))
        fx_rates.append(fx_rate)

    edges_df = edges_df.copy()
    edges_df["fx_rate"] = fx_rates
    edges_df["fx_change_pct"] = fx_changes
    return edges_df


# -----------------------------
# Full PyG Graph
# -----------------------------
def run_country_graph_pipeline(
    countries_path=None,
    country_edges_path=None,
    feature_weights: nn.ParameterDict | dict | None = None,
    force_rebuild_edges: bool = False,
    persist_edges: bool = True,
    trade_tii_min: float = 0.2,
) -> Data:
    """
    Pipeline to build country graph:
    1) Load features.
    2) Build/Load edges.
    3) Calculate Gower & attach to edges (if weights provided).
    4) Merge trade data, normalize, filter by TII, calculate trade_strength.
    5) Organization similarity (Jaccard).
    6) FX.
    7) Return torch_geometric.data.Data.
    """
    countries_path = countries_path or settings.COUNTRIES_FEATURES
    country_edges_path = country_edges_path or settings.COUNTRY_EDGES
    
    if not countries_path.exists():
        raise FileNotFoundError(f"Countries features file not found: {countries_path}")
    countries_df = pd.read_csv(countries_path)

    # ✅ country is human name, iso3 is normalized unique ID
    if "iso3" not in countries_df.columns:
        raise ValueError("Missing iso3 column in countries_df")
    countries_df["iso3"] = countries_df["iso3"].astype(str).str.upper()

    # --- Edges ---
    edges_df = build_edges(countries_df)

    # --- Gower similarity ---
    if feature_weights is not None:
        S = compute_weighted_gower_by_columns(countries_df, feature_weights)
        edges_df = attach_gower_similarity_to_edges(edges_df, countries_df, S)

    # --- Trade Data ---
    trade_raw_path = settings.TRADE_RAW
    if trade_raw_path.exists():
        try:
            trade_df = pd.read_csv(trade_raw_path)

            # Keep only ISO3; normalize source/target
            edges_df["source"] = edges_df["source"].astype(str).str.upper()
            edges_df["target"] = edges_df["target"].astype(str).str.upper()
            trade_df["source"] = trade_df["source"].astype(str).str.upper()
            trade_df["target"] = trade_df["target"].astype(str).str.upper()

            edges_df = edges_df.merge(trade_df, on=["source", "target"], how="left", suffixes=("", "_trade"))

            # Normalize & Enrich
            if "import_share_pct" in edges_df.columns:
                edges_df["import_share_frac"] = pd.to_numeric(edges_df["import_share_pct"], errors="coerce") / 100.0
            if "export_share_pct" in edges_df.columns:
                edges_df["export_share_frac"] = pd.to_numeric(edges_df["export_share_pct"], errors="coerce") / 100.0

            for col in ["import_value_usd", "export_value_usd", "trade_total", "trade_balance"]:
                if col in edges_df.columns:
                    edges_df[col] = pd.to_numeric(edges_df[col], errors="coerce").fillna(0.0)
            edges_df["trade_total_log1p"] = np.log1p(edges_df.get("trade_total", 0.0))
            edges_df["trade_balance_log1p"] = np.log1p(np.abs(edges_df.get("trade_balance", 0.0))) * np.sign(edges_df.get("trade_balance", 0.0))

            if "trade_intensity_index" in edges_df.columns:
                edges_df["trade_intensity_index"] = pd.to_numeric(edges_df["trade_intensity_index"], errors="coerce").fillna(0.0)
                edges_df = edges_df[edges_df["trade_intensity_index"] >= float(trade_tii_min)].copy()

            edges_df["trade_strength"] = edges_df["trade_total_log1p"] * edges_df.get("trade_intensity_index", 0.0)

        except Exception as e:
            logger.warning(f"Failed to merge/enrich trade data: {e}")

    # --- Org Similarity ---
    try:
        # org_jaccard based on country names (for now)
        country_order = countries_df["country"].astype(str).str.upper().tolist()
        org_sim = _pairwise_shared_orgs(GEO_GROUPS, country_order)
        country_to_idx = {c: i for i, c in enumerate(country_order)}

        iso3_to_country = dict(zip(
            countries_df["iso3"].astype(str).str.upper(),
            countries_df["country"].astype(str).str.upper()
        ))

        def _org_score(s_iso3, t_iso3):
            s_name = iso3_to_country.get(s_iso3)
            t_name = iso3_to_country.get(t_iso3)
            if s_name is None or t_name is None:
                return 0.0
            si = country_to_idx.get(s_name)
            ti = country_to_idx.get(t_name)
            if si is None or ti is None:
                return 0.0
            return float(org_sim[si, ti])

        edges_df["org_jaccard"] = [ _org_score(s, t) for s, t in zip(edges_df["source"], edges_df["target"]) ]

    except Exception as e:
        logger.warning(f"Failed to compute org_jaccard: {e}")
        edges_df["org_jaccard"] = 0.0

    # --- Placeholders ---
    for col in ["fx_corr", "geo_distance", "diplomatic_score"]:
        if col not in edges_df.columns:
            edges_df[col] = 0.0

    # --- FX ---
    try:
        edges_df = _attach_fx_to_edges(edges_df, countries_df)
    except Exception as e:
        logger.warning(f"Failed to compute FX: {e}")
        edges_df["fx_rate"] = 0.0
        edges_df["fx_change_pct"] = 0.0

    # --- Save Edges ---
    if persist_edges:
        save_edges(edges_df, country_edges_path)

    # --- Node Features ---
    node_features = build_node_features(countries_df)
    x = torch.tensor(node_features.values, dtype=torch.float)

    # --- Edge Index + Edge Attr ---
    iso3_to_idx = {c: i for i, c in enumerate(countries_df["iso3"])}
    src = edges_df["source"].map(iso3_to_idx).to_numpy()
    tgt = edges_df["target"].map(iso3_to_idx).to_numpy()
    edge_index = torch.from_numpy(np.vstack([src, tgt])).long()

    edge_numeric = edges_df.drop(columns=["source", "target"]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    edge_attr = torch.tensor(edge_numeric.values, dtype=torch.float) if not edge_numeric.empty \
        else torch.empty((edge_index.shape[1], 0), dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    logger.info(f"Graph built: nodes={data.num_nodes}, edges={data.num_edges}, edge_attr_dim={edge_attr.shape[1]}")
    return data


# -----------------------------
# TEST MAIN
# -----------------------------
if __name__ == "__main__":
    from src.utils.feature_weights import FeatureWeights
    logging.basicConfig(level=logging.INFO)

    print("=== Running trade_graph test ===")
    countries_file = settings.COUNTRIES_FEATURES
    if not countries_file.exists():
        print("Countries file missing, run country_features pipeline first.")
        exit(1)
        
    df = pd.read_csv(countries_file)
    feature_names = [c for c in df.columns if c.startswith("num_pca_")] + ["importance_score", "organizations"]
    fw = FeatureWeights(feature_names, init_val=1.0)

    data = run_country_graph_pipeline(
        countries_path=countries_file,
        country_edges_path=settings.COUNTRY_EDGES,
        feature_weights=fw(),
        force_rebuild_edges=True,
        persist_edges=True,
        trade_tii_min=0.5,
    )

    print("\n--- Graph summary ---")
    print(f"Nodes: {data.num_nodes}")
    print(f"Edges: {data.num_edges}")
    print(f"Node feature dim: {data.x.shape[1]}")
    print(f"Edge attr dim: {data.edge_attr.shape[1]}")
    print("\n=== End of test ===")

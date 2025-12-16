import numpy as np
import pandas as pd
import torch.nn as nn
from src.country.geo_groups import GEO_GROUPS as org_series
from src.config.settings import settings

# ------------------------------------------------
# Numeric Similarity (Cosine-like)
# ------------------------------------------------
def _pairwise_numeric_similarity(x: np.ndarray) -> np.ndarray:
    x = pd.to_numeric(pd.Series(x), errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    N = x.shape[0]
    rng = float(x.max() - x.min())
    if rng <= 1e-12:
        return np.ones((N, N), dtype=np.float32)
    D = np.abs(x[:, None] - x[None, :]) / rng  # ∈ [0,1]
    return (1.0 - D).astype(np.float32)        # ∈ [0,1]

# ------------------------------------------------
# Categorical Similarity
# ------------------------------------------------
def _pairwise_categorical_similarity(df: pd.DataFrame, col: str) -> np.ndarray:
    vals = df[col].astype(str).fillna("__NA__").values
    return (vals[:, None] == vals[None, :]).astype(np.float32)

# ------------------------------------------------
# Organizations – Shared Membership (Jaccard)
# ------------------------------------------------
def _pairwise_shared_orgs(org_series: dict, country_order: list[str]) -> np.ndarray:
    # Normalize names (lower; no ISO3)
    org_sets = {org: {c.strip().lower() for c in members}
                for org, members in org_series.items()}
    order_norm = [c.strip().lower() for c in country_order]

    # Binary membership matrix (N×K)
    all_orgs = list(org_sets.keys())
    A = np.array([[1 if cn in org_sets[org] else 0 for org in all_orgs]
                  for cn in order_norm], dtype=np.uint8)

    # Jaccard: intersection / union
    inter = A @ A.T
    row_sums = A.sum(axis=1, keepdims=True)
    union = row_sums + row_sums.T - inter
    union = np.clip(union, 1, None)
    sims = inter / union
    return sims.astype(np.float32)

# ------------------------------------------------
# Main Function
# ------------------------------------------------
def compute_weighted_gower_by_columns(df: pd.DataFrame, weights) -> np.ndarray:
    N = len(df)
    sims, wts = [], []

    if isinstance(weights, nn.ParameterDict):
        weights = {k: float(v.detach().cpu().item()) for k, v in weights.items()}

    for col, w in weights.items():
        if col == "organizations":
            # Always calculate directly from GEO_GROUPS
            country_order = df["country"].tolist()
            sim = _pairwise_shared_orgs(org_series, country_order)
            sims.append(sim); wts.append(float(w))
            continue

        if col not in df.columns:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            sim = _pairwise_numeric_similarity(df[col].values)
            sims.append(sim); wts.append(w)

        else:
            sim = _pairwise_categorical_similarity(df, col)
            sims.append(sim); wts.append(w)

    if not sims:
        return np.eye(N, dtype=np.float32)

    W = sum(wts)
    S = sum(w * s for w, s in zip(wts, sims)) / W
    return np.clip(S.astype(np.float32), 0.0, 1.0)

# ------------------------------------------------
# Attach Similarity to Edges
# ------------------------------------------------
def attach_gower_similarity_to_edges(edges_df, countries_df, sim_matrix):
    iso3_to_idx = {c: i for i, c in enumerate(countries_df["iso3"].astype(str).str.upper())}
    src_idx = edges_df["source"].map(iso3_to_idx).astype(int)
    tgt_idx = edges_df["target"].map(iso3_to_idx).astype(int)

    edges_df = edges_df.copy()
    edges_df["gower_similarity"] = sim_matrix[src_idx, tgt_idx]
    return edges_df


if __name__ == "__main__":
    import os
    from src.utils.feature_weights import FeatureWeights

    print("=== Running gower test on countries_features ===")

    countries_features_path = settings.COUNTRIES_FEATURES

    if not countries_features_path.exists():
        print(f"❌ File not found: {countries_features_path}")
        raise SystemExit(1)

    # Load features
    df = pd.read_csv(countries_features_path)

    # Feature list
    feature_names = [
        "population", "gdp_per_capita", "gdp_estimate", "inflation",
        "credit_rating", "credit_outlook", "economic_freedom", "human_freedom",
        "fx_usd", "fx_30d_change_pct", "importance_score", "organizations"
    ]
    # Add PCA
    feature_names += [c for c in df.columns if c.startswith("num_pca_")]

    # Init weights
    fw = FeatureWeights(feature_names, init_val=1.0)

    # Compute similarity
    S = compute_weighted_gower_by_columns(df, fw())

    # Summary
    print(f"\nCountries: {len(df)}")
    print("Similarity matrix shape:", S.shape)
    print("Range:", S.min(), "→", S.max())

    # Sample
    sample = df["country"].head(10).tolist()
    idxs = [df.index[df["country"] == c][0] for c in sample]
    S_sub = pd.DataFrame(S[np.ix_(idxs, idxs)], index=sample, columns=sample)

    print("\n--- Similarity (first 5 countries) ---")
    print(S_sub.round(3))

    print("\n=== End of gower test ===")

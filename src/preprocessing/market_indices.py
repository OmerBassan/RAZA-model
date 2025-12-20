import csv
import torch
import logging

import pandas as pd
from typing import List, Optional

from src.config.settings import settings
from src.modeling.index_encoder import IndexTemporalEmbedder, CorrelationGraphBuilder, CorrelationAttentionUpdate

logger = logging.getLogger(__name__)

class Index:
    """
    Represents a market index with its metadata and weekly returns.
    
    Attributes:
        ticker: Symbol/Ticker of the index.
        country: Country name associated with the index.
        sector: Sector or category of the index.
        returns: List of weekly return values (typically 52 weeks).
        embedding: Tensor embedding of the index after processing.
    """
    def __init__(self, ticker, country, sector, returns=None):
        self.ticker = ticker
        self.country = country
        self.sector = sector
        self.returns = returns  # List/Tensor of 52 values
        self.embedding = None   # Updated later

def load_indices_from_csv(csv_path) -> List[Index]:
    """
    Loads indices from a CSV file.
    
    Expected CSV format:
    - Columns: ticker, country, sector, week_1, week_2, ..., week_52
    
    Args:
        csv_path: Path to the CSV file.
        
    Returns:
        List of Index objects loaded from the CSV.
    """
    indices = []
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header or len(header) < 4:
                raise ValueError(f"CSV file {csv_path} missing required columns")

            for row in reader:
                try:
                    ticker, country, sector = row[0], row[1], row[2]
                    returns = list(map(float, row[3:]))
                    if len(returns) != 52:
                        logger.warning(f"Index {ticker} has incorrect returns count ({len(returns)})")
                        continue
                    index_obj = Index(ticker, country, sector, returns)
                    indices.append(index_obj)
                except Exception as e:
                    logger.warning(f"Skipping row due to error: {e}")
                    continue
    except FileNotFoundError:
        logger.error(f"CSV file not found: {csv_path}")
        raise
    return indices


def build_returns_tensor_from_indices(index_list: List[Index]) -> torch.Tensor:
    """
    Constructs a returns tensor from a list of Index objects.
    
    Args:
        index_list: List of Index objects.
        
    Returns:
        Tensor of shape (N, 1, 52) containing the weekly returns.
    """
    tensors = []
    for idx in index_list:
        if idx.returns is None or len(idx.returns) != 52:
            raise ValueError(f"Index {idx.ticker} missing valid returns")
        t = torch.tensor(idx.returns, dtype=torch.float).view(1, -1)
        tensors.append(t)

    if not tensors:
        raise ValueError("No valid indices found to build returns tensor")
    return torch.stack(tensors)


def assign_embeddings_to_indices(index_list: List[Index], embeddings_tensor: torch.Tensor):
    """
    Assigns computed embeddings back to their corresponding Index objects.
    
    Args:
        index_list: List of Index objects.
        embeddings_tensor: Tensor of shape (N, d_emb) containing computed embeddings.
    """
    assert len(index_list) == embeddings_tensor.size(0), "Mismatch between indices count and tensor size"

    for i, idx in enumerate(index_list):
        idx.embedding = embeddings_tensor[i]

def extract_clusters_from_indices(index_list):
    state_cluster = [idx.country for idx in index_list]
    sector_cluster = [idx.sector for idx in index_list]
    return state_cluster, sector_cluster


def assign_final_embeddings_to_indices(index_list, final_tensor):
    assert len(index_list) == final_tensor.size(0), "Mismatch indices count"
    for i, idx in enumerate(index_list):
        idx.embedding = final_tensor[i]


def run_index_embedding_pipeline(csv_path: Optional[str] = None):
    """
    Executes the full pipeline to generate and save index embeddings.
    
    Steps:
    1. Load index data from CSV.
    2. Convert returns to tensor format.
    3. Generate temporal embeddings using Conv1D.
    4. Construct a correlation graph based on clusters (country/sector).
    5. Update embeddings using GNN (Correlation Attention).
    6. Save final embeddings to CSV and PT files.
    
    Args:
        csv_path: Optional path to override the default input CSV.
        
    Returns:
        List of Index objects with populated embeddings.
    """
    csv_path = csv_path or settings.WEEKLY_RETURNS_RAW
    logging.basicConfig(level=logging.INFO)
    logger.info("Starting Index Embedding Pipeline...")

    # --- Step 1: Load ---
    index_list = load_indices_from_csv(csv_path)

    # --- Step 2: Tensor ---
    returns_tensor = build_returns_tensor_from_indices(index_list)

    # --- Step 3: Temporal Embedding ---
    embedder = IndexTemporalEmbedder()
    temporal_embeddings = embedder(returns_tensor)

    # --- Step 4: Map back to objects ---
    assign_embeddings_to_indices(index_list, temporal_embeddings)

    # --- Step 5: Clusters ---
    state_cluster, sector_cluster = extract_clusters_from_indices(index_list)

    # --- Step 6: Correlation Graph ---
    builder = CorrelationGraphBuilder(mode='both', threshold=0.1)
    graph = builder.build_graph(index_list, state_cluster, sector_cluster)

    # --- Step 7: GNN Update ---
    update_layer = CorrelationAttentionUpdate(embedding_dim=graph.x.shape[1])
    x_updated = update_layer(graph.x, graph.edge_index, graph.edge_attr)

    # --- Step 8: Final Assignment ---
    assign_final_embeddings_to_indices(index_list, x_updated)

    # --- Step 9: DataFrame & Save ---
    records = []
    for idx in index_list:
        emb = idx.embedding.detach().cpu().numpy().flatten()
        row = {
            "ticker": idx.ticker,
            "country": idx.country,
            "sector": idx.sector,
        }
        for k, val in enumerate(emb, start=1):
            row[f"num_emb_{k}"] = val
        records.append(row)

    df = pd.DataFrame.from_records(records)

    # Enrich with ISO codes if available
    try:
        countries_features = settings.COUNTRIES_FEATURES
        if countries_features.exists():
            countries_df = pd.read_csv(countries_features)[["country", "iso2", "iso3"]]
            countries_df["iso2"] = countries_df["iso2"].astype(str).str.upper()
            countries_df["iso3"] = countries_df["iso3"].astype(str).str.upper()
            df = df.merge(countries_df, on="country", how="left")
        else:
            logger.warning(f"Countries file {countries_features} not found, skipping ISO enrichment")
            df["iso2"] = ""
            df["iso3"] = ""
    except Exception as e:
        logger.warning(f"Failed to join ISO columns: {e}")
        df["iso2"] = ""
        df["iso3"] = ""

    # Reorder columns
    cols_order = ["ticker", "country", "iso2", "iso3", "sector"] + [c for c in df.columns if c.startswith("num_emb_")]
    # Ensure all columns exist
    cols_order = [c for c in cols_order if c in df.columns]
    df = df[cols_order]

    # Save
    out_csv = settings.INDICES_PROCESSED
    out_pt = settings.DATA_PROCESSED / "indices_embeddings.pt" # Or define in settings if not present
    
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    
    torch.save({
        "ticker": df["ticker"].tolist(),
        "country": df["country"].tolist(),
        "iso2": df.get("iso2", pd.Series([""]*len(df))).tolist(),
        "iso3": df.get("iso3", pd.Series([""]*len(df))).tolist(),
        "sector": df["sector"].tolist(),
        "z_index": torch.tensor(
            df[[c for c in df.columns if c.startswith("num_emb_")]].values,
            dtype=torch.float
        )
    }, out_pt)

    logger.info(f"Pipeline completed. Saved: {out_csv} and {out_pt}")
    return index_list


if __name__ == "__main__":
    if settings.WEEKLY_RETURNS_RAW.exists():
        run_index_embedding_pipeline()
    else:
        print(f"Skipping test, file not found: {settings.WEEKLY_RETURNS_RAW}")
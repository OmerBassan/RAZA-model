import os
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

from src.utils.feature_weights import FeatureWeights
from src.config.settings import settings
from src.preprocessing.trade_graph import run_country_graph_pipeline
from src.modeling.layers import eGATv2Layer

logger = logging.getLogger(__name__)

class CountryGNN(nn.Module):
    def __init__(self, input_dim: int, edge_dim: int, hidden_dim: int, feature_names: list[str]):
        super().__init__()
        # We pass FeatureWeights object to the layer to handle input scaling dynamically
        self.fw = FeatureWeights(feature_names, init_val=1.0)
        
        self.layer1 = eGATv2Layer(input_dim, hidden_dim, edge_dim, feature_names=feature_names, feature_weights=self.fw)
        self.layer2 = eGATv2Layer(hidden_dim, hidden_dim, edge_dim, feature_names=None) # No weights for 2nd layer
        self.out_layer = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        x = self.layer1(x, edge_index, edge_attr)
        x = F.relu(x)
        x = self.layer2(x, edge_index, edge_attr)
        return self.out_layer(x)


def save_country_gnn(model, name: str = "country_gnn"):
    checkpoints_dir = settings.CHECKPOINTS
    os.makedirs(checkpoints_dir, exist_ok=True)
    path = checkpoints_dir / f"{name}.pt"
    torch.save(model.state_dict(), path)
    logger.info(f"CountryGNN weights saved: {path}")


def load_country_gnn(model, path=None):
    if path is None:
        path = settings.CHECKPOINTS / "country_gnn.pt"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    logger.info(f"CountryGNN weights loaded: {path}")

# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("=== Running CountryGNN pipeline ===")

    countries_features = settings.COUNTRIES_FEATURES
    
    if not countries_features.exists():
        logger.error(f"Countries features file not found: {countries_features}")
        exit(1)

    # Load features to get column names
    df = pd.read_csv(countries_features)
    
    # Validation
    required_cols = {"country", "iso2", "iso3"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"countries_features.csv must contain: {required_cols}")

    # Feature columns: PCA + importance_score
    feature_names = [c for c in df.columns if c.startswith("num_pca_")]
    if "importance_score" in df.columns:
        feature_names += ["importance_score"]

    # Build Graph (reuse pipeline)
    fw = FeatureWeights(feature_names, init_val=1.0)
    
    # Note: run_country_graph_pipeline expects dict weights usually, but here we run it to get the Data object
    # The pipeline uses its own internal FeatureWeights or takes the dict.
    # We'll pass the dict from our local fw instance.
    graph = run_country_graph_pipeline(
        countries_path=countries_features,
        country_edges_path=settings.COUNTRY_EDGES,
        feature_weights=fw(),
        force_rebuild_edges=False,
        persist_edges=True,
        trade_tii_min=0.5,
    )

    # Initialize Model
    model = CountryGNN(
        input_dim=graph.x.shape[1],
        edge_dim=graph.edge_attr.shape[1],
        hidden_dim=64,
        feature_names=feature_names,
    )
    model.eval()
    
    # Inference (untrained random weights, or load if available)
    # Ideally should load checkpoint here if it exists, but for pipeline demo we just run forward.
    with torch.no_grad():
        embeddings = model(graph).detach().cpu().numpy()

    # Save Results
    out_path = settings.DATA_PROCESSED / "country_embeddings.csv"
    os.makedirs(out_path.parent, exist_ok=True)

    df_out = pd.DataFrame(
        embeddings,
        columns=[f"num_emb_{i+1}" for i in range(embeddings.shape[1])],
    )
    # Insert metadata
    df_out.insert(0, "country", df["country"])
    df_out.insert(1, "iso3", df["iso3"])

    df_out.to_csv(out_path, index=False)
    logger.info(f"Saved country embeddings to: {out_path}")
    print(df_out.head())

    logger.info("=== End of CountryGNN pipeline ===")

import torch
import torch.nn as nn
import logging

from src.config.settings import settings

logger = logging.getLogger(__name__)

class FusionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=3, dropout=0.2, output_dim=1):
        """
        Fusion MLP Head to combine index and country embeddings.

        Args:
            input_dim (int): Input vector size (z_country + z_index).
            hidden_dim (int): Hidden units per layer.
            num_layers (int): Number of blocks (Linear + Norm + ReLU + Dropout + Residual).
            dropout (float): Dropout rate.
            output_dim (int): Output size (1 for regression).
        """
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        # First block: input -> hidden
        self.input_layer = nn.Linear(input_dim, hidden_dim)

        # Repeating blocks
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            for _ in range(num_layers)
        ])

        # Output layer
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, z_country, z_index):
        # Validation
        assert z_country.shape[0] == z_index.shape[0], \
            f"Batch mismatch: z_country {z_country.shape}, z_index {z_index.shape}"

        # Concatenate embeddings
        z = torch.cat([z_country, z_index], dim=-1)  # (batch, input_dim)

        # Input projection
        h = self.input_layer(z)

        # Residual blocks
        for block in self.blocks:
            h = h + block(h)

        # Output
        out = self.output_layer(h)
        return out

# -----------------------------
# TEST MAIN
# -----------------------------
if __name__ == "__main__":
    import pandas as pd
    
    print("=== Running FusionHead test (real data) ===")
    
    indices_path = settings.INDICES_PROCESSED
    countries_path = settings.COUNTRIES_FEATURES

    if not indices_path.exists() or not countries_path.exists():
        print(f"Skipping test: Missing files ({indices_path} or {countries_path})")
        exit(0)

    # Load index embeddings
    indices_df = pd.read_csv(indices_path)
    z_index = torch.tensor(indices_df.filter(like="num_emb_").values, dtype=torch.float)

    # Load country features (PCA + importance)
    countries_df = pd.read_csv(countries_path)
    z_country = torch.tensor(
        countries_df.filter(regex=r"^num_pca_").values, dtype=torch.float
    )
    if "importance_score" in countries_df.columns:
        importance = torch.tensor(countries_df["importance_score"].values, dtype=torch.float).unsqueeze(1)
        z_country = torch.cat([z_country, importance], dim=1)

    # Match batch size (take min)
    n = min(len(z_index), len(z_country))
    z_index = z_index[:n]
    z_country = z_country[:n]

    print(f"Loaded {len(z_index)} index embeddings and {len(z_country)} country embeddings")
    print(f"z_index shape:   {z_index.shape}")
    print(f"z_country shape: {z_country.shape}")

    # Initialize FusionHead
    input_dim = z_index.shape[1] + z_country.shape[1]
    fusion = FusionHead(input_dim=input_dim, hidden_dim=128, num_layers=2, dropout=0.1, output_dim=1)

    out = fusion(z_country, z_index)

    print("\n--- FusionHead Output ---")
    print(f"Output shape: {out.shape}")
    print(f"First 5 predictions:\n{out[:5].detach().numpy()}")

    print("\n=== End of FusionHead test ===")

import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=3, dropout=0.2, output_dim=1):
        """
        Fusion MLP Head לשילוב embedding של מדדים ומדינות.

        Args:
            input_dim (int): גודל וקטור הקלט (z_country + z_index).
            hidden_dim (int): מספר יחידות בכל שכבת ביניים.
            num_layers (int): כמה בלוקים (Linear + Norm + ReLU + Dropout + Residual).
            dropout (float): שיעור Dropout.
            output_dim (int): גודל הפלט (1 לרגרסיה, >1 לסיווג).
        """
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        # בלוק ראשון: מ input_dim ל hidden_dim
        self.input_layer = nn.Linear(input_dim, hidden_dim)

        # בלוקים חוזרים
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            for _ in range(num_layers)
        ])

        # שכבת פלט
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, z_country, z_index):
        # בדיקת מימדים
        assert z_country.shape[0] == z_index.shape[0], \
            f"Batch mismatch: z_country {z_country.shape}, z_index {z_index.shape}"

        # חיבור embeddings
        z = torch.cat([z_country, z_index], dim=-1)  # (batch, input_dim)

        # כניסה
        h = self.input_layer(z)

        # בלוקים עם residual
        for block in self.blocks:
            h = h + block(h)  # residual

        # פלט סופי
        out = self.output_layer(h)
        return out

# -----------------------------
# MAIN לבדיקה עם נתונים אמיתיים
# -----------------------------
if __name__ == "__main__":
    import pandas as pd
    import torch
    from config.paths import INDICES_PROCESSED, COUNTRIES_FEATURES

    print("=== Running FusionHead test (real data) ===")

    # --- טען index embeddings שנשמרו ---
    indices_df = pd.read_csv(INDICES_PROCESSED)
    z_index = torch.tensor(indices_df.filter(like="num_emb_").values, dtype=torch.float)

    # --- טען country features (ניקח PCA + importance_score כייצוג בסיסי) ---
    countries_df = pd.read_csv(COUNTRIES_FEATURES)
    z_country = torch.tensor(
        countries_df.filter(regex=r"^num_pca_").values, dtype=torch.float
    )
    if "importance_score" in countries_df.columns:
        importance = torch.tensor(countries_df["importance_score"].values, dtype=torch.float).unsqueeze(1)
        z_country = torch.cat([z_country, importance], dim=1)

    # --- התאמת batch: ניקח min כדי להימנע מ-mismatch (פשוט לבדיקה) ---
    n = min(len(z_index), len(z_country))
    z_index = z_index[:n]
    z_country = z_country[:n]

    print(f"Loaded {len(z_index)} index embeddings and {len(z_country)} country embeddings")
    print(f"z_index shape:   {z_index.shape}")
    print(f"z_country shape: {z_country.shape}")

    # --- בדיקת FusionHead ---
    input_dim = z_index.shape[1] + z_country.shape[1]
    fusion = FusionHead(input_dim=input_dim, hidden_dim=128, num_layers=2, dropout=0.1, output_dim=1)

    out = fusion(z_country, z_index)

    print("\n--- FusionHead Output ---")
    print(f"Output shape: {out.shape}")
    print(f"First 5 predictions:\n{out[:5].detach().numpy()}")

    print("\n=== End of FusionHead test ===")

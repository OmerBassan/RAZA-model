from __future__ import annotations
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modeling.fusion_head import FusionHead

# ----------------------------------------------------------------------
# Internal components
# ----------------------------------------------------------------------
class IndexEncoder(nn.Module):
    """
    Encoder for index embeddings (short MLP). If d_out == d_in and no hidden layers, it's an identity.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        hidden: Optional[List[int]] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        hidden = hidden or []
        dims = [d_in] + hidden + [d_out]

        layers: List[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:  # between layers only
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.GELU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CountryEmbedding(nn.Module):
    """
    Embedding table for countries. Can be initialized randomly or with an init tensor.
    """

    def __init__(self, countries: List[str], d_country: int, init_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.countries = countries
        self.country_to_id: Dict[str, int] = {c: i for i, c in enumerate(countries)}
        self.emb = nn.Embedding(len(countries), d_country)
        if init_weights is not None:
            if init_weights.shape != (len(countries), d_country):
                raise ValueError("init_weights shape mismatch for CountryEmbedding")
            with torch.no_grad():
                self.emb.weight.copy_(init_weights)

    def ids_from_names(self, names: List[str], device: Optional[torch.device] = None) -> torch.LongTensor:
        idxs = [self.country_to_id.get(n, -1) for n in names]
        if any(i < 0 for i in idxs):
            raise KeyError("Found countries without mapping in CountryEmbedding")
        t = torch.tensor(idxs, dtype=torch.long)
        return t.to(device) if device is not None else t

    def forward(self, country_ids: torch.LongTensor) -> torch.Tensor:
        return self.emb(country_ids)


# ----------------------------------------------------------------------
# Unified model
# ----------------------------------------------------------------------
class UnifiedModel(nn.Module):
    """
    Unified model:
      z_index = IndexEncoder(X)
      z_country = CountryEmbedding(country_ids)  (Optional)
      y_hat = FusionHead([z_country, z_index])

    Notes:
        - If country_ids are not passed, z_country = zeros (the model works on indices only).
        - Dimensions must match the defined FusionHead.
    """

    def __init__(
        self,
        d_index_in: int,
        d_index_out: int,
        fusion_head: FusionHead,
        country_list: Optional[List[str]] = None,
        d_country: int = 32,
        index_hidden: Optional[List[int]] = None,
        index_dropout: float = 0.0,
        init_country_weights: Optional[torch.Tensor] = None,
        use_country: bool = True,
    ):
        super().__init__()
        self.use_country = use_country and (country_list is not None) and (len(country_list) > 0)

        # Index head
        self.index_enc = IndexEncoder(
            d_in=d_index_in,
            d_out=d_index_out,
            hidden=index_hidden,
            dropout=index_dropout,
        )

        # Country head (optional)
        if self.use_country:
            self.country_enc = CountryEmbedding(
                countries=country_list, d_country=d_country, init_weights=init_country_weights
            )
            self.d_country = d_country
        else:
            self.country_enc = None
            self.d_country = 0

        # Fusion
        self.fusion = fusion_head

    # --- Helper: encode country names from external code ---
    def encode_country_names(self, names: List[str], device: Optional[torch.device] = None) -> torch.LongTensor:
        if not self.use_country or self.country_enc is None:
            raise RuntimeError("CountryEmbedding not initialized in current model")
        return self.country_enc.ids_from_names(names, device=device)

    # --- forward ---
    def forward(self, X: torch.Tensor | Tuple[torch.Tensor, torch.Tensor], country_ids: Optional[torch.LongTensor] = None) -> torch.Tensor:
        """
        X: 
          - Tensor [B, d_in] (Single or pipeline feature)
          - Or Tuple[Tensor, Tensor] -> (z_index_input, z_country_input) from external source
        country_ids: [B] (Optional, relevant only if X is a single tensor and we want internal Embedding)

        Output: y_hat: [B]
        """
        z_country_ext = None

        if isinstance(X, (tuple, list)) and len(X) == 2:
            # Late Fusion mode directly from DataLoader: (z_index, z_country)
            z_idx_input, z_country_ext = X
            # Pass input through IndexEncoder (can be MLP or Identity)
            z_idx = self.index_enc(z_idx_input)
            # Take external z_country as is
            z_country = z_country_ext
        else:
            # Normal mode (single tensor + IDs)
            z_idx = self.index_enc(X)  # [B, d_index_out]
            
            if self.use_country and country_ids is not None:
                z_country = self.country_enc(country_ids)  # [B, d_country]
            else:
                # No country IDs — use zero vector (or configured)
                z_country = X.new_zeros((X.shape[0], self.d_country)) if self.d_country > 0 else None

        # FusionHead expects (z_country, z_index)
        if z_country is None:
             # If no country arm at all - feed zero vector with dimension 0
            z_country = z_idx.new_zeros((z_idx.shape[0], 0))

        y_hat = self.fusion(z_country, z_idx)
        if isinstance(y_hat, torch.Tensor) and y_hat.ndim > 1 and y_hat.shape[-1] == 1:
            y_hat = y_hat.squeeze(-1)
        return y_hat


# ----------------------------------------------------------------------
# Convenience function to build the model quickly
# ----------------------------------------------------------------------
def build_model(
    *,
    d_index_in: int,
    d_index_out: int,
    fusion_hidden: List[int],
    fusion_dropout: float = 0.0,
    country_list: Optional[List[str]] = None,
    d_country: int = 32,
    index_hidden: Optional[List[int]] = None,
    index_dropout: float = 0.0,
    init_country_weights: Optional[torch.Tensor] = None,
    use_country: bool = True,
) -> UnifiedModel:
    """
    booleans:
      use_country -> if True, we include d_country in the fusion input dimension.
    """
    f_hidden = fusion_hidden[0] if isinstance(fusion_hidden, (list, tuple)) else fusion_hidden
    
    #  input_dim, hidden_dim=256, num_layers=3, dropout=0.2, output_dim=1
    fusion = FusionHead(
        input_dim=d_index_out + (d_country if use_country else 0),
        hidden_dim=f_hidden,
        num_layers=3,
        dropout=fusion_dropout,
        output_dim=1,
    )
    model = UnifiedModel(
        d_index_in=d_index_in,
        d_index_out=d_index_out,
        fusion_head=fusion,
        country_list=country_list,
        d_country=d_country,
        index_hidden=index_hidden,
        index_dropout=index_dropout,
        init_country_weights=init_country_weights,
        use_country=use_country,
    )
    return model

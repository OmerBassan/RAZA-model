import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MixConv1D(nn.Module):
    """
    MixConv1D: Parallel 1D convolutions with different kernel sizes (e.g., 3, 5, 9),
    mixed via learnable softmax weights.
    in_channels = out_channels for simplicity.
    """
    def __init__(self, channels: int, kernel_sizes=(3, 5, 9), padding="same"):
        super().__init__()
        self.channels = channels
        self.ks = list(kernel_sizes)
        self.branches = nn.ModuleList([
            nn.Conv1d(channels, channels, k, padding=(k//2 if padding=="same" else 0))
            for k in self.ks
        ])
        # Learnable mixing weights
        self.alpha = nn.Parameter(torch.zeros(len(self.ks)))
        self.norm = nn.LayerNorm(channels)
        self.act = nn.GELU()

    def forward(self, x):
        """
        x: [B, C, T]
        """
        mixes = [br(x) for br in self.branches]   # each: [B, C, T]
        w = F.softmax(self.alpha, dim=0)          # [n_kernels]
        y = 0
        for i, m in enumerate(mixes):
            y = y + w[i] * m
        # Residual + Channel Last Norm
        y = y + x
        # LayerNorm works on last dim -> permute to [B, T, C] then back
        y_ln = self.norm(y.transpose(1, 2)).transpose(1, 2)
        return self.act(y_ln)


class RelationScalars(nn.Module):
    """
    Learnable scalars for each relation type (e.g., country, sector).
    """
    def __init__(self, relation_names=("country", "sector")):
        super().__init__()
        self.names = list(relation_names)
        self.alpha = nn.ParameterDict({n: nn.Parameter(torch.tensor(0.0)) for n in self.names})

    def weight(self, name: str) -> torch.Tensor:
        return torch.exp(self.alpha[name])  # Positive, scalable


class HypergraphAttention(nn.Module):
    """
    Updates index embedding via its neighbors in two 'hyper-communities': country and sector.
    • Attention mechanism with learnable Wq/Wk/Wv.
    • Learnable temperature τ.
    • Learnable scalars per relation type.
    
    Input:
      z          : [N, D]   — embedding for each index
      nbrs_country: list[list[int]] — neighbors in country community
      nbrs_sector : list[list[int]] — neighbors in sector community
    Output:
      z_updated  : [N, D]
    """
    def __init__(self, dim: int, n_heads: int = 2, relation_names=("country", "sector")):
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        self.dim = dim
        self.h = n_heads
        self.dh = dim // n_heads

        self.Wq = nn.Linear(dim, dim, bias=False)
        self.Wk = nn.Linear(dim, dim, bias=False)
        self.Wv = nn.Linear(dim, dim, bias=False)

        # Learnable temperature (positive)
        self.log_tau = nn.Parameter(torch.zeros(1))  # tau = exp(log_tau)

        # Scalars per relation
        self.relation = RelationScalars(relation_names)

        # Post-fusion
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.act = nn.GELU()

    def _multihead_split(self, X):  # [N, D] -> [N, H, Dh]
        N, D = X.shape
        return X.view(N, self.h, self.dh)

    def _multihead_merge(self, X):  # [N, H, Dh] -> [N, D]
        N, H, Dh = X.shape
        return X.reshape(N, H*Dh)

    def _attend(self, q, K, V, tau):
        """
        q:  [H, Dh] (single node vector, split heads)
        K:  [M, H, Dh]
        V:  [M, H, Dh]
        """
        # Dot product for each neighbor: [M, H]
        scores = torch.einsum("hd,mhd->mh", q, K) / (math.sqrt(self.dh) * tau)
        a = F.softmax(scores, dim=0)  # softmax over M (neighbors)
        out = torch.einsum("mh,mhd->hd", a, V)  # [H, Dh]
        return out

    def _gather(self, Z, nbrs):
        """
        Z: [N, D], nbrs: list[int] -> [M, D]
        If no neighbors, return 0 (handle empty case).
        """
        if len(nbrs) == 0:
            return Z.new_zeros((1, self.dim)), True
        idx = torch.tensor(nbrs, device=Z.device, dtype=torch.long)
        return Z.index_select(0, idx), False

    def forward(self, z: torch.Tensor, nbrs_country, nbrs_sector):
        """
        z: [N, D]
        nbrs_country / nbrs_sector: list (len=N) of neighbor lists for each i
        """
        N, D = z.shape
        Q = self._multihead_split(self.Wq(z))   # [N, H, Dh]
        K = self._multihead_split(self.Wk(z))   # [N, H, Dh]
        V = self._multihead_split(self.Wv(z))   # [N, H, Dh]
        tau = torch.exp(self.log_tau) + 1e-6

        out = []
        for i in range(N):
            q_i = Q[i]  # [H, Dh]

            # ---- Country ----
            kc, empty_c = self._gather(K, nbrs_country[i])
            vc, _       = self._gather(V, nbrs_country[i])
            kc = self._multihead_split(kc) if not empty_c else kc.unsqueeze(0).repeat(1, self.h, 1)
            vc = self._multihead_split(vc) if not empty_c else vc.unsqueeze(0).repeat(1, self.h, 1)
            out_c = self._attend(q_i, kc, vc, tau)  # [H, Dh]
            out_c = self._multihead_merge(out_c)    # [D]

            # ---- Sector ----
            ks, empty_s = self._gather(K, nbrs_sector[i])
            vs, _       = self._gather(V, nbrs_sector[i])
            ks = self._multihead_split(ks) if not empty_s else ks.unsqueeze(0).repeat(1, self.h, 1)
            vs = self._multihead_split(vs) if not empty_s else vs.unsqueeze(0).repeat(1, self.h, 1)
            out_s = self._attend(q_i, ks, vs, tau)  # [H, Dh]
            out_s = self._multihead_merge(out_s)    # [D]

            # Weighted sum by relation scalars
            wc = self.relation.weight("country")
            ws = self.relation.weight("sector")
            h_i = wc * out_c + ws * out_s          # [D]

            out.append(h_i)

        H = torch.stack(out, dim=0)  # [N, D]
        # Residual + Norm + Projection
        y = z + self.proj(H)
        y = self.norm(y)
        return self.act(y)


class eGATv2Layer(nn.Module):
    """
    Edge-Featured Graph Attention Network Layer (v2 style).
    Incorporates edge features into attention computation.
    """
    def __init__(self, in_dim, out_dim, edge_dim, feature_names: list[str] | None = None, feature_weights=None):
        super().__init__()
        self.W_node = nn.Linear(in_dim, out_dim, bias=False)
        self.W_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.a = nn.Parameter(torch.empty(size=(3 * out_dim, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        # Optional input feature weighting (can be passed in or handled externally)
        # Assuming the caller handles FeatureWeights if needed, or we pass a callable.
        # For simplicity here, we assume x is already weighted or we take a simple approach.
        # To match previous logic, we can keep the feature_names/weights logic if we import FeatureWeights,
        # but layers.py should probably be pure.
        # Let's strip the complex FeatureWeights dependency from the *Layer* definition if possible,
        # or keep it if strictly necessary. 
        # The previous implementation imported FeatureWeights.
        # To avoid circular imports or messy dependencies in layers.py, 
        # let's assume 'x' passed to forward is already pre-processed/weighted if needed,
        # OR we inject the weighting module.
        # For now, I will implement a simpler version that takes an optional 'channel_scale' 
        # or expects `feature_weights` module to be passed in init.
        
        self.input_weights = feature_weights # Expecting a callable or module if provided
        self.feature_names = feature_names
        self.channel_scale = None
        if feature_names is None and feature_weights is None:
             self.channel_scale = nn.Parameter(torch.ones(in_dim))

    def _apply_input_weights(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_weights is not None and self.feature_names is not None:
            # Check if input_weights is the FeatureWeights object from utils
            # This makes layers.py coupled to utils.feature_weights if we use the specific class,
            # so we'll treat it as a generic callable returning a dict.
             wdict = self.input_weights()
             w = torch.stack([wdict[name] for name in self.feature_names], dim=0).to(x.device)
             return x * w.view(1, -1)
        elif self.channel_scale is not None:
            return x * self.channel_scale.view(1, -1)
        return x

    def forward(self, x, edge_index, edge_attr):
        # Apply input weights
        x = self._apply_input_weights(x)

        # Update node + edge embeddings
        x_proj = self.W_node(x)
        edge_attr_proj = self.W_edge(edge_attr.float()) # Ensure float

        row, col = edge_index
        h_i, h_j, e_ij = x_proj[row], x_proj[col], edge_attr_proj
        
        # Concatenate for attention: [h_i || h_j || e_ij]
        cat = torch.cat([h_i, h_j, e_ij], dim=1)  # (E, 3D)
        alpha = F.leaky_relu(cat @ self.a).squeeze()  # (E,)

        # Softmax over neighbors
        weights_alpha = torch.zeros_like(alpha)
        # Naive implementation loop - can be optimized with scatter_softmax but loop is fine for small/medium graphs
        for i in torch.unique(row):
            mask = (row == i)
            weights_alpha[mask] = torch.softmax(alpha[mask], dim=0)

        messages = weights_alpha.unsqueeze(-1) * h_j
        out = torch.zeros_like(x_proj)
        out.index_add_(0, row, messages)

        return x_proj + out  # residual

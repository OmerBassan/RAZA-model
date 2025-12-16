import torch
import torch.nn as nn
import itertools
from torch_geometric.data import Data

class IndexTemporalEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=2,      # 2 filters for time vector
            kernel_size=8,
            stride=2
        )

    def forward(self, x):
        """
        Input: (N, 1, 52)
        Output: (N, 23, 2)
        """
        x = self.conv(x)          # (N, 2, 23)
        x = x.permute(0, 2, 1)    # (N, 23, 2)
        return x

class CorrelationGraphBuilder:
    def __init__(self, mode='both', threshold=0.1):
        """
        mode: 'state', 'sector', or 'both'
        threshold: min correlation threshold (abs)
        """
        self.mode = mode
        self.threshold = threshold

    def fast_pearson(self, x, y):
        x = x - x.mean()
        y = y - y.mean()
        return torch.dot(x, y) / (x.norm() * y.norm())

    def build_graph(self, index_list, state_cluster, sector_cluster):
        """
        Input:
            index_list — list of Index objects with embedding (23, 2)
            state_cluster, sector_cluster — ordered lists
        Output:
            torch_geometric.data.Data
        """
        if not index_list:
            return Data(x=torch.empty((0,0)), edge_index=torch.empty((2,0), dtype=torch.long), edge_attr=torch.empty((0,)))

        # Assuming Index object has .embedding attribute which is a tensor
        node_embeddings = torch.stack([idx.embedding.reshape(-1) for idx in index_list])
        num_nodes = len(index_list)
        edge_index = []
        edge_attr = []

        for i, j in itertools.combinations(range(num_nodes), 2):
            same_cluster = (
                (self.mode == 'state' and state_cluster[i] == state_cluster[j]) or
                (self.mode == 'sector' and sector_cluster[i] == sector_cluster[j]) or
                (self.mode == 'both' and (state_cluster[i] == state_cluster[j] or sector_cluster[i] == sector_cluster[j]))
            )

            if same_cluster:
                corr = self.fast_pearson(node_embeddings[i], node_embeddings[j])
                if abs(corr) >= self.threshold:
                    edge_index += [[i, j], [j, i]]
                    edge_attr += [corr, corr]

        edge_index = torch.tensor(edge_index, dtype=torch.long).T if edge_index else torch.empty((2, 0), dtype=torch.long)
        if edge_attr:
            edge_attr = torch.as_tensor(edge_attr, dtype=torch.float).detach()
        else:
            edge_attr = torch.empty((0,), dtype=torch.float)

        return Data(x=node_embeddings, edge_index=edge_index, edge_attr=edge_attr)


class CorrelationAttentionUpdate(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softplus()  # Ensures positive value
        )

    def forward(self, x, edge_index, edge_attr):
        """
        Input:
            x — embedding for each index (N, D)
            edge_index — (2, E)
            edge_attr — (E,)
        Output:
            x' — updated embedding (N, D)
        """
        row, col = edge_index  # i <- j
        h_i = x[row]
        h_j = x[col]

        edge_input = torch.cat([h_i, h_j], dim=1)
        raw_weights = self.edge_mlp(edge_input).squeeze()  # (E,)

        weights = torch.zeros_like(raw_weights)
        for i in torch.unique(row):
            mask = (row == i)
            weights[mask] = torch.softmax(raw_weights[mask], dim=0)

        messages = weights.unsqueeze(1) * edge_attr.unsqueeze(1) * h_j
        agg = torch.zeros_like(x)
        agg.index_add_(0, row, messages)

        return x + agg  # Residual connection

# Graph-aware Market & Macro Forecasting (RAZA)

**Project ID:** raza_model  
**Objective:** Short-term (1-week ahead) prediction of index returns by integrating graph-based country data (GNN) and temporal index embeddings.

## Overview

RAZA is a forecasting system capable of modeling complex market dependencies. It combines macro-economic signals with market data using a unique dual-branch architecture:

1.  **Country Branch (GNN):** models global economic relationships using a graph where nodes are countries and edges represent trade flows (import/export). It uses Graph Neural Networks (e.g., GAT/GraphSAGE) to learn country-level representations.
2.  **Index Branch (Temporal Conv1D):** models specific market index behaviors using 1D temporal convolutions on historical returns.
3.  **Fusion Layer:** A final MLP head that combines the learned country and index representations to predict the next week's return.

## Key Features

*   **Graph-Based Modeling:** Uses global trade networks to inform market predictions.
*   **Temporal Embeddings:** Captures time-series patterns in market indices.
*   **Walk-Forward Evaluation:** rigorous validation scheme simulating real-world weekly/monthly updates.
*   **Dual-Branch Fusion:** Effectively mixes macro (country) and micro (index) signals.
*   **Modern Config:** Uses Pydantic for type-safe, environment-aware configuration.

## Project Structure

```text
Project-root/
├── data/               # Data storage
│   ├── raw/            # Raw input data
│   └── processed/      # Processed Parquet/PT files (Embeddings, Graphs)
├── checkpoints/        # Model checkpoints
├── src/                # Source code
│   ├── config/         # Pydantic Settings
│   ├── preprocessing/  # Feature pipelines (County Features, Trade Graph, Market Indices)
│   ├── modeling/       # PyTorch model definitions (GNN, Encoder, Fusion)
│   ├── training/       # Training loops (Trainer)
│   ├── eval/           # Evaluation metrics and reporting
│   └── utils/          # Shared utilities
└── scripts/            # Utility and smoke test scripts
```

## Installation

1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: This project relies on `torch` and `torch_geometric`. Ensure you have the correct versions installed for your CUDA environment if applicable.*

## Usage

### 1. Feature Engineering
Run pipelines to prepare data:

*   **Country Features:** `python -m src.preprocessing.country_features`
*   **Trade Graph:** `python -m src.preprocessing.trade_graph`
*   **Market Indices:** `python -m src.preprocessing.market_indices`

### 2. Training
To train the model using the Walk-Forward Evaluation scheme:

```bash
python -m src.training.trainer
```

### 3. Testing
Run smoke tests to verify pipeline integrity:
```bash
python -m scripts.smoke_test index_embedding_pipeline
python -m scripts.smoke_test country_graph_pipeline
```

## Artifacts

The system generates several key artifacts in `data/processed/`:

*   `country_graph.pt`: The constructed country graph (nodes & edges).
*   `indices_embeddings.pt`: Learned time-series embeddings for indices.
*   `bilateral_trade.parquet`: Processed trade network data.
*   `predictions_week_YYYY-MM-DD.parquet`: Final output predictions.

## Methodology

*   **Loss Function:** Huber Loss.
*   **Metrics:** MAE, RMSE, IC (Information Coefficient - Spearman), R2.
*   **Updates:**
    *   *Weekly:* Returns, Predictions.
    *   *Monthly:* Trade data, macro features.

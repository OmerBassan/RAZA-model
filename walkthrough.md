# RAZA Codebase Walkthrough

This document provides a guided tour of the refactored RAZA project. The codebase has been modernized to use Pydantic for configuration, a modular structure for pipelines and models, and standard logging.

## 1. Project Structure

The project is organized into clear logical modules under `src/`:

```text
src/
├── config/           # Configuration
│   └── settings.py   # Main Pydantic Settings class (env vars + defaults)
├── preprocessing/    # Feature Engineering Pipelines
│   ├── country_features.py  # Country macro data & PCA
│   ├── trade_graph.py       # Trade network graph construction
│   └── market_indices.py    # Index temporal embeddings & GNN updates
├── modeling/         # Model Definitions
│   ├── layers.py            # Reusable layers (MixConv1D, eGATv2)
│   ├── gnn_encoder.py       # Graph Neural Network for country embeddings
│   ├── index_encoder.py     # Temporal encoder for market indices
│   ├── fusion_head.py       # MLP head for combining signals
│   └── fusion_model.py      # UnifiedModel class (The main model)
├── training/         # Training Logic
│   └── trainer.py           # Trainer class with fitting & validation loops
├── data/             # Data Handling
│   └── dataloader.py        # FusionDataset and DataLoader creation
└── utils/            # Shared Utilities
    └── gower.py             # Gower distance calculations
```

## 2. Configuration

We now use **Pydantic** for configuration. All settings are defined in `src/config/settings.py`.

*   **Access:** import `settings` from `src.config.settings`.
*   **Environment Variables:** You can override any setting by creating a `.env` file in the project root (e.g., `TRAIN_BATCH_SIZE=64`).
*   **Key Settings:**
    *   `DATA_DIR`, `CHECKPOINTS_DIR`: Path handling (automatically resolved).
    *   `INDEX_HISTORY_WEEKS`: Input window size.
    *   `TRAIN_EPOCHS`, `TRAIN_LR`: Hyperparameters.

## 3. Workflow

### Step 1: Feature Engineering
Run the pipelines to generate processed artifacts (`.csv`, `.pt`, `.parquet`) in `data/processed/`.

```bash
# 1. Process country macro features
python -m src.preprocessing.country_features

# 2. Build the trade network graph
python -m src.preprocessing.trade_graph

# 3. Generate index embeddings (Temporal + Correlation GNN)
python -m src.preprocessing.market_indices
```

### Step 2: Training
Run the trainer. This automatically loads the processed data, builds the model context, and executes the training loop (including Walk-Forward Validation if enabled).

```bash
python -m src.training.trainer
```

## 4. Key Improvements

*   **Type Safety:** Heavy use of Python type hints and Pydantic validation.
*   **Modularity:** Models are decoupled from pipelines. You can import `UnifiedModel` without triggering data processing.
*   **Robust Paths:** All file paths are handled via `pathlib`, making them OS-agnostic (fixing Windows backslash issues).
*   **Standard Logging:** Replaced scattered `print` statements with `logging.getLogger()`.
*   **Unified DataLoader:** The `FusionDataset` class handles the complex merging of index data, country embeddings, and targets transparently.

## 5. Troubleshooting

*   **Dependencies:** If you see `ModuleNotFoundError`, ensure you've installed requirements (`pip install -r requirements.txt`) and specifically `pydantic-settings`.
*   **Torch Geometric:** Warnings about `torch_scatter` or `pyg_lib` are usually benign if you aren't using sparse tensors explicitly, but installing the specific binaries for your CUDA version is recommended for speed.


# Graph-aware Market & Macro Forecasting (RAZA)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![GNN](https://img.shields.io/badge/Graph_Neural_Networks-PyG-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**RAZA** is a production-grade forecasting system designed to predict short-term (1-week ahead) market index returns. It uniquely integrates global macroeconomic relationships (via Graph Neural Networks on trade data) with micro-market signals (via Temporal Convolutional Networks on index returns).

---

## 🏗️ System Architecture

The model uses a **Dual-Branch Fusion Architecture**:

```mermaid
graph TD
    subgraph "Macro Branch (Global Context)"
    A[Country Features] --> B("GraphSAGE / GAT")
    C[Trade Network] --> B
    B --> D[Country Embeddings]
    end

    subgraph "Micro Branch (Market Signals)"
    E[Index Returns Time-Series] --> F("1D CNN / Temporal Conv")
    F --> G[Index Embeddings]
    end

    D --> H(Fusion Layer - MLP)
    G --> H
    H --> I["Final Prediction (t+1)"]
```

For more details, see [Architecture Documentation](docs/architecture.md).

---

## 🚀 Key Features

*   **Graph-Based Reasoning:** Explicitly models the global supply chain and economic dependencies between nations.
*   **Walk-Forward Validation:** Implements a rigorous validation scheme that simulates real-world production deployment (training on past, strictly predicting future).
*   **Production Engineering:**
    *   **Type-Safe Configuration:** Centralized settings management using `pydantic`.
    *   **Reproducibility:** Explicit seeding for deterministic training runs.
    *   **Robust Data Pipeline:** Cached data loading and validated ingestion steps.
    *   **Comprehensive Testing:** Unit and integration tests ensure stability.

---

## 📂 Project Structure

```text
src/
├── config/           # Pydantic settings & env handling
├── country/          # Macro feature collection & Trade graph logic
├── data/             # Datasets & Dataloaders (FusionDataset)
├── eval/             # Walk-Forward validation & Metrics (IC, MAE)
├── modeling/         # PyTorch Modules (GNN, TCN, FusionHead)
├── preprocessing/    # ETL pipelines (Country, Trade, Market Indices)
├── training/         # Training loop & Checkpointing
└── utils/            # Logging, Seeds, Exceptions

scripts/
├── fetch_data.py         # Entrypoint to fetch YF market data
├── smoke_test.py         # Fast E2E sanity check
└── integration_checks.py # Data integrity validation

tests/                    # Pytest suite
docs/                     # Documentation & Assets
```

---

## ⚡ Quickstart

### 1. Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/raza-model.git
cd raza-model

# Create environment (recommended)
python -m venv venv
# Linux/Mac:
source venv/bin/activate
# Windows:
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Setup

Create a `.env` file (optional) to override defaults:

```bash
cp .env.example .env  # Or just create one
```

**Example `.env`:**
```ini
TRAIN_DEVICE=cuda
TRAIN_BATCH_SIZE=64
INDEX_HISTORY_WEEKS=52
```

### 3. Data Preparation

Build the necessary artifacts (Features -> Graph -> Embeddings):

```bash
# 1. Process Country Features & Trade Graph
python -m src.preprocessing.country_features
python -m src.preprocessing.trade_graph

# 2. Fetch Market Data & Create Embeddings
python scripts/fetch_data.py --mode history --weeks 52
python -m src.preprocessing.market_indices
```

### 4. Training

Run the training loop (includes Walk-Forward Verification):

```bash
python -m src.training.trainer
```

*Outputs will be saved to `checkpoints/`.*

---

## ⚙️ Configuration

Configuration is managed via `src/config/settings.py`. Key parameters (overridable via `.env`):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `TRAIN_EPOCHS` | `50` | Training epochs per cycle |
| `TRAIN_LR` | `1e-3` | Learning rate (AdamW) |
| `TRAIN_DEVICE` | `cpu` | `cpu` or `cuda` |
| `INDEX_HISTORY_WEEKS` | `52` | Lookback window size |
| `EVAL_WALKFORWARD_ENABLED` | `True` | enable rigorous time-series eval |

---

## 🧪 Development

### Running Tests

```bash
# Run full suite
pytest

# Run fast sanity check
python scripts/smoke_test.py
```

### Code Style

We use `black` and `ruff`.

```bash
pip install -r requirements-dev.txt
ruff check .
black .
```

---

## 📊 Methodology

*   **Primary Metric:** **Information Coefficient (IC)** - Spearman correlation between predicted and actual ranks.
*   **Loss Function:** **Huber Loss** - Robust regression loss.
*   **Data Split:** Pure Walk-Forward (Expanding Window) to prevent look-ahead bias.

---

## License

TBD.

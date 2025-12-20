# 🌍 RAZA: Graph-Aware Market & Macro Forecasting

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=for-the-badge&logo=pytorch)
![GNN](https://img.shields.io/badge/GNN-PyG-green?style=for-the-badge&logo=graph)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge)

> **"Can a graph of global trade flows help predict the S&P 500?"**

**RAZA** is a production-grade forecasting system that bridges the gap between **Macroeconomics** and **Deep Learning**. Unlike standard models that rely solely on historical price data, RAZA integrates global trade networks (GNN) with technical market signals (TCN) to predict short-term index returns.

---

## 🧠 The Architecture: Dual-Branch Fusion

RAZA utilizes a hybrid neural network architecture designed to capture both global context and local market trends.

![Model Architecture](path/to/your/infographic.jpg)
*(Note: Replace this path with the actual link to your architecture diagram)*

### 1. Macro Branch (Global Context) 🌐
* **Tech:** Graph Attention Networks (GAT).
* **Logic:** Models the world economy as a graph where **Nodes** are countries and **Edges** are import/export flows.
* **Output:** Generates a rich embedding for each country, capturing how economic shocks propagate through the global supply chain.

### 2. Market Branch (Technical Signals) 📈
* **Tech:** Temporal Conv1D (TCN).
* **Logic:** Processes sector-specific indices to identify fast-moving technical patterns and trends.
* **Output:** Produces a time-aware embedding of market sentiment.

### 3. Fusion Layer ⚛️
* **Logic:** Merges the macro-economic embeddings with technical market signals to output a final $\alpha$ forecast (t+1 return).

---

## 🚀 Key Features

* **Production-First Engineering:** Built with strict type-safety (`Pydantic`) and modular pipelines, moving away from "notebook spaghetti code."
* **Walk-Forward Validation:** Implements a rigorous evaluation scheme to simulate real-world deployment and prevent **Look-Ahead Bias** (a common pitfall in financial ML).
* **Graph-Based Reasoning:** Explicitly models dependencies between nations rather than treating them as isolated features.
* **Reproducible Pipelines:** Separated ETL steps for Country Features, Trade Graphs, and Market Data.

---

## 🛠️ Installation & Setup

### 1. Clone the repository
```bash
git clone [https://github.com/OmerBassan/RAZA-model.git](https://github.com/OmerBassan/RAZA-model.git)
cd raza-model

```

### 2. Set up the environment

```bash
# It is recommended to use a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

```

### 3. Configuration

Create a `.env` file to override default settings (managed via `src/config/settings.py`):

```bash
cp .env.example .env

```

*Example `.env`:*

```ini
TRAIN_DEVICE=cuda
TRAIN_BATCH_SIZE=64
INDEX_HISTORY_WEEKS=52

```

---

## 🏃‍♂️ Usage

### Step 1: Feature Engineering

Run the pipelines to generate the graph and index artifacts:

```bash
# 1. Process Macro Data & Build Trade Graph
python -m src.preprocessing.country_features
python -m src.preprocessing.trade_graph

# 2. Fetch Market Data & Create Embeddings
python scripts/fetch_data.py --mode history --weeks 52
python -m src.preprocessing.market_indices

```

### Step 2: Training (Walk-Forward)

Launch the training loop. This will automatically handle the time-series splitting.

```bash
python -m src.training.trainer

```

*Checkpoints and logs will be saved to the `checkpoints/` directory.*

---

## 📊 Methodology & Metrics

* **Loss Function:** Huber Loss (Robust to outliers).
* **Primary Metric:** Information Coefficient (IC) - Spearman correlation between predicted and actual ranks.
* **Validation:** Expanding Window Walk-Forward Validation.

---

## 📂 Project Structure

```text
src/
├── config/           # Pydantic settings & env handling
├── country/          # Macro feature collection & Trade graph logic
├── data/             # Datasets & Dataloaders (FusionDataset)
├── modeling/         # PyTorch Modules (GNN, TCN, FusionHead)
├── preprocessing/    # ETL pipelines
├── training/         # Training loop & Checkpointing
└── utils/            # Logging, Seeds, Exceptions

```

---

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a PR for any improvements.

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.

---

### Author

**Omer Bassan** - [LinkedIn](https://www.google.com/search?q=https://www.linkedin.com/in/omer-bassan/)

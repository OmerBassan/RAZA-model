# Architecture & Components

## High-Level Overview

RAZA solves the market return forecasting problem by fusing two distinct data modalities:
1.  **Macro-Economic State (Global):** How countries interact via trade and their economic health.
2.  **Market Dynamics (Local):** How specific indices (e.g., S&P 500, DAX) behave over time.

This separation allows the model to learn *general* economic rules (from the graph) and *specific* asset behaviors (from time-series).

## Components

### 1. Country Component (Macro Branch)

*   **Input:** 
    *   Node Features: GDP, Inflation, Credit Rating, Economic Freedom, etc.
    *   Edge Features: Bilateral Trade Volume (Import/Export).
*   **Model:** Graph Neural Network (GNN).
    *   Typically `GraphSAGE` or `GATv2`.
    *   Aggregates information from trading partners to create a `z_country` embedding for each nation.
*   **Output:** Vector $z_{country} \in \mathbb{R}^{d}$.

### 2. Index Component (Micro Branch)

*   **Input:**
    *   Time-series of weekly returns ($r_{t-k}, \dots, r_t$).
*   **Model:** Temporal Convolutional Network (TCN) or 1D-CNN.
    *   Extracts local trends, volatility clusters, and momentum signals.
*   **Output:** Vector $z_{index} \in \mathbb{R}^{d}$.

### 3. Fusion Head

*   **Operation:** Concatenation.
    *   $z_{joint} = [z_{country} \parallel z_{index}]$
*   **Model:** Multi-Layer Perceptron (MLP).
    *   Non-linear mapping from the joint latent space to the target return.
*   **Output:** Scalar $\hat{y}_{t+1}$ (Predicted return).

## Data Flow

1.  **Ingestion:** Raw CSVs from World Bank/Yahoo Finance.
2.  **Preprocessing:**
    *   Indices -> Log Returns -> Rolling Windows.
    *   Trade Data -> Adjacency Matrix.
3.  **Training:**
    *   Batches are sampled from historical windows.
    *   Loss: Huber Loss (robust to outliers).
4.  **Evaluation:**
    *   Walk-Forward: Train on weeks $[0, T]$, Test on $T+1$.
    *   Expand window: Train on $[0, T+1]$, Test on $T+2$.

## Diagram

```mermaid
graph LR
    subgraph Data
    I[Indices History]
    C[Country Feats]
    T[Trade Graph]
    end

    subgraph "Encoders"
    I -->|Conv1D| E_idx[Index Emb]
    C & T -->|GNN| E_cty[Country Emb]
    end

    subgraph "Fusion"
    E_idx & E_cty --> |Concat| F[MLP Head]
    F --> Pred[Prediction]
    end
```

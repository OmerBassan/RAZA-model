# scripts/smoke_test.py
# Minimal smoke test, no legacy dependencies.
# Checks: Index embedding creation, FusionDataset build, Training step, Checkpoint save/load.

import os
import math
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

from src.config.settings import settings

# Pipeline
from src.preprocessing.market_indices import run_index_embedding_pipeline

# DataLoader
from src.data.dataloader import build_fusion_dataset

# --------------------------
# Helper: Save/Load Checkpoint
# --------------------------
def save_model_checkpoint(model, optimizer=None, epoch=None, best_metric=None, out_dir=None, name="unified_model_smoke"):
    out_dir = out_dir or settings.CHECKPOINTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.pt")
    payload = {"model_state_dict": model.state_dict()}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if epoch is not None:
        payload["epoch"] = int(epoch)
    if best_metric is not None:
        payload["best_metric"] = float(best_metric)
    torch.save(payload, path)
    print(f"saved checkpoint -> {path}")
    return path


def load_model_checkpoint(model, path, optimizer=None, strict=True):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=strict)
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    print(f"loaded checkpoint <- {path}")
    return ckpt.get("epoch", 0), ckpt.get("best_metric", None)


# -----------------------------------
# Phase 0: Make Dummy Data if missing
# -----------------------------------
def ensure_dirs():
    settings.DATA_RAW.mkdir(parents=True, exist_ok=True)
    settings.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    settings.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)


def ensure_weekly_returns_csv():
    """
    Creates minimal weekly_returns.csv if missing.
    """
    path = settings.WEEKLY_RETURNS_RAW
    if path.exists():
        return
    rows = [
        # ticker, country, sector, weeks...
        ["^FCHI",   "France",  "General"] + list(np.random.normal(0, 0.02, 52)),
        ["^GDAXI",  "Germany", "General"] + list(np.random.normal(0, 0.02, 52)),
        ["^FTSE",   "United Kingdom", "General"] + list(np.random.normal(0, 0.02, 52)),
    ]
    cols = ["ticker", "country", "sector"] + [f"week_{i}" for i in range(1, 53)]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(path, index=False)
    print(f"created dummy WEEKLY_RETURNS_RAW -> {path}")


def ensure_country_embeddings_csv():
    """
    Creates dummy country_embeddings.csv because dataloader expects it.
    """
    path = settings.DATA_PROCESSED / "country_embeddings.csv"
    if path.exists():
        return
    rows = [
        ["France",          "FRA"] + [0.10, -0.05,  0.02,  0.01],
        ["Germany",         "DEU"] + [0.03,  0.07, -0.02,  0.05],
        ["United Kingdom",  "GBR"] + [0.00,  0.01,  0.04, -0.01],
    ]
    cols = ["country", "iso3"] + [f"num_emb_{i}" for i in range(1, 5)]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(path, index=False)
    print(f"created dummy country_embeddings.csv -> {path}")


# -----------------------------------
# Phase 1: Indices Embedding Pipeline
# -----------------------------------
def run_indices_pipeline():
    """
    Runs the pipeline on WEEKLY_RETURNS_RAW.
    """
    print("running market_indices_pipeline...")
    # run_index_embedding_pipeline writes to INDICES_PROCESSED
    run_index_embedding_pipeline() 
    path = settings.INDICES_PROCESSED
    if not path.exists():
        raise FileNotFoundError(f"indices_embeddings.csv was not created at {path}")
    print(f"indices embeddings ready at: {path}")


# -----------------------------------
# Phase 2: Build FusionDataset
# -----------------------------------
def build_dataset_for_smoke():
    ds = build_fusion_dataset(
        target_horizon=None,
        debug_save_merged_csv=None,
        country_embeddings_path=None
    )
    # Check
    print(f"FusionDataset: N={len(ds)}")
    z_idx, z_cty = ds.z_index, ds.z_country
    print(f"X shapes: idx={tuple(z_idx.shape)}, cty={tuple(z_cty.shape)}, y={tuple(ds.y.shape)}")
    return ds


# -----------------------------------
# Phase 3: Tiny Model + Train Step
# -----------------------------------
class TinyRegressor(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
    def forward(self, X):
        out = self.net(X)
        return out.squeeze(-1)  # [B]


def train_one_step(model, X, y):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    pred = model(X)
    loss = torch.nn.functional.smooth_l1_loss(pred, y)  # Huber-like
    loss.backward()
    opt.step()
    return float(loss.item()), opt


def run_smoke_end2end():
    ensure_dirs()
    ensure_weekly_returns_csv()
    ensure_country_embeddings_csv()

    # 1) indices pipeline
    run_indices_pipeline()

    # 2) dataset
    ds = build_dataset_for_smoke()

    # 3) tiny model
    # X is tuple (z_idx, z_cty). We concatenate for this tiny model example
    z_idx, z_cty = ds.z_index, ds.z_country
    X_concat = torch.cat([z_idx, z_cty], dim=1)
    d_in = X_concat.shape[1]
    
    model = TinyRegressor(d_in)
    
    # Take batch
    X_batch = X_concat[:32]
    y_batch = ds.y[:32]

    loss_before, opt = train_one_step(model, X_batch, y_batch)
    print(f"train step ok — loss_before={loss_before:.4f}")

    # 4) save + load checkpoint
    ckpt_path = save_model_checkpoint(model, optimizer=opt, epoch=1, best_metric=loss_before, name="unified_model_smoke")
    model2 = TinyRegressor(d_in)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    load_model_checkpoint(model2, ckpt_path, optimizer=opt2)

    # 5) forward sanity
    with torch.no_grad():
        test_batch = X_concat[:8]
        out = model2(test_batch)
        assert out.shape[0] == test_batch.shape[0], f"output batch size mismatch: expected {test_batch.shape[0]}, got {out.shape[0]}"
    print("smoke test passed")


if __name__ == "__main__":
    run_smoke_end2end()

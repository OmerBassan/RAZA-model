# src/eval/walkforward.py
"""
Walk-Forward Evaluation for time-ordered financial data.

Compatible with the existing project:
- Does not rely on missing functions.
- Uses configuration via `settings` but parameters are overrideable.
- Supports dataset returning (X, y) or (X, y, meta) — as implemented in `trainer`.
- Allows two modes:
  (A) Evaluation only: No training per window (default, stable, fast).
  (B) Fine-tune Refit: Runs a few update steps (with Dropout active), to test robustness.
- Includes optional "feature dropout" on input (if X is Tensor).
- Returns both average metrics (MAE/RMSE/R2/IC) and prediction series.

Note: The country column is internally referred to as "country".
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
import copy

import torch
from torch.utils.data import DataLoader, Subset
import torch.nn as nn
import torch.optim as optim

from src.config.settings import settings
from src.eval.metrics import mae, rmse, r2, ic_spearman


# ----------------------------
# Internal Utilities
# ----------------------------
def _unpack_batch(batch):
    """
    Unpacks batch into X, y, meta.
    Supports (X, y) and (X, y, meta) formats.
    """
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            X, y = batch
            meta = None
        else:
            X, y, meta = batch
        # Squeeze target if it is [B,1]
        if isinstance(y, torch.Tensor) and y.ndim > 1 and y.shape[-1] == 1:
            y = y.squeeze(-1)
        return X, y, meta
    raise ValueError("Unexpected batch structure; expected (X,y) or (X,y,meta)")


def _to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, (list, tuple)):
        return type(x)(_to_device(xx, device) for xx in x)
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    return x


def _ensure_tensor_1d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim > 1 and x.shape[-1] == 1:
        return x.squeeze(-1)
    return x


def _spearman_ic(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Internal IC version to avoid changing other files:
    Calculates Spearman correlation between pred and target.
    """
    if pred.numel() < 2:
        return float("nan")
    # Ranks
    pr = torch.argsort(torch.argsort(pred))
    tr = torch.argsort(torch.argsort(target))
    pr = pr.float()
    tr = tr.float()
    # Pearson correlation on ranks
    pr_c = pr - pr.mean()
    tr_c = tr - tr.mean()
    denom = pr_c.norm() * tr_c.norm()
    if denom == 0:
        return float("nan")
    return float(torch.dot(pr_c, tr_c) / denom)


def _feature_dropout(x: torch.Tensor, p: float) -> torch.Tensor:
    """
    Drops random features (columns) with probability p without changing dimensions.
    Implemented via element-wise binary mask. Suitable for tensor [B, D] or [B, T, D].
    """
    if p <= 0.0:
        return x
    if not isinstance(x, torch.Tensor):
        return x
    mask = torch.bernoulli(torch.full_like(x, 1.0 - p))
    return x * mask


# ----------------------------
# Walk-Forward Core
# ----------------------------
@torch.no_grad()
def _eval_on_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    preds, targets = [], []
    for batch in loader:
        X, y, _ = _unpack_batch(batch)
        X = _to_device(X, device)
        y = _to_device(y, device)

        pred = model(X)
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        pred = _ensure_tensor_1d(pred)

        preds.append(pred.detach().cpu())
        targets.append(y.detach().cpu())
    if len(preds) == 0:
        return torch.empty(0), torch.empty(0)
    return torch.cat(preds, dim=0), torch.cat(targets, dim=0)


def walk_forward_evaluate(
    model: nn.Module,
    dataset,
    device: Optional[torch.device] = None,
    *,
    window: Optional[int] = None,
    stride: Optional[int] = None,
    batch_size: int = 128,
    criterion: Optional[nn.Module] = None,
    refit_per_window: bool = False,
    refit_epochs: int = 3,
    feature_dropout_p: float = 0.0,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Performs Walk-Forward Evaluation on time-ordered data.

    Args:
        model: Trained model (a deepcopy is made if refit_per_window=True).
        dataset: Any Dataset object supporting sequence indexing (time-ordered).
        device: Calculation device; if None, chosen automatically (cuda/cpu).
        window: Training window size; defaults to settings.EVAL_TRAIN_WINDOW_WEEKS.
        stride: Step stride size; defaults to settings.EVAL_TEST_STRIDE_WEEKS.
        batch_size: Batch size for evaluation/training within window.
        criterion: Loss function; required if refit_per_window=True.
        refit_per_window: If True, performs fine-tuning (AdamW) updates per window.
        refit_epochs: Number of small fine-tuning epochs per window (default 3).
        feature_dropout_p: Probability for input feature dropout during window refit.
        verbose: Print progress to stdout.

    Returns:
        dict containing:
          - "preds": List[float]
          - "targets": List[float]
          - "indices": List[int] (test indices)
          - "metrics": Dict[str, float] (Average MAE/RMSE/R2/IC across all test points)
    """
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    window = int(window or settings.EVAL_TRAIN_WINDOW_WEEKS)
    stride = int(stride or settings.EVAL_TEST_STRIDE_WEEKS)

    N = len(dataset)
    if N <= window:
        raise ValueError(f"Dataset too short for walk-forward: N={N}, window={window}")

    test_points = list(range(window, N, stride))
    if verbose:
        print(f"[WF] dataset={N}  window={window}  stride={stride}  tests={len(test_points)}")

    all_preds: List[float] = []
    all_targets: List[float] = []
    all_indices: List[int] = []

    # Prepare for refit state
    base_state = copy.deepcopy(model.state_dict())

    for t in test_points:
        train_idx = list(range(t - window, t))
        test_idx = [t]

        train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=False)
        test_loader  = DataLoader(Subset(dataset, test_idx),  batch_size=1, shuffle=False)

        # Load base weights before each window
        model.load_state_dict(base_state)

        if refit_per_window:
            if criterion is None:
                raise ValueError("criterion must be provided when refit_per_window=True")

            model.train()  # Activate Dropout in model layers
            optimizer = optim.AdamW(model.parameters(), lr=settings.TRAIN_LR, weight_decay=settings.TRAIN_WEIGHT_DECAY)

            for _ in range(int(refit_epochs)):
                for batch in train_loader:
                    X, y, _ = _unpack_batch(batch)
                    # Feature dropout (if X is Tensor)
                    if isinstance(X, torch.Tensor) and feature_dropout_p > 0.0:
                        X = _feature_dropout(X, feature_dropout_p)
                    X = _to_device(X, device)
                    y = _to_device(y, device)

                    optimizer.zero_grad(set_to_none=True)
                    pred = model(X)
                    if isinstance(pred, (list, tuple)):
                        pred = pred[0]
                    pred = _ensure_tensor_1d(pred)
                    loss = criterion(pred, y)
                    loss.backward()
                    optimizer.step()

        # Evaluation on test point
        P, T = _eval_on_loader(model, test_loader, device)
        if P.numel() == 0:
            continue
        all_preds.append(float(P.squeeze().item()))
        all_targets.append(float(T.squeeze().item()))
        all_indices.append(int(test_idx[0]))

    # Calculate metrics across all test points
    if len(all_preds) == 0:
        metrics = {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "ic": float("nan")}
    else:
        P = torch.tensor(all_preds, dtype=torch.float32)
        T = torch.tensor(all_targets, dtype=torch.float32)
        metrics = {
            "mae": mae(P, T),
            "rmse": rmse(P, T),
            "r2": r2(P, T),
            "ic": ic_spearman(P, T),
        }

    if verbose:
        print(f"[WF] results: MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}  R2={metrics['r2']:.4f}  IC={metrics['ic']:.4f}")
        print(f"[WF] produced {len(all_preds)} predictions")

    return {
        "preds": all_preds,
        "targets": all_targets,
        "indices": all_indices,
        "metrics": metrics,
    }

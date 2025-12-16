# src/eval/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class HuberLoss(nn.Module):
    """
    Huber Loss for regression.
    δ (delta) controls the transition between L2 and L1.
    """
    def __init__(self, delta: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.delta = delta
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        error = pred - target
        abs_error = error.abs()
        quadratic = torch.minimum(abs_error, torch.tensor(self.delta, dtype=abs_error.dtype, device=abs_error.device))
        linear = abs_error - quadratic
        loss = 0.5 * quadratic**2 + self.delta * linear
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

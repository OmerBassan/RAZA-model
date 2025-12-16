# src/eval/metrics.py
"""
Evaluation metrics for regression tasks.
- MAE
- RMSE
- R²
- IC Spearman
"""
import torch


def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    return torch.mean(torch.abs(pred - target)).item()


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return torch.sqrt(torch.mean((pred - target) ** 2)).item()


def r2(pred: torch.Tensor, target: torch.Tensor) -> float:
    target_mean = torch.mean(target)
    ss_tot = torch.sum((target - target_mean) ** 2)
    ss_res = torch.sum((target - pred) ** 2)
    return (1 - ss_res / ss_tot).item()

def ic_spearman(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Information Coefficient (Spearman rank correlation).
    מחזיר את המתאם בין דירוגי התחזיות לערכים האמיתיים.
    """
    if pred.numel() < 2:
        return float('nan')
    pred_rank = torch.argsort(torch.argsort(pred))
    target_rank = torch.argsort(torch.argsort(target))
    cov = torch.cov(torch.stack([pred_rank.float(), target_rank.float()]))
    if cov.numel() < 4 or cov[0,0] == 0 or cov[1,1] == 0:
        return float('nan')
    return (cov[0,1] / torch.sqrt(cov[0,0]*cov[1,1])).item()

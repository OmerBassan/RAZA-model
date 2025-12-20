# src/eval/walkforward.py
"""
Walk-Forward Evaluation for time-ordered financial data.

תואם לפרויקט הקיים:
- לא מסתמך על פונקציות לא קיימות.
- משתמש ב-configuration (cfg) אם רוצים, אך הפרמטרים כולם קיימים עם ברירות מחדל בפונקציה.
- תומך בדאטהסט שמחזיר (X, y) או (X, y, meta) — כפי שממומש ב-trainer.
- מאפשר שני מצבים:
  (A) הערכה בלבד: לא מבצע אימון בכל חלון (ברירת מחדל, יציב ומהיר).
  (B) Refit עדין לכל חלון: מבצע כמה צעדים בודדים של עדכון משקלים (עם Dropout פעיל), כדי לבדוק עמידות.
- כולל "feature dropout" אופציונלי על הקלט (אם X הוא Tensor), כדי לאתגר את המודל.
- מחזיר גם ממוצעי מדדים (MAE/RMSE/R2/IC) וגם סדרת תחזיות לכל נקודת בדיקה.

הערה: עמודת המדינה נקראת אצלנו "country" (לידע כללי באינטגרציה). כאן לא נוגעים בדאטה-פריים ישירות.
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
# כלי עזר פנימיים
# ----------------------------
def _unpack_batch(batch):
    # תומך גם ב-(X,y) וגם ב-(X,y,meta)
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            X, y = batch
            meta = None
        else:
            X, y, meta = batch
        # squeeze ליעד במקרה שהוא בצורה [B,1]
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
    גרסת IC פנימית, כדי לא לשנות קבצים אחרים:
    מחשבת מתאם ספירמן בין pred ל-target.
    """
    if pred.numel() < 2:
        return float("nan")
    # דירוגים
    pr = torch.argsort(torch.argsort(pred))
    tr = torch.argsort(torch.argsort(target))
    pr = pr.float()
    tr = tr.float()
    # מתאם פירסון על הדירוגים
    pr_c = pr - pr.mean()
    tr_c = tr - tr.mean()
    denom = pr_c.norm() * tr_c.norm()
    if denom == 0:
        return float("nan")
    return float(torch.dot(pr_c, tr_c) / denom)


def _feature_dropout(x: torch.Tensor, p: float) -> torch.Tensor:
    """
    מפיל תכונות (עמודות) אקראיות בהסתברות p מבלי לשנות את הממדים:
    מממש ע"י מסכה בינארית ברמת אלמנט. מתאים לנתוני טנזור בצורת [B, D] או [B, T, D].
    """
    if p <= 0.0:
        return x
    if not isinstance(x, torch.Tensor):
        return x
    mask = torch.bernoulli(torch.full_like(x, 1.0 - p))
    return x * mask


# ----------------------------
# ליבת ה-Walk-Forward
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
    מבצע Walk-Forward Evaluation על dataset מסודר בזמן.

    פרמטרים:
    - model: המודל המאומן (ייעשה לו deepcopy אם refit_per_window=True).
    - dataset: כל אובייקט Dataset שתומך באינדוקס כרונולוגי.
    - device: מכשיר ריצה; אם None ייבחר אוטומטית (cuda אם זמין).
    - window: גודל חלון אימון; ברירת מחדל settings.EVAL_TRAIN_WINDOW_WEEKS.
    - stride: צעד הזזה; ברירת מחדל settings.EVAL_TEST_STRIDE_WEEKS.
    - batch_size: גודל באץ' להערכה/אימון בתוך החלון.
    - criterion: פונקציית הפסד; אם None ונעשה refit, תיזרק שגיאה.
    - refit_per_window: אם True, מבצע עדכון משקלים עדין בכל חלון (AdamW).
    - refit_epochs: מספר אפוקים קטנים לכל חלון (ברירת מחדל 3).
    - feature_dropout_p: הסתברות להפלת מאפייני קלט (Data Dropout) בזמן אימון החלון.
    - verbose: הדפסה למסך.

    מחזיר:
    dict עם שדות:
      - "preds": List[float]
      - "targets": List[float]
      - "indices": List[int]  (אינדקסי הבדיקה)
      - "metrics": Dict[str, float]  (MAE/RMSE/R2/IC ממוצעים על כל נקודות הבדיקה)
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

    # הכנה למצב Refit עדין
    base_state = copy.deepcopy(model.state_dict())

    for t in test_points:
        train_idx = list(range(t - window, t))
        test_idx = [t]

        train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=False)
        test_loader  = DataLoader(Subset(dataset, test_idx),  batch_size=1, shuffle=False)

        # נטען משקלי בסיס לפני כל חלון
        model.load_state_dict(base_state)

        if refit_per_window:
            if criterion is None:
                raise ValueError("criterion must be provided when refit_per_window=True")

            model.train()  # מפעיל Dropout בשכבות המודל
            optimizer = optim.AdamW(model.parameters(), lr=settings.TRAIN_LR, weight_decay=settings.TRAIN_WEIGHT_DECAY)

            for _ in range(int(refit_epochs)):
                for batch in train_loader:
                    X, y, _ = _unpack_batch(batch)
                    # Feature dropout (אם X טנזור)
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

        # הערכה על נקודת הבדיקה
        P, T = _eval_on_loader(model, test_loader, device)
        if P.numel() == 0:
            continue
        all_preds.append(float(P.squeeze().item()))
        all_targets.append(float(T.squeeze().item()))
        all_indices.append(int(test_idx[0]))

    # חישוב מדדים על פני כל נקודות הבדיקה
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

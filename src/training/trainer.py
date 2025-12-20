from __future__ import annotations
from typing import Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
import math
import os
import logging
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim

from src.config.settings import settings
from src.eval.losses import HuberLoss
from src.eval.walkforward import walk_forward_evaluate
from src.eval.metrics import mae, rmse, r2, ic_spearman
from src.utils.exceptions import ModelError

logger = logging.getLogger(__name__)

def save_model_checkpoint(model, optimizer=None, epoch=None, name="unified_model", extra: dict | None = None):
    """
    Saves model state_dict + optimizer + extra info.
    """
    checkpoints_dir = settings.CHECKPOINTS_DIR
    os.makedirs(checkpoints_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = checkpoints_dir / f"{name}_{ts}.pt"

    payload = {"model_state_dict": model.state_dict()}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if epoch is not None:
        payload["epoch"] = int(epoch)
    if extra:
        payload.update(extra)

    torch.save(payload, path)
    logger.info(f"Saved checkpoint -> {path}")
    return path


def load_model_checkpoint(model, path, optimizer=None, strict=True):
    """
    Loads weights from a checkpoint file.
    """
    if not os.path.exists(path):
         raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=strict)
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    logger.info(f"Loaded checkpoint <- {path}")
    return ckpt.get("epoch", 0)


# ----------------------------
# EMA (Exponential Moving Avg)
# ----------------------------
class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self.collected: Dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.data.clone()

    def update(self, model: nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            assert name in self.shadow
            new_avg = (1.0 - self.decay) * p.data + self.decay * self.shadow[name]
            self.shadow[name] = new_avg.clone()

    def apply_shadow(self, model: nn.Module):
        self.collected = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.collected[name] = p.data.clone()
            p.data = self.shadow[name].clone()

    def restore(self, model: nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            p.data = self.collected[name].clone()
        self.collected = {}


# --------------- Utilities ---------------
def _to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, (list, tuple)):
        return type(x)(_to_device(t, device) for t in x)
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    return x


def _unpack_batch(batch) -> Tuple[Any, torch.Tensor, Optional[Dict[str, Any]]]:
    """
    Supports two formats:
    1) batch as tuple: (X, y, meta) — Unified DataLoader (X=concat[z_index||z_country] or tuple)
    2) batch as dict: {'z_index','z_country','target', ...} — Legacy format
    Returns X, y, meta. X might be a unified tensor or tuple(z_index, z_country).
    """
    # New format: (X, y, meta)
    if isinstance(batch, (list, tuple)) and len(batch) >= 2:
        X, y = batch[0], batch[1]
        meta = batch[2] if len(batch) > 2 else {}
        return X, y, meta

    # Legacy format: dict
    if isinstance(batch, dict):
        X = (batch["z_index"], batch["z_country"])
        y = batch["target"]
        meta = {k: batch.get(k) for k in ("ticker", "country", "sector", "iso2", "iso3") if k in batch}
        return X, y, meta

    raise TypeError(f"Unsupported batch type: {type(batch)}")


def _ensure_1d(pred: torch.Tensor) -> torch.Tensor:
    if pred.ndim > 1 and pred.shape[-1] == 1:
        return pred.squeeze(-1)
    return pred


def _save_checkpoint(model: nn.Module, path):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)
    except Exception as e:
        logger.warning(f"Failed to save checkpoint: {e}")


# ----------------------------
# Trainer
# ----------------------------
@dataclass
class TrainState:
    epoch: int = 0
    best_metric: float = math.inf  # Lower MAE is better
    best_path: str = str(settings.CHECKPOINT_FILE)
    history: Dict[str, list] = field(default_factory=lambda: {
        "train_loss": [], "val_loss": [], "val_mae": [], "val_rmse": [], "val_r2": []
    })


class Trainer:
    def __init__(self, model: nn.Module):
        """
        Initialize the trainer.
        
        Args:
            model: PyTorch module to train (must be nn.Module)
        """
        if not isinstance(model, nn.Module):
             raise ValueError(f"Model must be an instance of nn.Module, got {type(model)}")
             
        self.model = model
        self.device = torch.device(settings.TRAIN_DEVICE)
        self.model.to(self.device)

        self.criterion = HuberLoss(delta=settings.HUBER_DELTA, reduction="mean")
        self.optimizer = optim.AdamW(self.model.parameters(), lr=settings.TRAIN_LR, weight_decay=settings.TRAIN_WEIGHT_DECAY)
        self.scheduler = self._build_scheduler(self.optimizer, settings.TRAIN_SCHEDULER)
        self.ema = EMA(self.model, decay=settings.EMA_DECAY) if settings.EMA_ENABLED else None

        self.state = TrainState()

    def _build_scheduler(self, optimizer, kind: str):
        kind = (kind or "none").lower()
        if kind == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings.TRAIN_EPOCHS)
        if kind == "reduce_on_plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5, verbose=False)
        return None

    # ------------- One Epoch -------------
    def train_one_epoch(self, loader) -> float:
        """
        Train the model for one epoch.
        
        Args:
            loader: DataLoader instance
            
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss, n = 0.0, 0
        for batch in loader:
            X, y, _ = _unpack_batch(batch)
            X = _to_device(X, self.device)
            y = _to_device(y, self.device)

            self.optimizer.zero_grad(set_to_none=True)
            try:
                # Optimized: UnifiedModel.forward now handles tuple(z_index, z_country) internally
                pred = self.model(X)
            except Exception as e:
                raise ModelError(f"Model forward failed: {e}") from e

            pred = _ensure_1d(pred)
            if pred.shape[0] != y.shape[0]:
                save_model_checkpoint(self.model, optimizer=self.optimizer, epoch=1, name="unified_model_crash")
                raise ValueError(f"Output-target size mismatch: y_pred={pred.shape}, y_true={y.shape}")

            loss = self.criterion(pred, y)
            loss.backward()
            self.optimizer.step()
            if self.ema:
                self.ema.update(self.model)

            total_loss += float(loss.item()) * y.shape[0]
            n += y.shape[0]
        nsafe = max(n, 1)
        return total_loss / nsafe

    @torch.no_grad()
    def validate(self, loader) -> Dict[str, float]:
        """
        Validate the model.
        
        Args:
            loader: DataLoader for validation
            
        Returns:
            Dictionary of metrics (loss, mae, rmse, etc.)
        """
        self.model.eval()
        using_ema = self.ema is not None
        if using_ema:
            self.ema.apply_shadow(self.model)

        total_loss, n = 0.0, 0
        preds, targets = [], []
        for batch in loader:
            X, y, _ = _unpack_batch(batch)
            X = _to_device(X, self.device)
            y = _to_device(y, self.device)

            pred = self.model(X)

            pred = _ensure_1d(pred)
            if pred.shape[0] != y.shape[0]:
                _save_checkpoint(self.model, str(settings.CHECKPOINTS_DIR / "unified_model_crash_val.pt"))
                raise ValueError(f"Output-target size mismatch in validation: y_pred={pred.shape}, y_true={y.shape}")

            loss = self.criterion(pred, y)
            total_loss += float(loss.item()) * y.shape[0]
            n += y.shape[0]

            preds.append(pred.detach().cpu())
            targets.append(y.detach().cpu())

        if using_ema:
            self.ema.restore(self.model)

        if n == 0:
            return {"loss": float("nan"), "mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
            
        P = torch.cat(preds, dim=0)
        T = torch.cat(targets, dim=0)
        return {"loss": total_loss / n, "mae": mae(P, T), "rmse": rmse(P, T), "r2": r2(P, T), "ic": ic_spearman(P, T)}

    # ------------- Fit Loop -------------
    def fit(self, train_loader, val_loader=None) -> Dict[str, list]:
        """
        Run the full training loop with early stopping.
        
        Args:
            train_loader: DataLoader for training
            val_loader: Optional DataLoader for validation
            
        Returns:
            History dictionary containing loss and metrics per epoch
        """
        patience = settings.EARLY_STOPPING_PATIENCE
        no_improve = 0

        for epoch in range(settings.TRAIN_EPOCHS):
            self.state.epoch = epoch + 1

            train_loss = self.train_one_epoch(train_loader)
            self.state.history["train_loss"].append(train_loss)

            if val_loader is not None:
                val_stats = self.validate(val_loader)
                val_loss = val_stats["loss"]
                self.state.history["val_loss"].append(val_loss)
                self.state.history["val_mae"].append(val_stats["mae"])
                self.state.history["val_rmse"].append(val_stats["rmse"])
                self.state.history["val_r2"].append(val_stats["r2"])

                if self.scheduler is not None:
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_loss)
                    else:
                        self.scheduler.step()

                metric = val_stats["mae"]
                if metric < self.state.best_metric:
                    self.state.best_metric = metric
                    _save_checkpoint(self.model, self.state.best_path)
                    no_improve = 0
                else:
                    no_improve += 1

                logger.info(f"[Epoch {self.state.epoch:03d}] train_loss={train_loss:.4f}  "
                      f"val_loss={val_loss:.4f}  MAE={val_stats['mae']:.4f}  "
                      f"RMSE={val_stats['rmse']:.4f}  R2={val_stats['r2']:.4f}  "
                      f"no_improve={no_improve}/{patience}")
                if no_improve >= patience:
                    logger.info("Early stopping.")
                    break
            else:
                if self.scheduler is not None and not isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step()
                logger.info(f"[Epoch {self.state.epoch:03d}] train_loss={train_loss:.4f}")

        if settings.EVAL_WALKFORWARD_ENABLED:
            logger.info("Starting Walk-Forward Evaluation...")
            wf = walk_forward_evaluate(
                self.model,
                train_loader.dataset,
                device=self.device,
                window=settings.EVAL_TRAIN_WINDOW_WEEKS,
                stride=settings.EVAL_TEST_STRIDE_WEEKS,
                batch_size=128,
                criterion=self.criterion,
                refit_per_window=False,
                refit_epochs=3,
                feature_dropout_p=0.0,
                verbose=True,
            )
            logger.info(f"WF metrics: {wf['metrics']}")

        return self.state.history


# -----------------------------
# MAIN (I/O Test)
# -----------------------------
if __name__ == "__main__":
    import sys
    # Add root to path if needed for local run
    sys.path.append(str(settings.PROJECT_ROOT))

    # Delayed imports to avoid circular issues during top-level
    from src.data.dataloader import make_fusion_dataloader
    from src.modeling.fusion_model import build_model
    
    logging.basicConfig(level=logging.INFO)
    logger.info("=== Running Trainer main test ===")

    # 1) Build dataloaders
    try:
        train_loader = make_fusion_dataloader(batch_size=settings.TRAIN_BATCH_SIZE, shuffle=True)
        val_loader   = make_fusion_dataloader(batch_size=settings.TRAIN_BATCH_SIZE, shuffle=False)
    except Exception as e:
        logger.warning(f"Failed to build dataloaders (missing files?): {e}")
        logger.warning("Skipping trainer test.")
        exit(0)

    # 2) Check dimensions from first batch
    try:
        first_batch = next(iter(train_loader))
        X_sample, _, _ = _unpack_batch(first_batch)
    except StopIteration:
        logger.error("Train loader is empty!")
        exit(1)

    d_index_in = 0
    d_country_in = 0
    
    if isinstance(X_sample, (tuple, list)) and len(X_sample) == 2:
        z_idx, z_cty = X_sample
        d_index_in = z_idx.shape[1]
        d_country_in = z_cty.shape[1]
        logger.info(f"Detected dimensions from loader: Index={d_index_in}, Country={d_country_in}")
    else:
        # Fallback for single tensor
        d_index_in = X_sample.shape[1]
        logger.info(f"Detected single input dimension: {d_index_in}")

    # 3) Build Model
    model = build_model(
        d_index_in=d_index_in,
        d_index_out=d_index_in, # Identity essentially if d_in=d_out
        fusion_hidden=[128, 64],
        d_country=d_country_in,
        use_country=(d_country_in > 0),
        country_list=[], # Not needed if we pass embeddings directly
    )

    # 4) Train
    trainer = Trainer(model)
    # Limit epochs for test
    original_epochs = settings.TRAIN_EPOCHS
    settings.TRAIN_EPOCHS = 1
    history = trainer.fit(train_loader, val_loader)
    settings.TRAIN_EPOCHS = original_epochs

    # 5) Summary
    logger.info("=== Training finished ===")
    logger.info(f"Epochs run: {trainer.state.epoch}")
    logger.info(f"Best MAE: {trainer.state.best_metric:.4f}")
    if os.path.exists(trainer.state.best_path):
        logger.info(f"Checkpoint saved at: {trainer.state.best_path}")
    logger.info(f"History keys: {list(history.keys())}")
    logger.info("=== End of Trainer main test ===")

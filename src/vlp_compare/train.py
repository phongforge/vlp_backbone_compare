from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import ExperimentConfig
from .evaluate import errors_3d_m


@dataclass(frozen=True)
class TrainResult:
    history: list[dict[str, float]]
    best_epoch: int
    best_val_3d_error_cm: float | None
    best_checkpoint_path: Path
    final_checkpoint_path: Path


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, *, shuffle: bool, seed: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y.astype(np.float32)))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def learning_rate_for_epoch(epoch: int, cfg: ExperimentConfig) -> float:
    t = cfg.training
    return float(t.lr_a / (1.0 + np.exp(t.lr_c * (epoch - t.lr_b))))


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    cfg: ExperimentConfig,
    device: torch.device,
    output_dir: Path,
    model_name: str,
) -> TrainResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate_for_epoch(1, cfg))
    history: list[dict[str, float]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_val: float | None = None
    started_at = time.perf_counter()
    log_interval = max(1, int(cfg.training.log_interval))

    print(
        f"[{model_name}] training start: epochs={cfg.training.epochs}, "
        f"train_batches={len(train_loader)}, val_batches={0 if val_loader is None else len(val_loader)}, device={device}",
        flush=True,
    )

    for epoch in range(1, cfg.training.epochs + 1):
        epoch_started_at = time.perf_counter()
        lr = learning_rate_for_epoch(epoch, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        train_losses: list[float] = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        row = {
            "epoch": float(epoch),
            "learning_rate": lr,
            "train_loss": float(np.mean(train_losses)),
        }
        if val_loader is None:
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            val_loss, val_error_cm = _validate(model, val_loader, loss_fn, device)
            row["val_loss"] = val_loss
            row["val_mean_3d_error_cm"] = val_error_cm
            if best_val is None or val_error_cm < best_val:
                best_val = val_error_cm
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(row)
        if _should_log_epoch(epoch, cfg.training.epochs, log_interval):
            elapsed = time.perf_counter() - started_at
            epoch_seconds = time.perf_counter() - epoch_started_at
            metric_text = (
                f"val_loss={row['val_loss']:.6f} "
                f"val_mean_3d_error_cm={row['val_mean_3d_error_cm']:.3f} "
                f"best_cm={best_val:.3f}@{best_epoch}"
                if val_loader is not None and best_val is not None
                else "validation=disabled"
            )
            print(
                f"[{model_name}] epoch {epoch:04d}/{cfg.training.epochs} "
                f"lr={lr:.6g} train_loss={row['train_loss']:.6f} "
                f"{metric_text} epoch_s={epoch_seconds:.2f} elapsed_s={elapsed:.1f}",
                flush=True,
            )

    if best_state is None:
        raise RuntimeError("Training did not produce a best checkpoint")

    best_checkpoint_path = output_dir / f"{model_name}_best_checkpoint.pt"
    final_checkpoint_path = output_dir / f"{model_name}_final_checkpoint.pt"
    torch.save({"model_state_dict": best_state, "best_epoch": best_epoch, "best_val_3d_error_cm": best_val}, best_checkpoint_path)
    torch.save({"model_state_dict": model.state_dict(), "epochs": cfg.training.epochs}, final_checkpoint_path)
    model.load_state_dict(best_state)
    save_history_csv(history, output_dir / f"{model_name}_history.csv")
    print(
        f"[{model_name}] training done: best_epoch={best_epoch}, "
        f"best_val_3d_error_cm={'n/a' if best_val is None else f'{best_val:.3f}'}, "
        f"total_s={time.perf_counter() - started_at:.1f}",
        flush=True,
    )
    return TrainResult(
        history=history,
        best_epoch=best_epoch,
        best_val_3d_error_cm=best_val,
        best_checkpoint_path=best_checkpoint_path,
        final_checkpoint_path=final_checkpoint_path,
    )


def save_history_csv(history: list[dict[str, float]], path: Path) -> None:
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def _should_log_epoch(epoch: int, epochs: int, log_interval: int) -> bool:
    return epoch == 1 or epoch == epochs or epoch % log_interval == 0


def _validate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            losses.append(float(loss_fn(pred, yb).detach().cpu()))
            preds.append(pred.cpu().numpy())
            targets.append(yb.cpu().numpy())
    y_pred = np.vstack(preds)
    y_true = np.vstack(targets)
    return float(np.mean(losses)), float(np.mean(errors_3d_m(y_pred, y_true)) * 100.0)

#### End of file ####

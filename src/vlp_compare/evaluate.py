from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class Metrics:
    mse: float
    mean_3d_error_cm: float
    median_3d_error_cm: float
    p95_3d_error_cm: float
    max_3d_error_cm: float
    inference_time_ms_per_sample: float


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def errors_3d_m(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    pred = np.asarray(y_pred, dtype=np.float64)
    true = np.asarray(y_true, dtype=np.float64)
    if pred.shape != true.shape or pred.ndim != 2 or pred.shape[1] != 3:
        raise ValueError(f"Expected y_pred and y_true shapes (N, 3), got {pred.shape} and {true.shape}")
    return np.linalg.norm(pred - true, axis=1)


def metrics_from_predictions(y_pred: np.ndarray, y_true: np.ndarray, inference_time_ms_per_sample: float = 0.0) -> Metrics:
    errors_cm = errors_3d_m(y_pred, y_true) * 100.0
    mse = float(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2))
    return Metrics(
        mse=mse,
        mean_3d_error_cm=float(np.mean(errors_cm)),
        median_3d_error_cm=float(np.median(errors_cm)),
        p95_3d_error_cm=float(np.percentile(errors_cm, 95)),
        max_3d_error_cm=float(np.max(errors_cm)),
        inference_time_ms_per_sample=float(inference_time_ms_per_sample),
    )


def evaluate_model(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device, batch_size: int = 512) -> tuple[np.ndarray, Metrics]:
    model.eval()
    dataset = TensorDataset(torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y.astype(np.float32)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds: list[np.ndarray] = []
    start = time.perf_counter()
    with torch.no_grad():
        for xb, _ in loader:
            pred = model(xb.to(device)).cpu().numpy()
            preds.append(pred)
    elapsed = time.perf_counter() - start
    y_pred = np.vstack(preds)
    ms_per_sample = elapsed * 1000.0 / max(1, len(dataset))
    return y_pred, metrics_from_predictions(y_pred, y, ms_per_sample)


def error_by_height(y_pred: np.ndarray, y_true: np.ndarray) -> list[dict[str, float]]:
    errors_cm = errors_3d_m(y_pred, y_true) * 100.0
    rows: list[dict[str, float]] = []
    for height in np.unique(np.round(y_true[:, 2], decimals=10)):
        mask = np.isclose(y_true[:, 2], height)
        rows.append(
            {
                "height_m": float(height),
                "mean_3d_error_cm": float(np.mean(errors_cm[mask])),
                "median_3d_error_cm": float(np.median(errors_cm[mask])),
                "p95_3d_error_cm": float(np.percentile(errors_cm[mask], 95)),
                "n_samples": int(mask.sum()),
            }
        )
    return rows

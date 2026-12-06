from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MinMaxScaler:
    min_: np.ndarray
    max_: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        denom = np.where((self.max_ - self.min_) == 0.0, 1.0, self.max_ - self.min_)
        return ((X - self.min_) / denom).astype(np.float32)


def fit_minmax(X_train: np.ndarray) -> MinMaxScaler:
    if X_train.ndim != 3 or X_train.shape[1:] != (3, 2):
        raise AssertionError(f"Expected train input shape (N, 3, 2), got {X_train.shape}")
    return MinMaxScaler(
        min_=np.asarray(X_train.min(), dtype=np.float32),
        max_=np.asarray(X_train.max(), dtype=np.float32),
    )


def normalize_inputs(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]:
    scaler = fit_minmax(X_train)
    return scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test), scaler

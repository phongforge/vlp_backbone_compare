from __future__ import annotations

import numpy as np

from .channel import make_wall_elements, received_power_for_point
from .config import ExperimentConfig


def make_reference_trajectory(cfg: ExperimentConfig, *, points_per_segment: int = 32, z_m: float | None = None) -> np.ndarray:
    """Create a deterministic reference path for trajectory-tracking visualization."""

    length, width, _ = cfg.room.size_m
    z_min, z_max = cfg.room.positioning_height_m
    z_value = 0.96 if z_m is None else float(z_m)
    z_value = float(np.clip(z_value, z_min, z_max))
    margin = min(0.6, length * 0.15, width * 0.15)
    path_vertices = np.array(
        [
            [margin, margin, z_value],
            [length - margin, margin, z_value],
            [length - margin, width * 0.5, z_value],
            [length * 0.5, width * 0.5, z_value],
            [margin, width - margin, z_value],
            [length - margin, width - margin, z_value],
        ],
        dtype=np.float64,
    )
    return _interpolate_path_vertices(path_vertices, points_per_segment=points_per_segment)


def trajectory_features(points: np.ndarray, cfg: ExperimentConfig) -> np.ndarray:
    walls = make_wall_elements(cfg) if cfg.channel.include_nlos else None
    X = np.empty((points.shape[0], 3, 2), dtype=np.float32)
    for idx, point in enumerate(points):
        X[idx] = received_power_for_point(point, cfg, walls).astype(np.float32)
    return X


def prediction_rows(y_true: np.ndarray, y_pred: np.ndarray, *, index_name: str = "sample_index") -> list[dict[str, float | int]]:
    diff = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    error_3d_cm = np.linalg.norm(diff, axis=1) * 100.0
    error_xy_cm = np.linalg.norm(diff[:, :2], axis=1) * 100.0
    error_z_cm = diff[:, 2] * 100.0
    rows: list[dict[str, float | int]] = []
    for idx in range(len(y_true)):
        rows.append(
            {
                index_name: int(idx),
                "true_x_m": float(y_true[idx, 0]),
                "true_y_m": float(y_true[idx, 1]),
                "true_z_m": float(y_true[idx, 2]),
                "pred_x_m": float(y_pred[idx, 0]),
                "pred_y_m": float(y_pred[idx, 1]),
                "pred_z_m": float(y_pred[idx, 2]),
                "error_3d_cm": float(error_3d_cm[idx]),
                "error_xy_cm": float(error_xy_cm[idx]),
                "error_z_cm": float(error_z_cm[idx]),
            }
        )
    return rows


def _interpolate_path_vertices(path_vertices: np.ndarray, *, points_per_segment: int) -> np.ndarray:
    if len(path_vertices) < 2:
        raise ValueError("Need at least two path vertices for a trajectory")
    points: list[np.ndarray] = []
    for idx in range(len(path_vertices) - 1):
        start = path_vertices[idx]
        end = path_vertices[idx + 1]
        endpoint = idx == len(path_vertices) - 2
        ts = np.linspace(0.0, 1.0, points_per_segment, endpoint=endpoint, dtype=np.float64)
        if idx > 0:
            ts = ts[1:]
        segment = start[None, :] * (1.0 - ts[:, None]) + end[None, :] * ts[:, None]
        points.append(segment)
    return np.vstack(points).astype(np.float64)

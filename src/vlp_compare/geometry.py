from __future__ import annotations

import numpy as np

from .config import ExperimentConfig


def led_positions(cfg: ExperimentConfig) -> np.ndarray:
    positions = np.asarray(cfg.leds.positions_m, dtype=np.float64)
    if positions.shape != (2, 3):
        raise ValueError(f"VLP setup requires exactly 2 fixed LEDs, got {positions.shape}")
    return positions


def compute_pd_positions(reference_point: np.ndarray, cfg: ExperimentConfig) -> np.ndarray:
    point = np.asarray(reference_point, dtype=np.float64)
    if point.shape != (3,):
        raise ValueError(f"Reference point must have shape (3,), got {point.shape}")

    radius = cfg.receiver.radius_m
    beta = cfg.receiver.arc_length_m / radius
    horizontal_offset = radius * np.sin(beta)
    vertical_drop = radius * (1.0 - np.cos(beta))
    alpha = np.deg2rad(np.asarray(cfg.receiver.pd_azimuth_deg, dtype=np.float64))

    pd = np.empty((3, 3), dtype=np.float64)
    pd[:, 0] = point[0] + horizontal_offset * np.cos(alpha)
    pd[:, 1] = point[1] + horizontal_offset * np.sin(alpha)
    pd[:, 2] = point[2] - vertical_drop
    return pd


def compute_pd_normals(cfg: ExperimentConfig) -> np.ndarray:
    beta = cfg.receiver.arc_length_m / cfg.receiver.radius_m
    alpha = np.deg2rad(np.asarray(cfg.receiver.pd_azimuth_deg, dtype=np.float64))

    normals = np.empty((3, 3), dtype=np.float64)
    normals[:, 0] = np.cos(alpha) * np.sin(beta)
    normals[:, 1] = np.sin(alpha) * np.sin(beta)
    normals[:, 2] = np.cos(beta)
    return normals


def make_grid_points(cfg: ExperimentConfig, step: float) -> np.ndarray:
    length, width, _ = cfg.room.size_m
    z_min, z_max = cfg.room.positioning_height_m
    x = _inclusive_axis(0.0, length, step)
    y = _inclusive_axis(0.0, width, step)
    z = _inclusive_axis(z_min, z_max, step)
    xx, yy, zz = np.meshgrid(x, y, z, indexing="xy")
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]).astype(np.float64)


def assert_grid_step(points: np.ndarray, step: float, *, name: str) -> None:
    points = np.asarray(points, dtype=np.float64)
    for axis in range(3):
        unique = np.unique(np.round(points[:, axis], decimals=10))
        if unique.size <= 1:
            continue
        diffs = np.diff(unique)
        if not np.allclose(diffs, step, atol=1e-8):
            raise AssertionError(f"{name} axis {axis} does not use grid step {step}: {np.unique(np.round(diffs, 10))[:5]}")


def _inclusive_axis(start: float, stop: float, step: float) -> np.ndarray:
    count = int(np.floor((stop - start) / step + 1e-12)) + 1
    values = start + step * np.arange(count, dtype=np.float64)
    return np.round(values[values <= stop + 1e-10], decimals=10)

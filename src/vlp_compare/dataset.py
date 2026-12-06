from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channel import make_wall_elements, received_power_for_point
from .config import ExperimentConfig
from .geometry import assert_grid_step, make_grid_points


@dataclass(frozen=True)
class VLPDataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_points: np.ndarray
    test_points: np.ndarray


FEATURE_NAMES = ("P11", "P12", "P21", "P22", "P31", "P32")


def generate_dataset(cfg: ExperimentConfig) -> VLPDataset:
    train_points = make_grid_points(cfg, cfg.dataset.train_grid_step_m)
    test_points = make_grid_points(cfg, cfg.dataset.test_grid_step_m)
    assert_grid_step(train_points, cfg.dataset.train_grid_step_m, name="train")
    assert_grid_step(test_points, cfg.dataset.test_grid_step_m, name="test")

    walls = make_wall_elements(cfg) if cfg.channel.include_nlos else None
    X_train = _features_for_points(train_points, cfg, walls)
    X_test = _features_for_points(test_points, cfg, walls)
    y_train = train_points.astype(np.float32)
    y_test = test_points.astype(np.float32)

    _assert_vlp_shapes(X_train, y_train, X_test, y_test)
    return VLPDataset(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        train_points=train_points,
        test_points=test_points,
    )


def make_validation_split(n_samples: int, validation_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if validation_fraction == 0.0:
        return np.arange(n_samples), np.empty(0, dtype=int)
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    val_size = max(1, int(round(n_samples * validation_fraction)))
    val_idx = np.sort(indices[:val_size])
    train_idx = np.sort(indices[val_size:])
    if np.intersect1d(train_idx, val_idx).size:
        raise AssertionError("Validation split overlaps training split")
    return train_idx, val_idx


def augment_training_set(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    train_points: np.ndarray,
    cfg: ExperimentConfig,
    backbone: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int | float | bool]]:
    summary: dict[str, int | float | bool] = {
        "enabled": False,
        "top_boundary_plane_points": 0,
        "top_band_random_points": 0,
    }
    if not _augmentation_enabled_for_backbone(cfg, backbone):
        return X_fit, y_fit, summary

    aug_points = _top_augmentation_points(train_points, cfg)
    if aug_points.size == 0:
        return X_fit, y_fit, summary

    walls = make_wall_elements(cfg) if cfg.channel.include_nlos else None
    X_aug = _features_for_points(aug_points, cfg, walls)
    y_aug = aug_points.astype(np.float32)
    summary.update(
        {
            "enabled": True,
            "top_boundary_plane_points": int(_top_boundary_plane_count(train_points, cfg)),
            "top_band_random_points": int(max(0, cfg.dataset.top_band_random_points)),
            "total_augmented_points": int(len(aug_points)),
            "base_training_points": int(len(X_fit)),
            "final_training_points": int(len(X_fit) + len(aug_points)),
        }
    )
    return np.concatenate([X_fit, X_aug], axis=0), np.concatenate([y_fit, y_aug], axis=0), summary


def assert_same_arrays(reference: np.ndarray, candidate: np.ndarray, *, name: str) -> None:
    if reference.shape != candidate.shape or not np.array_equal(reference, candidate):
        raise AssertionError(f"{name} changed between backbone runs")


def _features_for_points(points: np.ndarray, cfg: ExperimentConfig, walls: object | None) -> np.ndarray:
    X = np.empty((points.shape[0], 3, 2), dtype=np.float32)
    for idx, point in enumerate(points):
        X[idx] = received_power_for_point(point, cfg, walls).astype(np.float32)
    return X


def _top_augmentation_points(train_points: np.ndarray, cfg: ExperimentConfig) -> np.ndarray:
    chunks: list[np.ndarray] = []
    if cfg.dataset.augment_top_boundary_plane:
        chunks.append(_top_boundary_plane(train_points, cfg))
    random_count = max(0, int(cfg.dataset.top_band_random_points))
    if random_count:
        chunks.append(_top_band_random_points(train_points, cfg, random_count))
    if not chunks:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(chunks).astype(np.float64)


def _augmentation_enabled_for_backbone(cfg: ExperimentConfig, backbone: str | None) -> bool:
    has_augmentation = cfg.dataset.augment_top_boundary_plane or cfg.dataset.top_band_random_points > 0
    if not has_augmentation:
        return False
    selected = tuple(cfg.dataset.augmentation_backbones)
    if not selected or backbone is None:
        return True
    return backbone in selected


def _top_boundary_plane_count(train_points: np.ndarray, cfg: ExperimentConfig) -> int:
    if not cfg.dataset.augment_top_boundary_plane:
        return 0
    return int(np.unique(train_points[:, 0]).size * np.unique(train_points[:, 1]).size)


def _top_boundary_plane(train_points: np.ndarray, cfg: ExperimentConfig) -> np.ndarray:
    xs = np.unique(train_points[:, 0])
    ys = np.unique(train_points[:, 1])
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    return np.column_stack(
        [
            xx.ravel(),
            yy.ravel(),
            np.full(xx.size, cfg.room.positioning_height_m[1], dtype=np.float64),
        ]
    )


def _top_band_random_points(train_points: np.ndarray, cfg: ExperimentConfig, count: int) -> np.ndarray:
    length, width, _ = cfg.room.size_m
    _, z_max = cfg.room.positioning_height_m
    z_min = cfg.dataset.top_band_min_height_m
    if z_min is None:
        z_min = float(np.max(train_points[:, 2]))
    if not 0.0 <= z_min <= z_max:
        raise ValueError(f"top_band_min_height_m must be within the positioning height range, got {z_min}")
    rng = np.random.default_rng(cfg.seed + int(cfg.dataset.top_band_seed_offset))
    return np.column_stack(
        [
            rng.uniform(0.0, length, count),
            rng.uniform(0.0, width, count),
            rng.uniform(float(z_min), z_max, count),
        ]
    )


def _assert_vlp_shapes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> None:
    if X_train.ndim != 3 or X_train.shape[1:] != (3, 2):
        raise AssertionError(f"Expected X_train shape (N, 3, 2), got {X_train.shape}")
    if X_test.ndim != 3 or X_test.shape[1:] != (3, 2):
        raise AssertionError(f"Expected X_test shape (N, 3, 2), got {X_test.shape}")
    if y_train.ndim != 2 or y_train.shape[1] != 3:
        raise AssertionError(f"Expected y_train shape (N, 3), got {y_train.shape}")
    if y_test.ndim != 2 or y_test.shape[1] != 3:
        raise AssertionError(f"Expected y_test shape (N, 3), got {y_test.shape}")
    if X_train.shape[-1] == 7 or X_test.shape[-1] == 7:
        raise AssertionError("7-channel features are not allowed in this controlled experiment")
    if len(FEATURE_NAMES) != 6 or any("dpp" in name.lower() or "coord" in name.lower() for name in FEATURE_NAMES):
        raise AssertionError("Only received-power features Pij are allowed; DPP and coordinate maps are not allowed")

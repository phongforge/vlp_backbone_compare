from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .config import ExperimentConfig, load_config, save_config_yaml, with_overrides
from .dataset import FEATURE_NAMES, VLPDataset, assert_same_arrays, augment_training_set, generate_dataset, make_validation_split
from .evaluate import error_by_height, evaluate_model, metrics_from_predictions, parameter_count
from .io_utils import git_commit_hash, package_versions, timestamped_run_dir, write_csv, write_json
from .models import CNNRegressor, GRURegressor
from .plots import (
    errors_cm,
    plot_error_cdf,
    plot_training_curve,
    plot_trajectory_along_cross_error_over_step,
    plot_trajectory_axis_error_over_step,
    plot_trajectory_error_colored_xy,
    plot_trajectory_error_over_step,
    plot_trajectory_residual_vectors_xy,
    plot_trajectory_tracking_3d,
    plot_trajectory_tracking_xy,
)
from .preprocessing import MinMaxScaler, fit_minmax, normalize_inputs
from .seed import set_global_seed
from .train import make_loader, train_model
from .trajectory import make_reference_trajectory, prediction_rows, trajectory_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_DIR = PROJECT_ROOT / "configs"


@dataclass(frozen=True)
class PreparedBackboneData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray | None
    y_val: np.ndarray | None
    X_test: np.ndarray
    y_test_model: np.ndarray
    input_scaler: MinMaxScaler
    inverse_target: Callable[[np.ndarray], np.ndarray]
    clip_predictions: bool
    training_samples: int
    validation_samples: int
    augmentation_summary: dict[str, int | float | bool]
    training_options: dict[str, bool]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    scenarios = ["los", "los_nlos"] if args.scenario == "both" else [args.scenario]
    aggregate_rows: list[dict[str, object]] = []
    aggregate_summary: dict[str, object] = {}
    for scenario in scenarios:
        cfg = _load_scenario_config(scenario)
        cfg = with_overrides(cfg, epochs=args.epochs, seed=args.seed, log_interval=args.log_interval)
        rows, summary = run_scenario(cfg, args.backbones, RESULTS_DIR)
        aggregate_rows.extend(rows)
        aggregate_summary[scenario] = summary

    if aggregate_rows:
        write_csv(aggregate_rows, RESULTS_DIR / "backbone_results.csv")
        write_json(aggregate_summary, RESULTS_DIR / "backbone_summary.json")
    return 0


def run_scenario(cfg: ExperimentConfig, backbones: list[str], results_dir: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    set_global_seed(cfg.seed)
    run_dir = timestamped_run_dir(results_dir, cfg.scenario)
    save_config_yaml(cfg, run_dir / "config.yaml")
    print(f"Scenario: {cfg.scenario}", flush=True)
    print(f"Run directory: {run_dir}", flush=True)

    dataset = generate_dataset(cfg)
    print(f"Dataset sizes: train_grid={len(dataset.X_train)}, test_grid={len(dataset.X_test)}", flush=True)
    print(f"X_train shape: {dataset.X_train.shape}", flush=True)
    print(f"y_train shape: {dataset.y_train.shape}", flush=True)
    print(f"X_test shape:  {dataset.X_test.shape}", flush=True)
    print(f"y_test shape:  {dataset.y_test.shape}", flush=True)

    train_idx, val_idx = make_validation_split(len(dataset.X_train), cfg.dataset.validation_fraction, cfg.seed)

    device = _resolve_device(cfg.training.device)
    print(f"Resolved device: {device}", flush=True)
    rows: list[dict[str, object]] = []
    summary: dict[str, object] = {
        "scenario": cfg.scenario,
        "seed": cfg.seed,
        "git_commit": git_commit_hash(PROJECT_ROOT.parent),
        "packages": package_versions(["numpy", "torch", "matplotlib", "pyyaml"]),
        "run_dir": str(run_dir),
        "dataset": {
            "X_train_shape": list(dataset.X_train.shape),
            "y_train_shape": list(dataset.y_train.shape),
            "X_test_shape": list(dataset.X_test.shape),
            "y_test_shape": list(dataset.y_test.shape),
            "train_grid_step_m": cfg.dataset.train_grid_step_m,
            "test_grid_step_m": cfg.dataset.test_grid_step_m,
            "validation_fraction": cfg.dataset.validation_fraction,
            "base_training_samples": int(len(train_idx)),
            "validation_samples": int(len(val_idx)),
            "feature_names": list(FEATURE_NAMES),
        },
        "models": {},
    }
    predictions: dict[str, np.ndarray] = {}
    error_curves: dict[str, np.ndarray] = {}
    trajectory_points = make_reference_trajectory(cfg)
    trajectory_X_raw = trajectory_features(trajectory_points, cfg)
    trajectory_predictions: dict[str, np.ndarray] = {}
    reference_arrays = {
        "X_train": dataset.X_train.copy(),
        "X_test": dataset.X_test.copy(),
        "y_train": dataset.y_train.copy(),
        "y_test": dataset.y_test.copy(),
    }

    for backbone in backbones:
        assert_same_arrays(reference_arrays["X_train"], dataset.X_train, name="X_train")
        assert_same_arrays(reference_arrays["X_test"], dataset.X_test, name="X_test")
        assert_same_arrays(reference_arrays["y_train"], dataset.y_train, name="y_train")
        assert_same_arrays(reference_arrays["y_test"], dataset.y_test, name="y_test")
        model = _build_model(backbone)
        count = parameter_count(model)
        print(f"{backbone.upper()} parameter count: {count}", flush=True)
        prepared = _prepare_backbone_data(cfg, dataset, train_idx, val_idx, backbone)

        train_loader = make_loader(prepared.X_train, prepared.y_train, cfg.training.batch_size, shuffle=True, seed=cfg.seed)
        val_loader = (
            None
            if prepared.X_val is None or prepared.y_val is None
            else make_loader(prepared.X_val, prepared.y_val, cfg.training.batch_size, shuffle=False, seed=cfg.seed)
        )
        train_result = train_model(model, train_loader, val_loader, cfg, device, run_dir, backbone)
        y_pred_model, eval_metrics = evaluate_model(model, prepared.X_test, prepared.y_test_model, device, cfg.training.batch_size)
        y_pred = prepared.inverse_target(y_pred_model)
        if prepared.clip_predictions:
            y_pred = _clip_predictions_to_room(y_pred, cfg)
        metrics = metrics_from_predictions(
            y_pred,
            dataset.y_test,
            inference_time_ms_per_sample=eval_metrics.inference_time_ms_per_sample,
        )
        predictions[backbone] = y_pred
        error_curves[backbone] = errors_cm(y_pred, dataset.y_test)
        plot_training_curve(train_result.history, run_dir / f"training_curve_{backbone}.png", f"{cfg.scenario.upper()} {backbone.upper()} training")
        write_csv(prediction_rows(dataset.y_test, y_pred), run_dir / f"predictions_{backbone}.csv")

        trajectory_pred_model = _predict_model(
            model,
            prepared.input_scaler.transform(trajectory_X_raw),
            device,
            cfg.training.batch_size,
        )
        trajectory_pred = prepared.inverse_target(trajectory_pred_model)
        if prepared.clip_predictions:
            trajectory_pred = _clip_predictions_to_room(trajectory_pred, cfg)
        trajectory_predictions[backbone] = trajectory_pred
        write_csv(prediction_rows(trajectory_points, trajectory_pred, index_name="step"), run_dir / f"trajectory_{backbone}.csv")

        row = {
            "scenario": cfg.scenario,
            "model_name": model.__class__.__name__,
            "backbone": backbone,
            "input_shape": "(3, 2)",
            "output_shape": "(3,)",
            "parameter_count": count,
            "mse": metrics.mse,
            "mean_3d_error_cm": metrics.mean_3d_error_cm,
            "median_3d_error_cm": metrics.median_3d_error_cm,
            "p95_3d_error_cm": metrics.p95_3d_error_cm,
            "max_3d_error_cm": metrics.max_3d_error_cm,
            "inference_time_ms_per_sample": metrics.inference_time_ms_per_sample,
            "inference_timing_source": "training run forward pass",
        }
        rows.append(row)
        summary["models"][backbone] = {
            **row,
            "training_samples": prepared.training_samples,
            "validation_samples": prepared.validation_samples,
            "augmentation": prepared.augmentation_summary,
            "training_options": prepared.training_options,
            "best_epoch": train_result.best_epoch,
            "best_val_3d_error_cm": train_result.best_val_3d_error_cm,
            "best_checkpoint": str(train_result.best_checkpoint_path),
            "final_checkpoint": str(train_result.final_checkpoint_path),
        }
        print(
            f"{backbone.upper()} metrics: mean={metrics.mean_3d_error_cm:.3f} cm, "
            f"median={metrics.median_3d_error_cm:.3f} cm, p95={metrics.p95_3d_error_cm:.3f} cm, "
            f"mse={metrics.mse:.6f}, inference={metrics.inference_time_ms_per_sample:.4f} ms/sample",
            flush=True,
        )

    cdf_name = f"cdf_gru_vs_cnn_{cfg.scenario}.png"
    plot_error_cdf(error_curves, run_dir / "cdf_gru_vs_cnn.png", f"{cfg.scenario.upper()} 3D error CDF")
    plot_error_cdf(error_curves, results_dir / cdf_name, f"{cfg.scenario.upper()} 3D error CDF")
    write_csv(rows, run_dir / "metrics.csv")
    write_json(summary, run_dir / "summary.json")

    height_rows: list[dict[str, object]] = []
    for backbone, y_pred in predictions.items():
        for row in error_by_height(y_pred, dataset.y_test):
            height_rows.append({"scenario": cfg.scenario, "backbone": backbone, **row})
    write_csv(height_rows, run_dir / "error_by_height.csv")
    write_csv(height_rows, results_dir / f"error_by_height_{cfg.scenario}.csv")
    if trajectory_predictions:
        plot_trajectory_tracking_xy(
            trajectory_points,
            trajectory_predictions,
            run_dir / "trajectory_tracking_xy.png",
            f"{cfg.scenario.upper()} trajectory tracking",
        )
        plot_trajectory_residual_vectors_xy(
            trajectory_points,
            trajectory_predictions,
            run_dir / "trajectory_residual_vectors_xy.png",
            f"{cfg.scenario.upper()} trajectory residual vectors",
        )
        plot_trajectory_error_colored_xy(
            trajectory_points,
            trajectory_predictions,
            run_dir / "trajectory_error_colored_xy.png",
            f"{cfg.scenario.upper()} error-colored trajectory",
        )
        plot_trajectory_error_over_step(
            trajectory_points,
            trajectory_predictions,
            run_dir / "trajectory_error_over_step.png",
            f"{cfg.scenario.upper()} trajectory tracking error",
        )
        plot_trajectory_along_cross_error_over_step(
            trajectory_points,
            trajectory_predictions,
            run_dir / "trajectory_along_cross_error_over_step.png",
            f"{cfg.scenario.upper()} along/cross-track trajectory error",
        )
        plot_trajectory_tracking_3d(
            trajectory_points,
            trajectory_predictions,
            run_dir / "trajectory_tracking_3d.png",
            f"{cfg.scenario.upper()} 3D trajectory tracking",
        )
        plot_trajectory_axis_error_over_step(
            trajectory_points,
            trajectory_predictions,
            run_dir / "trajectory_axis_error_over_step.png",
            f"{cfg.scenario.upper()} trajectory axis error",
        )

    print(f"Saved metrics: {run_dir / 'metrics.csv'}", flush=True)
    print(f"Saved summary: {run_dir / 'summary.json'}", flush=True)
    print(f"Saved CDF plot: {run_dir / 'cdf_gru_vs_cnn.png'}", flush=True)
    return rows, summary


def _prepare_backbone_data(
    cfg: ExperimentConfig,
    dataset: VLPDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    backbone: str,
) -> PreparedBackboneData:
    X_fit = dataset.X_train[train_idx]
    y_fit = dataset.y_train[train_idx]
    X_fit, y_fit, augmentation_summary = augment_training_set(X_fit, y_fit, dataset.train_points, cfg, backbone)

    if val_idx.size:
        X_val_raw = dataset.X_train[val_idx]
        y_val_raw = dataset.y_train[val_idx]
        X_train, X_val, X_test, input_scaler = normalize_inputs(X_fit, X_val_raw, dataset.X_test)
    else:
        y_val_raw = None
        input_scaler = fit_minmax(X_fit)
        X_train = input_scaler.transform(X_fit)
        X_val = None
        X_test = input_scaler.transform(dataset.X_test)

    normalize_targets = _option_enabled_for_backbone(cfg.training.normalize_targets, cfg.training.normalize_target_backbones, backbone)
    clip_predictions = _option_enabled_for_backbone(
        cfg.training.clip_predictions_to_room,
        cfg.training.clip_prediction_backbones,
        backbone,
    )
    target_transform = _target_transform(cfg, normalize_targets)
    y_train = target_transform["transform"](y_fit)
    y_val = None if y_val_raw is None else target_transform["transform"](y_val_raw)
    y_test_model = target_transform["transform"](dataset.y_test)

    return PreparedBackboneData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test_model=y_test_model,
        input_scaler=input_scaler,
        inverse_target=target_transform["inverse_transform"],
        clip_predictions=clip_predictions,
        training_samples=int(len(X_fit)),
        validation_samples=int(len(val_idx)),
        augmentation_summary=augmentation_summary,
        training_options={
            "normalize_targets": bool(normalize_targets),
            "clip_predictions_to_room": bool(clip_predictions),
        },
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Controlled GRU-vs-CNN VLP backbone comparison.")
    parser.add_argument("--scenario", choices=["los", "los_nlos", "both"], default="los")
    parser.add_argument("--backbones", nargs="+", choices=["gru", "cnn"], default=["gru", "cnn"])
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs, useful for smoke tests.")
    parser.add_argument("--log-interval", type=int, default=None, help="Print training progress every N epochs.")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed.")
    return parser.parse_args(argv)


def _option_enabled_for_backbone(global_enabled: bool, selected_backbones: tuple[str, ...], backbone: str) -> bool:
    if selected_backbones:
        return backbone in selected_backbones
    return bool(global_enabled)


def _target_transform(cfg: ExperimentConfig, normalize_targets: bool) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    if not normalize_targets:
        return {
            "transform": lambda y: y,
            "inverse_transform": lambda y: y,
        }
    target_min = np.array([0.0, 0.0, cfg.room.positioning_height_m[0]], dtype=np.float32)
    target_max = np.array([cfg.room.size_m[0], cfg.room.size_m[1], cfg.room.positioning_height_m[1]], dtype=np.float32)
    target_scale = target_max - target_min

    def transform(y: np.ndarray) -> np.ndarray:
        return ((y - target_min) / target_scale).astype(np.float32)

    def inverse_transform(y: np.ndarray) -> np.ndarray:
        return (y * target_scale + target_min).astype(np.float32)

    return {
        "transform": transform,
        "inverse_transform": inverse_transform,
    }


def _clip_predictions_to_room(y_pred: np.ndarray, cfg: ExperimentConfig) -> np.ndarray:
    lower = np.array([0.0, 0.0, cfg.room.positioning_height_m[0]], dtype=np.float32)
    upper = np.array([cfg.room.size_m[0], cfg.room.size_m[1], cfg.room.positioning_height_m[1]], dtype=np.float32)
    return np.clip(y_pred, lower, upper).astype(np.float32)


def _predict_model(model: torch.nn.Module, X: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size].astype(np.float32)).to(device)
            preds.append(model(xb).cpu().numpy())
    return np.vstack(preds)


def _load_scenario_config(scenario: str) -> ExperimentConfig:
    path = CONFIG_DIR / ("los_nlos.yaml" if scenario == "los_nlos" else "los.yaml")
    return load_config(path)


def _build_model(backbone: str) -> torch.nn.Module:
    if backbone == "gru":
        return GRURegressor()
    if backbone == "cnn":
        return CNNRegressor()
    raise ValueError(f"Unknown backbone: {backbone}")


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        if _cuda_is_usable():
            return torch.device("cuda")
        if _truthy(os.getenv("VLP_REQUIRE_GPU", "false")):
            raise RuntimeError("GPU is required for this run, but CUDA is not usable.")
        return torch.device("cpu")
    return torch.device(device)


def _cuda_is_usable() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        probe = torch.zeros(1, device="cuda")
        _ = probe + 1
        torch.cuda.synchronize()
    except Exception as exc:
        print(f"CUDA is visible but not usable, falling back to CPU: {exc}", flush=True)
        return False
    return True


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .io_utils import write_csv
from .paper_outputs import generate_paper_artifacts
from .plots import (
    plot_trajectory_along_cross_error_over_step,
    plot_trajectory_axis_error_over_step,
    plot_trajectory_error_colored_xy,
    plot_trajectory_error_over_step,
    plot_trajectory_residual_vectors_xy,
    plot_trajectory_tracking_3d,
    plot_trajectory_tracking_xy,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "results"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "visualizations" / "visualize_results"
DEFAULT_XY_SLICE_Z_M = 0.96


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_DIR
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("--output-dir must not be the same directory as --input-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.generate_trajectories_from_checkpoints:
        generated = _generate_trajectory_csv_from_checkpoints(input_dir)
        if generated:
            print(f"Generated {generated} trajectory CSV files from checkpoints", flush=True)

    result_rows = _read_csv_dicts(_find_required(input_dir, "backbone_results.csv"))
    selected_run_dirs = _select_latest_complete_run_directories(input_dir, result_rows)
    _plot_metric_bars(result_rows, output_dir)
    _plot_mse_bars(result_rows, output_dir)

    height_files = sorted(input_dir.glob("error_by_height_*.csv"))
    for path in height_files:
        rows = _read_csv_dicts(path)
        if rows:
            scenario = _scenario_from_height_filename(path)
            _plot_error_by_height(rows, output_dir / f"error_by_height_{scenario}.png", scenario)

    _plot_training_histories(input_dir, output_dir)
    _copy_existing_cdf_plots(input_dir, output_dir)
    prediction_files = sorted(path for run_dir in selected_run_dirs for path in run_dir.glob("predictions_*.csv"))
    if prediction_files:
        _plot_cdf_from_prediction_outputs(prediction_files, output_dir)
        _plot_prediction_outputs(prediction_files, output_dir, z_slice=args.z_slice)
    trajectory_files = sorted(path for run_dir in selected_run_dirs for path in run_dir.glob("trajectory_*.csv"))
    if trajectory_files:
        _plot_trajectory_outputs(trajectory_files, output_dir)
    _copy_existing_trajectory_plots(input_dir, output_dir)

    _write_report(output_dir, input_dir, result_rows, height_files, prediction_files, trajectory_files)
    _write_figure_layout_qa(output_dir, result_rows)
    _write_figure_style_qa(output_dir)
    generate_paper_artifacts(input_dir, output_dir, result_rows, height_files, prediction_files, trajectory_files)
    print(f"Saved result visualizations: {output_dir}", flush=True)
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize trained VLP result artifacts.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="Directory containing backbone_results.csv.")
    parser.add_argument("--output-dir", default=None, help=f"Output directory. Defaults to {DEFAULT_OUTPUT_DIR}.")
    parser.add_argument("--z-slice", type=float, default=None, help="Optional z slice for prediction spatial plots.")
    parser.add_argument(
        "--generate-trajectories-from-checkpoints",
        action="store_true",
        help="Load saved checkpoints and write trajectory_*.csv before plotting. CPU inference only; no training.",
    )
    return parser.parse_args(argv)


def _find_required(input_dir: Path, name: str) -> Path:
    direct = input_dir / name
    if direct.exists():
        return direct
    matches = sorted(input_dir.glob(f"**/{name}"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find {name} under {input_dir}")


def _select_latest_complete_run_directories(input_dir: Path, result_rows: list[dict[str, str]]) -> list[Path]:
    expected: dict[str, set[str]] = {}
    for row in result_rows:
        expected.setdefault(str(row["scenario"]), set()).add(str(row["backbone"]))

    selected: dict[str, Path] = {}
    for config_path in input_dir.glob("**/config.yaml"):
        if "visualizations" in config_path.parts:
            continue
        run_dir = config_path.parent
        scenario = _scenario_from_run_dir(run_dir)
        required_backbones = expected.get(scenario)
        if not required_backbones:
            continue
        required_paths = [
            *(run_dir / f"{backbone}_best_checkpoint.pt" for backbone in required_backbones),
            *(run_dir / f"predictions_{backbone}.csv" for backbone in required_backbones),
            run_dir / "metrics.csv",
            run_dir / "summary.json",
        ]
        if not all(path.is_file() and path.stat().st_size > 0 for path in required_paths):
            continue
        previous = selected.get(scenario)
        if previous is None or (run_dir.name, run_dir.stat().st_mtime_ns) > (previous.name, previous.stat().st_mtime_ns):
            selected[scenario] = run_dir

    missing = sorted(set(expected) - set(selected))
    if missing:
        raise RuntimeError(f"No complete result run found for: {', '.join(missing)}")
    return [selected[scenario] for scenario in sorted(expected)]


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _scenario_from_height_filename(path: Path) -> str:
    name = path.stem
    prefix = "error_by_height_"
    return name[len(prefix) :] if name.startswith(prefix) else name


def _plot_metric_bars(rows: list[dict[str, str]], output_dir: Path) -> None:
    metrics = [
        ("mean_3d_error_cm", "Mean 3D error (cm)"),
        ("median_3d_error_cm", "Median 3D error (cm)"),
        ("p95_3d_error_cm", "P95 3D error (cm)"),
        ("max_3d_error_cm", "Max 3D error (cm)"),
    ]
    scenarios = _ordered_unique(row["scenario"] for row in rows)
    backbones = _ordered_unique(row["backbone"] for row in rows)
    colors = {"gru": "#1f77b4", "cnn": "#ff7f0e"}
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4), dpi=150, squeeze=False)
    x = np.arange(len(scenarios))
    width = 0.34
    for ax, (metric, label) in zip(axes.ravel(), metrics):
        label_positions: list[float] = []
        label_values: list[float] = []
        for idx, backbone in enumerate(backbones):
            values = [_value_for(rows, scenario, backbone, metric) for scenario in scenarios]
            positions = x + (idx - (len(backbones) - 1) / 2) * width
            ax.bar(positions, values, width, label=backbone.upper(), color=colors.get(backbone))
            label_positions.extend(float(pos) for pos in positions)
            label_values.extend(values)
        _add_bar_value_labels(ax, label_positions, label_values, "{:.2f}")
        ax.set_xticks(x, [scenario.upper() for scenario in scenarios])
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=len(labels), frameon=True)
    fig.suptitle("GRU vs CNN positioning-error metrics")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _save_png(fig, output_dir / "metric_bars_error_cm.png")
    plt.close(fig)


def _plot_mse_bars(rows: list[dict[str, str]], output_dir: Path) -> None:
    scenarios = _ordered_unique(row["scenario"] for row in rows)
    backbones = _ordered_unique(row["backbone"] for row in rows)
    x = np.arange(len(scenarios))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=150)
    label_positions: list[float] = []
    label_values: list[float] = []
    for idx, backbone in enumerate(backbones):
        values = [_value_for(rows, scenario, backbone, "mse") for scenario in scenarios]
        positions = x + (idx - (len(backbones) - 1) / 2) * width
        ax.bar(positions, values, width, label=backbone.upper())
        label_positions.extend(float(pos) for pos in positions)
        label_values.extend(values)
    _add_bar_value_labels(ax, label_positions, label_values, "{:.1e}")
    ax.set_xticks(x, [scenario.upper() for scenario in scenarios])
    ax.set_ylabel("MSE")
    ax.set_title("MSE comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    _save_png(fig, output_dir / "metric_bars_mse.png")
    plt.close(fig)


def _add_bar_value_labels(ax: plt.Axes, positions: list[float], values: list[float], fmt: str) -> None:
    finite_values = [float(value) for value in values if np.isfinite(value)]
    if not finite_values:
        return
    ymin, y_upper, _ = _bar_label_limits(finite_values)
    ax.set_ylim(ymin, y_upper)
    for xpos, value in zip(positions, values):
        ax.annotate(
            fmt.format(value),
            xy=(xpos, value),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            clip_on=False,
        )


def _bar_label_limits(values: list[float]) -> tuple[float, float, float]:
    finite_values = [float(value) for value in values if np.isfinite(value)]
    if not finite_values:
        return 0.0, 1.0, 1.0
    ymax = max(finite_values)
    ymin = min(0.0, min(finite_values))
    span = max(ymax - ymin, abs(ymax), 1.0e-12)
    return ymin, ymax + span * 0.16, span


def _write_figure_layout_qa(output_dir: Path, rows: list[dict[str, str]]) -> None:
    metrics = [
        ("mean_3d_error_cm", "metric_bars_error_cm / mean"),
        ("median_3d_error_cm", "metric_bars_error_cm / median"),
        ("p95_3d_error_cm", "metric_bars_error_cm / p95"),
        ("max_3d_error_cm", "metric_bars_error_cm / max"),
        ("mse", "metric_bars_mse"),
    ]
    lines = [
        "# Figure Layout QA Report",
        "",
        "Automated checks for chart label headroom. PASS means the y-axis upper limit leaves at least 12% of the data span above the tallest bar label anchor.",
        "",
        "| figure | max value | top headroom | status |",
        "| --- | ---: | ---: | --- |",
    ]
    for metric, label in metrics:
        values = [_float(row, metric) for row in rows]
        finite_values = [value for value in values if np.isfinite(value)]
        if not finite_values:
            continue
        _, y_upper, span = _bar_label_limits(finite_values)
        ymax = max(finite_values)
        headroom = (y_upper - ymax) / span if span else 0.0
        status = "PASS" if headroom >= 0.12 else "FAIL"
        lines.append(f"| {label} | {ymax:.6g} | {headroom:.1%} | {status} |")
    lines.append("")
    (output_dir / "FIGURE_LAYOUT_QA.md").write_text("\n".join(lines), encoding="utf-8")


def _write_figure_style_qa(output_dir: Path) -> None:
    lines = [
        "# Figure Style QA Report",
        "",
        "Automated checks for 3D actual-vs-predicted marker visibility. PASS requires both marker layers to be present and neither color layer to be visually negligible.",
        "",
        "| figure | red pixels | blue pixels | blue/red ratio | status |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    paths = sorted(output_dir.glob("position_3d_actual_vs_predicted_*.png"))
    for path in paths:
        image = plt.imread(path)
        if image.ndim != 3:
            continue
        rgb = image[:, :, :3]
        if rgb.dtype.kind in {"u", "i"}:
            rgb = rgb.astype(np.float32) / 255.0
        red = (rgb[:, :, 0] > 0.55) & (rgb[:, :, 1] < 0.36) & (rgb[:, :, 2] < 0.42)
        blue = (rgb[:, :, 2] > 0.45) & (rgb[:, :, 0] < 0.48) & (rgb[:, :, 1] < 0.55)
        red_count = int(np.count_nonzero(red))
        blue_count = int(np.count_nonzero(blue))
        ratio = blue_count / max(red_count, 1)
        status = "PASS" if red_count >= 100 and blue_count >= 100 and 0.05 <= ratio <= 20.0 else "FAIL"
        lines.append(f"| {path.name} | {red_count} | {blue_count} | {ratio:.2f} | {status} |")
    if not paths:
        lines.append("| no 3D overlay figures found | 0 | 0 | 0.00 | SKIP |")
    lines.append("")
    (output_dir / "FIGURE_STYLE_QA.md").write_text("\n".join(lines), encoding="utf-8")


def _plot_error_by_height(rows: list[dict[str, str]], output_path: Path, scenario: str) -> None:
    backbones = _ordered_unique(row["backbone"] for row in rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150, sharex=True)
    for backbone in backbones:
        selected = sorted([row for row in rows if row["backbone"] == backbone], key=lambda row: _float(row, "height_m"))
        heights = np.array([_float(row, "height_m") for row in selected])
        mean = np.array([_float(row, "mean_3d_error_cm") for row in selected])
        p95 = np.array([_float(row, "p95_3d_error_cm") for row in selected])
        axes[0].plot(heights, mean, marker="o", linewidth=2, label=backbone.upper())
        axes[1].plot(heights, p95, marker="o", linewidth=2, label=backbone.upper())
    axes[0].set_title("Mean error by height")
    axes[1].set_title("P95 error by height")
    for ax in axes:
        ax.set_xlabel("z height (m)")
        ax.set_ylabel("3D error (cm)")
        ax.grid(True, alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=len(labels), frameon=True)
    fig.suptitle(f"{scenario.upper()} error by receiver height")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save_png(fig, output_path)
    plt.close(fig)


def _plot_training_histories(input_dir: Path, output_dir: Path) -> None:
    history_files = sorted(input_dir.glob("**/*_history.csv"))
    grouped: dict[Path, list[Path]] = {}
    for path in history_files:
        grouped.setdefault(path.parent, []).append(path)
    for run_dir, paths in grouped.items():
        scenario = _scenario_from_run_dir(run_dir)
        fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=150)
        for path in sorted(paths):
            rows = _read_csv_dicts(path)
            epochs = np.array([_float(row, "epoch") for row in rows])
            loss = np.array([_float(row, "train_loss") for row in rows])
            label = path.stem.replace("_history", "").upper()
            ax.plot(epochs, loss, linewidth=1.8, label=label)
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Train MSE, log scale")
        ax.set_title(f"{scenario.upper()} training loss")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", frameon=True)
        fig.tight_layout()
        _save_png(fig, output_dir / f"training_loss_{scenario}.png")
        plt.close(fig)


def _copy_existing_cdf_plots(input_dir: Path, output_dir: Path) -> None:
    for path in sorted(input_dir.glob("cdf_gru_vs_cnn_*.png")):
        shutil.copy2(path, output_dir / path.name)


def _copy_existing_trajectory_plots(input_dir: Path, output_dir: Path) -> None:
    patterns = [
        "**/trajectory_tracking_xy.png",
        "**/trajectory_residual_vectors_xy.png",
        "**/trajectory_error_colored_xy.png",
        "**/trajectory_error_over_step.png",
        "**/trajectory_along_cross_error_over_step.png",
        "**/trajectory_tracking_3d.png",
        "**/trajectory_axis_error_over_step.png",
    ]
    for pattern in patterns:
        for path in sorted(input_dir.glob(pattern)):
            scenario = _scenario_from_run_dir(path.parent)
            destination = output_dir / f"{path.stem}_{scenario}.png"
            if not destination.exists():
                shutil.copy2(path, destination)


def _generate_trajectory_csv_from_checkpoints(input_dir: Path) -> int:
    try:
        import torch

        from .cli import _build_model, _clip_predictions_to_room, _predict_model, _prepare_backbone_data
        from .config import load_config
        from .dataset import generate_dataset, make_validation_split
        from .trajectory import make_reference_trajectory, prediction_rows, trajectory_features
    except ModuleNotFoundError as exc:
        print(f"Skipping checkpoint trajectory generation because dependency is missing: {exc}", flush=True)
        return 0

    generated = 0
    for run_dir in sorted({path.parent for path in input_dir.glob("**/*_best_checkpoint.pt")}):
        config_path = run_dir / "config.yaml"
        if not config_path.exists():
            continue
        cfg = load_config(config_path)
        dataset = generate_dataset(cfg)
        train_idx, val_idx = make_validation_split(len(dataset.X_train), cfg.dataset.validation_fraction, cfg.seed)
        trajectory_points = make_reference_trajectory(cfg)
        trajectory_X_raw = trajectory_features(trajectory_points, cfg)
        for checkpoint_path in sorted(run_dir.glob("*_best_checkpoint.pt")):
            backbone = checkpoint_path.name.replace("_best_checkpoint.pt", "")
            if backbone not in {"gru", "cnn"}:
                continue
            output_path = run_dir / f"trajectory_{backbone}.csv"
            model = _build_model(backbone)
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            model.load_state_dict(checkpoint["model_state_dict"])
            prepared = _prepare_backbone_data(cfg, dataset, train_idx, val_idx, backbone)
            y_pred_model = _predict_model(
                model,
                prepared.input_scaler.transform(trajectory_X_raw),
                torch.device("cpu"),
                cfg.training.batch_size,
            )
            y_pred = prepared.inverse_target(y_pred_model)
            if prepared.clip_predictions:
                y_pred = _clip_predictions_to_room(y_pred, cfg)
            write_csv(prediction_rows(trajectory_points, y_pred, index_name="step"), output_path)
            generated += 1
    return generated


def _plot_prediction_outputs(prediction_files: list[Path], output_dir: Path, z_slice: float | None) -> None:
    for path in prediction_files:
        rows = _read_csv_dicts(path)
        if not rows:
            continue
        scenario = _scenario_from_run_dir(path.parent)
        backbone = path.stem.replace("predictions_", "")
        data = _prediction_arrays(rows)
        _plot_predicted_vs_true(data, output_dir / f"predicted_vs_true_{scenario}_{backbone}.png", scenario, backbone)
        _plot_axis_error_histograms(data, output_dir / f"axis_error_hist_{scenario}_{backbone}.png", scenario, backbone)
        _plot_prediction_error_heatmap(data, output_dir / f"prediction_error_heatmap_{scenario}_{backbone}.png", scenario, backbone, z_slice)
        _plot_xy_actual_vs_predicted(data, output_dir / f"xy_actual_vs_predicted_{scenario}_{backbone}.png", scenario, backbone, z_slice)
        _plot_3d_actual_vs_predicted(data, output_dir / f"position_3d_actual_vs_predicted_{scenario}_{backbone}.png", scenario, backbone)


def _plot_cdf_from_prediction_outputs(prediction_files: list[Path], output_dir: Path) -> None:
    grouped: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for path in prediction_files:
        rows = _read_csv_dicts(path)
        if not rows:
            continue
        scenario = _scenario_from_run_dir(path.parent)
        backbone = path.stem.replace("predictions_", "")
        grouped.setdefault(scenario, {})[backbone] = _prediction_arrays(rows)
    for scenario, by_backbone in grouped.items():
        fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=150)
        for backbone in _ordered_unique(by_backbone.keys()):
            errors = np.sort(by_backbone[backbone]["error_3d_cm"])
            cdf = np.arange(1, len(errors) + 1) / len(errors)
            ax.plot(errors, cdf, linewidth=2.0, label=backbone.upper())
        ax.set_xlabel("3D positioning error (cm)")
        ax.set_ylabel("CDF")
        ax.set_title(f"{scenario.upper()} 3D positioning-error CDF")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", frameon=True)
        fig.tight_layout()
        _save_png(fig, output_dir / f"cdf_gru_vs_cnn_{scenario}.png")
        plt.close(fig)


def _plot_trajectory_outputs(trajectory_files: list[Path], output_dir: Path) -> None:
    grouped: dict[Path, list[Path]] = {}
    for path in trajectory_files:
        grouped.setdefault(path.parent, []).append(path)
    for run_dir, paths in grouped.items():
        scenario = _scenario_from_run_dir(run_dir)
        trajectories: dict[str, dict[str, np.ndarray]] = {}
        for path in sorted(paths):
            rows = _read_csv_dicts(path)
            if rows:
                backbone = path.stem.replace("trajectory_", "")
                trajectories[backbone] = _prediction_arrays(rows)
        if trajectories:
            y_true, predictions = _trajectory_model_arrays(trajectories)
            plot_trajectory_tracking_xy(
                y_true,
                predictions,
                output_dir / f"trajectory_tracking_xy_{scenario}.png",
                f"{scenario.upper()} trajectory tracking",
            )
            plot_trajectory_residual_vectors_xy(
                y_true,
                predictions,
                output_dir / f"trajectory_residual_vectors_xy_{scenario}.png",
                f"{scenario.upper()} trajectory residual vectors",
            )
            plot_trajectory_error_colored_xy(
                y_true,
                predictions,
                output_dir / f"trajectory_error_colored_xy_{scenario}.png",
                f"{scenario.upper()} error-colored trajectory",
            )
            plot_trajectory_error_over_step(
                y_true,
                predictions,
                output_dir / f"trajectory_error_over_step_{scenario}.png",
                f"{scenario.upper()} trajectory tracking error",
            )
            plot_trajectory_along_cross_error_over_step(
                y_true,
                predictions,
                output_dir / f"trajectory_along_cross_error_over_step_{scenario}.png",
                f"{scenario.upper()} along/cross-track trajectory error",
            )
            plot_trajectory_tracking_3d(
                y_true,
                predictions,
                output_dir / f"trajectory_tracking_3d_{scenario}.png",
                f"{scenario.upper()} 3D trajectory tracking",
            )
            plot_trajectory_axis_error_over_step(
                y_true,
                predictions,
                output_dir / f"trajectory_axis_error_over_step_{scenario}.png",
                f"{scenario.upper()} trajectory axis error",
            )


def _trajectory_model_arrays(
    trajectories: dict[str, dict[str, np.ndarray]],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    first = next(iter(trajectories.values()))
    y_true = np.column_stack([first["true_x_m"], first["true_y_m"], first["true_z_m"]])
    predictions = {
        backbone: np.column_stack([data["pred_x_m"], data["pred_y_m"], data["pred_z_m"]])
        for backbone, data in trajectories.items()
    }
    return y_true, predictions


def _prediction_arrays(rows: list[dict[str, str]]) -> dict[str, np.ndarray]:
    keys = ["true_x_m", "true_y_m", "true_z_m", "pred_x_m", "pred_y_m", "pred_z_m", "error_3d_cm", "error_xy_cm", "error_z_cm"]
    arrays = {key: np.array([_float(row, key) for row in rows], dtype=np.float64) for key in keys}
    index_key = "step" if "step" in rows[0] else "sample_index" if "sample_index" in rows[0] else None
    arrays["step"] = (
        np.array([_float(row, index_key) for row in rows], dtype=np.float64)
        if index_key is not None
        else np.arange(len(rows), dtype=np.float64)
    )
    return arrays


def _plot_trajectory_tracking_xy_from_rows(
    trajectories: dict[str, dict[str, np.ndarray]],
    output_path: Path,
    scenario: str,
) -> None:
    first = next(iter(trajectories.values()))
    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=150)
    ax.plot(first["true_x_m"], first["true_y_m"], color="black", linestyle="--", linewidth=2.0, label="True trajectory")
    for backbone, data in trajectories.items():
        ax.plot(data["pred_x_m"], data["pred_y_m"], linewidth=1.8, label=f"{backbone.upper()} predicted")
    ax.scatter(first["true_x_m"][0], first["true_y_m"][0], marker="o", s=65, color="#2ca02c", label="Start")
    ax.scatter(first["true_x_m"][-1], first["true_y_m"][-1], marker="s", s=65, color="#d62728", label="End")
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")
    _set_trajectory_xy_limits_from_rows(ax, trajectories)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.suptitle(f"{scenario.upper()} trajectory tracking", y=0.98)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=5, fontsize=8, frameon=True)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save_png(fig, output_path)
    plt.close(fig)


def _set_trajectory_xy_limits_from_rows(
    ax: plt.Axes,
    trajectories: dict[str, dict[str, np.ndarray]],
) -> None:
    first = next(iter(trajectories.values()))
    x_parts = [first["true_x_m"]]
    y_parts = [first["true_y_m"]]
    for data in trajectories.values():
        x_parts.append(data["pred_x_m"])
        y_parts.append(data["pred_y_m"])
    xs = np.concatenate(x_parts)
    ys = np.concatenate(y_parts)
    x_span = float(xs.max() - xs.min())
    y_span = float(ys.max() - ys.min())
    x_pad = max(0.18, 0.07 * max(x_span, 1e-9))
    y_pad = max(0.18, 0.07 * max(y_span, 1e-9))
    ax.set_xlim(float(xs.min()) - x_pad, float(xs.max()) + x_pad)
    ax.set_ylim(float(ys.min()) - y_pad, float(ys.max()) + y_pad)


def _plot_trajectory_error_from_rows(trajectories: dict[str, dict[str, np.ndarray]], output_path: Path, scenario: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.2), dpi=150, sharex=True)
    for backbone, data in trajectories.items():
        axes[0].plot(data["step"], data["error_3d_cm"], linewidth=1.8, label=f"{backbone.upper()} 3D")
        axes[1].plot(data["step"], data["error_xy_cm"], linewidth=1.8, label=f"{backbone.upper()} XY")
    axes[0].set_ylabel("3D error (cm)")
    axes[1].set_ylabel("XY error (cm)")
    axes[1].set_xlabel("Trajectory step")
    all_handles: list[object] = []
    all_labels: list[str] = []
    for ax in axes:
        ax.grid(True, alpha=0.25)
        handles, labels = ax.get_legend_handles_labels()
        all_handles.extend(handles)
        all_labels.extend(labels)
    if all_handles:
        fig.legend(all_handles, all_labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=4, frameon=True)
    fig.suptitle(f"{scenario.upper()} trajectory tracking error")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save_png(fig, output_path)
    plt.close(fig)


def _plot_trajectory_axis_error_from_rows(trajectories: dict[str, dict[str, np.ndarray]], output_path: Path, scenario: str) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.4), dpi=150, sharex=True)
    for backbone, data in trajectories.items():
        for axis_idx, axis_name in enumerate(("x", "y", "z")):
            error_cm = np.abs(data[f"pred_{axis_name}_m"] - data[f"true_{axis_name}_m"]) * 100.0
            axes[axis_idx].plot(data["step"], error_cm, linewidth=1.8, label=f"{backbone.upper()} {axis_name.upper()}")
    for ax, axis_name in zip(axes, ("X", "Y", "Z")):
        ax.set_ylabel(f"{axis_name} error (cm)")
        ax.grid(True, alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, [label.split()[0] for label in labels], loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=True)
    axes[-1].set_xlabel("Trajectory step")
    fig.suptitle(f"{scenario.upper()} trajectory axis error")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save_png(fig, output_path)
    plt.close(fig)


def _plot_predicted_vs_true(data: dict[str, np.ndarray], output_path: Path, scenario: str, backbone: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), dpi=150)
    for ax, axis in zip(axes, ("x", "y", "z")):
        true = data[f"true_{axis}_m"]
        pred = data[f"pred_{axis}_m"]
        ax.scatter(true, pred, s=8, alpha=0.45)
        lower = min(true.min(), pred.min())
        upper = max(true.max(), pred.max())
        ax.plot([lower, upper], [lower, upper], color="#d62728", linewidth=1.5)
        ax.set_xlabel(f"true {axis} (m)")
        ax.set_ylabel(f"pred {axis} (m)")
        ax.set_title(axis.upper())
        ax.grid(True, alpha=0.25)
    fig.suptitle(f"{scenario.upper()} {backbone.upper()} predicted vs true coordinates")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save_png(fig, output_path)
    plt.close(fig)


def _plot_axis_error_histograms(data: dict[str, np.ndarray], output_path: Path, scenario: str, backbone: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), dpi=150)
    values = [
        data["error_3d_cm"],
        data["error_xy_cm"],
        np.abs(data["error_z_cm"]),
    ]
    labels = ["3D error (cm)", "XY error (cm)", "|Z error| (cm)"]
    for ax, vals, label in zip(axes, values, labels):
        ax.hist(vals, bins=40, color="#1f77b4", alpha=0.8)
        mean_value = float(np.mean(vals))
        ax.axvline(mean_value, color="#d62728", linestyle="--", linewidth=1.5)
        ax.set_xlabel(label)
        ax.set_ylabel("count")
        ax.set_title(label)
        ax.text(
            0.98,
            0.92,
            f"mean={mean_value:.2f} cm",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "#cfcfcf", "alpha": 0.9, "pad": 3},
        )
        ax.grid(True, alpha=0.25)
    fig.suptitle(f"{scenario.upper()} {backbone.upper()} error distributions")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save_png(fig, output_path)
    plt.close(fig)


def _plot_prediction_error_heatmap(
    data: dict[str, np.ndarray],
    output_path: Path,
    scenario: str,
    backbone: str,
    z_slice: float | None,
) -> None:
    heights = np.unique(np.round(data["true_z_m"], decimals=10))
    if z_slice is None:
        height_means = []
        for height in heights:
            mask = np.isclose(data["true_z_m"], height)
            height_means.append(np.mean(data["error_3d_cm"][mask]))
        z_value = float(heights[int(np.argmax(height_means))])
    else:
        z_value = float(heights[np.argmin(np.abs(heights - z_slice))])
    mask = np.isclose(data["true_z_m"], z_value)
    points = np.column_stack([data["true_x_m"][mask], data["true_y_m"][mask]])
    grid, xs, ys = _xy_grid_values(points, data["error_3d_cm"][mask])
    fig, ax = plt.subplots(figsize=(6.2, 5.3), dpi=150)
    image = ax.imshow(grid, origin="lower", extent=[xs.min(), xs.max(), ys.min(), ys.max()], aspect="equal", cmap="magma")
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")
    ax.set_title(f"{scenario.upper()} {backbone.upper()} 3D error at z={z_value:.2f} m")
    ax.grid(True, alpha=0.2)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="3D error (cm)")
    fig.tight_layout()
    _save_png(fig, output_path)
    plt.close(fig)


def _plot_xy_actual_vs_predicted(
    data: dict[str, np.ndarray],
    output_path: Path,
    scenario: str,
    backbone: str,
    z_slice: float | None,
) -> None:
    z_value = _representative_z_value(data, z_slice)
    mask = np.isclose(data["true_z_m"], z_value)
    if not np.any(mask):
        return

    true_x = data["true_x_m"][mask]
    true_y = data["true_y_m"][mask]
    pred_x = data["pred_x_m"][mask]
    pred_y = data["pred_y_m"][mask]

    fig, ax = plt.subplots(figsize=(5.5, 5.1), dpi=150)
    ax.scatter(
        pred_x,
        pred_y,
        marker="o",
        s=22,
        facecolors="none",
        edgecolors="#d62728",
        linewidths=0.8,
        label="Predicted position",
        zorder=2,
    )
    ax.scatter(
        true_x,
        true_y,
        marker="+",
        s=30,
        c="#111111",
        linewidths=0.8,
        label="Actual position",
        zorder=3,
    )
    _apply_xy_position_axes(ax, true_x, true_y, pred_x, pred_y)
    handles, labels = ax.get_legend_handles_labels()
    fig.suptitle(f"{scenario.upper()} {backbone.upper()} XY positions at z={z_value:.2f} m", y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=2, fontsize=8.5, frameon=True)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save_png(fig, output_path)
    plt.close(fig)


def _plot_3d_actual_vs_predicted(data: dict[str, np.ndarray], output_path: Path, scenario: str, backbone: str) -> None:
    fig = plt.figure(figsize=(7.4, 5.4), dpi=150)
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    max_points = 650
    indices = (
        np.arange(len(data["true_x_m"]))
        if len(data["true_x_m"]) <= max_points
        else np.linspace(0, len(data["true_x_m"]) - 1, max_points, dtype=int)
    )
    ax.scatter(
        data["true_x_m"][indices],
        data["true_y_m"][indices],
        data["true_z_m"][indices],
        marker="o",
        s=12,
        facecolors="none",
        edgecolors="#d62728",
        linewidths=0.65,
        alpha=0.85,
        depthshade=False,
        label="Actual position",
        zorder=3,
    )
    ax.scatter(
        data["pred_x_m"][indices],
        data["pred_y_m"][indices],
        data["pred_z_m"][indices],
        marker="x",
        s=10,
        c="#0072b2",
        linewidths=0.65,
        alpha=0.85,
        depthshade=False,
        label="Predicted position",
        zorder=4,
    )
    _apply_3d_position_axes(ax, data)
    handles, labels = ax.get_legend_handles_labels()
    label_to_handle = dict(zip(labels, handles))
    ordered_labels = ["Actual position", "Predicted position"]
    handles = [label_to_handle[label] for label in ordered_labels if label in label_to_handle]
    labels = [label for label in ordered_labels if label in label_to_handle]
    fig.suptitle(f"{scenario.upper()} {backbone.upper()} 3D actual vs predicted positions", y=0.98)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=2,
        fontsize=8.5,
        frameon=True,
        markerscale=3.0,
    )
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.82)
    _save_png(fig, output_path)
    plt.close(fig)


def _write_report(
    output_dir: Path,
    input_dir: Path,
    result_rows: list[dict[str, str]],
    height_files: list[Path],
    prediction_files: list[Path],
    trajectory_files: list[Path],
) -> None:
    lines = [
        "# Result Visualization",
        "",
        f"- input directory: `{input_dir}`",
        f"- models: `{', '.join(_ordered_unique(row['backbone'] for row in result_rows))}`",
        f"- scenarios: `{', '.join(_ordered_unique(row['scenario'] for row in result_rows))}`",
        f"- height summary files: `{len(height_files)}`",
        f"- prediction files: `{len(prediction_files)}`",
        f"- trajectory files: `{len(trajectory_files)}`",
        "",
        "Figures:",
        "",
        "- `metric_bars_error_cm.png`: mean, median, P95, and max 3D errors",
        "- `metric_bars_mse.png`: MSE comparison",
        "- `error_by_height_*.png`: mean/P95 error by receiver height",
        "- `training_loss_*.png`: train loss curves on log scale",
        "- `cdf_gru_vs_cnn_*.png`: copied CDF plots from training outputs when available",
        "- `predicted_vs_true_*.png`: per-axis prediction scatter, only when `predictions_*.csv` exists",
        "- `axis_error_hist_*.png`: 3D/XY/Z error histograms, only when `predictions_*.csv` exists",
        "- `prediction_error_heatmap_*.png`: spatial error heatmap, only when `predictions_*.csv` exists",
        "- `xy_actual_vs_predicted_*.png`: 2D actual/predicted XY overlay at a fixed z slice, only when `predictions_*.csv` exists",
        "- `position_3d_actual_vs_predicted_*.png`: 3D actual/predicted position overlay, only when `predictions_*.csv` exists",
        "- `trajectory_tracking_xy_*.png`: 2D reference trajectory vs predicted trajectory, only when `trajectory_*.csv` exists",
        "- `trajectory_residual_vectors_xy_*.png`: XY residual vectors from true positions to predicted positions",
        "- `trajectory_error_colored_xy_*.png`: predicted trajectory colored by 3D localization error",
        "- `trajectory_error_over_step_*.png`: 3D/XY trajectory error over step",
        "- `trajectory_along_cross_error_over_step_*.png`: signed along-track and cross-track XY error over step",
        "- `trajectory_tracking_3d_*.png`: 3D reference trajectory vs predicted trajectory",
        "- `trajectory_axis_error_over_step_*.png`: absolute X/Y/Z trajectory error over time/step",
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _save_png(fig: plt.Figure, output_path: Path) -> None:
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.04)


def _ordered_unique(values: Any) -> list[str]:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


def _value_for(rows: list[dict[str, str]], scenario: str, backbone: str, metric: str) -> float:
    for row in rows:
        if row["scenario"] == scenario and row["backbone"] == backbone:
            return _float(row, metric)
    return float("nan")


def _scenario_from_run_dir(path: Path) -> str:
    name = path.name
    if "_" not in name:
        return name
    parts = name.split("_")
    if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
        return "_".join(parts[2:])
    return name


def _xy_grid_values(points: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.unique(points[:, 0])
    ys = np.unique(points[:, 1])
    grid = np.full((len(ys), len(xs)), np.nan, dtype=np.float64)
    x_lookup = {float(value): idx for idx, value in enumerate(xs)}
    y_lookup = {float(value): idx for idx, value in enumerate(ys)}
    for point, value in zip(points, values):
        grid[y_lookup[float(point[1])], x_lookup[float(point[0])]] = value
    return grid, xs, ys


def _representative_z_value(data: dict[str, np.ndarray], z_slice: float | None) -> float:
    heights = np.unique(np.round(data["true_z_m"], decimals=10))
    target = DEFAULT_XY_SLICE_Z_M if z_slice is None else z_slice
    return float(heights[int(np.argmin(np.abs(heights - target)))])


def _apply_xy_position_axes(
    ax: plt.Axes,
    true_x: np.ndarray,
    true_y: np.ndarray,
    pred_x: np.ndarray,
    pred_y: np.ndarray,
) -> None:
    all_x = np.concatenate([true_x, pred_x])
    all_y = np.concatenate([true_y, pred_y])
    x_lower = min(0.0, float(np.floor(np.nanmin(all_x) * 10.0) / 10.0))
    y_lower = min(0.0, float(np.floor(np.nanmin(all_y) * 10.0) / 10.0))
    x_upper = max(4.0, float(np.ceil(np.nanmax(all_x) * 10.0) / 10.0))
    y_upper = max(4.0, float(np.ceil(np.nanmax(all_y) * 10.0) / 10.0))
    ax.set_xlim(x_lower - 0.12, x_upper + 0.12)
    ax.set_ylim(y_lower - 0.12, y_upper + 0.12)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.25)


def _apply_3d_position_axes(ax: plt.Axes, data: dict[str, np.ndarray]) -> None:
    true_x = data["true_x_m"]
    true_y = data["true_y_m"]
    true_z = data["true_z_m"]
    pred_x = data["pred_x_m"]
    pred_y = data["pred_y_m"]
    pred_z = data["pred_z_m"]
    x_lower, x_upper = _axis_limits_with_room_floor(true_x, pred_x, room_upper=4.0)
    y_lower, y_upper = _axis_limits_with_room_floor(true_y, pred_y, room_upper=4.0)
    z_lower, z_upper = _axis_limits_with_room_floor(true_z, pred_z, room_upper=1.7)
    ax.set_xlim(x_lower, x_upper)
    ax.set_ylim(y_lower, y_upper)
    ax.set_zlim(z_lower, z_upper)
    ax.set_xticks(np.arange(0.0, 4.1, 1.0))
    ax.set_yticks(np.arange(0.0, 4.1, 1.0))
    z_ticks = np.unique(np.round(data["true_z_m"], decimals=2))
    ax.set_zticks(z_ticks)
    ax.set_zticklabels([f"{value:.2f}" for value in z_ticks])
    ax.tick_params(axis="x", labelsize=8, pad=0)
    ax.tick_params(axis="y", labelsize=8, pad=0)
    ax.tick_params(axis="z", labelsize=8, pad=2)
    ax.set_xlabel("x (m)", labelpad=7, fontsize=9)
    ax.set_ylabel("y (m)", labelpad=13, fontsize=9)
    ax.set_zlabel("z (m)", labelpad=8, fontsize=9)
    ax.view_init(elev=16, azim=-130)
    try:
        xy_span = max(x_upper - x_lower, y_upper - y_lower)
        z_span = max(2.2 * (z_upper - z_lower), 0.82 * xy_span)
        ax.set_box_aspect((x_upper - x_lower, y_upper - y_lower, z_span))
    except AttributeError:
        pass
    ax.grid(True, alpha=0.25)


def _axis_limits_with_room_floor(first: np.ndarray, second: np.ndarray, room_upper: float) -> tuple[float, float]:
    values = np.concatenate([first, second])
    lower = min(0.0, float(np.floor(np.nanmin(values) * 10.0) / 10.0))
    upper = max(room_upper, float(np.ceil(np.nanmax(values) * 10.0) / 10.0))
    return lower - 0.05, upper + 0.05


if __name__ == "__main__":
    raise SystemExit(main())

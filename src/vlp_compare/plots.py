from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np


def plot_error_cdf(errors_by_model_cm: dict[str, np.ndarray], output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=140)
    for model_name, errors in errors_by_model_cm.items():
        sorted_errors = np.sort(errors)
        cdf = np.arange(1, sorted_errors.size + 1) / sorted_errors.size
        ax.plot(sorted_errors, cdf, label=model_name.upper(), linewidth=2)
    ax.set_xlabel("3D positioning error (cm)")
    ax.set_ylabel("CDF")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    _save_png(fig, output_path)
    plt.close(fig)


def plot_training_curve(history: list[dict[str, float]], output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    fig, ax1 = plt.subplots(figsize=(7.0, 4.5), dpi=140)
    ax1.plot(epochs, train_loss, color="#1f77b4", label="Train MSE")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train MSE", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(True, alpha=0.3)

    if history and "val_mean_3d_error_cm" in history[0]:
        val_metric = [row["val_mean_3d_error_cm"] for row in history]
        ax2 = ax1.twinx()
        ax2.plot(epochs, val_metric, color="#d62728", label="Validation mean 3D error")
        ax2.set_ylabel("Validation mean 3D error (cm)", color="#d62728")
        ax2.tick_params(axis="y", labelcolor="#d62728")
    ax1.set_title(title)
    handles, labels = ax1.get_legend_handles_labels()
    if "ax2" in locals():
        h2, l2 = ax2.get_legend_handles_labels()
        handles.extend(h2)
        labels.extend(l2)
    if handles:
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.98), ncol=1, frameon=True)
    fig.tight_layout()
    _save_png(fig, output_path)
    plt.close(fig)


def errors_cm(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(y_pred) - np.asarray(y_true), axis=1) * 100.0


def plot_trajectory_tracking_xy(
    y_true: np.ndarray,
    predictions_by_model: dict[str, np.ndarray],
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=150)
    ax.plot(y_true[:, 0], y_true[:, 1], color="black", linestyle="--", linewidth=2.0, label="True trajectory")
    for model_name, y_pred in predictions_by_model.items():
        ax.plot(y_pred[:, 0], y_pred[:, 1], linewidth=1.8, label=f"{model_name.upper()} predicted")
    ax.scatter(y_true[0, 0], y_true[0, 1], marker="o", s=65, color="#2ca02c", label="Start")
    ax.scatter(y_true[-1, 0], y_true[-1, 1], marker="s", s=65, color="#d62728", label="End")
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")
    _set_trajectory_xy_limits(ax, y_true, predictions_by_model.values())
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.suptitle(title, y=0.98)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=5, fontsize=8, frameon=True)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save_png(fig, output_path)
    plt.close(fig)


def plot_trajectory_residual_vectors_xy(
    y_true: np.ndarray,
    predictions_by_model: dict[str, np.ndarray],
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_items = list(predictions_by_model.items())
    fig, axes = plt.subplots(1, len(model_items), figsize=(6.2 * len(model_items), 5.5), dpi=150, squeeze=False)
    stride = max(1, len(y_true) // 32)
    residual_scale = 20.0
    for ax, (model_name, y_pred) in zip(axes.ravel(), model_items):
        true_xy = np.asarray(y_true, dtype=np.float64)[:, :2]
        pred_xy = np.asarray(y_pred, dtype=np.float64)[:, :2]
        sample = np.arange(0, len(true_xy), stride)
        ax.plot(true_xy[:, 0], true_xy[:, 1], color="black", linestyle="--", linewidth=1.7, label="True trajectory")
        ax.plot(pred_xy[:, 0], pred_xy[:, 1], color="#1f77b4", linewidth=1.4, alpha=0.85, label="Predicted trajectory")
        ax.quiver(
            true_xy[sample, 0],
            true_xy[sample, 1],
            residual_scale * (pred_xy[sample, 0] - true_xy[sample, 0]),
            residual_scale * (pred_xy[sample, 1] - true_xy[sample, 1]),
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.003,
            color="#d62728",
            alpha=0.75,
            label=f"True-to-pred residual ({residual_scale:.0f}x)",
        )
        ax.scatter(true_xy[0, 0], true_xy[0, 1], marker="o", s=48, color="#2ca02c", label="Start")
        ax.scatter(true_xy[-1, 0], true_xy[-1, 1], marker="s", s=48, color="#d62728", label="End")
        ax.set_title(model_name.upper())
        ax.set_xlabel("x position (m)")
        ax.set_ylabel("y position (m)")
        _set_trajectory_xy_limits(ax, y_true, [y_pred])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.suptitle(title, y=0.98)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=4, fontsize=8, frameon=True)
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    _save_png(fig, output_path)
    plt.close(fig)


def plot_trajectory_error_colored_xy(
    y_true: np.ndarray,
    predictions_by_model: dict[str, np.ndarray],
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_items = list(predictions_by_model.items())
    fig, axes = plt.subplots(1, len(model_items), figsize=(6.2 * len(model_items), 5.5), dpi=150, squeeze=False)
    all_errors = [
        np.linalg.norm(np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64), axis=1) * 100.0
        for _, y_pred in model_items
    ]
    color_upper = max(float(np.percentile(np.concatenate(all_errors), 98)), 1e-9)
    for ax, (model_name, y_pred), errors_cm in zip(axes.ravel(), model_items, all_errors):
        true_xy = np.asarray(y_true, dtype=np.float64)[:, :2]
        pred_xy = np.asarray(y_pred, dtype=np.float64)[:, :2]
        segments = np.stack([pred_xy[:-1], pred_xy[1:]], axis=1)
        segment_errors = 0.5 * (errors_cm[:-1] + errors_cm[1:])
        collection = LineCollection(segments, cmap="viridis", norm=Normalize(0.0, color_upper))
        collection.set_array(segment_errors)
        collection.set_linewidth(2.3)
        ax.add_collection(collection)
        ax.plot(true_xy[:, 0], true_xy[:, 1], color="black", linestyle="--", linewidth=1.3, alpha=0.75, label="True trajectory")
        ax.scatter(true_xy[0, 0], true_xy[0, 1], marker="o", s=48, color="#2ca02c", label="Start")
        ax.scatter(true_xy[-1, 0], true_xy[-1, 1], marker="s", s=48, color="#d62728", label="End")
        ax.set_title(model_name.upper())
        ax.set_xlabel("x position (m)")
        ax.set_ylabel("y position (m)")
        _set_trajectory_xy_limits(ax, y_true, [y_pred])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)
        cbar = fig.colorbar(collection, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("3D error (cm)")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.suptitle(title, y=0.98)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=3, fontsize=8, frameon=True)
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    _save_png(fig, output_path)
    plt.close(fig)


def _set_trajectory_xy_limits(ax: plt.Axes, y_true: np.ndarray, predictions: object) -> None:
    x_parts = [np.asarray(y_true)[:, 0]]
    y_parts = [np.asarray(y_true)[:, 1]]
    for pred in predictions:
        pred = np.asarray(pred)
        x_parts.append(pred[:, 0])
        y_parts.append(pred[:, 1])
    xs = np.concatenate(x_parts)
    ys = np.concatenate(y_parts)
    x_span = float(xs.max() - xs.min())
    y_span = float(ys.max() - ys.min())
    x_pad = max(0.18, 0.07 * max(x_span, 1e-9))
    y_pad = max(0.18, 0.07 * max(y_span, 1e-9))
    ax.set_xlim(float(xs.min()) - x_pad, float(xs.max()) + x_pad)
    ax.set_ylim(float(ys.min()) - y_pad, float(ys.max()) + y_pad)


def plot_trajectory_error_over_step(
    y_true: np.ndarray,
    predictions_by_model: dict[str, np.ndarray],
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(len(y_true))
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.2), dpi=150, sharex=True)
    for model_name, y_pred in predictions_by_model.items():
        diff = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
        error_3d_cm = np.linalg.norm(diff, axis=1) * 100.0
        error_xy_cm = np.linalg.norm(diff[:, :2], axis=1) * 100.0
        axes[0].plot(steps, error_3d_cm, linewidth=1.8, label=f"{model_name.upper()} 3D")
        axes[1].plot(steps, error_xy_cm, linewidth=1.8, label=f"{model_name.upper()} XY")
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
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save_png(fig, output_path)
    plt.close(fig)


def plot_trajectory_axis_error_over_step(
    y_true: np.ndarray,
    predictions_by_model: dict[str, np.ndarray],
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(len(y_true))
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.4), dpi=150, sharex=True)
    for model_name, y_pred in predictions_by_model.items():
        diff_cm = np.abs(np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)) * 100.0
        for axis_idx, axis_name in enumerate(("X", "Y", "Z")):
            axes[axis_idx].plot(steps, diff_cm[:, axis_idx], linewidth=1.8, label=f"{model_name.upper()} {axis_name}")
    for ax, axis_name in zip(axes, ("X", "Y", "Z")):
        ax.set_ylabel(f"{axis_name} error (cm)")
        ax.grid(True, alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, [label.split()[0] for label in labels], loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=True)
    axes[-1].set_xlabel("Trajectory step")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save_png(fig, output_path)
    plt.close(fig)


def plot_trajectory_along_cross_error_over_step(
    y_true: np.ndarray,
    predictions_by_model: dict[str, np.ndarray],
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(len(y_true))
    tangents, normals = _trajectory_tangent_normal_xy(np.asarray(y_true, dtype=np.float64))
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.2), dpi=150, sharex=True)
    for model_name, y_pred in predictions_by_model.items():
        diff_xy = (np.asarray(y_pred, dtype=np.float64)[:, :2] - np.asarray(y_true, dtype=np.float64)[:, :2]) * 100.0
        along_cm = np.sum(diff_xy * tangents, axis=1)
        cross_cm = np.sum(diff_xy * normals, axis=1)
        axes[0].plot(steps, along_cm, linewidth=1.7, label=f"{model_name.upper()} along-track")
        axes[1].plot(steps, cross_cm, linewidth=1.7, label=f"{model_name.upper()} cross-track")
    axes[0].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    axes[0].set_ylabel("Along-track error (cm)")
    axes[1].set_ylabel("Cross-track error (cm)")
    axes[1].set_xlabel("Trajectory step")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, [label.split()[0] for label in labels], loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=True)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save_png(fig, output_path)
    plt.close(fig)


def plot_trajectory_tracking_3d(
    y_true: np.ndarray,
    predictions_by_model: dict[str, np.ndarray],
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(8.4, 5.9), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    y_true = np.asarray(y_true, dtype=np.float64)
    ax.plot(y_true[:, 0], y_true[:, 1], y_true[:, 2], color="black", linestyle="--", linewidth=2.0, label="True trajectory")
    for model_name, y_pred in predictions_by_model.items():
        y_pred = np.asarray(y_pred, dtype=np.float64)
        ax.plot(y_pred[:, 0], y_pred[:, 1], y_pred[:, 2], linewidth=1.7, label=f"{model_name.upper()} predicted")
    ax.scatter(y_true[0, 0], y_true[0, 1], y_true[0, 2], marker="o", s=55, color="#2ca02c", label="Start")
    ax.scatter(y_true[-1, 0], y_true[-1, 1], y_true[-1, 2], marker="s", s=55, color="#d62728", label="End")
    _set_trajectory_3d_limits(ax, y_true, predictions_by_model.values())
    ax.set_xlabel("x position (m)", labelpad=8)
    ax.set_ylabel("y position (m)", labelpad=10)
    ax.set_zlabel("z (m)", labelpad=1)
    ax.tick_params(axis="z", pad=1)
    ax.view_init(elev=26, azim=-125)
    handles, labels = ax.get_legend_handles_labels()
    fig.suptitle(title, y=0.98)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=5, fontsize=8, frameon=True)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.02, top=0.82)
    _save_png(fig, output_path)
    plt.close(fig)


def _trajectory_tangent_normal_xy(y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xy = np.asarray(y_true, dtype=np.float64)[:, :2]
    tangents = np.empty_like(xy)
    tangents[0] = xy[1] - xy[0]
    tangents[-1] = xy[-1] - xy[-2]
    if len(xy) > 2:
        tangents[1:-1] = xy[2:] - xy[:-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = np.divide(tangents, norms, out=np.zeros_like(tangents), where=norms > 1e-12)
    stationary = np.linalg.norm(tangents, axis=1) <= 1e-12
    if np.any(stationary):
        tangents[stationary] = np.array([1.0, 0.0])
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    return tangents, normals


def _set_trajectory_3d_limits(ax: plt.Axes, y_true: np.ndarray, predictions: object) -> None:
    arrays = [np.asarray(y_true, dtype=np.float64)]
    arrays.extend(np.asarray(pred, dtype=np.float64) for pred in predictions)
    points = np.vstack(arrays)
    pads = np.maximum((points.max(axis=0) - points.min(axis=0)) * 0.07, np.array([0.18, 0.18, 0.05]))
    lower = points.min(axis=0) - pads
    upper = points.max(axis=0) + pads
    ax.set_xlim(float(lower[0]), float(upper[0]))
    ax.set_ylim(float(lower[1]), float(upper[1]))
    ax.set_zlim(float(lower[2]), float(upper[2]))
    try:
        ax.set_box_aspect((upper[0] - lower[0], upper[1] - lower[1], max(upper[2] - lower[2], 0.6)))
    except Exception:
        pass


def _save_png(fig: plt.Figure, output_path: Path) -> None:
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.04)

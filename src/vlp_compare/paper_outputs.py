from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import StrMethodFormatter
import numpy as np

from .config import ExperimentConfig, config_to_dict, load_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_XY_SLICE_Z_M = 0.96
NOISE_ROBUSTNESS_LEVELS = (0.0, 0.01, 0.03, 0.05, 0.10)
IEEE_COLUMN_WIDTH_IN = 3.5
IEEE_TEXT_WIDTH_IN = 7.16
IEEE_DPI = 300
# MATLAB's first two default line colors, with redundant marker/line encodings
# retained so the plots also remain legible in grayscale.
MODEL_COLORS = {"gru": "#d95319", "cnn": "#0072bd"}
MODEL_MARKERS = {"gru": "o", "cnn": "s"}
MODEL_LINESTYLES = {"gru": "--", "cnn": "-"}
MODEL_HATCHES = {"gru": "//", "cnn": "\\\\"}
POSITION_ACTUAL_COLOR = "#d95319"
POSITION_PREDICTED_COLOR = "#0072bd"
SCENARIO_LINESTYLES = {"los": "-", "los_nlos": "--"}
SCENARIO_LABELS = {"los": "LOS", "los_nlos": "LOS+NLOS"}
MODEL_LABELS = {"gru": "GRU", "cnn": "CNN"}
NOISE_ROBUSTNESS_REPEATS = 20
MATLAB_PARULA = LinearSegmentedColormap.from_list(
    "matlab_parula",
    (
        "#352a87",
        "#0f5cdd",
        "#087fdc",
        "#06a4ca",
        "#25b7a1",
        "#6cc56c",
        "#b7cc32",
        "#f9e721",
    ),
)


def generate_paper_artifacts(
    input_dir: Path,
    output_dir: Path,
    result_rows: list[dict[str, str]],
    height_files: list[Path],
    prediction_files: list[Path],
    trajectory_files: list[Path],
) -> None:
    """Generate paper-oriented figures, tables, and reports from real artifacts only."""

    _set_ieee_matplotlib_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = _load_available_summaries(input_dir)
    configs = _load_configs(input_dir, result_rows)
    captions: list[tuple[str, str]] = []

    _plot_pipeline_overview(output_dir, captions)
    _write_architecture_outputs(output_dir, captions)
    _write_hyperparameter_outputs(output_dir, result_rows, configs, summaries)
    _write_degradation_outputs(output_dir, result_rows, captions)
    _write_cdf_outputs(output_dir, prediction_files, captions)
    _write_error_by_height_outputs(output_dir, height_files, captions)
    _write_spatial_region_outputs(output_dir, prediction_files, captions, configs)
    _write_xy_position_outputs(output_dir, prediction_files, captions)
    _write_xy_height_slice_outputs(output_dir, prediction_files, captions)
    _write_3d_position_outputs(output_dir, prediction_files, captions)
    _write_trajectory_outputs(output_dir, trajectory_files, captions)
    _write_computational_cost_outputs(output_dir, input_dir, result_rows, captions)
    _write_reproducibility_outputs(output_dir, input_dir, result_rows, configs, summaries)
    _write_statistical_outputs(output_dir, prediction_files, captions)
    noise_rows = _write_noise_robustness_outputs(output_dir, input_dir, result_rows, captions)
    _write_ablation_outputs(output_dir, noise_rows)
    _write_final_reports(output_dir, captions, result_rows, prediction_files, trajectory_files)
    _build_paper_ready_folder(output_dir)
    _organize_output_figures(output_dir)
    _organize_output_files(output_dir)


def _load_available_summaries(input_dir: Path) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for name in ("backbone_summary.json", "paper_backbone_summary.json"):
        path = input_dir / name
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if isinstance(loaded, dict):
                summaries.update(loaded)
    for path in sorted(input_dir.glob("**/summary.json")):
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        scenario = str(loaded.get("scenario") or _scenario_from_run_dir(path.parent))
        summaries.setdefault(scenario, loaded)
    return summaries


def _load_configs(input_dir: Path, result_rows: list[dict[str, str]]) -> dict[str, ExperimentConfig]:
    configs: dict[str, ExperimentConfig] = {}
    for path in sorted(input_dir.glob("**/config.yaml")):
        try:
            cfg = load_config(path)
        except Exception:
            continue
        configs[cfg.scenario] = cfg
    for scenario in _ordered_unique(row["scenario"] for row in result_rows):
        if scenario in configs:
            continue
        default_path = CONFIG_DIR / ("los_nlos.yaml" if scenario == "los_nlos" else "los.yaml")
        if default_path.exists():
            configs[scenario] = load_config(default_path)
    return configs


def _set_ieee_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "figure.titlesize": 9.0,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#202020",
            "axes.labelcolor": "#202020",
            "axes.axisbelow": True,
            "grid.linewidth": 0.45,
            "grid.color": "#d1d5db",
            "lines.linewidth": 1.55,
            "lines.markersize": 4.2,
            "text.color": "#202020",
            "xtick.color": "#202020",
            "ytick.color": "#202020",
            "legend.framealpha": 1.0,
            "legend.edgecolor": "#b8b8b8",
            "hatch.linewidth": 0.45,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": IEEE_DPI,
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
        }
    )


def _scenario_label(scenario: str) -> str:
    return SCENARIO_LABELS.get(scenario, scenario.upper())


def _model_label(backbone: str) -> str:
    return MODEL_LABELS.get(backbone, backbone.upper())


def _model_color(backbone: str) -> str:
    return MODEL_COLORS.get(backbone, "#111827")


def _model_marker(backbone: str) -> str:
    return MODEL_MARKERS.get(backbone, "o")


def _model_linestyle(backbone: str) -> str:
    return MODEL_LINESTYLES.get(backbone, "-")


def _scenario_linestyle(scenario: str) -> str:
    return SCENARIO_LINESTYLES.get(scenario, "-")


def _contrasting_text_color(rgb: tuple[float, ...]) -> str:
    channels = np.asarray(rgb[:3], dtype=np.float64)
    linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
    luminance = float(0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2])
    contrast_black = (luminance + 0.05) / 0.05
    contrast_white = 1.05 / (luminance + 0.05)
    return "#101010" if contrast_black >= contrast_white else "white"


def _style_cartesian_axis(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.0, width=0.65)


def _percentage_reduction(reference: float, candidate: float) -> float:
    if reference <= 0.0:
        raise ValueError("Reference value must be positive.")
    return 100.0 * (reference - candidate) / reference


def _plot_pipeline_overview(output_dir: Path, captions: list[tuple[str, str]]) -> None:
    labels = [
        "VLP receiver\ngrid",
        "RSS tensor\n3 PD x 2 LED",
        "Scaling and\ntrain/test split",
        "GRU or CNN\nbackbone",
        "3D position\nestimate",
        "Inverse scaling\nand metrics",
    ]
    fig, ax = plt.subplots(figsize=(IEEE_TEXT_WIDTH_IN, 1.62), dpi=IEEE_DPI)
    ax.set_axis_off()
    left = 0.010
    right = 0.990
    gap = 0.028
    width = (right - left - gap * (len(labels) - 1)) / len(labels)
    x_positions = np.array([left + idx * (width + gap) for idx in range(len(labels))])
    height = 0.64
    y = 0.18
    for idx, (x, label) in enumerate(zip(x_positions, labels)):
        box = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.004,rounding_size=0.014",
            linewidth=0.85,
            edgecolor="#202020",
            facecolor="#f5f5f5",
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=9.0, transform=ax.transAxes)
        if idx < len(labels) - 1:
            arrow = FancyArrowPatch(
                (x + width + 0.003, y + height / 2),
                (x_positions[idx + 1] - 0.003, y + height / 2),
                arrowstyle="-|>",
                mutation_scale=7.5,
                linewidth=0.85,
                color="#303030",
                transform=ax.transAxes,
            )
            ax.add_patch(arrow)
    _save_figure(fig, output_dir / "publication_pipeline_overview.png")
    captions.append(
        (
            "publication_pipeline_overview",
            "End-to-end VLP localization pipeline used to generate features, train GRU/CNN backbones, predict 3D receiver position, and evaluate localization error.",
        )
    )


def _write_architecture_outputs(output_dir: Path, captions: list[tuple[str, str]]) -> None:
    gru_parameters = _gru_parameter_count()
    cnn_parameters = _cnn_parameter_count()
    gru_rows = [
        {"component": "input", "detail": "RSS tensor", "shape_or_value": "(B, 3, 2)"},
        {"component": "sequence_axis", "detail": "3 receiver PDs, not robot time steps", "shape_or_value": "length=3"},
        {"component": "feature_axis", "detail": "2 LED/frequency responses per PD", "shape_or_value": "input_size=2"},
        {"component": "x_head.gru", "detail": "GRU", "shape_or_value": "hidden_size=24, num_layers=2, dropout=0"},
        {"component": "y_head.gru", "detail": "GRU", "shape_or_value": "hidden_size=24, num_layers=2, dropout=0"},
        {"component": "z_head.gru", "detail": "GRU", "shape_or_value": "hidden_size=24, num_layers=2, dropout=0"},
        {"component": "head_output", "detail": "Linear hidden-to-coordinate per head", "shape_or_value": "24 -> 1"},
        {"component": "concat", "detail": "Concatenate x/y/z heads", "shape_or_value": "(B, 3)"},
        {"component": "trainable_parameters", "detail": "parameter_count", "shape_or_value": gru_parameters},
    ]
    cnn_rows = [
        {"component": "input", "detail": "RSS tensor", "shape_or_value": "(B, 3, 2)"},
        {"component": "transpose", "detail": "Conv1d channel layout", "shape_or_value": "(B, 2, 3)"},
        {"component": "conv1", "detail": "Conv1d + GroupNorm + SiLU", "shape_or_value": "2 -> 32, kernel=1"},
        {"component": "conv2", "detail": "Conv1d + GroupNorm + SiLU", "shape_or_value": "32 -> 32, kernel=3, padding=1"},
        {"component": "residual_block", "detail": "2 x Conv1d + GroupNorm + SiLU residual", "shape_or_value": "32 channels, kernel=3"},
        {"component": "flatten", "detail": "Flatten sequence features", "shape_or_value": "32 x 3 = 96"},
        {"component": "dense1", "detail": "Linear + LayerNorm + SiLU", "shape_or_value": "96 -> 43"},
        {"component": "dense2", "detail": "Linear coordinate head", "shape_or_value": "43 -> 3"},
        {"component": "output_scale", "detail": "learned scalar multiplier", "shape_or_value": "1 parameter"},
        {"component": "trainable_parameters", "detail": "parameter_count", "shape_or_value": cnn_parameters},
    ]
    _write_csv(output_dir / "gru_architecture_summary.csv", gru_rows)
    _write_csv(output_dir / "cnn_architecture_summary.csv", cnn_rows)
    _write_architecture_markdown(output_dir / "GRU_ARCHITECTURE.md", "GRURegressor", gru_rows)
    _write_architecture_markdown(output_dir / "CNN_ARCHITECTURE.md", "CNNRegressor", cnn_rows)
    _plot_architecture_diagram(
        output_dir / "publication_gru_architecture.png",
        "GRU backbone",
        [
            "Input\nB x 3 x 2",
            "Three coordinate\nheads",
            "2-layer GRU\n24 hidden units",
            "Linear head\n24 -> 1",
            "Concatenate\n(x, y, z)",
        ],
    )
    _plot_architecture_diagram(
        output_dir / "publication_cnn_architecture.png",
        "CNN backbone",
        [
            "Input\nB x 3 x 2",
            "Transpose\nB x 2 x 3",
            "Conv1d stack\n32 channels",
            "Residual\nConv1d block",
            "Flatten\n96 features",
            "MLP head\n96 -> 43 -> 3",
        ],
    )
    captions.extend(
        [
            (
                "publication_gru_architecture",
                "GRU architecture with three independent coordinate heads. The sequence axis represents the three receiver PDs, not temporal robot history.",
            ),
            (
                "publication_cnn_architecture",
                "CNN architecture using the same 3-by-2 RSS tensor as the GRU, followed by a residual Conv1d block and coordinate regression head.",
            ),
        ]
    )


def _plot_architecture_diagram(output_path: Path, title: str, labels: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(IEEE_TEXT_WIDTH_IN, 1.72), dpi=IEEE_DPI)
    ax.set_axis_off()
    left = 0.015
    right = 0.985
    gap = 0.035
    width = (right - left - gap * (len(labels) - 1)) / len(labels)
    x_positions = np.array([left + idx * (width + gap) for idx in range(len(labels))])
    y = 0.16
    height = 0.60
    for idx, (x, label) in enumerate(zip(x_positions, labels)):
        box = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.006,rounding_size=0.014",
            linewidth=0.85,
            edgecolor="#202020",
            facecolor="#f5f5f5",
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=9.0, transform=ax.transAxes)
        if idx < len(labels) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + width + 0.003, y + height / 2),
                    (x_positions[idx + 1] - 0.003, y + height / 2),
                    arrowstyle="-|>",
                    mutation_scale=8,
                    linewidth=0.85,
                    color="#303030",
                    transform=ax.transAxes,
                )
            )
    ax.set_title(title, fontsize=10, pad=3)
    _save_figure(fig, output_path)


def _write_architecture_markdown(path: Path, title: str, rows: list[dict[str, Any]]) -> None:
    lines = [f"# {title}", "", "| Component | Detail | Value |", "|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['component']} | {row['detail']} | {row['shape_or_value']} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_hyperparameter_outputs(
    output_dir: Path,
    result_rows: list[dict[str, str]],
    configs: dict[str, ExperimentConfig],
    summaries: dict[str, Any],
) -> None:
    rows: list[dict[str, Any]] = []
    for row in result_rows:
        scenario = row["scenario"]
        backbone = row["backbone"]
        cfg = configs.get(scenario)
        summary = summaries.get(scenario, {})
        model_summary = ((summary.get("models") or {}).get(backbone) or {}) if isinstance(summary, dict) else {}
        dataset_summary = summary.get("dataset", {}) if isinstance(summary, dict) else {}
        training_options = model_summary.get("training_options") or summary.get("training_options") or {}
        augmentation = model_summary.get("augmentation") or dataset_summary.get("augmentation") or {}
        if cfg is None:
            continue
        rows.append(
            {
                "scenario": scenario,
                "backbone": backbone,
                "seed": cfg.seed,
                "input_shape": row.get("input_shape", "(3, 2)"),
                "output_shape": row.get("output_shape", "(3,)"),
                "room_size_m": str(tuple(cfg.room.size_m)),
                "positioning_height_m": str(tuple(cfg.room.positioning_height_m)),
                "num_leds": len(cfg.leds.positions_m),
                "num_pds": len(cfg.receiver.pd_azimuth_deg),
                "train_grid_step_m": cfg.dataset.train_grid_step_m,
                "test_grid_step_m": cfg.dataset.test_grid_step_m,
                "validation_fraction": cfg.dataset.validation_fraction,
                "train_samples": dataset_summary.get("X_train_shape", [""])[0] if dataset_summary else "",
                "test_samples": dataset_summary.get("X_test_shape", [""])[0] if dataset_summary else "",
                "batch_size": cfg.training.batch_size,
                "epochs": cfg.training.epochs,
                "optimizer": "Adam",
                "loss_function": "MSELoss",
                "learning_rate_schedule": f"lr_a/(1+exp(lr_c*(epoch-lr_b))), a={cfg.training.lr_a}, b={cfg.training.lr_b}, c={cfg.training.lr_c}",
                "normalize_targets": bool(training_options.get("normalize_targets", cfg.training.normalize_targets)),
                "clip_predictions_to_room": bool(training_options.get("clip_predictions_to_room", cfg.training.clip_predictions_to_room)),
                "augmentation_enabled": bool(augmentation.get("enabled", False)),
                "sequence_axis_meaning": "3 receiver PDs; not temporal robot sequence",
            }
        )
    _write_csv(output_dir / "hyperparameter_summary.csv", rows)
    _write_markdown_table(output_dir / "HYPERPARAMETER_TABLE.md", "Hyperparameter Table", rows)


def _write_degradation_outputs(output_dir: Path, result_rows: list[dict[str, str]], captions: list[tuple[str, str]]) -> None:
    by_key = {(row["scenario"], row["backbone"]): row for row in result_rows}
    rows: list[dict[str, Any]] = []
    for backbone in _ordered_unique(row["backbone"] for row in result_rows):
        los = by_key.get(("los", backbone))
        nlos = by_key.get(("los_nlos", backbone))
        if not los or not nlos:
            continue
        mean_los = _float(los, "mean_3d_error_cm")
        mean_nlos = _float(nlos, "mean_3d_error_cm")
        p95_los = _float(los, "p95_3d_error_cm")
        p95_nlos = _float(nlos, "p95_3d_error_cm")
        rows.append(
            {
                "backbone": backbone,
                "mean_error_los_cm": mean_los,
                "mean_error_los_nlos_cm": mean_nlos,
                "degradation_mean_cm": mean_nlos - mean_los,
                "degradation_mean_percent": _percent_change(mean_los, mean_nlos),
                "p95_los_cm": p95_los,
                "p95_los_nlos_cm": p95_nlos,
                "degradation_p95_cm": p95_nlos - p95_los,
                "degradation_p95_percent": _percent_change(p95_los, p95_nlos),
            }
        )
    _write_csv(output_dir / "scenario_degradation_summary.csv", rows)
    if not rows:
        return
    labels = [row["backbone"].upper() for row in rows]
    x = np.arange(len(rows))
    width = 0.36
    fig, ax = plt.subplots(figsize=(IEEE_COLUMN_WIDTH_IN, 2.45), dpi=IEEE_DPI)
    mean_values = [row["degradation_mean_cm"] for row in rows]
    p95_values = [row["degradation_p95_cm"] for row in rows]
    mean_bars = ax.bar(
        x - width / 2,
        mean_values,
        width,
        label="Mean increase",
        color="#0072b2",
        edgecolor="#202020",
        linewidth=0.6,
        hatch="///",
    )
    p95_bars = ax.bar(
        x + width / 2,
        p95_values,
        width,
        label="P95 increase",
        color="#e69f00",
        edgecolor="#202020",
        linewidth=0.6,
        hatch="\\\\",
    )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Error increase (cm)")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=True, columnspacing=0.8)
    _add_bar_value_labels(ax, [bar.get_x() + bar.get_width() / 2 for bar in mean_bars], mean_values, "{:.2f}")
    _add_bar_value_labels(ax, [bar.get_x() + bar.get_width() / 2 for bar in p95_bars], p95_values, "{:.2f}")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save_figure(fig, output_dir / "publication_los_to_nlos_degradation.png")
    captions.append(
        (
            "publication_los_to_nlos_degradation",
            "Increase in mean and P95 3D localization error when moving from LOS-only to LOS+NLOS channel conditions.",
        )
    )


def _write_cdf_outputs(output_dir: Path, prediction_files: list[Path], captions: list[tuple[str, str]]) -> None:
    panels: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for path in prediction_files:
        data = _prediction_data(path)
        if data is None:
            continue
        scenario, backbone, arrays = data
        panels[(scenario, backbone)] = arrays
    scenario_order = _preferred_order([scenario for scenario, _ in panels], ["los", "los_nlos"])
    backbone_order = _preferred_order([backbone for _, backbone in panels], ["gru", "cnn"])
    if not scenario_order or not backbone_order:
        return

    fig, axes = plt.subplots(
        1,
        len(scenario_order),
        figsize=(IEEE_TEXT_WIDTH_IN, 2.50),
        dpi=IEEE_DPI,
        squeeze=False,
        sharey=True,
    )
    for panel_idx, (ax, scenario) in enumerate(zip(axes.ravel(), scenario_order)):
        max_x = 0.0
        for backbone in backbone_order:
            arrays = panels.get((scenario, backbone))
            if arrays is None:
                continue
            errors = np.sort(arrays["error_3d_cm"])
            cdf = np.arange(1, len(errors) + 1) / len(errors)
            max_x = max(max_x, float(np.max(errors)))
            marker_indices = sorted(
                {int(round((len(errors) - 1) * quantile)) for quantile in (0.10, 0.30, 0.50, 0.70, 0.90)}
            )
            ax.plot(
                errors,
                cdf,
                label=_model_label(backbone),
                color=_model_color(backbone),
                linestyle=_model_linestyle(backbone),
                marker=_model_marker(backbone),
                markevery=marker_indices,
                markersize=4.2,
                linewidth=1.70,
                drawstyle="steps-post",
            )
        letter = chr(ord("a") + panel_idx)
        ax.set_title(f"({letter}) {_scenario_label(scenario)}", fontweight="bold")
        ax.set_xlabel("3D error (cm)")
        ax.set_ylim(0.0, 1.01)
        ax.set_yticks(np.linspace(0.0, 1.0, 5))
        if max_x > 0.0:
            ax.set_xlim(0.0, max_x * 1.03)
        _style_cartesian_axis(ax, grid_axis="y")
    axes.ravel()[0].set_ylabel("Cumulative probability")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=len(labels),
            frameon=True,
            borderpad=0.30,
            handlelength=2.4,
            columnspacing=1.5,
        )
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.15)
    _save_figure(fig, output_dir / "publication_error_cdf.png")
    captions.append(
        (
            "publication_error_cdf",
            "Cumulative distribution of 3D positioning errors for the reproduced GRU baseline and proposed CNN backbone under LOS and LOS+NLOS conditions.",
        )
    )


def _write_error_by_height_outputs(output_dir: Path, height_files: list[Path], captions: list[tuple[str, str]]) -> None:
    rows: list[dict[str, str]] = []
    for path in height_files:
        rows.extend(_read_csv(path))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_TEXT_WIDTH_IN, 2.95), dpi=IEEE_DPI, sharex=True)
    for scenario in _ordered_unique(row["scenario"] for row in rows):
        for backbone in _ordered_unique(row["backbone"] for row in rows if row["scenario"] == scenario):
            selected = sorted(
                [row for row in rows if row["scenario"] == scenario and row["backbone"] == backbone],
                key=lambda row: float(row["height_m"]),
            )
            heights = np.array([float(row["height_m"]) for row in selected])
            mean = np.array([float(row["mean_3d_error_cm"]) for row in selected])
            p95 = np.array([float(row["p95_3d_error_cm"]) for row in selected])
            plot_kwargs = {
                "marker": _model_marker(backbone),
                "linestyle": _scenario_linestyle(scenario),
                "linewidth": 1.65,
                "markersize": 4.8,
                "color": _model_color(backbone),
            }
            axes[0].plot(heights, mean, **plot_kwargs)
            axes[1].plot(heights, p95, **plot_kwargs)
    axes[0].set_title("(a) Mean error", fontweight="bold")
    axes[1].set_title("(b) 95th-percentile error", fontweight="bold")
    for ax in axes:
        ax.set_xlabel(r"Receiver height $z$ (m)")
        ax.set_ylabel("3D error (cm)")
        ax.set_xticks(sorted({float(row["height_m"]) for row in rows}))
        _style_cartesian_axis(ax, grid_axis="y")
    # Decode the two independent visual channels separately.  A four-entry
    # combination legend makes the solid/dashed distinction disappear at
    # IEEE print scale and unnecessarily repeats the model names.
    backbone_handles = [
        plt.Line2D(
            [0],
            [0],
            color=_model_color(backbone),
            marker=_model_marker(backbone),
            linestyle="None",
            markersize=5.2,
        )
        for backbone in ("gru", "cnn")
    ]
    channel_color = "#4b5563"
    channel_handles = [
        plt.Line2D([0], [0], color=channel_color, linestyle="-", linewidth=1.75),
        plt.Line2D([0], [0], color=channel_color, linestyle=(0, (5.0, 2.2)), linewidth=1.75),
    ]
    legend_kwargs = {
        "loc": "upper center",
        "ncol": 2,
        "frameon": True,
        "borderpad": 0.28,
        "handletextpad": 0.45,
        "columnspacing": 0.90,
        "title_fontsize": 7.6,
    }
    fig.legend(
        backbone_handles,
        ["GRU", "CNN"],
        title="Backbone (color/marker)",
        bbox_to_anchor=(0.30, 1.005),
        handlelength=1.0,
        **legend_kwargs,
    )
    fig.legend(
        channel_handles,
        ["LOS", "LOS+NLOS"],
        title="Channel (line style)",
        bbox_to_anchor=(0.73, 1.005),
        handlelength=3.0,
        **legend_kwargs,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.79), w_pad=1.0)
    _save_figure(fig, output_dir / "publication_error_by_height.png")
    captions.append(
        (
            "publication_error_by_height",
            "Mean and P95 3D localization error as a function of receiver height for LOS and LOS+NLOS scenarios.",
        )
    )


def _write_spatial_region_outputs(
    output_dir: Path,
    prediction_files: list[Path],
    captions: list[tuple[str, str]],
    configs: dict[str, ExperimentConfig],
) -> None:
    rows: list[dict[str, Any]] = []
    heatmaps: dict[tuple[str, str], tuple[np.ndarray, list[str], list[str]]] = {}
    for path in prediction_files:
        data = _prediction_data(path)
        if data is None:
            continue
        scenario, backbone, arrays = data
        if scenario not in configs:
            raise ValueError(f"Missing experiment configuration for spatial-region plot: {scenario}")
        x = arrays["true_x_m"]
        y = arrays["true_y_m"]
        x_edges, y_edges = _spatial_bin_edges(configs[scenario].room.size_m, n_bins=4)
        grid = np.full((4, 4), np.nan, dtype=np.float64)
        x_labels = [f"{x_edges[i]:.2f}-{x_edges[i + 1]:.2f}" for i in range(4)]
        y_labels = [f"{y_edges[i]:.2f}-{y_edges[i + 1]:.2f}" for i in range(4)]
        for xi in range(4):
            for yi in range(4):
                x_mask = (x >= x_edges[xi]) & (x <= x_edges[xi + 1] if xi == 3 else x < x_edges[xi + 1])
                y_mask = (y >= y_edges[yi]) & (y <= y_edges[yi + 1] if yi == 3 else y < y_edges[yi + 1])
                mask = x_mask & y_mask
                if not np.any(mask):
                    continue
                e3 = arrays["error_3d_cm"][mask]
                exy = arrays["error_xy_cm"][mask]
                grid[yi, xi] = float(np.mean(exy))
                rows.append(
                    {
                        "scenario": scenario,
                        "backbone": backbone,
                        "x_bin_m": x_labels[xi],
                        "y_bin_m": y_labels[yi],
                        "n_samples": int(mask.sum()),
                        "mean_3d_error_cm": float(np.mean(e3)),
                        "median_3d_error_cm": float(np.median(e3)),
                        "p95_3d_error_cm": float(np.percentile(e3, 95)),
                        "mean_xy_error_cm": float(np.mean(exy)),
                        "median_xy_error_cm": float(np.median(exy)),
                        "p95_xy_error_cm": float(np.percentile(exy, 95)),
                    }
                )
        heatmaps[(scenario, backbone)] = (grid, x_labels, y_labels)
    _write_csv(output_dir / "spatial_region_error_summary.csv", rows)
    if not heatmaps:
        return
    ordered_keys = [
        (scenario, backbone)
        for scenario in _preferred_order([key[0] for key in heatmaps], ["los", "los_nlos"])
        for backbone in _preferred_order([key[1] for key in heatmaps], ["gru", "cnn"])
        if (scenario, backbone) in heatmaps
    ]
    n = len(ordered_keys)
    ncols = min(2, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(IEEE_TEXT_WIDTH_IN, 4.30 if nrows > 1 else 2.35),
        dpi=IEEE_DPI,
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for ax in axes.ravel():
        ax.axis("off")
    vmax = max(float(np.nanmax(grid)) for grid, _, _ in heatmaps.values() if not np.isnan(grid).all())
    image = None
    for ax, key in zip(axes.ravel(), ordered_keys):
        scenario, backbone = key
        grid, x_labels, y_labels = heatmaps[key]
        ax.axis("on")
        image = ax.imshow(
            grid,
            origin="lower",
            cmap=MATLAB_PARULA,
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
            aspect="equal",
        )
        short_x_labels = [f"{float(label.split('-')[0]):g}\N{EN DASH}{float(label.split('-')[1]):g}" for label in x_labels]
        short_y_labels = [f"{float(label.split('-')[0]):g}\N{EN DASH}{float(label.split('-')[1]):g}" for label in y_labels]
        ax.set_xticks(np.arange(4), short_x_labels)
        ax.set_yticks(np.arange(4), short_y_labels)
        row_idx, col_idx = divmod(ordered_keys.index(key), ncols)
        if row_idx == nrows - 1:
            ax.set_xlabel(r"$x$ region (m)")
        if col_idx == 0:
            ax.set_ylabel(r"$y$ region (m)")
        panel_idx = ordered_keys.index(key)
        letter = chr(ord("a") + panel_idx)
        ax.set_title(
            f"({letter}) {_scenario_label(scenario)} \N{EM DASH} {_model_label(backbone)}",
            fontweight="bold",
            pad=3.0,
        )
        ax.set_xticks(np.arange(-0.5, 4.0, 1.0), minor=True)
        ax.set_yticks(np.arange(-0.5, 4.0, 1.0), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.75, alpha=0.80)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(direction="out", length=2.4, width=0.6)
        for yi in range(grid.shape[0]):
            for xi in range(grid.shape[1]):
                if np.isfinite(grid[yi, xi]):
                    rgba = image.cmap(image.norm(grid[yi, xi]))
                    text_color = _contrasting_text_color(rgba)
                    ax.text(
                        xi,
                        yi,
                        f"{grid[yi, xi]:.2f}",
                        ha="center",
                        va="center",
                        color=text_color,
                        fontsize=8.0,
                        fontweight="bold",
                    )
    if image is not None:
        fig.subplots_adjust(left=0.085, right=0.885, bottom=0.105, top=0.955, wspace=0.12, hspace=0.24)
        colorbar_axis = fig.add_axes((0.835, 0.16, 0.016, 0.72))
        colorbar = fig.colorbar(image, cax=colorbar_axis)
        colorbar.set_label("Mean XY error (cm)", labelpad=4.0)
        colorbar.ax.tick_params(length=2.4, width=0.6)
    _save_figure(fig, output_dir / "publication_error_by_spatial_region.png")
    captions.append(
        (
            "publication_error_by_spatial_region",
            "Spatial-region mean XY localization error computed using a common 4-by-4 partition of the physical room.",
        )
    )


def _spatial_bin_edges(
    room_size_m: tuple[float, float, float],
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    width_m, depth_m = float(room_size_m[0]), float(room_size_m[1])
    if width_m <= 0.0 or depth_m <= 0.0:
        raise ValueError("Room width and depth must be positive")
    return np.linspace(0.0, width_m, n_bins + 1), np.linspace(0.0, depth_m, n_bins + 1)


def _write_xy_position_outputs(output_dir: Path, prediction_files: list[Path], captions: list[tuple[str, str]]) -> None:
    panels: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for path in prediction_files:
        data = _prediction_data(path)
        if data is None:
            continue
        scenario, backbone, arrays = data
        panels[(scenario, backbone)] = arrays
    if not panels:
        return

    scenario_order = _preferred_order([scenario for scenario, _ in panels], ["los", "los_nlos"])
    backbone_order = _preferred_order([backbone for _, backbone in panels], ["gru", "cnn"])
    panel_keys = [(scenario, backbone) for scenario in scenario_order for backbone in backbone_order if (scenario, backbone) in panels]
    if not panel_keys:
        return

    ncols = min(max(len(backbone_order), 1), 2)
    nrows = int(np.ceil(len(panel_keys) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(IEEE_TEXT_WIDTH_IN, 6.15 if nrows > 1 else 3.0),
        dpi=IEEE_DPI,
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for ax in axes.ravel():
        ax.axis("off")
    for panel_idx, (ax, (scenario, backbone)) in enumerate(zip(axes.ravel(), panel_keys)):
        arrays = panels[(scenario, backbone)]
        z_value = _representative_z_value(arrays, None)
        mask = np.isclose(arrays["true_z_m"], z_value)
        if not np.any(mask):
            continue
        true_x = arrays["true_x_m"][mask]
        true_y = arrays["true_y_m"][mask]
        pred_x = arrays["pred_x_m"][mask]
        pred_y = arrays["pred_y_m"][mask]

        ax.axis("on")
        ax.scatter(
            pred_x,
            pred_y,
            marker="o",
            s=18,
            facecolors="none",
            edgecolors=_model_color(backbone),
            linewidths=0.75,
            label="Predicted position",
            zorder=2,
        )
        ax.scatter(
            true_x,
            true_y,
            marker="+",
            s=28,
            c="#111111",
            linewidths=0.75,
            label="Actual position",
            zorder=3,
        )
        _apply_xy_position_axes(ax, true_x, true_y, pred_x, pred_y)
        letter = chr(ord("a") + panel_idx)
        ax.set_title(f"({letter}) {_scenario_label(scenario)}, {_model_label(backbone)}\nz={z_value:.2f} m")

    legend_backbones = [backbone for backbone in ("gru", "cnn") if backbone in backbone_order]
    handles = [
        plt.Line2D([0], [0], marker="+", linestyle="none", color="#111111", markersize=6.0, markeredgewidth=0.9),
        *[
            plt.Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor="none",
                markeredgecolor=_model_color(backbone),
                markersize=5.0,
            )
            for backbone in legend_backbones
        ],
    ]
    legend_labels = ["Actual position", *[f"{_model_label(backbone)} prediction" for backbone in legend_backbones]]
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=len(handles), frameon=True)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.07, top=0.86, wspace=0.10, hspace=0.38)
    _save_figure(fig, output_dir / "publication_xy_actual_vs_predicted.png")
    captions.append(
        (
            "publication_xy_actual_vs_predicted",
            "Representative 2D XY overlay of actual receiver grid positions and model-predicted positions at a fixed z slice, matching the qualitative visualization style commonly used in GRU-based VLP positioning papers.",
        )
    )


def _write_xy_height_slice_outputs(output_dir: Path, prediction_files: list[Path], captions: list[tuple[str, str]]) -> None:
    panels: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for path in prediction_files:
        data = _prediction_data(path)
        if data is None:
            continue
        scenario, backbone, arrays = data
        panels[(scenario, backbone)] = arrays
    if not panels:
        return

    scenario_order = _preferred_order([scenario for scenario, _ in panels], ["los", "los_nlos"])
    backbone_order = _preferred_order([backbone for _, backbone in panels], ["gru", "cnn"])
    for backbone in backbone_order:
        heights = sorted(
            {
                float(height)
                for (scenario, model), arrays in panels.items()
                if model == backbone
                for height in np.unique(np.round(arrays["true_z_m"], decimals=10))
            }
        )
        entries = [
            (height, scenario, panels[(scenario, backbone)])
            for height in heights
            for scenario in scenario_order
            if (scenario, backbone) in panels
        ]
        if not entries:
            continue

        ncols = min(4, len(entries))
        nrows = int(np.ceil(len(entries) / ncols))
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(IEEE_TEXT_WIDTH_IN, 8.75),
            dpi=IEEE_DPI,
            squeeze=False,
            sharex=True,
            sharey=True,
        )
        for ax in axes.ravel():
            ax.set_axis_off()

        handles = []
        legend_labels = []
        for idx, (height, scenario, arrays) in enumerate(entries):
            ax = axes.ravel()[idx]
            mask = np.isclose(arrays["true_z_m"], height)
            if not np.any(mask):
                continue
            ax.set_axis_on()
            pred = ax.scatter(
                arrays["pred_x_m"][mask],
                arrays["pred_y_m"][mask],
                marker="o",
                s=7,
                facecolors="none",
                edgecolors=_model_color(backbone),
                linewidths=0.65,
                label="Predicted position",
                zorder=2,
            )
            true = ax.scatter(
                arrays["true_x_m"][mask],
                arrays["true_y_m"][mask],
                marker="+",
                s=14,
                c="#111111",
                linewidths=0.65,
                label="Actual position",
                zorder=3,
            )
            if not handles:
                handles = [pred, true]
                legend_labels = ["Predicted position", "Actual position"]
            ax.set_xlim(-0.12, 4.12)
            ax.set_ylim(-0.12, 4.12)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([0, 2, 4])
            ax.set_yticks([0, 2, 4])
            ax.grid(True, alpha=0.22)
            ax.set_title(f"{_scenario_label(scenario)}\nz={height:.2f} m", fontsize=9.0)

            row = idx // ncols
            col = idx % ncols
            if row == nrows - 1:
                ax.set_xlabel("x (m)", fontsize=9.0)
            else:
                ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_ylabel("y (m)", fontsize=9.0)
            else:
                ax.tick_params(labelleft=False)
            ax.tick_params(axis="both", labelsize=8.8)

        if handles:
            fig.legend(
                handles,
                legend_labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.995),
                ncol=2,
                frameon=True,
                markerscale=1.5,
            )
        # Reserve a dedicated header band for the figure-level legend.  At the
        # manuscript's final text-width scale, a 0.94 top boundary lets the
        # legend collide with the first-row two-line subplot titles.
        fig.subplots_adjust(left=0.07, right=0.985, bottom=0.055, top=0.89, wspace=0.14, hspace=0.46)
        output_name = f"publication_xy_height_slices_{backbone}.png"
        _save_figure(fig, output_dir / output_name)
        captions.append(
            (
                output_name.removesuffix(".png"),
                f"2D XY overlays for {backbone.upper()} at every receiver-height slice, shown for LOS and LOS+NLOS channel conditions.",
            )
        )


def _write_3d_position_outputs(output_dir: Path, prediction_files: list[Path], captions: list[tuple[str, str]]) -> None:
    panels: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for path in prediction_files:
        data = _prediction_data(path)
        if data is None:
            continue
        scenario, backbone, arrays = data
        panels[(scenario, backbone)] = arrays
    if not panels:
        return

    _write_3d_position_comparison_output(output_dir, captions, panels)
    backbone_order = _preferred_order([backbone for _, backbone in panels], ["gru", "cnn"])
    for backbone in backbone_order:
        _write_3d_position_output_for_backbone(output_dir, captions, panels, backbone)


def _write_3d_position_comparison_output(
    output_dir: Path,
    captions: list[tuple[str, str]],
    panels: dict[tuple[str, str], dict[str, np.ndarray]],
) -> None:
    # Extend the qualitative layout of the reference GRU study as small
    # multiples: propagation scenarios form columns and backbones form rows.
    # Keeping one actual--prediction pair per panel avoids an unreadable
    # three-layer overlay on the dense common test grid.
    backbone_order = _preferred_order([model for _, model in panels], ["gru", "cnn"])
    scenario_order = _preferred_order([scenario for scenario, _ in panels], ["los", "los_nlos"])
    if not backbone_order or not scenario_order:
        return

    for scenario in scenario_order:
        available = [model for model in backbone_order if (scenario, model) in panels]
        if len(available) > 1:
            reference = panels[(scenario, available[0])]
            for model in available[1:]:
                _assert_same_prediction_reference(reference, panels[(scenario, model)], scenario)

    fig_height = 2.85 * len(backbone_order) + 0.45
    fig = plt.figure(figsize=(IEEE_TEXT_WIDTH_IN, fig_height), dpi=IEEE_DPI)
    grid = fig.add_gridspec(
        len(backbone_order),
        len(scenario_order),
        wspace=-0.04,
        hspace=0.16,
    )
    panel_index = 0
    for row, backbone in enumerate(backbone_order):
        for column, scenario in enumerate(scenario_order):
            if (scenario, backbone) not in panels:
                continue
            ax = fig.add_subplot(grid[row, column], projection="3d", computed_zorder=False)
            _plot_3d_position_axis(ax, panels[(scenario, backbone)], backbone, max_points=None)
            letter = chr(ord("a") + panel_index)
            panel_index += 1
            ax.text2D(
                0.50,
                0.98,
                f"({letter}) {_model_label(backbone)}, {_scenario_label(scenario)}",
                ha="center",
                va="top",
                transform=ax.transAxes,
                fontweight="bold",
            )
    legend_handles, legend_labels = _position_legend_handles()
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        frameon=True,
        borderpad=0.30,
        handlelength=1.0,
        columnspacing=1.15,
    )
    # Projected 3D labels are not included reliably in tight-bbox calculations,
    # so reserve explicit margins at the final IEEE text width.
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.035)
    output_name = "publication_3d_actual_vs_predicted_comparison.png"
    _save_figure(fig, output_dir / output_name, tight=False)
    captions.append(
        (
            output_name.removesuffix(".png"),
            "Actual-versus-predicted 3D receiver positions for the reproduced GRU and proposed CNN under LOS and LOS+NLOS propagation.",
        )
    )


def _write_3d_position_output_for_backbone(
    output_dir: Path,
    captions: list[tuple[str, str]],
    panels: dict[tuple[str, str], dict[str, np.ndarray]],
    backbone: str,
) -> None:
    scenario_order = _preferred_order([scenario for scenario, model in panels if model == backbone], ["los", "los_nlos"])
    panel_keys = [(scenario, backbone) for scenario in scenario_order if (scenario, backbone) in panels]
    if not panel_keys:
        return

    fig = plt.figure(figsize=(IEEE_TEXT_WIDTH_IN, 3.50), dpi=IEEE_DPI)
    grid = fig.add_gridspec(1, len(panel_keys), wspace=0.00)
    for idx, (scenario, model) in enumerate(panel_keys):
        ax = fig.add_subplot(grid[0, idx], projection="3d", computed_zorder=False)
        _plot_3d_position_axis(ax, panels[(scenario, model)], model, max_points=None)
        panel_letter = chr(ord("a") + idx)
        ax.text2D(
            0.03,
            0.96,
            f"({panel_letter}) {_scenario_label(scenario)}",
            ha="left",
            va="top",
            transform=ax.transAxes,
            fontweight="bold",
        )
    legend_handles, legend_labels = _position_legend_handles()
    fig.legend(legend_handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.17)

    output_name = f"publication_3d_actual_vs_predicted_{backbone}.png"
    _save_figure(fig, output_dir / output_name, tight=False)
    captions.append(
        (
            output_name.removesuffix(".png"),
            f"3D overlay of actual receiver positions and {backbone.upper()} predicted positions for LOS and LOS+NLOS channel conditions.",
        )
    )


def _write_computational_cost_outputs(
    output_dir: Path,
    input_dir: Path,
    result_rows: list[dict[str, str]],
    captions: list[tuple[str, str]],
) -> None:
    runtime_rows: list[dict[str, Any]] = []
    complexity_rows: list[dict[str, Any]] = []
    needs_posthoc_timing = any(_float(row, "inference_time_ms_per_sample") <= 0.0 for row in result_rows)
    posthoc_timings = _measure_inference_times_from_checkpoints(input_dir) if needs_posthoc_timing else {}
    for row in result_rows:
        checkpoint = _find_checkpoint(input_dir, row["scenario"], row["backbone"])
        checkpoint_mb = checkpoint.stat().st_size / (1024 * 1024) if checkpoint else ""
        timing_key = (row["scenario"], row["backbone"])
        inference_time = _float(row, "inference_time_ms_per_sample")
        timing_source = row.get("inference_timing_source", "training run")
        if inference_time <= 0.0 and timing_key in posthoc_timings:
            inference_time = posthoc_timings[timing_key]
            timing_source = "posthoc checkpoint measurement on visualization host"
        runtime_rows.append(
            {
                "scenario": row["scenario"],
                "backbone": row["backbone"],
                "training_time_s": "",
                "inference_time_ms_per_sample": inference_time,
                "total_test_samples": "",
                "hardware": "CPU (visualization host)" if timing_source.startswith("posthoc") else "",
                "timing_source": timing_source,
                "note": "Training time and hardware are unavailable unless captured in the run log.",
            }
        )
        complexity_rows.append(
            {
                "scenario": row["scenario"],
                "backbone": row["backbone"],
                "number_of_parameters": int(float(row["parameter_count"])),
                "trainable_parameters": int(float(row["parameter_count"])),
                "model_size_mb": checkpoint_mb,
                "inference_time_ms_per_sample": inference_time,
                "mean_3d_error_cm": _float(row, "mean_3d_error_cm"),
                "p95_3d_error_cm": _float(row, "p95_3d_error_cm"),
            }
        )
    _write_csv(output_dir / "runtime_summary.csv", runtime_rows)
    _write_csv(output_dir / "model_complexity_summary.csv", complexity_rows)
    lines = [
        "# Computational Cost Report",
        "",
        "Parameter counts are read from result metrics and checkpoint sizes are measured when checkpoint files are available.",
        (
            "Inference time was recovered from checkpoint forward passes where the source metrics reported 0.0 ms/sample."
            if posthoc_timings
            else "Inference time is read from result metrics. An accuracy-vs-inference-time plot is not generated unless a dedicated runtime benchmark is available."
        ),
        "",
    ]
    (output_dir / "COMPUTATIONAL_COST_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    if complexity_rows:
        parameters_by_backbone: dict[str, float] = {}
        for row in complexity_rows:
            backbone = str(row["backbone"])
            value = float(row["number_of_parameters"])
            previous = parameters_by_backbone.get(backbone)
            if previous is not None and not np.isclose(previous, value):
                raise ValueError(f"Parameter count for {backbone} differs across scenarios: {previous} vs {value}")
            parameters_by_backbone[backbone] = value
        backbone_order = _preferred_order(parameters_by_backbone, ["gru", "cnn"])
        labels = [_model_label(backbone) for backbone in backbone_order]
        params = [parameters_by_backbone[backbone] for backbone in backbone_order]
        colors = [_model_color(backbone) for backbone in backbone_order]
        fig, ax = plt.subplots(figsize=(IEEE_COLUMN_WIDTH_IN, 1.75), dpi=IEEE_DPI)
        y_positions = np.arange(len(labels))
        bars = ax.barh(
            y_positions,
            params,
            color=colors,
            height=0.56,
            edgecolor="#202020",
            linewidth=0.65,
        )
        for bar, backbone in zip(bars, backbone_order):
            bar.set_hatch(MODEL_HATCHES.get(backbone, ""))
        ax.set_yticks(y_positions, labels)
        ax.invert_yaxis()
        ax.set_xlabel("Trainable parameters")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xlim(0.0, max(params) * 1.20)
        _style_cartesian_axis(ax, grid_axis="x")
        for bar, value in zip(bars, params):
            ax.text(
                bar.get_width() + max(params) * 0.025,
                bar.get_y() + bar.get_height() / 2.0,
                f"{value:,.0f}",
                ha="left",
                va="center",
                fontsize=8.2,
            )
        if "gru" in parameters_by_backbone and "cnn" in parameters_by_backbone:
            reduction = _percentage_reduction(parameters_by_backbone["gru"], parameters_by_backbone["cnn"])
            ax.text(
                0.99,
                0.04,
                f"{reduction:.1f}% fewer",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                color=_model_color("cnn"),
                fontweight="bold",
            )
        fig.tight_layout(pad=0.45)
        _save_figure(fig, output_dir / "publication_model_complexity_bar_chart.png")
        captions.append(
            (
                "publication_model_complexity_bar_chart",
                "Trainable parameter counts for the GRU and CNN localization backbones, with the relative CNN reduction annotated directly.",
            )
        )


def _measure_inference_times_from_checkpoints(input_dir: Path) -> dict[tuple[str, str], float]:
    try:
        import torch

        from .cli import _build_model, _prepare_backbone_data
        from .dataset import generate_dataset, make_validation_split
        from .evaluate import evaluate_model
    except ModuleNotFoundError as exc:
        print(f"Skipping posthoc inference timing because dependency is missing: {exc}", flush=True)
        return {}

    timings: dict[tuple[str, str], float] = {}
    run_dirs = sorted({path.parent for path in input_dir.glob("**/*_best_checkpoint.pt") if "visualizations" not in path.parts})
    for run_dir in run_dirs:
        config_path = run_dir / "config.yaml"
        if not config_path.exists():
            continue
        try:
            cfg = load_config(config_path)
            dataset = generate_dataset(cfg)
            train_idx, val_idx = make_validation_split(len(dataset.X_train), cfg.dataset.validation_fraction, cfg.seed)
        except Exception as exc:
            print(f"Skipping posthoc inference timing for {run_dir} because setup failed: {exc}", flush=True)
            continue

        for checkpoint_path in sorted(run_dir.glob("*_best_checkpoint.pt")):
            backbone = checkpoint_path.name.replace("_best_checkpoint.pt", "")
            if backbone not in {"gru", "cnn"}:
                continue
            try:
                model = _build_model(backbone)
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
                state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
                model.load_state_dict(state_dict)
                prepared = _prepare_backbone_data(cfg, dataset, train_idx, val_idx, backbone)
                _, metrics = evaluate_model(model, prepared.X_test, prepared.y_test_model, torch.device("cpu"), cfg.training.batch_size)
            except Exception as exc:
                print(f"Skipping posthoc inference timing for {checkpoint_path} because model evaluation failed: {exc}", flush=True)
                continue
            timings[(cfg.scenario, backbone)] = metrics.inference_time_ms_per_sample
    return timings


def _write_reproducibility_outputs(
    output_dir: Path,
    input_dir: Path,
    result_rows: list[dict[str, str]],
    configs: dict[str, ExperimentConfig],
    summaries: dict[str, Any],
) -> None:
    rows: list[dict[str, Any]] = []
    git_commit = _git_commit()
    for scenario in _ordered_unique(row["scenario"] for row in result_rows):
        cfg = configs.get(scenario)
        summary = summaries.get(scenario, {}) if isinstance(summaries.get(scenario, {}), dict) else {}
        dataset = summary.get("dataset", {}) if isinstance(summary, dict) else {}
        packages = summary.get("packages", {}) if isinstance(summary, dict) else {}
        rows.append(
            {
                "scenario": scenario,
                "seed": "" if cfg is None else cfg.seed,
                "git_commit": summary.get("git_commit") or git_commit,
                "run_dir": summary.get("run_dir", ""),
                "X_train_shape": dataset.get("X_train_shape", ""),
                "X_test_shape": dataset.get("X_test_shape", ""),
                "validation_fraction": dataset.get("validation_fraction", "" if cfg is None else cfg.dataset.validation_fraction),
                "numpy": packages.get("numpy", ""),
                "torch": packages.get("torch", ""),
                "matplotlib": packages.get("matplotlib", ""),
                "pyyaml": packages.get("pyyaml", ""),
                "input_directory": str(input_dir),
            }
        )
    _write_csv(output_dir / "reproducibility_summary.csv", rows)
    snapshot = {
        "input_dir": str(input_dir),
        "configs": {scenario: config_to_dict(cfg) for scenario, cfg in configs.items()},
        "summaries_found": sorted(summaries.keys()),
    }
    (output_dir / "visualization_config_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    report = [
        "# Reproducibility Report",
        "",
        f"- input directory: `{input_dir}`",
        f"- scenarios: `{', '.join(_ordered_unique(row['scenario'] for row in result_rows))}`",
        f"- git commit: `{git_commit or 'not available'}`",
        "- multiple-seed experiments: not found in the available artifacts.",
        "",
    ]
    (output_dir / "REPRODUCIBILITY_REPORT.md").write_text("\n".join(report), encoding="utf-8")


def _write_statistical_outputs(output_dir: Path, prediction_files: list[Path], captions: list[tuple[str, str]]) -> None:
    grouped: dict[tuple[Path, str], dict[str, Path]] = {}
    for path in prediction_files:
        run_dir = path.parent
        scenario = _scenario_from_run_dir(run_dir)
        backbone = path.stem.replace("predictions_", "")
        grouped.setdefault((run_dir, scenario), {})[backbone] = path
    rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)
    for (_, scenario), paths in grouped.items():
        if "cnn" not in paths or "gru" not in paths:
            continue
        cnn = _prediction_arrays(_read_csv(paths["cnn"]))
        gru = _prediction_arrays(_read_csv(paths["gru"]))
        if cnn is None or gru is None or len(cnn["error_3d_cm"]) != len(gru["error_3d_cm"]):
            continue
        _assert_same_prediction_reference(cnn, gru, scenario)
        for metric_name in ("error_3d_cm", "error_xy_cm"):
            diff = cnn[metric_name] - gru[metric_name]
            ci_mean = _bootstrap_ci(diff, np.mean, rng)
            ci_median = _bootstrap_ci(diff, np.median, rng)
            rows.append(
                {
                    "scenario": scenario,
                    "metric": metric_name,
                    "mean_difference_cnn_minus_gru_cm": float(np.mean(diff)),
                    "median_difference_cnn_minus_gru_cm": float(np.median(diff)),
                    "percent_cnn_better": float(np.mean(diff < 0.0) * 100.0),
                    "percent_gru_better": float(np.mean(diff > 0.0) * 100.0),
                    "percent_abs_difference_lt_1cm": float(np.mean(np.abs(diff) < 1.0) * 100.0),
                }
            )
            ci_rows.append(
                {
                    "scenario": scenario,
                    "metric": metric_name,
                    "mean_ci_low_cm": ci_mean[0],
                    "mean_ci_high_cm": ci_mean[1],
                    "median_ci_low_cm": ci_median[0],
                    "median_ci_high_cm": ci_median[1],
                }
            )
    _write_csv(output_dir / "statistical_comparison_gru_cnn.csv", rows)
    if rows:
        report = [
            "# Statistical Comparison Report",
            "",
            "Difference is defined as `CNN error - GRU error`. Negative values mean CNN is better.",
            "Bootstrap confidence intervals use deterministic numpy resampling with seed 42 and are conditional on the fixed spatial test grid.",
            "",
        ]
        _write_markdown_table_lines(report, rows)
        (output_dir / "STATISTICAL_COMPARISON_REPORT.md").write_text("\n".join(report), encoding="utf-8")
        _plot_error_difference_ci(output_dir, rows, ci_rows, captions)
    else:
        (output_dir / "STATISTICAL_COMPARISON_REPORT.md").write_text(
            "# Statistical Comparison Report\n\nPaired CNN/GRU prediction files were not found.\n",
            encoding="utf-8",
        )


def _plot_error_difference_ci(
    output_dir: Path,
    rows: list[dict[str, Any]],
    ci_rows: list[dict[str, Any]],
    captions: list[tuple[str, str]],
) -> None:
    ci_lookup = {(row["scenario"], row["metric"]): row for row in ci_rows}
    labels = []
    means = []
    lower = []
    upper = []
    for row in rows:
        key = (row["scenario"], row["metric"])
        ci = ci_lookup[key]
        value = row["mean_difference_cnn_minus_gru_cm"]
        labels.append(f"{_scenario_label(str(row['scenario']))}\n{row['metric'].replace('error_', '').replace('_cm', '').upper()}")
        means.append(value)
        lower.append(value - ci["mean_ci_low_cm"])
        upper.append(ci["mean_ci_high_cm"] - value)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(IEEE_TEXT_WIDTH_IN, 2.75), dpi=IEEE_DPI)
    ax.errorbar(x, means, yerr=np.vstack([lower, upper]), fmt="o", capsize=4, color="#202020", markersize=4.8)
    ax.axhline(0.0, color="#505050", linestyle="--", linewidth=1.1)
    ax.set_xticks(x, labels)
    ax.set_ylabel("CNN error - GRU error (cm)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, output_dir / "publication_error_difference_ci.png")
    captions.append(
        (
            "publication_error_difference_ci",
            "Bootstrap confidence intervals for paired CNN-minus-GRU error differences on the fixed spatial test grid. Negative values indicate lower CNN error.",
        )
    )


def _write_noise_robustness_outputs(
    output_dir: Path,
    input_dir: Path,
    result_rows: list[dict[str, str]],
    captions: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    headers = [
        "scenario",
        "backbone",
        "noise_std_ratio",
        "noise_std_percent",
        "noise_model",
        "mean_3d_error_cm",
        "median_3d_error_cm",
        "p95_3d_error_cm",
        "max_3d_error_cm",
        "mse",
        "n_samples",
        "n_realizations",
        "mean_3d_error_std_cm",
        "mean_3d_error_ci_low_cm",
        "mean_3d_error_ci_high_cm",
        "mean_3d_error_increase_cm",
        "mean_3d_error_increase_ci_low_cm",
        "mean_3d_error_increase_ci_high_cm",
        "reported_zero_noise_error_cm",
        "posthoc_zero_noise_error_cm",
        "posthoc_minus_reported_error_cm",
        "baseline_match_status",
        "artifact_run_dir",
        "checkpoint_path",
        "evaluation_device",
        "python_version",
        "numpy_version",
        "torch_version",
    ]
    source = "checkpoint_re_evaluation"
    rows = _compute_noise_robustness_from_checkpoints(input_dir, result_rows)
    if not rows:
        source = "existing_summary"
        rows = _load_existing_noise_robustness(input_dir)
    if not rows:
        return []

    rows = sorted(rows, key=lambda row: (str(row["scenario"]), str(row["backbone"]), float(row["noise_std_ratio"])))
    _write_csv(output_dir / "noise_robustness_summary.csv", rows, headers=headers)
    _plot_noise_robustness(rows, output_dir / "publication_noise_robustness.png")
    if source == "checkpoint_re_evaluation":
        caption = (
            "Increase in mean 3D error relative to each checkpoint's zero-noise re-evaluation on the same CPU host. "
            f"Nonzero levels use {NOISE_ROBUSTNESS_REPEATS} paired RSS-noise realizations shared by GRU and CNN; "
            "error bars are marginal 95% Student-t confidence intervals across realizations."
        )
    else:
        caption = "Noise robustness reconstructed from an existing summary; see the accompanying CSV for realization counts and provenance."
    captions.append(("publication_noise_robustness", caption))
    return rows


def _write_trajectory_outputs(output_dir: Path, trajectory_files: list[Path], captions: list[tuple[str, str]]) -> None:
    grouped: dict[Path, list[Path]] = {}
    for path in trajectory_files:
        grouped.setdefault(path.parent, []).append(path)
    if not grouped:
        return

    preferred_runs = [run_dir for run_dir in grouped if _scenario_from_run_dir(run_dir) == "los_nlos"]
    selected_run = max(preferred_runs or list(grouped), key=lambda path: (path.name, path.stat().st_mtime_ns))

    scenario = _scenario_from_run_dir(selected_run)
    trajectories: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted(grouped[selected_run]):
        rows = _read_csv(path)
        if not rows:
            continue
        backbone = path.stem.replace("trajectory_", "")
        arrays = _trajectory_arrays(rows)
        if arrays is not None:
            trajectories[backbone] = arrays
    if not {"gru", "cnn"}.issubset(trajectories):
        return
    _assert_same_trajectory_reference(trajectories)

    _plot_publication_trajectory_comparison(
        trajectories,
        scenario,
        output_dir / f"publication_trajectory_tracking_{scenario}.png",
    )
    captions.append(
        (
            f"publication_trajectory_tracking_{scenario}",
            "Representative trajectory-tracking comparison. The CNN more closely follows the reference path and maintains lower per-step 3D error than the reproduced GRU baseline under the same optical-channel model.",
        )
    )


def _trajectory_arrays(rows: list[dict[str, str]]) -> dict[str, np.ndarray] | None:
    keys = [
        "step",
        "true_x_m",
        "true_y_m",
        "true_z_m",
        "pred_x_m",
        "pred_y_m",
        "pred_z_m",
        "error_3d_cm",
        "error_xy_cm",
        "error_z_cm",
    ]
    if not rows or any(key not in rows[0] for key in keys):
        return None
    return {key: np.array([float(row[key]) for row in rows], dtype=np.float64) for key in keys}


def _assert_same_trajectory_reference(trajectories: dict[str, dict[str, np.ndarray]]) -> None:
    reference = trajectories["cnn"]
    for backbone, data in trajectories.items():
        for axis in ("x", "y", "z"):
            key = f"true_{axis}_m"
            if not np.allclose(reference[key], data[key], rtol=0.0, atol=1.0e-12):
                raise ValueError(f"Trajectory reference mismatch for {backbone}: {key}")


def _plot_publication_trajectory_comparison(
    trajectories: dict[str, dict[str, np.ndarray]],
    scenario: str,
    output_path: Path,
) -> None:
    reference = trajectories["cnn"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(IEEE_TEXT_WIDTH_IN, 3.05),
        dpi=IEEE_DPI,
        gridspec_kw={"width_ratios": [1.0, 1.18]},
    )
    path_ax, error_ax = axes
    path_ax.plot(
        reference["true_x_m"],
        reference["true_y_m"],
        color="#202020",
        linestyle=":",
        linewidth=1.50,
        label="Reference",
    )
    for backbone in ("gru", "cnn"):
        data = trajectories[backbone]
        path_ax.plot(
            data["pred_x_m"],
            data["pred_y_m"],
            color=_model_color(backbone),
            linestyle=_model_linestyle(backbone),
            linewidth=1.40,
            alpha=0.96,
            label=_model_label(backbone),
        )
    path_ax.scatter(reference["true_x_m"][0], reference["true_y_m"][0], marker="o", s=26, facecolor="white", edgecolor="#202020", zorder=5)
    path_ax.scatter(reference["true_x_m"][-1], reference["true_y_m"][-1], marker="s", s=26, facecolor="#202020", edgecolor="#202020", zorder=5)
    path_ax.annotate("Start", (reference["true_x_m"][0], reference["true_y_m"][0]), xytext=(6, 6), textcoords="offset points", fontsize=9.0)
    path_ax.annotate("End", (reference["true_x_m"][-1], reference["true_y_m"][-1]), xytext=(-25, -11), textcoords="offset points", fontsize=9.0)
    _apply_trajectory_xy_axes(path_ax, trajectories)
    path_ax.set_title(f"(a) {_scenario_label(scenario)} trajectory", fontweight="bold")

    for backbone in ("gru", "cnn"):
        data = trajectories[backbone]
        error_ax.plot(
            data["step"],
            data["error_3d_cm"],
            color=_model_color(backbone),
            linestyle=_model_linestyle(backbone),
            marker=_model_marker(backbone),
            markevery=max(len(data["step"]) // 10, 1),
            markersize=3.6,
            linewidth=1.40,
            label=_model_label(backbone),
        )
    error_ax.set_xlabel("Trajectory step")
    error_ax.set_ylabel("3D error (cm)")
    error_ax.set_title("(b) Per-step 3D error", fontweight="bold")
    _style_cartesian_axis(error_ax, grid_axis="y")
    error_ax.set_xlim(float(reference["step"].min()), float(reference["step"].max()))

    handles = [
        plt.Line2D([0], [0], color="#202020", linestyle=":", linewidth=1.35),
        plt.Line2D([0], [0], color=_model_color("gru"), linestyle=_model_linestyle("gru"), marker=_model_marker("gru"), markersize=4.0),
        plt.Line2D([0], [0], color=_model_color("cnn"), linestyle=_model_linestyle("cnn"), marker=_model_marker("cnn"), markersize=4.0),
    ]
    fig.legend(
        handles,
        ["Reference", "GRU", "CNN"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=True,
        borderpad=0.30,
        columnspacing=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.5)
    _save_figure(fig, output_path)


def _apply_trajectory_xy_axes(ax: plt.Axes, trajectories: dict[str, dict[str, np.ndarray]]) -> None:
    reference = next(iter(trajectories.values()))
    x_values = [reference["true_x_m"]]
    y_values = [reference["true_y_m"]]
    for data in trajectories.values():
        x_values.append(data["pred_x_m"])
        y_values.append(data["pred_y_m"])
    xs = np.concatenate(x_values)
    ys = np.concatenate(y_values)
    span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 1e-9)
    pad = max(0.16, 0.06 * span)
    ax.set_xlim(float(xs.min()) - pad, float(xs.max()) + pad)
    ax.set_ylim(float(ys.min()) - pad, float(ys.max()) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.25)


def _compute_noise_robustness_from_checkpoints(
    input_dir: Path,
    result_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    try:
        import platform
        import sys

        import torch

        from .cli import _build_model, _clip_predictions_to_room, _predict_model, _prepare_backbone_data
        from .dataset import generate_dataset, make_validation_split
        from .evaluate import metrics_from_predictions
    except ModuleNotFoundError as exc:
        print(f"Skipping noise robustness because dependency is missing: {exc}", flush=True)
        return []

    expected_pairs = {(str(row["scenario"]), str(row["backbone"])) for row in result_rows}
    reported_lookup = {
        (str(row["scenario"]), str(row["backbone"])): float(row["mean_3d_error_cm"])
        for row in result_rows
    }
    rows: list[dict[str, Any]] = []
    run_dirs = _latest_complete_run_directories_by_scenario(input_dir, expected_pairs)
    for run_dir in run_dirs:
        config_path = run_dir / "config.yaml"
        if not config_path.exists():
            continue
        try:
            cfg = load_config(config_path)
            dataset = generate_dataset(cfg)
            train_idx, val_idx = make_validation_split(len(dataset.X_train), cfg.dataset.validation_fraction, cfg.seed)
        except Exception as exc:
            print(f"Skipping noise robustness for {run_dir} because setup failed: {exc}", flush=True)
            continue

        positive_features = dataset.X_train[np.isfinite(dataset.X_train) & (dataset.X_train > 0.0)]
        feature_floor = float(np.percentile(positive_features, 5) * 0.05) if positive_features.size else 1.0e-12
        scenario_backbones = sorted(backbone for scenario, backbone in expected_pairs if scenario == cfg.scenario)
        saved_baselines = _saved_prediction_baselines(run_dir, cfg.scenario, dataset.y_test, scenario_backbones)
        for backbone, saved_mean in saved_baselines.items():
            reported_mean = reported_lookup[(cfg.scenario, backbone)]
            if not np.isclose(saved_mean, reported_mean, rtol=0.0, atol=1.0e-6):
                raise ValueError(
                    f"Saved predictions do not match backbone_results.csv for {cfg.scenario}/{backbone}: "
                    f"{saved_mean:.9f} cm versus {reported_mean:.9f} cm"
                )

        models: dict[str, tuple[Any, Any, Path]] = {}
        for checkpoint_path in sorted(run_dir.glob("*_best_checkpoint.pt")):
            backbone = checkpoint_path.name.replace("_best_checkpoint.pt", "")
            if backbone not in {"gru", "cnn"}:
                continue
            try:
                model = _build_model(backbone)
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
                state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
                model.load_state_dict(state_dict)
                prepared = _prepare_backbone_data(cfg, dataset, train_idx, val_idx, backbone)
                models[backbone] = (model, prepared, checkpoint_path)
            except Exception as exc:
                print(f"Skipping noise robustness for {checkpoint_path} because model load failed: {exc}", flush=True)
        missing_backbones = sorted(set(scenario_backbones) - set(models))
        if missing_backbones:
            raise RuntimeError(f"Incomplete checkpoint set for {cfg.scenario}: missing {', '.join(missing_backbones)}")

        metrics_by_noise: dict[float, dict[str, list[Any]]] = {}
        for noise_ratio in NOISE_ROBUSTNESS_LEVELS:
            repeat_count = 1 if noise_ratio == 0.0 else NOISE_ROBUSTNESS_REPEATS
            metrics_by_backbone: dict[str, list[Any]] = {backbone: [] for backbone in models}
            for repeat_index in range(repeat_count):
                noisy_X = _noisy_received_power_features(
                    dataset.X_test,
                    noise_ratio,
                    cfg.seed,
                    cfg.scenario,
                    repeat_index,
                    feature_floor,
                )
                for backbone, (model, prepared, _) in models.items():
                    y_pred_model = _predict_model(
                        model,
                        prepared.input_scaler.transform(noisy_X),
                        torch.device("cpu"),
                        cfg.training.batch_size,
                    )
                    y_pred = prepared.inverse_target(y_pred_model)
                    if prepared.clip_predictions:
                        y_pred = _clip_predictions_to_room(y_pred, cfg)
                    metrics_by_backbone[backbone].append(metrics_from_predictions(y_pred, dataset.y_test))

            metrics_by_noise[float(noise_ratio)] = metrics_by_backbone

        posthoc_baselines = {
            backbone: metric_rows[0]
            for backbone, metric_rows in metrics_by_noise[0.0].items()
        }
        for noise_ratio, metrics_by_backbone in metrics_by_noise.items():
            for backbone, metric_rows in metrics_by_backbone.items():
                mean_values = np.array([metric.mean_3d_error_cm for metric in metric_rows], dtype=np.float64)
                ci_low, ci_high, std = _mean_confidence_interval(mean_values)
                posthoc_baseline = float(posthoc_baselines[backbone].mean_3d_error_cm)
                reported_baseline = float(saved_baselines[backbone])
                increase_values = mean_values - posthoc_baseline
                increase_ci_low, increase_ci_high, _ = _mean_confidence_interval(increase_values)
                drift = posthoc_baseline - reported_baseline
                drift_tolerance = max(0.005, 0.01 * reported_baseline)
                baseline_status = "MATCH" if abs(drift) <= drift_tolerance else "ENVIRONMENT_DRIFT"
                if noise_ratio == 0.0 and baseline_status != "MATCH":
                    print(
                        f"Noise baseline provenance warning for {cfg.scenario}/{backbone}: "
                        f"saved={reported_baseline:.6f} cm, current CPU re-evaluation={posthoc_baseline:.6f} cm",
                        flush=True,
                    )
                checkpoint_path = models[backbone][2]
                rows.append(
                    {
                        "scenario": cfg.scenario,
                        "backbone": backbone,
                        "noise_std_ratio": float(noise_ratio),
                        "noise_std_percent": float(noise_ratio * 100.0),
                        "noise_model": "paired test RSS Gaussian noise with std = ratio * max(abs(feature), floor), clipped to nonnegative RSS",
                        "mean_3d_error_cm": float(np.mean(mean_values)),
                        "median_3d_error_cm": float(np.mean([metric.median_3d_error_cm for metric in metric_rows])),
                        "p95_3d_error_cm": float(np.mean([metric.p95_3d_error_cm for metric in metric_rows])),
                        "max_3d_error_cm": float(np.mean([metric.max_3d_error_cm for metric in metric_rows])),
                        "mse": float(np.mean([metric.mse for metric in metric_rows])),
                        "n_samples": int(len(dataset.X_test)),
                        "n_realizations": len(metric_rows),
                        "mean_3d_error_std_cm": std,
                        "mean_3d_error_ci_low_cm": ci_low,
                        "mean_3d_error_ci_high_cm": ci_high,
                        "mean_3d_error_increase_cm": float(np.mean(increase_values)),
                        "mean_3d_error_increase_ci_low_cm": increase_ci_low,
                        "mean_3d_error_increase_ci_high_cm": increase_ci_high,
                        "reported_zero_noise_error_cm": reported_baseline,
                        "posthoc_zero_noise_error_cm": posthoc_baseline,
                        "posthoc_minus_reported_error_cm": drift,
                        "baseline_match_status": baseline_status,
                        "artifact_run_dir": str(run_dir),
                        "checkpoint_path": str(checkpoint_path),
                        "evaluation_device": "cpu",
                        "python_version": platform.python_version(),
                        "numpy_version": np.__version__,
                        "torch_version": torch.__version__,
                    }
                )
    return rows


def _latest_complete_run_directories_by_scenario(
    input_dir: Path,
    expected_pairs: set[tuple[str, str]],
) -> list[Path]:
    selected: dict[str, Path] = {}
    candidates = {path.parent for path in input_dir.glob("**/config.yaml") if "visualizations" not in path.parts}
    for run_dir in candidates:
        config_path = run_dir / "config.yaml"
        if not config_path.exists():
            continue
        try:
            scenario = load_config(config_path).scenario
        except Exception:
            continue
        required_backbones = {backbone for expected_scenario, backbone in expected_pairs if expected_scenario == scenario}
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
    expected_scenarios = {scenario for scenario, _ in expected_pairs}
    missing_scenarios = sorted(expected_scenarios - set(selected))
    if missing_scenarios:
        raise RuntimeError(f"No complete result run found for: {', '.join(missing_scenarios)}")
    return [selected[scenario] for scenario in sorted(expected_scenarios)]


def _saved_prediction_baselines(
    run_dir: Path,
    scenario: str,
    generated_y_true: np.ndarray,
    backbones: list[str],
) -> dict[str, float]:
    baselines: dict[str, float] = {}
    reference: dict[str, np.ndarray] | None = None
    generated_y_true = np.asarray(generated_y_true, dtype=np.float64)
    for backbone in backbones:
        arrays = _prediction_arrays(_read_csv(run_dir / f"predictions_{backbone}.csv"))
        if arrays is None:
            raise ValueError(f"Invalid saved prediction file for {scenario}/{backbone}")
        if reference is None:
            reference = arrays
        else:
            _assert_same_prediction_reference(reference, arrays, scenario)
        saved_y_true = np.column_stack([arrays["true_x_m"], arrays["true_y_m"], arrays["true_z_m"]])
        if saved_y_true.shape != generated_y_true.shape or not np.allclose(saved_y_true, generated_y_true, rtol=0.0, atol=1.0e-7):
            raise ValueError(f"Generated test grid does not match saved predictions for {scenario}/{backbone}")
        baselines[backbone] = float(np.mean(arrays["error_3d_cm"]))
    return baselines


def _mean_confidence_interval(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(np.mean(values))
    if len(values) <= 1:
        return mean, mean, 0.0
    std = float(np.std(values, ddof=1))
    margin = _student_t_critical_95(len(values) - 1) * std / np.sqrt(len(values))
    return mean - margin, mean + margin, std


def _student_t_critical_95(degrees_of_freedom: int) -> float:
    """Return the conventional two-sided 95% Student-t critical value."""

    if degrees_of_freedom < 1:
        raise ValueError("degrees_of_freedom must be positive")
    table = (
        12.706,
        4.303,
        3.182,
        2.776,
        2.571,
        2.447,
        2.365,
        2.306,
        2.262,
        2.228,
        2.201,
        2.179,
        2.160,
        2.145,
        2.131,
        2.120,
        2.110,
        2.101,
        2.093,
        2.086,
        2.080,
        2.074,
        2.069,
        2.064,
        2.060,
        2.056,
        2.052,
        2.048,
        2.045,
        2.042,
    )
    if degrees_of_freedom <= len(table):
        return table[degrees_of_freedom - 1]
    # Cornish-Fisher expansion about the 0.975 standard-normal quantile.
    z = 1.959963984540054
    df = float(degrees_of_freedom)
    return (
        z
        + (z**3 + z) / (4.0 * df)
        + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * df**2)
        + (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / (384.0 * df**3)
    )


def _noisy_received_power_features(
    X: np.ndarray,
    noise_ratio: float,
    seed: int,
    scenario: str,
    repeat_index: int,
    feature_floor: float,
) -> np.ndarray:
    if noise_ratio == 0.0:
        return X.astype(np.float32, copy=True)
    scenario_offset = 0 if scenario == "los" else 100_000
    noise_offset = int(round(noise_ratio * 1_000_000))
    repeat_offset = int(repeat_index) * 1_000_003
    rng = np.random.default_rng(int(seed) + scenario_offset + noise_offset + repeat_offset)
    scale = np.maximum(np.abs(X), feature_floor)
    noisy = X + rng.normal(loc=0.0, scale=noise_ratio * scale, size=X.shape)
    return np.maximum(noisy, 0.0).astype(np.float32)


def _load_existing_noise_robustness(input_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(input_dir.glob("**/noise_robustness_summary.csv")):
        if "visualizations" in path.parts:
            continue
        rows.extend(_read_csv(path))
    return rows


def _plot_noise_robustness(rows: list[dict[str, Any]], output_path: Path) -> None:
    available = {(str(row["scenario"]), str(row["backbone"])) for row in rows}
    scenario_order = [
        scenario
        for scenario in ("los", "los_nlos")
        if any(available_scenario == scenario for available_scenario, _ in available)
    ]
    if not scenario_order:
        return
    fig, axes = plt.subplots(
        1,
        len(scenario_order),
        figsize=(IEEE_TEXT_WIDTH_IN, 2.75),
        dpi=IEEE_DPI,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    value_key = "mean_3d_error_increase_cm" if "mean_3d_error_increase_cm" in rows[0] else "mean_3d_error_cm"
    ci_low_key = "mean_3d_error_increase_ci_low_cm" if value_key == "mean_3d_error_increase_cm" else "mean_3d_error_ci_low_cm"
    ci_high_key = "mean_3d_error_increase_ci_high_cm" if value_key == "mean_3d_error_increase_cm" else "mean_3d_error_ci_high_cm"
    for panel_index, (ax, scenario) in enumerate(zip(axes.ravel(), scenario_order)):
        for backbone in ("gru", "cnn"):
            if (scenario, backbone) not in available:
                continue
            selected = sorted(
                [row for row in rows if row["scenario"] == scenario and row["backbone"] == backbone],
                key=lambda row: float(row["noise_std_ratio"]),
            )
            x = np.array([float(row["noise_std_percent"]) for row in selected], dtype=np.float64)
            y = np.array([float(row[value_key]) for row in selected], dtype=np.float64)
            ci_low = np.array([float(row.get(ci_low_key, row[value_key])) for row in selected], dtype=np.float64)
            ci_high = np.array([float(row.get(ci_high_key, row[value_key])) for row in selected], dtype=np.float64)
            ax.errorbar(
                x,
                y,
                yerr=np.vstack([np.maximum(y - ci_low, 0.0), np.maximum(ci_high - y, 0.0)]),
                marker=_model_marker(backbone),
                linestyle=_model_linestyle(backbone),
                linewidth=1.45,
                markersize=4.5,
                capsize=2.2,
                elinewidth=0.8,
                label=_model_label(backbone),
                color=_model_color(backbone),
            )
        letter = chr(ord("a") + panel_index)
        ax.set_title(f"({letter}) {_scenario_label(scenario)}", fontweight="bold")
        ax.set_xticks([0, 1, 3, 5, 10])
        ax.set_xlabel("Relative RSS noise standard deviation (%)")
        ax.axhline(0.0, color="#505050", linewidth=0.8, linestyle=":")
        _style_cartesian_axis(ax, grid_axis="y")
    axes[0, 0].set_ylabel("Increase in mean 3D error (cm)" if value_key == "mean_3d_error_increase_cm" else "Mean 3D error (cm)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            frameon=True,
            borderpad=0.30,
            columnspacing=1.0,
        )
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.0)
    _save_figure(fig, output_path)


def _write_ablation_outputs(output_dir: Path, noise_rows: list[dict[str, Any]]) -> None:
    headers = [
        "experiment_name",
        "scenario",
        "backbone",
        "sequence_length",
        "hidden_size",
        "num_layers",
        "dropout",
        "feature_set",
        "noise_level",
        "mean_3d_error_cm",
        "median_3d_error_cm",
        "p95_3d_error_cm",
        "max_3d_error_cm",
        "mse",
        "inference_time_ms",
    ]
    _write_csv(output_dir / "ablation_summary.csv", [], headers=headers)
    report = [
        "# Ablation Report",
        "",
        "No explicit ablation runs were found in the available artifacts.",
        "LOS and LOS+NLOS are treated as main scenarios, not ablation settings.",
        "",
        "Feature ablation data were not found. To enable this figure, run experiments with different feature subsets and save their results under `results/ablation_feature_*`.",
        (
            f"Noise robustness summary generated for {len(noise_rows)} scenario/backbone/noise-level rows from the available checkpoints."
            if noise_rows
            else "Noise robustness experiments were not found. To enable this analysis, run experiments with multiple noise levels and store results under `results/noise_*`."
        ),
        "Sequence-length robustness is not reported because the current GRU sequence axis represents the three receiver PDs, not temporal robot history.",
        "",
    ]
    (output_dir / "ABLATION_REPORT.md").write_text("\n".join(report), encoding="utf-8")


def _write_final_reports(
    output_dir: Path,
    captions: list[tuple[str, str]],
    result_rows: list[dict[str, str]],
    prediction_files: list[Path],
    trajectory_files: list[Path],
) -> None:
    caption_lines = ["# Figure Captions", ""]
    for name, caption in captions:
        caption_lines.append(f"- `{name}.png` / `{name}.pdf`: {caption}")
    caption_lines.append("")
    (output_dir / "FIGURE_CAPTIONS.md").write_text("\n".join(caption_lines), encoding="utf-8")

    report_lines = [
        "# Visualization Report",
        "",
        f"- models: `{', '.join(_ordered_unique(row['backbone'] for row in result_rows))}`",
        f"- scenarios: `{', '.join(_ordered_unique(row['scenario'] for row in result_rows))}`",
        f"- prediction files: `{len(prediction_files)}`",
        f"- trajectory files: `{len(trajectory_files)}`",
        "- primary robot-floor metric recommendation: use XY error as the main localization metric when receiver height is fixed; use Z error as a secondary diagnostic.",
        "",
    ]
    (output_dir / "VISUALIZATION_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    _write_checklist(output_dir)


def _write_checklist(output_dir: Path) -> None:
    items = [
        ("Dataset / Simulation Setup", "Room geometry", "visualize_data/**/room_setup_robot_3d.png"),
        ("Dataset / Simulation Setup", "RSS spatial map", "visualize_data/**/led_total_power_heatmaps_db_z_*.png"),
        ("Method / Architecture", "Pipeline overview", "publication_pipeline_overview.png"),
        ("Method / Architecture", "GRU architecture", "publication_gru_architecture.png"),
        ("Method / Architecture", "CNN architecture", "publication_cnn_architecture.png"),
        ("Method / Architecture", "Hyperparameter table", "hyperparameter_summary.csv"),
        ("Main Results", "CDF LOS", "cdf_gru_vs_cnn_los.png"),
        ("Main Results", "CDF LOS+NLOS", "cdf_gru_vs_cnn_los_nlos.png"),
        ("Main Results", "Publication CDF comparison", "publication_error_cdf.png"),
        ("Main Results", "True-vs-pred", "predicted_vs_true_los_cnn.png"),
        ("Main Results", "2D representative-slice actual-vs-predicted XY overlay", "publication_xy_actual_vs_predicted.png"),
        ("Main Results", "2D all-height XY overlays GRU", "publication_xy_height_slices_gru.png"),
        ("Main Results", "2D all-height XY overlays CNN", "publication_xy_height_slices_cnn.png"),
        ("Main Results", "3D actual-vs-predicted overlay GRU", "publication_3d_actual_vs_predicted_gru.png"),
        ("Main Results", "3D actual-vs-predicted overlay CNN", "publication_3d_actual_vs_predicted_cnn.png"),
        ("Main Results", "3D actual-vs-predicted comparison", "publication_3d_actual_vs_predicted_comparison.png"),
        ("Main Results", "Spatial error map", "publication_error_by_spatial_region.png"),
        ("Robustness / Ablation", "Error by height", "publication_error_by_height.png"),
        ("Robustness / Ablation", "LOS to LOS+NLOS degradation", "publication_los_to_nlos_degradation.png"),
        ("Robustness / Ablation", "Noise robustness table", "noise_robustness_summary.csv"),
        ("Robustness / Ablation", "Noise robustness figure", "publication_noise_robustness.png"),
        ("Computational Cost", "Model complexity", "publication_model_complexity_bar_chart.png"),
        ("Computational Cost", "Runtime summary", "runtime_summary.csv"),
        ("Reproducibility / Statistics", "Reproducibility report", "REPRODUCIBILITY_REPORT.md"),
        ("Reproducibility / Statistics", "Statistical comparison GRU vs CNN", "statistical_comparison_gru_cnn.csv"),
        ("Reproducibility / Statistics", "Bootstrap confidence interval", "publication_error_difference_ci.png"),
    ]
    lines = ["# Paper Figure Checklist", ""]
    current = None
    for group, label, filename in items:
        if group != current:
            current = group
            lines.extend([f"## {group}", ""])
        if _checklist_item_exists(output_dir, filename):
            lines.append(f"- [x] Figure generated: `{filename}` ({label})")
        else:
            lines.append(f"- [ ] Missing data: `{filename}` ({label})")
    lines.append("")
    (output_dir / "PAPER_FIGURE_CHECKLIST.md").write_text("\n".join(lines), encoding="utf-8")


def _checklist_item_exists(output_dir: Path, filename: str) -> bool:
    if filename.startswith("visualize_data/"):
        pattern = filename.removeprefix("visualize_data/")
        data_root = output_dir.parent / "visualize_data"
        return any(path.is_file() and path.stat().st_size > 0 for path in data_root.glob(pattern))
    path = output_dir / filename
    return path.exists() and path.stat().st_size > 0


def _build_paper_ready_folder(output_dir: Path) -> None:
    root = output_dir / "paper_ready"
    tables = root / "tables"
    reports = root / "reports"
    _reset_directory(root)
    for directory in (tables, reports):
        directory.mkdir(parents=True, exist_ok=True)
    for path in sorted(output_dir.glob("*.csv")) + sorted(output_dir.glob("*.json")):
        _copy_if_exists(path, tables / path.name)
    for path in sorted(output_dir.glob("*.md")):
        _copy_if_exists(path, reports / path.name)


def _organize_output_figures(output_dir: Path) -> None:
    figures = output_dir / "figures"
    _reset_directory(figures)
    for path in sorted(output_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".png", ".pdf"}:
            continue
        destination = _figure_destination(figures, path.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))


def _organize_output_files(output_dir: Path) -> None:
    files = output_dir / "files"
    _reset_directory(files)
    for path in sorted(output_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".json", ".md"}:
            continue
        extension = path.suffix.lower().lstrip(".")
        destination = files / extension / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))


def _prediction_data(path: Path) -> tuple[str, str, dict[str, np.ndarray]] | None:
    rows = _read_csv(path)
    if not rows:
        return None
    scenario = _scenario_from_run_dir(path.parent)
    backbone = path.stem.replace("predictions_", "")
    arrays = _prediction_arrays(rows)
    if arrays is None:
        return None
    return scenario, backbone, arrays


def _prediction_arrays(rows: list[dict[str, str]]) -> dict[str, np.ndarray] | None:
    keys = ["true_x_m", "true_y_m", "true_z_m", "pred_x_m", "pred_y_m", "pred_z_m", "error_3d_cm", "error_xy_cm", "error_z_cm"]
    if not rows or any(key not in rows[0] for key in keys):
        return None
    arrays = {key: np.array([float(row[key]) for row in rows], dtype=np.float64) for key in keys}
    return arrays


def _assert_same_prediction_reference(
    first: dict[str, np.ndarray],
    second: dict[str, np.ndarray],
    scenario: str,
) -> None:
    for key in ("true_x_m", "true_y_m", "true_z_m"):
        if first[key].shape != second[key].shape or not np.allclose(first[key], second[key], rtol=0.0, atol=1.0e-12):
            raise ValueError(f"Prediction reference mismatch for {scenario}: {key}")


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


def _plot_3d_position_axis(
    ax: plt.Axes,
    data: dict[str, np.ndarray],
    backbone: str,
    max_points: int | None = None,
) -> None:
    indices = _stratified_position_indices(data, max_points)
    # Draw predictions first.  The filled reference points then remain visible
    # even where centimetre-scale errors make the two point clouds coincide.
    ax.scatter(
        data["pred_x_m"][indices],
        data["pred_y_m"][indices],
        data["pred_z_m"][indices],
        marker="x",
        s=5.5,
        c=POSITION_PREDICTED_COLOR,
        linewidths=0.28,
        alpha=0.82,
        depthshade=False,
        label="Predicted position",
        zorder=3,
    )
    ax.scatter(
        data["true_x_m"][indices],
        data["true_y_m"][indices],
        data["true_z_m"][indices],
        marker="o",
        s=4.0,
        c=POSITION_ACTUAL_COLOR,
        edgecolors="none",
        alpha=0.94,
        depthshade=False,
        label="Actual position",
        zorder=4,
    )
    _apply_3d_position_axes(ax, data)


def _stratified_position_indices(data: dict[str, np.ndarray], max_points: int | None) -> np.ndarray:
    n_points = len(data["true_x_m"])
    if max_points is None or n_points <= max_points:
        return np.arange(n_points)
    z_values = np.round(data["true_z_m"], decimals=10)
    groups = [np.flatnonzero(z_values == height) for height in np.unique(z_values)]
    quota = max(1, max_points // max(len(groups), 1))
    selected: list[int] = []
    for group in groups:
        take = min(quota, len(group))
        selected.extend(group[np.linspace(0, len(group) - 1, take, dtype=int)].tolist())
    remaining = max_points - len(selected)
    if remaining > 0:
        pool = np.setdiff1d(np.arange(n_points), np.asarray(selected, dtype=int), assume_unique=False)
        if len(pool):
            take = min(remaining, len(pool))
            selected.extend(pool[np.linspace(0, len(pool) - 1, take, dtype=int)].tolist())
    return np.asarray(sorted(set(selected[:max_points])), dtype=int)


def _position_legend_handles() -> tuple[list[Any], list[str]]:
    handles: list[Any] = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=POSITION_ACTUAL_COLOR,
            markeredgecolor=POSITION_ACTUAL_COLOR,
            markeredgewidth=0.0,
            markersize=3.8,
        )
    ]
    handles.append(
        plt.Line2D(
            [0],
            [0],
            marker="x",
            linestyle="None",
            color=POSITION_PREDICTED_COLOR,
            markeredgewidth=0.55,
            markersize=4.2,
        )
    )
    return handles, ["Actual position", "Predicted position"]


def _apply_3d_position_axes(
    ax: plt.Axes,
    data: dict[str, np.ndarray],
    additional_predictions: list[dict[str, np.ndarray]] | None = None,
) -> None:
    true_x = data["true_x_m"]
    true_y = data["true_y_m"]
    true_z = data["true_z_m"]
    prediction_sets = [data, *(additional_predictions or [])]
    pred_x = np.concatenate([item["pred_x_m"] for item in prediction_sets])
    pred_y = np.concatenate([item["pred_y_m"] for item in prediction_sets])
    pred_z = np.concatenate([item["pred_z_m"] for item in prediction_sets])
    x_lower, x_upper = _axis_limits_with_room_floor(true_x, pred_x, room_upper=4.0)
    y_lower, y_upper = _axis_limits_with_room_floor(true_y, pred_y, room_upper=4.0)
    z_lower, z_upper = _axis_limits_with_room_floor(true_z, pred_z, room_upper=1.7)
    ax.set_xlim(x_lower, x_upper)
    ax.set_ylim(y_lower, y_upper)
    ax.set_zlim(z_lower, z_upper)
    ax.set_xticks(np.arange(0.0, 4.1, 2.0))
    ax.set_yticks(np.arange(0.0, 4.1, 2.0))
    z_ticks = np.unique(np.round(data["true_z_m"], decimals=2))
    if len(z_ticks) > 5:
        reduced_ticks = z_ticks[::2]
        if not np.isclose(reduced_ticks[-1], z_ticks[-1]):
            reduced_ticks = np.append(reduced_ticks, z_ticks[-1])
        z_ticks = reduced_ticks
    ax.set_zticks(z_ticks)
    ax.set_zticklabels([f"{value:g}" for value in z_ticks])
    ax.tick_params(axis="x", labelsize=7.4, pad=-2)
    ax.tick_params(axis="y", labelsize=7.4, pad=-2)
    ax.tick_params(axis="z", labelsize=7.4, pad=0)
    ax.set_xlabel("x (m)", labelpad=0, fontsize=8.2)
    ax.set_ylabel("y (m)", labelpad=2, fontsize=8.2)
    ax.set_zlabel("z (m)", labelpad=1, fontsize=8.2)
    ax.view_init(elev=19, azim=-132)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor("#C7CDD5")
        axis._axinfo["grid"]["color"] = (0.78, 0.81, 0.85, 0.65)
        axis._axinfo["grid"]["linewidth"] = 0.45
    try:
        xy_span = max(x_upper - x_lower, y_upper - y_lower)
        z_span = max(1.35 * (z_upper - z_lower), 0.78 * xy_span)
        ax.set_box_aspect((x_upper - x_lower, y_upper - y_lower, z_span))
    except AttributeError:
        pass
    ax.grid(True, alpha=0.25)


def _axis_limits_with_room_floor(first: np.ndarray, second: np.ndarray, room_upper: float) -> tuple[float, float]:
    values = np.concatenate([first, second])
    lower = min(0.0, float(np.floor(np.nanmin(values) * 10.0) / 10.0))
    upper = max(room_upper, float(np.ceil(np.nanmax(values) * 10.0) / 10.0))
    return lower - 0.05, upper + 0.05


def _preferred_order(values: Any, preferred: list[str]) -> list[str]:
    unique = _ordered_unique(values)
    return [value for value in preferred if value in unique] + [value for value in unique if value not in preferred]


def _find_checkpoint(input_dir: Path, scenario: str, backbone: str) -> Path | None:
    candidates: list[Path] = []
    for path in input_dir.glob(f"**/{backbone}_best_checkpoint.pt"):
        if "visualizations" in path.parts:
            continue
        config_path = path.parent / "config.yaml"
        if not config_path.exists():
            continue
        try:
            if load_config(config_path).scenario == scenario:
                candidates.append(path)
        except Exception:
            continue
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path.parent.name, path.stat().st_mtime_ns))


def _save_figure(fig: plt.Figure, png_path: Path, *, tight: bool = True) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    save_options: dict[str, Any] = {
        "facecolor": "white",
        "edgecolor": "white",
        "transparent": False,
    }
    if tight:
        save_options.update({"bbox_inches": "tight", "pad_inches": 0.04})
    fig.savefig(png_path, **save_options)
    fig.savefig(png_path.with_suffix(".pdf"), **save_options)
    plt.close(fig)


def _write_csv(path: Path, rows: list[dict[str, Any]], headers: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if headers is None:
        headers = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _add_bar_value_labels(ax: plt.Axes, positions: list[float], values: list[float], fmt: str) -> None:
    finite_values = [float(value) for value in values if np.isfinite(value)]
    if not finite_values:
        return
    ymax = max(finite_values)
    ymin = min(0.0, min(finite_values))
    span = max(ymax - ymin, abs(ymax), 1.0e-12)
    ax.set_ylim(ymin, ymax + span * 0.16)
    for xpos, value in zip(positions, values):
        ax.annotate(
            fmt.format(value),
            xy=(xpos, value),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            clip_on=False,
        )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_markdown_table(path: Path, title: str, rows: list[dict[str, Any]]) -> None:
    lines = [f"# {title}", ""]
    _write_markdown_table_lines(lines, rows)
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_markdown_table_lines(lines: list[str], rows: list[dict[str, Any]]) -> None:
    if not rows:
        lines.append("No rows available.")
        lines.append("")
        return
    headers = list(rows[0].keys())
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    lines.append("")


def _ordered_unique(values: Any) -> list[str]:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


def _scenario_from_run_dir(path: Path) -> str:
    name = path.name
    if "_" not in name:
        return name
    parts = name.split("_")
    if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
        return "_".join(parts[2:])
    return name


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _percent_change(old: float, new: float) -> float:
    return float("nan") if old == 0.0 else (new - old) / old * 100.0


def _bootstrap_ci(values: np.ndarray, fn: Any, rng: np.random.Generator, n_bootstrap: int = 2000) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    stats = np.empty(n_bootstrap, dtype=np.float64)
    for idx in range(n_bootstrap):
        sample = values[rng.integers(0, len(values), len(values))]
        stats[idx] = float(fn(sample))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def _git_commit() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT.parent,
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
    except Exception:
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _figure_destination(figures_root: Path, filename: str) -> Path:
    extension = Path(filename).suffix.lower().lstrip(".") or "other"
    return figures_root / extension / filename


def _reset_directory(path: Path) -> None:
    if not path.exists():
        return
    for child in path.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _gru_parameter_count(input_size: int = 2, hidden_size: int = 24, num_layers: int = 2, heads: int = 3) -> int:
    per_head = 0
    for layer in range(num_layers):
        layer_input_size = input_size if layer == 0 else hidden_size
        per_head += 3 * hidden_size * layer_input_size
        per_head += 3 * hidden_size * hidden_size
        per_head += 2 * 3 * hidden_size
    per_head += hidden_size + 1
    return per_head * heads


def _cnn_parameter_count(channels: int = 32, head_hidden: int = 43) -> int:
    conv1 = channels * 2 * 1 + channels
    gn1 = channels * 2
    conv2 = channels * channels * 3 + channels
    gn2 = channels * 2
    residual = (channels * channels * 3 + channels + channels * 2) * 2
    dense1 = channels * 3 * head_hidden + head_hidden
    layer_norm = head_hidden * 2
    dense2 = head_hidden * 3
    output_scale = 1
    return conv1 + gn1 + conv2 + gn2 + residual + dense1 + layer_norm + dense2 + output_scale

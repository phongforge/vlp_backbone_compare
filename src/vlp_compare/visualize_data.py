from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .channel import make_wall_elements, received_power_for_point
from .config import ExperimentConfig, load_config
from .dataset import FEATURE_NAMES, VLPDataset, generate_dataset
from .geometry import compute_pd_normals, compute_pd_positions, led_positions
from .io_utils import write_csv, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "visualizations" / "visualize_data"

# Sequential palette with the blue-cyan-green-yellow progression commonly used
# by MATLAB's parula map.  The dark-to-light ordering also remains legible when
# the figure is printed at IEEE two-column page scale.
MATLAB_PARULA = LinearSegmentedColormap.from_list(
    "matlab_parula",
    ["#352A87", "#0F5CDD", "#087FDC", "#06A4CA", "#25B7A1", "#6CC56C", "#B7CC32", "#F9E721"],
    N=256,
)
PUBLICATION_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 7.5,
    "axes.edgecolor": "#303640",
    "axes.labelcolor": "#20242A",
    "text.color": "#20242A",
    "xtick.color": "#303640",
    "ytick.color": "#303640",
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


@dataclass(frozen=True)
class ScenarioData:
    cfg: ExperimentConfig
    dataset: VLPDataset
    output_dir: Path
    robot_point: np.ndarray


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    scenarios = ["los", "los_nlos"] if args.scenario == "both" else [args.scenario]
    output_dir = Path(args.output_dir)
    scenario_data: dict[str, ScenarioData] = {}
    summary_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []

    for scenario in scenarios:
        cfg = _load_scenario_config(scenario)
        dataset = generate_dataset(cfg)
        scenario_dir = output_dir / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        robot_point = _resolve_robot_point(cfg, dataset, args.robot_point, args.z_slice)
        data = ScenarioData(cfg=cfg, dataset=dataset, output_dir=scenario_dir, robot_point=robot_point)
        scenario_data[scenario] = data
        summary_rows.extend(_dataset_summary_rows(data))
        feature_rows.extend(_feature_summary_rows(data))
        _plot_target_grid_3d(data)
        _plot_xy_grid_by_height(data)
        _plot_room_setup_with_robot(data)
        _plot_receiver_geometry_top_view(data)
        _plot_feature_histograms(data)
        _plot_feature_heatmaps(data, args.z_slice)
        _plot_rss_surface_and_feature_maps(data, args.z_slice)
        _plot_led_total_power_heatmaps_db(data, args.z_slice)
        _plot_led_total_power_surfaces_db(data, args.z_slice)
        _plot_feature_target_correlation(data)
        _plot_feature_pair_scatter(data, args.max_scatter_points)
        _write_readme(data)
        print(f"Saved {scenario} visualizations: {scenario_dir}", flush=True)

    if {"los", "los_nlos"}.issubset(scenario_data):
        _plot_nlos_delta_heatmaps(scenario_data["los"], scenario_data["los_nlos"], output_dir, args.z_slice)

    write_csv(summary_rows, output_dir / "dataset_summary.csv")
    write_csv(feature_rows, output_dir / "feature_summary.csv")
    write_json(
        {
            "scenarios": scenarios,
            "output_dir": str(output_dir),
            "feature_names": list(FEATURE_NAMES),
            "robot_point_m": scenario_data[scenarios[0]].robot_point.tolist() if scenarios else None,
            "note": "Features are raw received optical power values with shape (N, 3 PDs, 2 LEDs).",
        },
        output_dir / "visualization_summary.json",
    )
    print(f"Saved aggregate summaries: {output_dir}", flush=True)
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize generated VLP datasets without training models.")
    parser.add_argument("--scenario", choices=["los", "los_nlos", "both"], default="both")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--z-slice", type=float, default=0.96, help="Height slice in meters for XY heatmaps.")
    parser.add_argument(
        "--robot-point",
        default=None,
        help="Example robot reference point as x,y,z in meters. Defaults to room center at the selected z slice.",
    )
    parser.add_argument("--max-scatter-points", type=int, default=2500)
    return parser.parse_args(argv)


def _load_scenario_config(scenario: str) -> ExperimentConfig:
    return load_config(CONFIG_DIR / ("los_nlos.yaml" if scenario == "los_nlos" else "los.yaml"))


def _dataset_summary_rows(data: ScenarioData) -> list[dict[str, object]]:
    cfg = data.cfg
    ds = data.dataset
    rows = []
    for split, X, y in (("train", ds.X_train, ds.y_train), ("test", ds.X_test, ds.y_test)):
        rows.append(
            {
                "scenario": cfg.scenario,
                "split": split,
                "samples": int(len(X)),
                "X_shape": str(tuple(X.shape)),
                "y_shape": str(tuple(y.shape)),
                "x_min_m": float(y[:, 0].min()),
                "x_max_m": float(y[:, 0].max()),
                "y_min_m": float(y[:, 1].min()),
                "y_max_m": float(y[:, 1].max()),
                "z_min_m": float(y[:, 2].min()),
                "z_max_m": float(y[:, 2].max()),
                "feature_min": float(X.min()),
                "feature_max": float(X.max()),
                "robot_x_m": float(data.robot_point[0]),
                "robot_y_m": float(data.robot_point[1]),
                "robot_z_m": float(data.robot_point[2]),
            }
        )
    return rows


def _feature_summary_rows(data: ScenarioData) -> list[dict[str, object]]:
    rows = []
    for split, X in (("train", data.dataset.X_train), ("test", data.dataset.X_test)):
        flat = _flatten_features(X)
        for idx, name in enumerate(FEATURE_NAMES):
            values = flat[:, idx]
            rows.append(
                {
                    "scenario": data.cfg.scenario,
                    "split": split,
                    "feature": name,
                    "min": float(values.min()),
                    "p05": float(np.percentile(values, 5)),
                    "median": float(np.median(values)),
                    "mean": float(values.mean()),
                    "p95": float(np.percentile(values, 95)),
                    "max": float(values.max()),
                }
            )
    return rows


def _flatten_features(X: np.ndarray) -> np.ndarray:
    return X.reshape(X.shape[0], -1)


def _aggregate_nlos_contribution(
    los_features: np.ndarray,
    los_nlos_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return aggregate reflected-power increment and its LOS-relative percentage."""

    if los_features.shape != los_nlos_features.shape:
        raise ValueError("LOS and LOS+NLOS feature arrays must have identical shapes.")
    los_total = _flatten_features(los_features).sum(axis=1)
    delta_total = _flatten_features(los_nlos_features - los_features).sum(axis=1)
    relative_percent = np.divide(
        100.0 * delta_total,
        los_total,
        out=np.zeros_like(delta_total),
        where=los_total > 0,
    )
    return delta_total, relative_percent


def _led_total_power(X: np.ndarray) -> np.ndarray:
    """Sum the three PD responses for each LED.

    The model still receives all six Pij features. This aggregate is only for
    report-style visualization, similar to an RSS map per active LED.
    """

    return X.sum(axis=1)


def _to_db(values: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(values, 1.0e-14))


def _robot_features(data: ScenarioData) -> np.ndarray:
    walls = make_wall_elements(data.cfg) if data.cfg.channel.include_nlos else None
    return received_power_for_point(data.robot_point, data.cfg, walls).astype(np.float64)


def _plot_target_grid_3d(data: ScenarioData) -> None:
    cfg = data.cfg
    ds = data.dataset
    fig = plt.figure(figsize=(8.0, 6.0), dpi=140)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(ds.train_points[:, 0], ds.train_points[:, 1], ds.train_points[:, 2], s=3, alpha=0.22, label="train grid")
    ax.scatter(ds.test_points[:, 0], ds.test_points[:, 1], ds.test_points[:, 2], s=8, alpha=0.55, label="test grid")
    leds = led_positions(cfg)
    ax.scatter(leds[:, 0], leds[:, 1], leds[:, 2], s=90, marker="*", color="#f2a900", label="LED")
    robot = data.robot_point
    ax.scatter(robot[0], robot[1], robot[2], s=110, marker="o", color="#d62728", label="example robot")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(f"{cfg.scenario.upper()} target grid")
    ax.set_xlim(0.0, cfg.room.size_m[0])
    ax.set_ylim(0.0, cfg.room.size_m[1])
    ax.set_zlim(0.0, cfg.room.size_m[2])
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    _save_png(fig, data.output_dir / "target_grid_3d.png")
    plt.close(fig)


def _plot_xy_grid_by_height(data: ScenarioData) -> None:
    cfg = data.cfg
    ds = data.dataset
    heights = np.unique(ds.test_points[:, 2])
    ncols = 4
    nrows = int(np.ceil(len(heights) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.0, 3.0 * nrows), dpi=140, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, z_value in zip(axes.ravel(), heights):
        train = ds.train_points[np.isclose(ds.train_points[:, 2], z_value)]
        test = ds.test_points[np.isclose(ds.test_points[:, 2], z_value)]
        if train.size:
            ax.scatter(train[:, 0], train[:, 1], s=8, alpha=0.35, label="train")
        if test.size:
            ax.scatter(test[:, 0], test[:, 1], s=18, alpha=0.7, label="test")
        if np.isclose(z_value, data.robot_point[2]):
            ax.scatter(data.robot_point[0], data.robot_point[1], s=110, marker="x", color="#d62728", linewidths=2.5, label="robot")
        ax.set_title(f"z={z_value:.2f} m")
        ax.set_xlim(-0.05, cfg.room.size_m[0] + 0.05)
        ax.set_ylim(-0.05, cfg.room.size_m[1] + 0.05)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.2)
        ax.axis("on")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, frameon=True)
    fig.suptitle(f"{cfg.scenario.upper()} XY grid by height", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save_png(fig, data.output_dir / "xy_grid_by_height.png")
    plt.close(fig)


def _plot_room_setup_with_robot(data: ScenarioData) -> None:
    cfg = data.cfg
    robot = data.robot_point
    leds = led_positions(cfg)
    pds = compute_pd_positions(robot, cfg)
    fig = plt.figure(figsize=(8.2, 6.2), dpi=140)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(leds[:, 0], leds[:, 1], leds[:, 2], s=120, marker="*", color="#f2a900", label="LED")
    ax.scatter(robot[0], robot[1], robot[2], s=110, color="#d62728", label="robot reference")
    ax.scatter(pds[:, 0], pds[:, 1], pds[:, 2], s=80, color="#1f77b4", label="PD")
    for led_idx, led in enumerate(leds, start=1):
        ax.text(led[0], led[1], led[2] + 0.08, f"LED{led_idx}")
    for pd_idx, pd in enumerate(pds, start=1):
        ax.text(pd[0], pd[1], pd[2] + 0.04, f"PD{pd_idx}")
        ax.plot([robot[0], pd[0]], [robot[1], pd[1]], [robot[2], pd[2]], color="#1f77b4", linewidth=1.2, alpha=0.8)
        for led in leds:
            ax.plot([led[0], pd[0]], [led[1], pd[1]], [led[2], pd[2]], color="#808080", linewidth=0.8, alpha=0.35)
    _draw_room_edges(ax, cfg)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_xlim(0.0, cfg.room.size_m[0])
    ax.set_ylim(0.0, cfg.room.size_m[1])
    ax.set_zlim(0.0, cfg.room.size_m[2])
    ax.set_title(f"{cfg.scenario.upper()} example robot and LOS links")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    _save_png(fig, data.output_dir / "room_setup_robot_3d.png")
    plt.close(fig)


def _plot_receiver_geometry_top_view(data: ScenarioData) -> None:
    cfg = data.cfg
    robot = data.robot_point
    pds = compute_pd_positions(robot, cfg)
    normals = compute_pd_normals(cfg)
    leds = led_positions(cfg)
    fig, (ax_zoom, ax_room) = plt.subplots(1, 2, figsize=(12.0, 5.8), dpi=140)

    ax_zoom.scatter(robot[0], robot[1], s=130, color="#d62728", label="robot reference")
    ax_zoom.scatter(pds[:, 0], pds[:, 1], s=95, color="#1f77b4", label="PD")
    for idx, pd in enumerate(pds, start=1):
        ax_zoom.text(pd[0] + 0.012, pd[1] + 0.012, f"PD{idx}")
        normal = normals[idx - 1]
        ax_zoom.arrow(
            pd[0],
            pd[1],
            normal[0] * 0.12,
            normal[1] * 0.12,
            width=0.004,
            head_width=0.025,
            color="#1f77b4",
            length_includes_head=True,
            alpha=0.9,
        )
    ax_zoom.text(
        0.02,
        0.98,
        "Feature matrix:\n"
        "        LED1   LED2\n"
        "PD1     P11    P12\n"
        "PD2     P21    P22\n"
        "PD3     P31    P32",
        transform=ax_zoom.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cfcfcf", "alpha": 0.92},
    )
    margin = 0.2
    ax_zoom.set_xlim(robot[0] - margin, robot[0] + margin)
    ax_zoom.set_ylim(robot[1] - margin, robot[1] + margin)
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.grid(True, alpha=0.25)
    ax_zoom.set_xlabel("x (m)")
    ax_zoom.set_ylabel("y (m)")
    ax_zoom.set_title("3-PD receiver geometry")

    ax_room.scatter(robot[0], robot[1], s=120, color="#d62728", label="robot reference")
    ax_room.scatter(pds[:, 0], pds[:, 1], s=70, color="#1f77b4", label="PD")
    ax_room.scatter(leds[:, 0], leds[:, 1], s=150, marker="*", color="#f2a900", label="LED projection")
    for idx, led in enumerate(leds, start=1):
        ax_room.text(led[0] + 0.05, led[1] + 0.05, f"LED{idx}")
    for pd in pds:
        for led in leds:
            ax_room.plot([led[0], pd[0]], [led[1], pd[1]], color="#808080", linewidth=0.8, alpha=0.35)
    ax_room.set_xlim(0.0, cfg.room.size_m[0])
    ax_room.set_ylim(0.0, cfg.room.size_m[1])
    ax_room.set_aspect("equal", adjustable="box")
    ax_room.grid(True, alpha=0.25)
    ax_room.set_xlabel("x (m)")
    ax_room.set_ylabel("y (m)")
    ax_room.set_title("Room top view")

    fig.suptitle(f"Receiver top view at robot point ({robot[0]:.2f}, {robot[1]:.2f}, {robot[2]:.2f}) m")
    handles, labels = _unique_legend_items([ax_zoom, ax_room])
    if handles:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, frameon=True)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    _save_png(fig, data.output_dir / "receiver_geometry_top_view.png")
    plt.close(fig)


def _plot_feature_histograms(data: ScenarioData) -> None:
    cfg = data.cfg
    train = _flatten_features(data.dataset.X_train)
    test = _flatten_features(data.dataset.X_test)
    epsilon = 1.0e-14
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.0), dpi=140, squeeze=False)
    for idx, ax in enumerate(axes.ravel()):
        ax.hist(np.log10(train[:, idx] + epsilon), bins=40, alpha=0.6, label="train", density=True)
        ax.hist(np.log10(test[:, idx] + epsilon), bins=40, alpha=0.6, label="test", density=True)
        ax.set_title(FEATURE_NAMES[idx])
        ax.set_xlabel("log10(power)")
        ax.set_ylabel("density")
        ax.grid(True, alpha=0.2)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=len(labels), frameon=True)
    fig.suptitle(f"{cfg.scenario.upper()} feature distributions")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _save_png(fig, data.output_dir / "feature_histograms_log10.png")
    plt.close(fig)


def _plot_feature_heatmaps(data: ScenarioData, z_slice: float) -> None:
    cfg = data.cfg
    ds = data.dataset
    z_value = _closest_height(ds.test_points, z_slice)
    mask = np.isclose(ds.test_points[:, 2], z_value)
    points = ds.test_points[mask]
    features_uw = ds.X_test[mask].astype(np.float64) * 1.0e6
    color_max = float(np.ceil(np.nanmax(features_uw) / 25.0) * 25.0)
    leds = led_positions(cfg)

    with plt.rc_context(PUBLICATION_RC):
        fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.30), sharex=True, sharey=True)
        panel_labels = (("(a)", "(b)", "(c)"), ("(d)", "(e)", "(f)"))
        image = None
        for led_idx in range(2):
            for pd_idx in range(3):
                ax = axes[led_idx, pd_idx]
                grid, _, _ = _xy_grid_values(points, features_uw[:, pd_idx, led_idx])
                image = ax.imshow(
                    grid,
                    origin="lower",
                    extent=[0.0, cfg.room.size_m[0], 0.0, cfg.room.size_m[1]],
                    interpolation="bilinear",
                    resample=True,
                    aspect="equal",
                    cmap=MATLAB_PARULA,
                    vmin=0.0,
                    vmax=color_max,
                )
                ax.scatter(
                    leds[led_idx, 0],
                    leds[led_idx, 1],
                    marker="^",
                    s=25,
                    facecolor="#E9AE28",
                    edgecolor="#20242A",
                    linewidth=0.55,
                    zorder=3,
                )
                ax.set_xlim(0.0, cfg.room.size_m[0])
                ax.set_ylim(0.0, cfg.room.size_m[1])
                ax.set_xticks(np.arange(0.0, cfg.room.size_m[0] + 0.1, 1.0))
                ax.set_yticks(np.arange(0.0, cfg.room.size_m[1] + 0.1, 1.0))
                ax.tick_params(direction="out", length=2.3, width=0.6)
                ax.set_title(
                    rf"{panel_labels[led_idx][pd_idx]} $P_{{{pd_idx + 1}{led_idx + 1}}}$",
                    loc="left",
                    pad=3.0,
                    fontweight="bold",
                )
                for spine in ax.spines.values():
                    spine.set_linewidth(0.65)

        for ax in axes[1, :]:
            ax.set_xlabel(r"$x$ (m)")
        for ax in axes[:, 0]:
            ax.set_ylabel(r"$y$ (m)")
        axes[0, 0].text(
            -0.32,
            0.5,
            "LED 1",
            transform=axes[0, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontweight="bold",
        )
        axes[1, 0].text(
            -0.32,
            0.5,
            "LED 2",
            transform=axes[1, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontweight="bold",
        )

        if image is None:
            raise RuntimeError("No feature heatmap panels were generated.")
        fig.subplots_adjust(left=0.09, right=0.89, bottom=0.11, top=0.965, wspace=0.15, hspace=0.18)
        colorbar_axis = fig.add_axes((0.915, 0.16, 0.016, 0.75))
        colorbar = fig.colorbar(image, cax=colorbar_axis)
        colorbar.set_label(r"Raw received optical power ($\mu$W)", labelpad=4.0)
        colorbar.ax.tick_params(length=2.3, width=0.6)

        output_base = data.output_dir / f"feature_heatmaps_z_{_format_z(z_value)}m"
        fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.025, facecolor="white")
        fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025, facecolor="white")
    plt.close(fig)


def _plot_rss_surface_and_feature_maps(data: ScenarioData, z_slice: float) -> None:
    """Plot aggregate LED surfaces together with the six raw RSS features.

    The two 3D panels sum the three PD responses only to expose the large-scale
    field generated by each LED.  The six heatmaps retain the actual 3 x 2
    tensor consumed by both learning backbones.
    """

    cfg = data.cfg
    ds = data.dataset
    z_value = _closest_height(ds.test_points, z_slice)
    mask = np.isclose(ds.test_points[:, 2], z_value)
    points = ds.test_points[mask]
    features = ds.X_test[mask].astype(np.float64)
    features_uw = features * 1.0e6
    led_power_dbw = _to_db(_led_total_power(features))
    heatmap_max = float(np.ceil(np.nanmax(features_uw) / 25.0) * 25.0)
    surface_min = float(np.nanmin(led_power_dbw))
    surface_max = float(np.nanmax(led_power_dbw))
    leds = led_positions(cfg)
    length, width, _ = cfg.room.size_m

    with plt.rc_context(PUBLICATION_RC):
        fig = plt.figure(figsize=(7.16, 6.05), dpi=300)
        grid_spec = fig.add_gridspec(
            3,
            6,
            height_ratios=(1.42, 1.0, 1.0),
            left=0.075,
            right=0.915,
            bottom=0.075,
            top=0.985,
            wspace=0.52,
            hspace=0.32,
        )

        surface_axes = [
            fig.add_subplot(grid_spec[0, 0:3], projection="3d"),
            fig.add_subplot(grid_spec[0, 3:6], projection="3d"),
        ]
        surface = None
        for led_idx, ax in enumerate(surface_axes):
            power_grid, xs, ys = _xy_grid_values(points, led_power_dbw[:, led_idx])
            xx, yy = np.meshgrid(xs, ys, indexing="xy")
            surface = ax.plot_surface(
                xx,
                yy,
                power_grid,
                cmap=MATLAB_PARULA,
                vmin=surface_min,
                vmax=surface_max,
                linewidth=0.15,
                edgecolor=(1.0, 1.0, 1.0, 0.20),
                antialiased=True,
            )
            led_height = float(np.nanmax(power_grid))
            ax.scatter(
                leds[led_idx, 0],
                leds[led_idx, 1],
                led_height,
                marker="^",
                s=42,
                facecolor="#D94841",
                edgecolor="#20242A",
                linewidth=0.65,
                depthshade=False,
                zorder=5,
            )
            ax.set_xlim(0.0, length)
            ax.set_ylim(0.0, width)
            ax.set_zlim(surface_min, surface_max)
            ax.set_xticks(np.arange(0.0, length + 0.1, 1.0))
            ax.set_yticks(np.arange(0.0, width + 0.1, 1.0))
            ax.set_zticks(np.arange(np.ceil(surface_min / 5.0) * 5.0, surface_max + 0.1, 5.0))
            ax.set_xlabel(r"$x$ (m)", labelpad=-1)
            ax.set_ylabel(r"$y$ (m)", labelpad=-1)
            ax.set_zlabel("")
            ax.tick_params(pad=0.5, length=2.0, width=0.5)
            ax.view_init(elev=27, azim=-135)
            ax.set_box_aspect((1.0, 1.0, 0.62))
            ax.set_title(
                rf"({chr(97 + led_idx)}) LED {led_idx + 1} aggregate surface",
                loc="left",
                pad=0.0,
                fontweight="bold",
            )

        if surface is None:
            raise RuntimeError("No aggregate LED surface panels were generated.")
        surface_colorbar_axis = fig.add_axes((0.935, 0.695, 0.012, 0.25))
        surface_colorbar = fig.colorbar(surface, cax=surface_colorbar_axis)
        surface_colorbar.set_label("Aggregate received power (dBW)", labelpad=3.0)
        surface_colorbar.ax.tick_params(length=2.0, width=0.55)

        heatmap_axes = np.empty((2, 3), dtype=object)
        heatmap = None
        for led_idx in range(2):
            for pd_idx in range(3):
                ax = fig.add_subplot(grid_spec[led_idx + 1, 2 * pd_idx : 2 * pd_idx + 2])
                heatmap_axes[led_idx, pd_idx] = ax
                feature_grid, _, _ = _xy_grid_values(points, features_uw[:, pd_idx, led_idx])
                heatmap = ax.imshow(
                    feature_grid,
                    origin="lower",
                    extent=[0.0, length, 0.0, width],
                    interpolation="bilinear",
                    resample=True,
                    aspect="equal",
                    cmap=MATLAB_PARULA,
                    vmin=0.0,
                    vmax=heatmap_max,
                )
                ax.scatter(
                    leds[led_idx, 0],
                    leds[led_idx, 1],
                    marker="^",
                    s=20,
                    facecolor="#E9AE28",
                    edgecolor="#20242A",
                    linewidth=0.5,
                    zorder=3,
                )
                ax.set_xlim(0.0, length)
                ax.set_ylim(0.0, width)
                ax.set_xticks(np.arange(0.0, length + 0.1, 1.0))
                ax.set_yticks(np.arange(0.0, width + 0.1, 1.0))
                ax.tick_params(direction="out", length=2.0, width=0.55, pad=1.0)
                panel_letter = chr(99 + 3 * led_idx + pd_idx)
                ax.set_title(
                    rf"({panel_letter}) $P_{{{pd_idx + 1}{led_idx + 1}}}$",
                    loc="left",
                    pad=2.0,
                    fontweight="bold",
                )
                for spine in ax.spines.values():
                    spine.set_linewidth(0.6)

        for ax in heatmap_axes[1, :]:
            ax.set_xlabel(r"$x$ (m)", labelpad=1.0)
        for ax in heatmap_axes[:, 0]:
            ax.set_ylabel(r"$y$ (m)", labelpad=1.0)
        heatmap_axes[0, 0].text(
            -0.29,
            0.5,
            "LED 1",
            transform=heatmap_axes[0, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontweight="bold",
        )
        heatmap_axes[1, 0].text(
            -0.29,
            0.5,
            "LED 2",
            transform=heatmap_axes[1, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontweight="bold",
        )

        if heatmap is None:
            raise RuntimeError("No raw-feature heatmap panels were generated.")
        heatmap_colorbar_axis = fig.add_axes((0.935, 0.105, 0.012, 0.47))
        heatmap_colorbar = fig.colorbar(heatmap, cax=heatmap_colorbar_axis)
        heatmap_colorbar.set_label(r"Raw received optical power ($\mu$W)", labelpad=3.0)
        heatmap_colorbar.ax.tick_params(length=2.0, width=0.55)

        output_base = data.output_dir / f"rss_surface_and_fingerprint_maps_z_{_format_z(z_value)}m"
        fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.025, facecolor="white")
        fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025, facecolor="white")
    plt.close(fig)


def _plot_led_total_power_heatmaps_db(data: ScenarioData, z_slice: float) -> None:
    cfg = data.cfg
    ds = data.dataset
    z_value = _closest_height(ds.test_points, z_slice)
    mask = np.isclose(ds.test_points[:, 2], z_value)
    points = ds.test_points[mask]
    led_power = _led_total_power(ds.X_test[mask])
    led_power_db = _to_db(led_power)
    robot_power_db = _to_db(_led_total_power(_robot_features(data)[None, :, :]))[0]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), dpi=150, squeeze=False)
    leds = led_positions(cfg)
    pds = compute_pd_positions(data.robot_point, cfg)
    vmin = float(np.nanmin(led_power_db))
    vmax = float(np.nanmax(led_power_db))
    levels = np.linspace(vmin, vmax, 12)
    for led_idx, ax in enumerate(axes.ravel()):
        grid, xs, ys = _xy_grid_values(points, led_power_db[:, led_idx])
        contour = ax.contourf(xs, ys, grid, levels=levels, cmap="magma", extend="both")
        ax.scatter(
            leds[led_idx, 0],
            leds[led_idx, 1],
            marker="^",
            s=110,
            facecolor="#e15759",
            edgecolor="black",
            linewidth=1.0,
            label=f"active LED{led_idx + 1}",
        )
        other_led = 1 - led_idx
        ax.scatter(
            leds[other_led, 0],
            leds[other_led, 1],
            marker="^",
            s=80,
            facecolor="none",
            edgecolor="#888888",
            linewidth=1.0,
            label=f"LED{other_led + 1} projection",
        )
        _mark_robot_on_xy_axis(ax, data.robot_point, z_value)
        ax.scatter(pds[:, 0], pds[:, 1], s=22, color="#1f77b4", label="PD projection")
        ax.text(
            data.robot_point[0] + 0.08,
            data.robot_point[1] - 0.17,
            f"{robot_power_db[led_idx]:.1f} dB",
            color="#ff2d20",
            fontsize=8,
            weight="bold",
        )
        ax.set_xlim(0.0, cfg.room.size_m[0])
        ax.set_ylim(0.0, cfg.room.size_m[1])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("x position (m)")
        ax.set_ylabel("y position (m)")
        ax.set_title(f"LED {led_idx + 1} total received power")
        fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04, label="Received power (dB)")
    fig.suptitle(f"{cfg.scenario.upper()} LED-total received-power maps at z={z_value:.2f} m")
    legend_handles, legend_labels = _unique_legend_items(list(axes.ravel()))
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=5, fontsize=7, frameon=True)
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    _save_png(fig, data.output_dir / f"led_total_power_heatmaps_db_z_{_format_z(z_value)}m.png")
    plt.close(fig)


def _plot_led_total_power_surfaces_db(data: ScenarioData, z_slice: float) -> None:
    cfg = data.cfg
    ds = data.dataset
    z_value = _closest_height(ds.test_points, z_slice)
    mask = np.isclose(ds.test_points[:, 2], z_value)
    points = ds.test_points[mask]
    led_power = _led_total_power(ds.X_test[mask])
    led_power_db = _to_db(led_power)
    robot_power_db = _to_db(_led_total_power(_robot_features(data)[None, :, :]))[0]

    fig = plt.figure(figsize=(13.5, 5.8), dpi=150)
    leds = led_positions(cfg)
    pds = compute_pd_positions(data.robot_point, cfg)
    vmin = float(np.nanmin(led_power_db))
    vmax = float(np.nanmax(led_power_db))
    for led_idx in range(2):
        ax = fig.add_subplot(1, 2, led_idx + 1, projection="3d")
        grid, xs, ys = _xy_grid_values(points, led_power_db[:, led_idx])
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        surface = ax.plot_surface(xx, yy, grid, cmap="magma", vmin=vmin, vmax=vmax, linewidth=0.0, antialiased=True, alpha=0.92)
        ax.scatter(
            data.robot_point[0],
            data.robot_point[1],
            robot_power_db[led_idx],
            marker="x",
            s=90,
            color="#1b9e9a",
            linewidths=2.5,
            label="robot reference",
        )
        ax.scatter(
            leds[led_idx, 0],
            leds[led_idx, 1],
            vmax,
            marker="^",
            s=90,
            facecolor="#e15759",
            edgecolor="black",
            linewidth=0.8,
            label=f"LED{led_idx + 1} projection",
        )
        ax.scatter(pds[:, 0], pds[:, 1], np.full(3, robot_power_db[led_idx]), s=25, color="#1f77b4", label="PD projection")
        ax.set_xlim(0.0, cfg.room.size_m[0])
        ax.set_ylim(0.0, cfg.room.size_m[1])
        ax.set_zlim(vmin, vmax)
        ax.set_xlabel("x position (m)")
        ax.set_ylabel("y position (m)")
        ax.set_zlabel("")
        ax.set_title(f"LED {led_idx + 1} received-power surface")
        ax.view_init(elev=28, azim=-135)
        fig.colorbar(surface, ax=ax, shrink=0.68, pad=0.12, label="Received power (dB)")
    fig.suptitle(
        f"{cfg.scenario.upper()} example robot at "
        f"({data.robot_point[0]:.2f}, {data.robot_point[1]:.2f}, {data.robot_point[2]:.2f}) m"
    )
    legend_handles, legend_labels = _unique_legend_items([ax for ax in fig.axes if getattr(ax, "name", "") == "3d"])
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, fontsize=7, frameon=True)
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    _save_png(fig, data.output_dir / f"led_total_power_surfaces_db_z_{_format_z(z_value)}m.png")
    plt.close(fig)


def _plot_feature_target_correlation(data: ScenarioData) -> None:
    cfg = data.cfg
    X = _flatten_features(data.dataset.X_train)
    y = data.dataset.y_train
    combined = np.column_stack([X, y])
    corr = np.corrcoef(combined, rowvar=False)[: len(FEATURE_NAMES), len(FEATURE_NAMES) :]
    fig, ax = plt.subplots(figsize=(5.8, 5.0), dpi=140)
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(3), labels=["x", "y", "z"])
    ax.set_yticks(np.arange(len(FEATURE_NAMES)), labels=FEATURE_NAMES)
    ax.set_title(f"{cfg.scenario.upper()} feature-target correlation")
    for row in range(corr.shape[0]):
        for col in range(corr.shape[1]):
            ax.text(col, row, f"{corr[row, col]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save_png(fig, data.output_dir / "feature_target_correlation.png")
    plt.close(fig)


def _plot_feature_pair_scatter(data: ScenarioData, max_points: int) -> None:
    cfg = data.cfg
    X = _flatten_features(data.dataset.X_train)
    y = data.dataset.y_train
    n_samples = len(X)
    if n_samples > max_points:
        rng = np.random.default_rng(cfg.seed)
        indices = np.sort(rng.choice(n_samples, size=max_points, replace=False))
        X = X[indices]
        y = y[indices]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=140)
    scatter = axes[0].scatter(X[:, 0], X[:, 1], c=y[:, 0], s=9, cmap="viridis", alpha=0.75)
    axes[0].set_xlabel("P11")
    axes[0].set_ylabel("P12")
    axes[0].set_title("LED pair on PD1, colored by x")
    fig.colorbar(scatter, ax=axes[0], label="x (m)")

    scatter = axes[1].scatter(X[:, 0], X[:, 4], c=y[:, 2], s=9, cmap="plasma", alpha=0.75)
    axes[1].set_xlabel("P11")
    axes[1].set_ylabel("P31")
    axes[1].set_title("PD1 vs PD3 for LED1, colored by z")
    fig.colorbar(scatter, ax=axes[1], label="z (m)")

    for ax in axes:
        ax.grid(True, alpha=0.25)
    fig.suptitle(f"{cfg.scenario.upper()} feature pair scatter")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save_png(fig, data.output_dir / "feature_pair_scatter.png")
    plt.close(fig)


def _plot_nlos_delta_heatmaps(los: ScenarioData, los_nlos: ScenarioData, output_dir: Path, z_slice: float) -> None:
    if los.dataset.X_test.shape != los_nlos.dataset.X_test.shape or not np.array_equal(los.dataset.y_test, los_nlos.dataset.y_test):
        return
    z_value = _closest_height(los.dataset.test_points, z_slice)
    mask = np.isclose(los.dataset.test_points[:, 2], z_value)
    points = los.dataset.test_points[mask]
    total_delta, relative_percent = _aggregate_nlos_contribution(
        los.dataset.X_test[mask],
        los_nlos.dataset.X_test[mask],
    )

    with plt.rc_context(PUBLICATION_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.56), dpi=300, constrained_layout=True)
        panels = (
            (total_delta * 1.0e6, r"(a) Absolute NLOS increment", r"$\Delta P_{\Sigma}$ ($\mu$W)"),
            (
                relative_percent,
                r"(b) Relative NLOS increment",
                "Relative increase (%)",
            ),
        )
        length, width, _ = los.cfg.room.size_m
        for ax, (values, title, colorbar_label) in zip(axes, panels):
            grid, _, _ = _xy_grid_values(points, values)
            image = ax.imshow(
                grid,
                origin="lower",
                extent=[0.0, length, 0.0, width],
                interpolation="bilinear",
                resample=True,
                aspect="equal",
                cmap=MATLAB_PARULA,
                vmin=0.0,
            )
            ax.set_title(title, loc="left", fontweight="bold", pad=3.0)
            ax.set_xlabel(r"$x$ (m)", labelpad=1)
            ax.set_ylabel(r"$y$ (m)", labelpad=1)
            ax.set_xlim(0.0, length)
            ax.set_ylim(0.0, width)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(np.arange(0.0, length + 0.1, 1.0))
            ax.set_yticks(np.arange(0.0, width + 0.1, 1.0))
            ax.tick_params(direction="out", length=2.3, width=0.6)
            for spine in ax.spines.values():
                spine.set_linewidth(0.65)
            colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
            colorbar.set_label(colorbar_label, rotation=90, labelpad=3.5)
            colorbar.ax.tick_params(length=2.3, width=0.6)
            colorbar.outline.set_linewidth(0.6)

        output_dir.mkdir(parents=True, exist_ok=True)
        output_base = output_dir / f"nlos_delta_heatmaps_z_{_format_z(z_value)}m"
        fig.savefig(output_base.with_suffix(".png"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
        fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


def _unique_legend_items(axes: list[plt.Axes]) -> tuple[list[object], list[str]]:
    handles: list[object] = []
    labels: list[str] = []
    for ax in axes:
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        for handle, label in zip(ax_handles, ax_labels):
            if label and label not in labels:
                handles.append(handle)
                labels.append(label)
    return handles, labels


def _save_png(fig: plt.Figure, output_path: Path) -> None:
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.04)


def _closest_height(points: np.ndarray, z_slice: float) -> float:
    heights = np.unique(points[:, 2])
    return float(heights[np.argmin(np.abs(heights - z_slice))])


def _resolve_robot_point(cfg: ExperimentConfig, dataset: VLPDataset, value: str | None, z_slice: float) -> np.ndarray:
    if value is None:
        return np.array(
            [
                cfg.room.size_m[0] / 2.0,
                cfg.room.size_m[1] / 2.0,
                _closest_height(dataset.test_points, z_slice),
            ],
            dtype=np.float64,
        )
    parts = [float(part.strip()) for part in value.split(",") if part.strip()]
    if len(parts) == 2:
        parts.append(_closest_height(dataset.test_points, z_slice))
    if len(parts) != 3:
        raise ValueError("--robot-point must use x,y,z or x,y")
    point = np.asarray(parts, dtype=np.float64)
    length, width, height = cfg.room.size_m
    z_min, z_max = cfg.room.positioning_height_m
    lower = np.array([0.0, 0.0, z_min], dtype=np.float64)
    upper = np.array([length, width, min(height, z_max)], dtype=np.float64)
    if np.any(point < lower) or np.any(point > upper):
        raise ValueError(f"--robot-point must be within [0,0,{z_min}] and [{length},{width},{z_max}], got {point}")
    return point


def _mark_robot_on_xy_axis(ax: plt.Axes, robot_point: np.ndarray, z_value: float) -> None:
    if not np.isclose(robot_point[2], z_value):
        return
    ax.scatter(robot_point[0], robot_point[1], s=130, marker="x", color="#ff2d20", linewidths=2.8)
    ax.text(robot_point[0] + 0.06, robot_point[1] + 0.06, "robot", color="#ff2d20", fontsize=9, weight="bold")


def _draw_room_edges(ax: plt.Axes, cfg: ExperimentConfig) -> None:
    length, width, height = cfg.room.size_m
    corners = np.array(
        [
            [0, 0, 0],
            [length, 0, 0],
            [length, width, 0],
            [0, width, 0],
            [0, 0, height],
            [length, 0, height],
            [length, width, height],
            [0, width, height],
        ],
        dtype=np.float64,
    )
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
    for start, end in edges:
        ax.plot(
            [corners[start, 0], corners[end, 0]],
            [corners[start, 1], corners[end, 1]],
            [corners[start, 2], corners[end, 2]],
            color="#bbbbbb",
            linewidth=0.8,
            alpha=0.65,
        )


def _xy_grid_values(points: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.unique(points[:, 0])
    ys = np.unique(points[:, 1])
    grid = np.full((len(ys), len(xs)), np.nan, dtype=np.float64)
    x_lookup = {float(value): idx for idx, value in enumerate(xs)}
    y_lookup = {float(value): idx for idx, value in enumerate(ys)}
    for point, value in zip(points, values):
        grid[y_lookup[float(point[1])], x_lookup[float(point[0])]] = value
    return grid, xs, ys


def _format_z(z_value: float) -> str:
    return f"{z_value:.2f}".replace(".", "p")


def _write_readme(data: ScenarioData) -> None:
    cfg = data.cfg
    ds = data.dataset
    lines = [
        f"# {cfg.scenario.upper()} Dataset Visualization",
        "",
        f"- `X_train`: `{tuple(ds.X_train.shape)}` raw received-power tensor `(samples, 3 PDs, 2 LEDs)`",
        f"- `y_train`: `{tuple(ds.y_train.shape)}` target coordinates `(x, y, z)` in meters",
        f"- `X_test`: `{tuple(ds.X_test.shape)}`",
        f"- `y_test`: `{tuple(ds.y_test.shape)}`",
        f"- example robot reference point: `({data.robot_point[0]:.2f}, {data.robot_point[1]:.2f}, {data.robot_point[2]:.2f}) m`",
        f"- features: `{', '.join(FEATURE_NAMES)}`",
        f"- train grid step: `{cfg.dataset.train_grid_step_m} m`",
        f"- test grid step: `{cfg.dataset.test_grid_step_m} m`",
        "",
        "Figures:",
        "",
        "- `target_grid_3d.png`: train/test target points and LED positions",
        "- `room_setup_robot_3d.png`: example robot point, 3 PDs, LEDs, and LOS rays",
        "- `receiver_geometry_top_view.png`: top-view placement of the 3 PDs around the robot point",
        "- `xy_grid_by_height.png`: XY grid coverage for every test height",
        "- `feature_histograms_log10.png`: received-power distribution per feature",
        "- `feature_heatmaps_z_*.png`: spatial feature maps at the selected height",
        "- `led_total_power_heatmaps_db_z_*.png`: report-style 2D RSS maps for LED1 and LED2",
        "- `led_total_power_surfaces_db_z_*.png`: report-style 3D RSS surfaces for LED1 and LED2",
        "- `feature_target_correlation.png`: correlation between each feature and x/y/z",
        "- `feature_pair_scatter.png`: two feature-pair views colored by target coordinate",
        "",
    ]
    (data.output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

#### End of file ####

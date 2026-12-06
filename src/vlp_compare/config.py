from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
import ast
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RoomConfig:
    size_m: tuple[float, float, float] = (4.0, 4.0, 3.0)
    positioning_height_m: tuple[float, float] = (0.0, 1.7)


@dataclass(frozen=True)
class LEDConfig:
    positions_m: tuple[tuple[float, float, float], ...] = ((1.0, 2.0, 3.0), (3.0, 2.0, 3.0))
    semi_angle_deg: float = 30.0
    signal_amplitude_v: float = 10.0
    frequencies_hz: tuple[float, float] = (4000.0, 5000.0)


@dataclass(frozen=True)
class ReceiverConfig:
    pd_azimuth_deg: tuple[float, float, float] = (0.0, 135.0, 225.0)
    radius_m: float = 0.15
    arc_length_m: float = 0.05
    pd_area_m2: float = 1.0e-4
    filter_gain: float = 1.0
    concentrator_refractive_index: float = 1.5
    fov_deg: float = 90.0


@dataclass(frozen=True)
class ChannelConfig:
    include_nlos: bool = False
    wall_reflectivity: float = 0.8
    reflection_element_area_m2: float = 0.0225
    sampling_frequency_hz: float = 15000.0
    filter_type: str = "butterworth_bandpass"


@dataclass(frozen=True)
class DatasetConfig:
    train_grid_step_m: float = 0.18
    test_grid_step_m: float = 0.24
    validation_fraction: float = 0.0
    augment_top_boundary_plane: bool = False
    top_band_random_points: int = 0
    top_band_min_height_m: float | None = None
    top_band_seed_offset: int = 1700
    augmentation_backbones: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 128
    epochs: int = 950
    log_interval: int = 25
    lr_a: float = 0.01
    lr_b: float = 700.0
    lr_c: float = 0.02
    device: str = "auto"
    normalize_targets: bool = False
    normalize_target_backbones: tuple[str, ...] = ()
    clip_predictions_to_room: bool = False
    clip_prediction_backbones: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExperimentConfig:
    scenario: str = "los"
    seed: int = 42
    room: RoomConfig = field(default_factory=RoomConfig)
    leds: LEDConfig = field(default_factory=LEDConfig)
    receiver: ReceiverConfig = field(default_factory=ReceiverConfig)
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def default_config(scenario: str = "los") -> ExperimentConfig:
    include_nlos = scenario == "los_nlos"
    return ExperimentConfig(scenario=scenario, channel=ChannelConfig(include_nlos=include_nlos))


def load_config(path: str | Path) -> ExperimentConfig:
    data = _read_yaml(Path(path))
    return config_from_mapping(data)


def config_from_mapping(data: dict[str, Any]) -> ExperimentConfig:
    scenario = str(data.get("scenario", "los"))
    cfg = default_config(scenario)
    return ExperimentConfig(
        scenario=scenario,
        seed=int(data.get("seed", cfg.seed)),
        room=_build_dataclass(RoomConfig, data.get("room", {}), cfg.room),
        leds=_build_dataclass(LEDConfig, data.get("leds", {}), cfg.leds),
        receiver=_build_dataclass(ReceiverConfig, data.get("receiver", {}), cfg.receiver),
        channel=_build_dataclass(ChannelConfig, data.get("channel", {}), cfg.channel),
        dataset=_build_dataclass(DatasetConfig, data.get("dataset", {}), cfg.dataset),
        training=_build_dataclass(TrainingConfig, data.get("training", {}), cfg.training),
    )


def with_overrides(
    cfg: ExperimentConfig,
    *,
    epochs: int | None = None,
    seed: int | None = None,
    log_interval: int | None = None,
) -> ExperimentConfig:
    training = cfg.training
    training_overrides: dict[str, int] = {}
    if epochs is not None:
        training_overrides["epochs"] = int(epochs)
    if log_interval is not None:
        training_overrides["log_interval"] = int(log_interval)
    if training_overrides:
        training = TrainingConfig(**{**asdict(training), **training_overrides})
    return ExperimentConfig(
        scenario=cfg.scenario,
        seed=cfg.seed if seed is None else int(seed),
        room=cfg.room,
        leds=cfg.leds,
        receiver=cfg.receiver,
        channel=cfg.channel,
        dataset=cfg.dataset,
        training=training,
    )


def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    return _to_plain(asdict(cfg))


def save_config_yaml(cfg: ExperimentConfig, path: str | Path) -> None:
    Path(path).write_text(_to_yaml(config_to_dict(cfg)), encoding="utf-8")


def _build_dataclass(cls: type[Any], values: dict[str, Any], defaults: Any) -> Any:
    merged = asdict(defaults)
    merged.update(values or {})
    converted = {}
    for item in fields(cls):
        value = merged[item.name]
        if item.name in {
            "size_m",
            "positioning_height_m",
            "positions_m",
            "frequencies_hz",
            "pd_azimuth_deg",
            "augmentation_backbones",
            "normalize_target_backbones",
            "clip_prediction_backbones",
        }:
            value = _deep_tuple(value)
        converted[item.name] = value
    return cls(**converted)


def _deep_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_deep_tuple(v) for v in value)
    return value


def _to_plain(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_to_plain(v) for v in value]
    if isinstance(value, list):
        return [_to_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    if is_dataclass(value):
        return _to_plain(asdict(value))
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ModuleNotFoundError as exc:
        return _read_simple_yaml(path)
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return loaded


def _read_simple_yaml(path: Path) -> dict[str, Any]:
    """Small fallback parser for this project's simple config files.

    PyYAML remains the documented dependency. This fallback keeps the CLI usable
    in lightweight local environments where only the training stack is present.
    """

    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    lines = path.read_text(encoding="utf-8").splitlines()
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        idx += 1
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]

        if stripped.startswith("- "):
            raise ValueError(f"Unsupported top-level list in fallback YAML parser: {path}")
        key, sep, value = stripped.partition(":")
        if not sep:
            raise ValueError(f"Invalid config line in {path}: {raw}")
        key = key.strip()
        value = value.strip()
        if value:
            current[key] = _parse_simple_scalar(value)
            continue

        next_items: list[Any] = []
        peek = idx
        while peek < len(lines):
            candidate = lines[peek]
            if not candidate.strip() or candidate.lstrip().startswith("#"):
                peek += 1
                continue
            next_indent = len(candidate) - len(candidate.lstrip(" "))
            if next_indent <= indent:
                break
            if candidate.strip().startswith("- "):
                next_items.append(_parse_simple_scalar(candidate.strip()[2:].strip()))
                peek += 1
                continue
            break
        if next_items:
            current[key] = next_items
            idx = peek
        else:
            nested: dict[str, Any] = {}
            current[key] = nested
            stack.append((indent, nested))
    return root


def _parse_simple_scalar(value: str) -> Any:
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in {"null", "none"}:
        return None
    if value.startswith("[") and value.endswith("]"):
        return ast.literal_eval(value)
    try:
        if any(ch in value for ch in ".eE"):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _to_yaml(data: dict[str, Any], indent: int = 0) -> str:
    lines: list[str] = []
    pad = " " * indent
    for key, value in data.items():
        if isinstance(value, dict):
            lines.append(f"{pad}{key}:")
            lines.append(_to_yaml(value, indent + 2).rstrip())
        elif isinstance(value, list):
            lines.append(f"{pad}{key}: {_format_scalar(value)}")
        else:
            lines.append(f"{pad}{key}: {_format_scalar(value)}")
    return "\n".join(lines) + "\n"


def _format_scalar(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        if all(not isinstance(v, (dict, list)) for v in value):
            return "[" + ", ".join(_format_list_item(v) for v in value) + "]"
        return "[" + ", ".join(_format_list_item(v) for v in value) + "]"
    return str(value)


def _format_list_item(value: Any) -> str:
    if isinstance(value, str):
        return repr(value)
    return _format_scalar(value)

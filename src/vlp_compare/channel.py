from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ExperimentConfig
from .geometry import compute_pd_normals, compute_pd_positions, led_positions


LED_AXIS = np.array([0.0, 0.0, -1.0], dtype=np.float64)


@dataclass(frozen=True)
class WallElements:
    positions: np.ndarray
    normals: np.ndarray
    area_m2: float


def lambertian_order(semi_angle_deg: float) -> float:
    return -np.log(2.0) / np.log(np.cos(np.deg2rad(semi_angle_deg)))


def concentrator_gain(cfg: ExperimentConfig) -> float:
    fov_rad = np.deg2rad(cfg.receiver.fov_deg)
    return cfg.receiver.concentrator_refractive_index**2 / (np.sin(fov_rad) ** 2)


def received_power_for_point(reference_point: np.ndarray, cfg: ExperimentConfig, walls: WallElements | None = None) -> np.ndarray:
    leds = led_positions(cfg)
    pds = compute_pd_positions(reference_point, cfg)
    pd_normals = compute_pd_normals(cfg)
    features = np.empty((3, 2), dtype=np.float64)
    for pd_idx, pd in enumerate(pds):
        for led_idx, led in enumerate(leds):
            pd_normal = pd_normals[pd_idx]
            los = _los_power(led, pd, pd_normal, cfg)
            nlos = 0.0
            if cfg.channel.include_nlos:
                if walls is None:
                    walls = make_wall_elements(cfg)
                nlos = _first_order_nlos_power(led, pd, pd_normal, cfg, walls)
            features[pd_idx, led_idx] = los + nlos
    return features


def make_wall_elements(cfg: ExperimentConfig) -> WallElements:
    length, width, height = cfg.room.size_m
    area = cfg.channel.reflection_element_area_m2
    step = float(np.sqrt(area))
    xs = np.arange(step / 2.0, length, step, dtype=np.float64)
    ys = np.arange(step / 2.0, width, step, dtype=np.float64)
    zs = np.arange(step / 2.0, height, step, dtype=np.float64)

    positions: list[np.ndarray] = []
    normals: list[np.ndarray] = []

    yy, zz = np.meshgrid(ys, zs, indexing="xy")
    positions.append(np.column_stack([np.zeros(yy.size), yy.ravel(), zz.ravel()]))
    normals.append(np.tile(np.array([1.0, 0.0, 0.0]), (yy.size, 1)))
    positions.append(np.column_stack([np.full(yy.size, length), yy.ravel(), zz.ravel()]))
    normals.append(np.tile(np.array([-1.0, 0.0, 0.0]), (yy.size, 1)))

    xx, zz = np.meshgrid(xs, zs, indexing="xy")
    positions.append(np.column_stack([xx.ravel(), np.zeros(xx.size), zz.ravel()]))
    normals.append(np.tile(np.array([0.0, 1.0, 0.0]), (xx.size, 1)))
    positions.append(np.column_stack([xx.ravel(), np.full(xx.size, width), zz.ravel()]))
    normals.append(np.tile(np.array([0.0, -1.0, 0.0]), (xx.size, 1)))

    return WallElements(
        positions=np.vstack(positions).astype(np.float64),
        normals=np.vstack(normals).astype(np.float64),
        area_m2=area,
    )


def _los_power(led: np.ndarray, pd: np.ndarray, pd_normal: np.ndarray, cfg: ExperimentConfig) -> float:
    vec_led_to_pd = pd - led
    distance = np.linalg.norm(vec_led_to_pd)
    if distance <= 0.0:
        return 0.0

    direction_led_to_pd = vec_led_to_pd / distance
    direction_pd_to_led = -direction_led_to_pd
    cos_phi = float(np.dot(LED_AXIS, direction_led_to_pd))
    cos_psi = float(np.dot(pd_normal, direction_pd_to_led))
    if cos_phi <= 0.0 or cos_psi <= np.cos(np.deg2rad(cfg.receiver.fov_deg)):
        return 0.0

    m = lambertian_order(cfg.leds.semi_angle_deg)
    gain = (
        (m + 1.0)
        * cfg.receiver.pd_area_m2
        / (2.0 * np.pi * distance**2)
        * (cos_phi**m)
        * cos_psi
        * cfg.receiver.filter_gain
        * concentrator_gain(cfg)
    )
    return float(cfg.leds.signal_amplitude_v * gain)


def _first_order_nlos_power(led: np.ndarray, pd: np.ndarray, pd_normal: np.ndarray, cfg: ExperimentConfig, walls: WallElements) -> float:
    patches = walls.positions
    normals = walls.normals

    led_to_patch = patches - led
    d1 = np.linalg.norm(led_to_patch, axis=1)
    valid = d1 > 0.0
    led_to_patch_dir = np.zeros_like(led_to_patch)
    led_to_patch_dir[valid] = led_to_patch[valid] / d1[valid, None]

    patch_to_led_dir = -led_to_patch_dir
    patch_to_pd = pd - patches
    d2 = np.linalg.norm(patch_to_pd, axis=1)
    valid &= d2 > 0.0
    patch_to_pd_dir = np.zeros_like(patch_to_pd)
    patch_to_pd_dir[valid] = patch_to_pd[valid] / d2[valid, None]
    pd_to_patch_dir = -patch_to_pd_dir

    cos_phi = led_to_patch_dir @ LED_AXIS
    cos_alpha = np.einsum("ij,ij->i", normals, patch_to_led_dir)
    cos_beta = np.einsum("ij,ij->i", normals, patch_to_pd_dir)
    cos_psi = pd_to_patch_dir @ pd_normal
    fov_cos = np.cos(np.deg2rad(cfg.receiver.fov_deg))
    valid &= (cos_phi > 0.0) & (cos_alpha > 0.0) & (cos_beta > 0.0) & (cos_psi > fov_cos)
    if not np.any(valid):
        return 0.0

    m = lambertian_order(cfg.leds.semi_angle_deg)
    gain = (
        (m + 1.0)
        * cfg.receiver.pd_area_m2
        * cfg.channel.wall_reflectivity
        * walls.area_m2
        / (2.0 * np.pi**2 * d1[valid] ** 2 * d2[valid] ** 2)
        * (cos_phi[valid] ** m)
        * cos_alpha[valid]
        * cos_beta[valid]
        * cos_psi[valid]
        * cfg.receiver.filter_gain
        * concentrator_gain(cfg)
    )
    return float(cfg.leds.signal_amplitude_v * np.sum(gain))

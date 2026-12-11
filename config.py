"""Configuration loading for the gesture pick-and-place demo."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_args, get_origin, get_type_hints


@dataclass(frozen=True)
class CameraCfg:
    index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    flip_horizontal: bool = True
    model_path: str = "models/hand_landmarker.task"


@dataclass(frozen=True)
class GestureCfg:
    fist_hold_ms: int = 600
    palm_hold_ms: int = 250
    hand_lost_grace_ms: int = 300
    pinch_ratio: float = 0.32
    smoothing: float = 0.55
    sensitivity: float = 1.0


@dataclass(frozen=True)
class ArmCfg:
    base: tuple[float, float] = (0.12, 0.46)
    length_1: float = 0.50
    length_2: float = 0.40
    wrist_length: float = 0.12
    speed_deg_per_s: float = 90.0
    gripper_speed: float = 2.5
    home: tuple[float, float] = (0.55, 0.62)
    joint_1_limits: tuple[float, float] = (-0.5, 1.6)
    joint_2_limits: tuple[float, float] = (-2.6, 0.0)


@dataclass(frozen=True)
class WorldCfg:
    table_height: float = 0.15
    cube_start: tuple[float, float] = (0.45, 0.18)
    cube_size: float = 0.06
    bin_center: float = 0.86
    bin_half_width: float = 0.09
    bin_rim: float = 0.30
    gravity: float = 9.81
    workspace_x: tuple[float, float] = (0.30, 1.00)
    workspace_y: tuple[float, float] = (0.18, 0.62)


@dataclass(frozen=True)
class UICfg:
    window: str = "Gesture Pick and Place"
    panel_width: int = 640
    panel_height: int = 480
    show_landmarks: bool = True


@dataclass(frozen=True)
class Config:
    camera: CameraCfg = field(default_factory=CameraCfg)
    gesture: GestureCfg = field(default_factory=GestureCfg)
    arm: ArmCfg = field(default_factory=ArmCfg)
    world: WorldCfg = field(default_factory=WorldCfg)
    ui: UICfg = field(default_factory=UICfg)


_SECTIONS = {
    "camera": CameraCfg,
    "gesture": GestureCfg,
    "arm": ArmCfg,
    "world": WorldCfg,
    "ui": UICfg,
}


def _convert(kind, value, where):
    origin = get_origin(kind)
    if origin is tuple:
        args = get_args(kind)
        if not isinstance(value, (list, tuple)) or len(value) != len(args):
            raise ValueError(f"{where}: expected a list of {len(args)} numbers")
        return tuple(_convert(arg, item, where) for arg, item in zip(args, value))
    if kind is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{where}: expected true or false")
        return value
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{where}: expected an integer")
        return value
    if kind is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{where}: expected a number")
        return float(value)
    if kind is str:
        if not isinstance(value, str):
            raise ValueError(f"{where}: expected text")
        return value
    raise ValueError(f"{where}: unsupported type {kind}")


def load_config(path: str | Path = "config.toml") -> Config:
    """Load TOML overrides; a missing default config.toml just means defaults."""
    file = Path(path)
    if not file.is_file():
        if str(path) == "config.toml":
            return Config()
        raise FileNotFoundError(f"Config file not found: {file}")
    with file.open("rb") as handle:
        try:
            raw = tomllib.load(handle)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"config: invalid TOML in {file}: {exc}") from exc
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"config: unknown section(s): {', '.join(sorted(unknown))}")
    parsed = {}
    for name, cls in _SECTIONS.items():
        values = raw.get(name, {})
        if not isinstance(values, dict):
            raise ValueError(f"config [{name}]: expected a table")
        hints = get_type_hints(cls)
        extra = set(values) - set(hints)
        if extra:
            raise ValueError(f"config [{name}]: unknown key(s): {', '.join(sorted(extra))}")
        parsed[name] = cls(
            **{
                key: _convert(hints[key], value, f"config [{name}] {key}")
                for key, value in values.items()
            }
        )
    return Config(**parsed)

"""Configuration loading and validation utilities."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_CONFIG_PATH = Path("configs/config.yaml")


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load YAML configuration file into a dictionary."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def load_class_mapping(mapping_path: str | Path) -> Dict[str, int]:
    """Load class_name -> integer index mapping."""
    path = Path(mapping_path)
    if not path.exists():
        raise FileNotFoundError(f"Class mapping file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def invert_class_mapping(class_mapping: Dict[str, int]) -> Dict[int, str]:
    """Invert class_name -> id mapping to id -> class_name."""
    return {int(v): str(k) for k, v in class_mapping.items()}


def merge_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep copy of cfg with nested overrides applied."""
    merged = copy.deepcopy(cfg)
    for key, value in overrides.items():
        if value is None:
            continue
        parts = key.split(".")
        cursor = merged
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return merged

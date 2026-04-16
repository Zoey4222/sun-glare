"""Canonical public package for the SunGlare project."""

from .paths import (
    DEFAULT_DATA_FILES,
    data_dir,
    default_data_paths,
    output_dir,
    project_root,
)
from .solar import compute_glare_indicators, compute_sun_position
from .traffic import load_and_merge, load_red_light_with_weather

__all__ = [
    "DEFAULT_DATA_FILES",
    "compute_glare_indicators",
    "compute_sun_position",
    "data_dir",
    "default_data_paths",
    "load_and_merge",
    "load_red_light_with_weather",
    "output_dir",
    "project_root",
]

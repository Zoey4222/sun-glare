from __future__ import annotations

from pathlib import Path


DEFAULT_DATA_FILES = {
    "hourly_traffic": "hourly_details_df_for_1kbuffer_intersectioin_atr.csv",
    "daily_weather": "daily_weather.csv",
    "hourly_weather": "hourly_weather.csv",
    "intersections_geojson": "intersection_spatial_data_2024-09-16.geojson",
    "red_light_events": "red_light_2017-06-05_2025-07-29.csv",
}


def project_root(start: str | Path | None = None) -> Path:
    """Resolve the repository root from a notebook/script location.

    Works whether code is run from the repo root, from ``scripts/``, or from a
    notebook nested under ``scripts/sun_glare``.
    """
    current = Path(start).resolve() if start is not None else Path.cwd().resolve()
    for candidate in (current, *current.parents):
        if (candidate / "data").exists() and (candidate / "scripts").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing both data/ and scripts/")


def data_dir(start: str | Path | None = None) -> Path:
    return project_root(start) / "data"


def output_dir(name: str | None = None, start: str | Path | None = None) -> Path:
    base = project_root(start) / "outputs"
    path = base if not name else base / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_data_paths(start: str | Path | None = None) -> dict[str, Path]:
    base = data_dir(start)
    return {key: base / filename for key, filename in DEFAULT_DATA_FILES.items()}

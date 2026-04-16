from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"


def normalize_location_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).upper()
    text = text.replace("&", " ")
    text = re.sub(r"\s*@\s*", " @ ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_sample() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    geo_path = DATA_DIR / "intersection_spatial_data_2024-09-16.geojson"
    traffic_path = DATA_DIR / "hourly_details_df_for_1kbuffer_intersectioin_atr.csv"
    redlight_path = DATA_DIR / "red_light_2017-06-05_2025-07-29.csv"
    daily_weather_path = DATA_DIR / "daily_weather.csv"
    hourly_weather_path = DATA_DIR / "hourly_weather.csv"

    geo = gpd.read_file(geo_path).copy()
    geo["location_key"] = geo["location_full"].map(normalize_location_text)
    geo["Intersection_id"] = pd.to_numeric(geo["Intersection_id"], errors="coerce").astype("Int64")
    geo_lookup = geo.dropna(subset=["location_key", "Intersection_id"]).drop_duplicates("location_key")

    red = pd.read_csv(redlight_path, usecols=["Issue Date", "Street Name", "Intersecting Street", "Camera_Location", "Violation Description"])
    desc = red["Violation Description"].astype(str).str.upper()
    red = red[desc.str.contains("RED LIGHT", na=False)].copy()
    red["street_key"] = (
        red["Street Name"].fillna("").astype(str).str.strip()
        + " "
        + red["Intersecting Street"].fillna("").astype(str).str.strip()
    ).map(normalize_location_text)
    red["camera_key"] = red["Camera_Location"].map(normalize_location_text)
    red["location_key"] = red["street_key"]
    no_match = ~red["location_key"].isin(geo_lookup["location_key"])
    red.loc[no_match, "location_key"] = red.loc[no_match, "camera_key"]
    red = red[red["location_key"].isin(geo_lookup["location_key"])].copy()

    chosen_keys = red["location_key"].drop_duplicates().head(2).tolist()
    sample_geo = geo_lookup[geo_lookup["location_key"].isin(chosen_keys)].copy()
    sample_geo_full = geo[geo["Intersection_id"].isin(sample_geo["Intersection_id"])].copy()

    sample_red = red[red["location_key"].isin(chosen_keys)].copy()
    sample_red["Issue Date"] = pd.to_datetime(sample_red["Issue Date"], errors="coerce").dt.normalize()
    sample_red = sample_red.sort_values(["location_key", "Issue Date"]).head(150).copy()

    sample_intersection_ids = sample_geo_full["Intersection_id"].dropna().astype(int).unique().tolist()
    traffic = pd.read_csv(traffic_path)
    traffic["Date"] = pd.to_datetime(traffic["Date"], errors="coerce").dt.normalize()
    traffic["Intersection_id"] = pd.to_numeric(traffic["Intersection_id"], errors="coerce").astype("Int64")
    traffic = traffic[traffic["Intersection_id"].isin(sample_intersection_ids)].copy()
    chosen_dates = sorted(traffic["Date"].dropna().unique())[:2]
    sample_traffic = traffic[traffic["Date"].isin(chosen_dates)].copy()

    red_dates = pd.to_datetime(sample_red["Issue Date"], errors="coerce").dt.normalize().dropna().unique().tolist()
    all_dates = sorted(set(pd.to_datetime(chosen_dates).tolist()) | set(pd.to_datetime(red_dates).tolist()))

    daily_weather = pd.read_csv(daily_weather_path)
    daily_weather["time"] = pd.to_datetime(daily_weather["time"], errors="coerce", format="mixed").dt.normalize()
    sample_daily_weather = daily_weather[daily_weather["time"].isin(all_dates)].copy()

    hourly_weather = pd.read_csv(hourly_weather_path, skiprows=2)
    hourly_weather["time"] = pd.to_datetime(hourly_weather["time"], errors="coerce")
    sample_hourly_weather = hourly_weather[hourly_weather["time"].dt.normalize().isin(all_dates)].copy()

    sample_traffic.to_csv(SAMPLE_DIR / "hourly_details_df_for_1kbuffer_intersectioin_atr.csv", index=False)
    sample_daily_weather.to_csv(SAMPLE_DIR / "daily_weather.csv", index=False)
    with (SAMPLE_DIR / "hourly_weather.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("sample hourly weather subset\n")
        f.write("generated for public repo example\n")
        sample_hourly_weather.to_csv(f, index=False)
    sample_red.to_csv(SAMPLE_DIR / "red_light_2017-06-05_2025-07-29.csv", index=False)
    sample_geo_full.drop(columns=["location_key"], errors="ignore").to_file(
        SAMPLE_DIR / "intersection_spatial_data_2024-09-16.geojson",
        driver="GeoJSON",
    )

    summary = pd.DataFrame(
        [
            {"file": "hourly_details_df_for_1kbuffer_intersectioin_atr.csv", "rows": len(sample_traffic)},
            {"file": "daily_weather.csv", "rows": len(sample_daily_weather)},
            {"file": "hourly_weather.csv", "rows": len(sample_hourly_weather)},
            {"file": "red_light_2017-06-05_2025-07-29.csv", "rows": len(sample_red)},
            {"file": "intersection_spatial_data_2024-09-16.geojson", "rows": len(sample_geo_full)},
        ]
    )
    summary.to_csv(SAMPLE_DIR / "sample_manifest.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    build_sample()

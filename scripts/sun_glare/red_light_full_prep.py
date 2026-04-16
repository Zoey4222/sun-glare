from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from scripts.sun_glare.data_prep import (
    HOURLY_WEATHER_RENAME_MAP,
    WEATHER_RENAME_MAP,
    _parse_face_direction,
)


RED_LIGHT_USECOLS = [
    "Issue Date",
    "Violation Time",
    "Street Name",
    "Intersecting Street",
    "Camera_Location",
    "Violation Description",
]


def normalize_location_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).upper()
    text = text.replace("&", " ")
    text = re.sub(r"\s*@\s*", " @ ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_violation_hour(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().upper()
    match = re.fullmatch(r"(\d{1,2})(\d{2})([AP])", text)
    if not match:
        return np.nan
    hour = int(match.group(1))
    minute = int(match.group(2))
    meridiem = match.group(3)
    if minute < 0 or minute > 59:
        return np.nan
    if meridiem == "A":
        hour = 0 if hour == 12 else hour
    else:
        hour = 12 if hour == 12 else hour + 12
    if hour < 0 or hour > 23:
        return np.nan
    return float(hour)


def build_geo_lookup(geojson_path: str) -> pd.DataFrame:
    geo = gpd.read_file(geojson_path)
    geo["Street"] = geo.get("Street", geo.get("Street_Name"))
    geo = geo[
        [
            "Intersection_id",
            "location_full",
            "Street",
            "Street_Name",
            "Intersecting_Street",
            "Direction",
            "geometry",
        ]
    ].copy()
    geo["Intersection_id"] = pd.to_numeric(geo["Intersection_id"], errors="coerce").astype("Int64")
    geo["Latitude"] = geo.geometry.y
    geo["Longitude"] = geo.geometry.x
    geo["face_direction"] = geo["Direction"].map(_parse_face_direction)
    geo["location_key"] = geo["location_full"].map(normalize_location_text)
    geo = pd.DataFrame(geo.drop(columns=["geometry"]))
    geo = geo.dropna(subset=["location_key"]).drop_duplicates(subset=["location_key"], keep="first")
    return geo


def aggregate_red_light_to_hourly(
    red_light_csv: str,
    geojson_path: str,
    chunk_size: int = 250_000,
) -> pd.DataFrame:
    red_light_path = Path(red_light_csv)
    geo_lookup = build_geo_lookup(geojson_path)
    lookup = geo_lookup.set_index("location_key")

    aggregates: list[pd.DataFrame] = []

    for chunk in pd.read_csv(red_light_path, usecols=RED_LIGHT_USECOLS, chunksize=chunk_size):
        chunk = chunk.copy()
        if "Violation Description" in chunk.columns:
            desc = chunk["Violation Description"].astype(str).str.upper()
            chunk = chunk[desc.str.contains("RED LIGHT", na=False)]

        chunk["Date"] = pd.to_datetime(chunk["Issue Date"], errors="coerce").dt.normalize()
        chunk["Hour"] = chunk["Violation Time"].map(parse_violation_hour).astype("Int64")
        chunk["street_key"] = (
            chunk["Street Name"].fillna("").astype(str).str.strip()
            + " "
            + chunk["Intersecting Street"].fillna("").astype(str).str.strip()
        ).map(normalize_location_text)
        chunk["camera_key"] = chunk["Camera_Location"].map(normalize_location_text)
        chunk["location_key"] = chunk["street_key"]
        no_match_mask = ~chunk["location_key"].isin(lookup.index)
        chunk.loc[no_match_mask, "location_key"] = chunk.loc[no_match_mask, "camera_key"]
        chunk = chunk[chunk["location_key"].isin(lookup.index)].copy()
        if chunk.empty:
            continue

        matched = chunk.merge(
            geo_lookup[
                [
                    "location_key",
                    "Intersection_id",
                    "Direction",
                    "Street",
                    "Street_Name",
                    "Intersecting_Street",
                    "Latitude",
                    "Longitude",
                    "face_direction",
                ]
            ],
            on="location_key",
            how="left",
        )
        matched = matched.dropna(subset=["Date", "Hour", "Intersection_id"])
        hourly = (
            matched.groupby(
                [
                    "Intersection_id",
                    "Date",
                    "Hour",
                    "Direction",
                    "Street",
                    "Street_Name",
                    "Intersecting_Street",
                    "Latitude",
                    "Longitude",
                    "face_direction",
                ],
                dropna=False,
            )
            .size()
            .reset_index(name="Total_Violations")
        )
        aggregates.append(hourly)

    if not aggregates:
        return pd.DataFrame(
            columns=[
                "Intersection_id",
                "Date",
                "Hour",
                "Direction",
                "Street",
                "Street_Name",
                "Intersecting_Street",
                "Latitude",
                "Longitude",
                "face_direction",
                "Total_Violations",
            ]
        )

    combined = pd.concat(aggregates, ignore_index=True)
    combined = (
        combined.groupby(
            [
                "Intersection_id",
                "Date",
                "Hour",
                "Direction",
                "Street",
                "Street_Name",
                "Intersecting_Street",
                "Latitude",
                "Longitude",
                "face_direction",
            ],
            dropna=False,
        )["Total_Violations"]
        .sum()
        .reset_index()
    )
    return combined


def load_red_light_with_weather(
    red_light_csv: str,
    geojson_path: str,
    weather_csv: str,
    hourly_weather_csv: str | None = None,
    chunk_size: int = 250_000,
) -> pd.DataFrame:
    hourly_red = aggregate_red_light_to_hourly(
        red_light_csv=red_light_csv,
        geojson_path=geojson_path,
        chunk_size=chunk_size,
    )

    merged = hourly_red.copy()
    merged["Date"] = pd.to_datetime(merged["Date"], errors="coerce").dt.normalize()
    merged["Hour"] = pd.to_numeric(merged["Hour"], errors="coerce").astype("Int64")
    merged["DayType"] = merged["Date"].dt.dayofweek.map(
        lambda x: "Weekend" if pd.notna(x) and x >= 5 else "Weekday"
    )

    import holidays

    us_holidays = holidays.US()
    merged["is_us_holiday"] = merged["Date"].dt.date.isin(us_holidays).astype(int)
    merged["is_wknd_holi"] = (
        (merged["DayType"] == "Weekend") | (merged["is_us_holiday"] == 1)
    ).astype(int)

    daily_weather = pd.read_csv(weather_csv).rename(columns=WEATHER_RENAME_MAP)
    daily_weather["Date"] = pd.to_datetime(
        daily_weather["Date"], errors="coerce", format="mixed"
    ).dt.normalize()
    merged = merged.merge(daily_weather, on="Date", how="left")
    merged["is_clear_day"] = (
        pd.to_numeric(merged["wmo_code"], errors="coerce") <= 2
    ).fillna(False).astype(int)

    if hourly_weather_csv:
        hourly_weather = pd.read_csv(hourly_weather_csv, skiprows=2).rename(
            columns=HOURLY_WEATHER_RENAME_MAP
        )
        hourly_weather["weather_time"] = pd.to_datetime(
            hourly_weather["weather_time"], errors="coerce"
        )
        hourly_weather["Date"] = hourly_weather["weather_time"].dt.normalize()
        hourly_weather["Hour"] = hourly_weather["weather_time"].dt.hour.astype("Int64")
        merged = merged.merge(
            hourly_weather[
                [
                    "Date",
                    "Hour",
                    "temp_hourly",
                    "prec_hourly",
                    "rain_hourly",
                    "snow_hourly",
                    "wmo_code_hourly",
                ]
            ],
            on=["Date", "Hour"],
            how="left",
        )
        merged["is_clear_hour"] = (
            pd.to_numeric(merged["wmo_code_hourly"], errors="coerce") <= 2
        ).fillna(False).astype(int)
    else:
        merged["is_clear_hour"] = 0

    merged["Total_Traffic_Volume"] = np.nan
    return merged

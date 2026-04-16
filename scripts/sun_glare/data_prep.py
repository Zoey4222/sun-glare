from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import holidays
import pandas as pd


WEATHER_RENAME_MAP = {
    "time": "Date",
    "temperature_2m_mean (C)": "temp",
    "precipitation_sum (mm)": "prec",
    "rain_sum (mm)": "rain",
    "snowfall_sum (cm)": "snow",
    "weather_code (wmo code)": "wmo_code",
    "precipitation_hours (h)": "prec_h",
}

HOURLY_WEATHER_RENAME_MAP = {
    "time": "weather_time",
    "temperature_2m (°C)": "temp_hourly",
    "precipitation (mm)": "prec_hourly",
    "rain (mm)": "rain_hourly",
    "snowfall (cm)": "snow_hourly",
    "weather_code (wmo code)": "wmo_code_hourly",
}


def _parse_face_direction(direction: object) -> str | None:
    if pd.isna(direction):
        return None
    direction_text = str(direction).upper()
    if "NW/B" in direction_text:
        return "NW"
    # Align with the demo notebook's hard-coded examples, which reverse
    # the literal E/B and W/B labels from the geojson.
    if "E/B" in direction_text:
        return "W"
    if "W/B" in direction_text:
        return "E"
    if "N/B" in direction_text:
        return "N"
    if "S/B" in direction_text:
        return "S"
    return None


def load_and_merge(
    hourly_csv: str,
    geojson_path: str,
    weather_csv: str,
    hourly_weather_csv: str | None = None,
) -> pd.DataFrame:
    hourly_path = Path(hourly_csv)
    geo_path = Path(geojson_path)
    weather_path = Path(weather_csv)
    hourly_weather_path = Path(hourly_weather_csv) if hourly_weather_csv else None

    hourly = pd.read_csv(hourly_path)
    hourly["Date"] = pd.to_datetime(hourly["Date"], errors="coerce").dt.normalize()
    hourly["Intersection_id"] = pd.to_numeric(
        hourly["Intersection_id"], errors="coerce"
    ).astype("Int64")
    hourly["Hour"] = pd.to_numeric(hourly["Hour"], errors="coerce").astype("Int64")
    hourly["DayType"] = hourly["Date"].dt.dayofweek.map(
        lambda x: "Weekend" if pd.notna(x) and x >= 5 else "Weekday"
    )

    us_holidays = holidays.US()
    hourly["is_us_holiday"] = hourly["Date"].dt.date.isin(us_holidays).astype(int)
    hourly["is_wknd_holi"] = (
        (hourly["DayType"] == "Weekend") | (hourly["is_us_holiday"] == 1)
    ).astype(int)

    geo = gpd.read_file(geo_path)
    geo["Street"] = geo.get("Street", geo.get("Street_Name"))
    geo = geo[["Intersection_id", "Direction", "Street", "geometry"]].copy()
    geo["Intersection_id"] = pd.to_numeric(geo["Intersection_id"], errors="coerce").astype(
        "Int64"
    )
    geo["Latitude"] = geo.geometry.y
    geo["Longitude"] = geo.geometry.x
    geo["face_direction"] = geo["Direction"].map(_parse_face_direction)
    geo["glare_eligible"] = geo["face_direction"].isin(["E", "W"]).astype(int)
    geo["glare_partial"] = geo["face_direction"].eq("NW").astype(int)
    geo = pd.DataFrame(geo.drop(columns=["geometry"]))

    merged = hourly.merge(geo, on="Intersection_id", how="left")

    weather = pd.read_csv(weather_path).rename(columns=WEATHER_RENAME_MAP)
    weather["Date"] = pd.to_datetime(weather["Date"], errors="coerce", format="mixed").dt.normalize()
    merged = merged.merge(weather, on="Date", how="left")
    merged["is_clear_day"] = (pd.to_numeric(merged["wmo_code"], errors="coerce") <= 2).fillna(False).astype(int)

    if hourly_weather_path is not None and hourly_weather_path.exists():
        hourly_weather = pd.read_csv(hourly_weather_path, skiprows=2).rename(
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
        merged["is_clear_hour"] = pd.Series(0, index=merged.index, dtype="int64")

    return merged

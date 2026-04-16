from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from astral import Observer
from astral.sun import azimuth, elevation, sun
from datetime import timedelta


NYC_LAT = 40.7128
NYC_LON = -74.0060
NYC_TZ = ZoneInfo("America/New_York")
NYC_OBSERVER = Observer(latitude=NYC_LAT, longitude=NYC_LON)


def compute_sun_position(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["Date"] = pd.to_datetime(result["Date"], errors="coerce").dt.normalize()
    result["Hour"] = pd.to_numeric(result["Hour"], errors="coerce").astype("Int64")

    unique_dates = pd.Series(result["Date"].dropna().drop_duplicates()).sort_values()

    sun_rows = []
    for date_value in unique_dates:
        sun_times = sun(NYC_OBSERVER, date=date_value.date(), tzinfo=NYC_TZ)
        sun_rows.append(
            {
                "Date": date_value,
                "sunrise": pd.Timestamp(sun_times["sunrise"]),
                "sunset": pd.Timestamp(sun_times["sunset"]),
                "am_start": pd.Timestamp(sun_times["sunrise"]) + timedelta(hours=0.5),
                "am_end": pd.Timestamp(sun_times["sunrise"]) + timedelta(hours=1.5),
                "pm_start": pd.Timestamp(sun_times["sunset"]) - timedelta(hours=1.5),
                "pm_end": pd.Timestamp(sun_times["sunset"]) - timedelta(hours=0.5),
            }
        )
    sun_table = pd.DataFrame(sun_rows)
    result = result.merge(sun_table, on="Date", how="left")

    date_hour = (
        result[["Date", "Hour"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["Date", "Hour"])
        .copy()
    )
    date_hour["dt_mid"] = pd.to_datetime(
        date_hour["Date"].dt.strftime("%Y-%m-%d") + " " + date_hour["Hour"].astype(int).astype(str) + ":30"
    ).dt.tz_localize(NYC_TZ, nonexistent="shift_forward", ambiguous="NaT")
    date_hour = date_hour.dropna(subset=["dt_mid"])
    date_hour["sun_azimuth"] = [
        azimuth(NYC_OBSERVER, dt.to_pydatetime()) for dt in date_hour["dt_mid"]
    ]
    date_hour["sun_elevation"] = [
        elevation(NYC_OBSERVER, dt.to_pydatetime()) for dt in date_hour["dt_mid"]
    ]
    date_hour = date_hour.drop(columns=["dt_mid"])

    result = result.merge(date_hour, on=["Date", "Hour"], how="left")

    row_mid = pd.to_datetime(
        result["Date"].dt.strftime("%Y-%m-%d") + " " + result["Hour"].astype("Int64").astype(str) + ":30",
        errors="coerce",
    ).dt.tz_localize(NYC_TZ, nonexistent="shift_forward", ambiguous="NaT")
    result["is_daytime"] = (
        (row_mid >= result["sunrise"]) & (row_mid < result["sunset"])
    ).fillna(False).astype(int)

    return result


def compute_glare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    sun_azimuth = pd.to_numeric(result["sun_azimuth"], errors="coerce")
    sun_elevation = pd.to_numeric(result["sun_elevation"], errors="coerce")
    volume = pd.to_numeric(result["Total_Traffic_Volume"], errors="coerce")
    violations = pd.to_numeric(result["Total_Violations"], errors="coerce")
    face_direction = result["face_direction"].astype("string")
    row_start = pd.to_datetime(
        result["Date"].dt.strftime("%Y-%m-%d") + " " + result["Hour"].astype("Int64").astype(str) + ":00",
        errors="coerce",
    ).dt.tz_localize(NYC_TZ, nonexistent="shift_forward", ambiguous="NaT")
    row_end = row_start + pd.to_timedelta(1, unit="h")

    am_overlap = ((row_start < result["am_end"]) & (row_end > result["am_start"])).fillna(False)
    pm_overlap = ((row_start < result["pm_end"]) & (row_end > result["pm_start"])).fillna(False)

    window_east = (face_direction.eq("E") & am_overlap).fillna(False)
    window_west = (face_direction.eq("W") & pm_overlap).fillna(False)

    east_geom = (
        face_direction.eq("E")
        & sun_azimuth.between(32.3, 147.7, inclusive="both")
        & sun_elevation.between(5.6, 29.0, inclusive="both")
    ).fillna(False)
    west_geom = (
        face_direction.eq("W")
        & sun_azimuth.between(212.3, 327.7, inclusive="both")
        & sun_elevation.between(5.6, 29.0, inclusive="both")
    ).fillna(False)

    result["is_sun_glare"] = (window_east | window_west).astype(int)
    result["is_sun_glare_clear"] = (
        result["is_sun_glare"].eq(1) & result["is_clear_day"].eq(1)
    ).astype(int)
    result["is_sun_glare_clear_hourly"] = (
        result["is_sun_glare"].eq(1) & result["is_clear_hour"].eq(1)
    ).astype(int)
    result["is_sun_glare_e"] = window_east.astype(int)
    result["is_sun_glare_w"] = window_west.astype(int)
    result["is_sun_glare_geom"] = (east_geom | west_geom).astype(int)
    result["is_sun_glare_geom_clear"] = (
        result["is_sun_glare_geom"].eq(1) & result["is_clear_day"].eq(1)
    ).astype(int)
    result["is_sun_glare_geom_clear_hourly"] = (
        result["is_sun_glare_geom"].eq(1) & result["is_clear_hour"].eq(1)
    ).astype(int)
    result["is_sun_glare_geom_e"] = east_geom.astype(int)
    result["is_sun_glare_geom_w"] = west_geom.astype(int)
    result["violation_rate"] = np.where(
        volume > 0, violations / volume * 10000.0, np.nan
    )
    result["log_violations"] = np.log1p(violations.clip(lower=0))
    result["log_volume"] = np.log1p(volume.clip(lower=0))

    return result

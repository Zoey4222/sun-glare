# Data Notes

This repository ignores raw data files by default in `.gitignore`, but includes a small
illustrative subset under `data/sample/`.

## Source note

The traffic, red-light violation, and intersection geometry tables in this project are
intended to represent NYC OpenData-style sources.

The weather tables should be documented using their original weather provider and should
not be described as NYC OpenData unless that is actually the source used for your release.

## Public sample folder

`data/sample/` contains small example files with the same filenames expected by the code:

- `hourly_details_df_for_1kbuffer_intersectioin_atr.csv`
- `daily_weather.csv`
- `hourly_weather.csv`
- `intersection_spatial_data_2024-09-16.geojson`
- `red_light_2017-06-05_2025-07-29.csv`
- `sample_manifest.csv`

These samples are meant to help readers inspect schemas and test the pipeline shape.
They are not a full reproducibility release.

## Recommended public release approach

- keep only a small `data/sample/` folder if you can share a reproducible subset
- otherwise document how to obtain the raw source data externally
- do not commit private or licensed data without checking permissions first

## Expected data inputs used by the notebooks and scripts

- hourly traffic / violations inputs
- daily weather
- hourly weather
- intersection geometry / metadata
- red-light camera violation records

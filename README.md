# sun-glare-rlv

Analysis code for studying how sun glare and sky conditions relate to traffic violations, with a focus on red-light violations and hourly weather conditions.

## Research Use Note

This repository is currently shared to document the research workflow and code development process.
It is not yet being released for general reuse, modification, or redistribution.
If you would like to use parts of this project, please contact the author first.

## What this repo contains

- reusable data-processing and glare-calculation code under `src/sunglare/`
- notebook builders and legacy working scripts under `scripts/sun_glare/`
- curated public-facing notebooks under `notebooks/`
- project notes under `docs/`

## Recommended notebooks

The main public notebooks are:

1. `notebooks/01_main_sun_glare_analysis_tight.ipynb`
   Main tight-weather sun-glare analysis.
2. `notebooks/02_option_b_hourly_clear_control.ipynb`
   Main hourly clear-vs-not-clear glare design.
3. `notebooks/02b_option_b_hourly_clear_control_le95.ipynb`
   Outlier-filtered robustness check excluding `violation_rate > 95`.
4. `notebooks/02c_option_b_geometry_glare_le95.ipynb`
   Geometry-based glare robustness check.
5. `notebooks/03_full_red_light_clear_vs_notclear_tight.ipynb`
   Full red-light count analysis with tight weather criteria.

## Package entry points

Public-facing imports use the `sunglare` package:

```python
from sunglare.paths import data_dir, output_dir, project_root
from sunglare.solar import compute_glare_indicators, compute_sun_position
from sunglare.traffic import load_and_merge, load_red_light_with_weather
```

## Environment

Create the environment from:

```bash
conda env create -f environment.yml
conda activate sunglare
```

## Data

Raw data files are ignored by default in `.gitignore`.

See `data/README.md` for guidance on what data the notebooks expect and how to handle public vs private datasets.

## Repo layout

```text
README.md
environment.yml
data/
docs/
notebooks/
scripts/
src/
```

## Notes

- `scripts/sun_glare/` still contains internal builders and working variants.
- `notebooks/` is intended to be the cleaner public entry point for GitHub readers.
- generated outputs are ignored by default.

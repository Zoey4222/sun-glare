from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]


TRAFFIC_SETUP_TEMPLATE = """
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS
from scipy import stats

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

CURRENT_DIR = Path.cwd().resolve()
PROJECT_ROOT = None
for candidate in (CURRENT_DIR, *CURRENT_DIR.parents):
    if (candidate / "src" / "sunglare").exists():
        PROJECT_ROOT = candidate
        break
if PROJECT_ROOT is None:
    raise FileNotFoundError("Could not locate repo root containing src/sunglare")

for extra_path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from sunglare.paths import data_dir, output_dir, project_root
from sunglare.solar import compute_glare_indicators, compute_sun_position
from sunglare.traffic import load_and_merge

PROJECT_ROOT = project_root(PROJECT_ROOT)
DATA_DIR = data_dir(PROJECT_ROOT)
OUTPUT_DIR = {output_expr}
""".strip()


REDLIGHT_SETUP_TEMPLATE = """
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

CURRENT_DIR = Path.cwd().resolve()
PROJECT_ROOT = None
for candidate in (CURRENT_DIR, *CURRENT_DIR.parents):
    if (candidate / "src" / "sunglare").exists():
        PROJECT_ROOT = candidate
        break
if PROJECT_ROOT is None:
    raise FileNotFoundError("Could not locate repo root containing src/sunglare")

for extra_path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from sunglare.paths import data_dir, output_dir, project_root
from sunglare.solar import compute_glare_indicators, compute_sun_position
from sunglare.traffic import load_red_light_with_weather

PROJECT_ROOT = project_root(PROJECT_ROOT)
DATA_DIR = data_dir(PROJECT_ROOT)
OUTPUT_DIR = {output_expr}
""".strip()


NOTEBOOKS = {
    ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_analysis_tight_wmo_le1.ipynb": {
        "setup": TRAFFIC_SETUP_TEMPLATE.format(output_expr='output_dir(start=PROJECT_ROOT)'),
        "replacements": {
            'OUTPUT_DIR = PROJECT_ROOT / "outputs_tight_wmo_le1"\nOUTPUT_DIR.mkdir(exist_ok=True)': 'OUTPUT_DIR = output_dir("tight_wmo_le1", PROJECT_ROOT)',
        },
    },
    ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight.ipynb": {
        "setup": TRAFFIC_SETUP_TEMPLATE.format(output_expr='output_dir("option_b_tight", PROJECT_ROOT)'),
        "replacements": {},
    },
    ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight_violation_rate_le95.ipynb": {
        "setup": TRAFFIC_SETUP_TEMPLATE.format(output_expr='output_dir("option_b_tight", PROJECT_ROOT)'),
        "replacements": {
            'OUTPUT_DIR = PROJECT_ROOT / "outputs" / "option_b_tight_violation_rate_le95"\nOUTPUT_DIR.mkdir(parents=True, exist_ok=True)': 'OUTPUT_DIR = output_dir("option_b_tight_violation_rate_le95", PROJECT_ROOT)',
        },
    },
    ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight_violation_rate_le95_geom.ipynb": {
        "setup": TRAFFIC_SETUP_TEMPLATE.format(output_expr='output_dir("option_b_tight", PROJECT_ROOT)'),
        "replacements": {
            'OUTPUT_DIR = PROJECT_ROOT / "outputs" / "option_b_tight_violation_rate_le95"\nOUTPUT_DIR.mkdir(parents=True, exist_ok=True)': 'OUTPUT_DIR = output_dir("option_b_tight_violation_rate_le95", PROJECT_ROOT)',
            'OUTPUT_DIR = PROJECT_ROOT / "outputs" / "option_b_tight_violation_rate_le95_geom"\nOUTPUT_DIR.mkdir(parents=True, exist_ok=True)': 'OUTPUT_DIR = output_dir("option_b_tight_violation_rate_le95_geom", PROJECT_ROOT)',
        },
    },
    ROOT / "scripts" / "sun_glare" / "red_light_full_sun_glare_clear_vs_notclear_tight_wmo_le1.ipynb": {
        "setup": REDLIGHT_SETUP_TEMPLATE.format(output_expr='output_dir("red_light_full_clear_vs_notclear", PROJECT_ROOT)'),
        "replacements": {
            'OUTPUT_DIR = PROJECT_ROOT / "outputs" / "red_light_full_clear_vs_notclear_tight_wmo_le1"\nOUTPUT_DIR.mkdir(exist_ok=True, parents=True)': 'OUTPUT_DIR = output_dir("red_light_full_clear_vs_notclear_tight_wmo_le1", PROJECT_ROOT)',
        },
    },
}


def migrate_notebook(path: Path, setup_source: str, replacements: dict[str, str]) -> None:
    nb = nbformat.read(path.open("r", encoding="utf-8"), as_version=4)
    nb.cells[2].source = setup_source

    for cell in nb.cells:
        src = getattr(cell, "source", "")
        for old, new in replacements.items():
            if old in src:
                cell.source = cell.source.replace(old, new)

    nbformat.write(nb, path.open("w", encoding="utf-8"))


def main() -> None:
    for path, config in NOTEBOOKS.items():
        migrate_notebook(path, config["setup"], config["replacements"])
        print(f"Migrated {path}")


if __name__ == "__main__":
    main()

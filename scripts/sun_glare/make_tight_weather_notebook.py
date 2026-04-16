from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_analysis.ipynb"
TARGET = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_analysis_tight_wmo_le1.ipynb"


OVERRIDE_CELL = """
# Tight-weather variant: require WMO <= 1 instead of <= 2
OUTPUT_DIR = PROJECT_ROOT / "outputs_tight_wmo_le1"
OUTPUT_DIR.mkdir(exist_ok=True)
print(f"Using separate output folder: {OUTPUT_DIR}")

df["is_clear_day"] = (pd.to_numeric(df["wmo_code"], errors="coerce") <= 1).fillna(False).astype(int)
if "wmo_code_hourly" in df.columns:
    df["is_clear_hour"] = (pd.to_numeric(df["wmo_code_hourly"], errors="coerce") <= 1).fillna(False).astype(int)
df = compute_glare_indicators(df)

df_ew = df[
    df["face_direction"].isin(["E", "W"])
    & df["Hour"].notna()
    & df["Intersection_id"].notna()
].copy()
df_ew["Hour"] = df_ew["Hour"].astype(int)
df_ew["Intersection_id"] = df_ew["Intersection_id"].astype(int)
print("Applied tight weather threshold: WMO <= 1")
print(df_ew[["is_clear_day", "is_clear_hour", "is_sun_glare_clear", "is_sun_glare_clear_hourly"]].describe())
""".strip()


def main() -> None:
    nb = nbformat.read(SOURCE, as_version=4)

    insert_at = None
    for idx, cell in enumerate(nb.cells):
        src = getattr(cell, "source", "")
        if 'print(f"Unique intersections:' in src or "print(f\"Unique intersections:" in src:
            insert_at = idx + 1
            break

    if insert_at is None:
        raise RuntimeError("Could not find insertion point in source notebook")

    nb.cells.insert(insert_at, nbformat.v4.new_markdown_cell("## Tight Weather Override"))
    nb.cells.insert(insert_at + 1, nbformat.v4.new_code_cell(OVERRIDE_CELL))

    nbformat.write(nb, TARGET)
    print(f"Wrote {TARGET}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight_violation_rate_le95.ipynb"
TARGET = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight_violation_rate_le95_geom.ipynb"


TITLE = """
# Sun Glare and Red-Light Violations — Option B (Tight Test, violation_rate <= 95, geometry glare)

**Geometry-based outlier-filtered version of Option B Tight** — removes rows with
`violation_rate > 95` and defines the glare-potential sample using
`is_sun_glare_geom == 1` instead of the sunrise/sunset time-window rule.
""".strip()


OVERRIDE_MD = """
## Geometry Sample Override

This variant uses the geometry-based glare indicator (`is_sun_glare_geom`) to define
the glare-potential sample, while keeping the same `violation_rate <= 95` filter.
""".strip()


OVERRIDE_CODE = """
# Geometry-based variant: use is_sun_glare_geom instead of is_sun_glare
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "option_b_tight_violation_rate_le95_geom"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df_tight = df_ew[df_ew["is_sun_glare_geom"] == 1].copy()

df_tight["actual_glare"] = df_tight["is_clear_hour"].astype(int)
df_tight["Glare"] = df_tight["is_clear_hour"].map(
    {1: "Clear hour (glare)", 0: "Cloudy hour (no glare)"}
)

print("Applied geometry-based glare sample: is_sun_glare_geom == 1")
print(f"Glare-potential rows: {len(df_tight):,}")
print(f"  actual_glare=1 (clear hour): {df_tight['actual_glare'].sum():,}")
print(f"  actual_glare=0 (cloudy hour): {(df_tight['actual_glare'] == 0).sum():,}")

agree = (df_tight["is_clear_day"] == df_tight["is_clear_hour"]).sum()
total = len(df_tight)
disagree = total - agree
print(f"\\nDiagnostic — daily vs. hourly clear flag:")
print(f"  Agree   : {agree:,} ({agree/total*100:.1f}%)")
print(f"  Disagree: {disagree:,} ({disagree/total*100:.1f}%)")
print("\\nCross-tab (rows=is_clear_day, cols=is_clear_hour):")
display(pd.crosstab(df_tight["is_clear_day"], df_tight["is_clear_hour"],
                    rownames=["is_clear_day"], colnames=["is_clear_hour"]))

print("\\nRows per direction:")
print(df_tight.groupby(["face_direction", "actual_glare"]).size().rename("n"))
""".strip()


def main() -> None:
    nb = nbformat.read(SOURCE, as_version=4)

    nb.cells[0].source = TITLE

    filtered = []
    skip_next = False
    for cell in nb.cells:
        if skip_next:
            skip_next = False
            continue
        src = getattr(cell, "source", "")
        if src.startswith("## Section 2: Build tight sample & compare with Option B sample"):
            skip_next = True
            continue
        if 'df_tight = df_ew[df_ew["is_sun_glare"] == 1].copy()' in src:
            continue
        filtered.append(cell)
    nb.cells = filtered

    insert_at = None
    for idx, cell in enumerate(nb.cells):
        src = getattr(cell, "source", "")
        if src.startswith("## Section 2b: Diagnostic - daily flagged glare hours under time-window vs geometry rules"):
            insert_at = idx
            break

    if insert_at is None:
        raise RuntimeError("Could not find insertion point before Section 2b")

    nb.cells.insert(insert_at, nbformat.v4.new_markdown_cell(OVERRIDE_MD))
    nb.cells.insert(insert_at + 1, nbformat.v4.new_code_cell(OVERRIDE_CODE))

    nbformat.write(nb, TARGET)
    print(f"Wrote {TARGET}")


if __name__ == "__main__":
    main()

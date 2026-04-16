from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight.ipynb"
TARGET = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight_violation_rate_le95.ipynb"


TITLE = """
# Sun Glare and Red-Light Violations — Option B (Tight Test, violation_rate <= 95)

**Outlier-filtered version of Option B Tight** — removes rows with `violation_rate > 95`
before building the glare-potential sample, so all summaries, plots, and models use
the trimmed dataset.
""".strip()


OVERRIDE_CELL = """
# Outlier-filtered variant: remove examples with violation_rate > 95
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "option_b_tight_violation_rate_le95"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

initial_rows = len(df_ew)
initial_nonnull = df_ew["violation_rate"].notna().sum()
removed_rows = (df_ew["violation_rate"] > 95).fillna(False).sum()
df_ew = df_ew[(df_ew["violation_rate"].isna()) | (df_ew["violation_rate"] <= 95)].copy()

print("Applied outlier filter: kept rows with violation_rate <= 95 (or missing)")
print(f"Rows before filter: {initial_rows:,}")
print(f"Rows with non-null violation_rate before filter: {initial_nonnull:,}")
print(f"Rows removed (violation_rate > 95): {removed_rows:,}")
print(f"Rows after filter: {len(df_ew):,}")
""".strip()


def main() -> None:
    nb = nbformat.read(SOURCE, as_version=4)

    nb.cells[0].source = TITLE

    insert_at = None
    for idx, cell in enumerate(nb.cells):
        src = getattr(cell, "source", "")
        if 'print(f"Unique intersections:' in src or "print(f\"Unique intersections:" in src:
            insert_at = idx + 1
            break

    if insert_at is None:
        raise RuntimeError("Could not find insertion point after the main load/prep cell")

    nb.cells.insert(insert_at, nbformat.v4.new_markdown_cell("## Outlier Filter"))
    nb.cells.insert(insert_at + 1, nbformat.v4.new_code_cell(OVERRIDE_CELL))

    nbformat.write(nb, TARGET)
    print(f"Wrote {TARGET}")


if __name__ == "__main__":
    main()

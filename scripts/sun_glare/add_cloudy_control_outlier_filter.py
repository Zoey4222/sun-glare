from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight_cloudy_control.ipynb"


SECTION_MD = "## Outlier Filter"


SECTION_CODE = """
# Outlier-filtered variant: remove examples with violation_rate > 95
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "option_b_tight_cloudy_control_violation_rate_le95"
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
    nb = nbformat.read(TARGET, as_version=4)

    filtered = []
    skip_next = False
    for cell in nb.cells:
        if skip_next:
            skip_next = False
            continue
        src = getattr(cell, "source", "")
        if src.strip() == SECTION_MD:
            skip_next = True
            continue
        if 'option_b_tight_cloudy_control_violation_rate_le95' in src:
            continue
        filtered.append(cell)
    nb.cells = filtered

    insert_at = None
    for idx, cell in enumerate(nb.cells):
        src = getattr(cell, "source", "")
        if src.startswith("## Section 2: Build tight sample with cloudy-hour-only controls"):
            insert_at = idx
            break

    if insert_at is None:
        raise RuntimeError("Could not find insertion point before Section 2")

    nb.cells.insert(insert_at, nbformat.v4.new_markdown_cell(SECTION_MD))
    nb.cells.insert(insert_at + 1, nbformat.v4.new_code_cell(SECTION_CODE))

    nbformat.write(nb, TARGET)
    print(f"Updated {TARGET}")


if __name__ == "__main__":
    main()

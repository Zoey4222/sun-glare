from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight_violation_rate_le95.ipynb"


SECTION_MD = """
## Section 2b: Diagnostic - daily flagged glare hours under time-window vs geometry rules

Quick diagnostic comparing how many hourly observations are flagged per day under:
- `is_sun_glare`: the sunrise/sunset time-window rule
- `is_sun_glare_geom`: the azimuth/elevation geometry rule

This helps check whether the implied glare duration is behaving consistently across days and whether the time-window rule is materially broader or narrower than the geometry-based rule.
""".strip()


SECTION_CODE = """
daily_glare_flags = (
    df_ew.groupby(["Date", "face_direction"])[["is_sun_glare", "is_sun_glare_geom"]]
    .sum()
    .reset_index()
    .rename(
        columns={
            "is_sun_glare": "flagged_hours_time_window",
            "is_sun_glare_geom": "flagged_hours_geometry",
        }
    )
)

daily_glare_flags["gap_time_minus_geom"] = (
    daily_glare_flags["flagged_hours_time_window"]
    - daily_glare_flags["flagged_hours_geometry"]
)

print("Summary of daily flagged glare hours by rule:")
display(
    daily_glare_flags.groupby("face_direction")[
        ["flagged_hours_time_window", "flagged_hours_geometry", "gap_time_minus_geom"]
    ].describe()
)

direction_summary = (
    daily_glare_flags.groupby("face_direction")
    .agg(
        days=("Date", "nunique"),
        avg_time_window=("flagged_hours_time_window", "mean"),
        avg_geometry=("flagged_hours_geometry", "mean"),
        median_time_window=("flagged_hours_time_window", "median"),
        median_geometry=("flagged_hours_geometry", "median"),
        share_same=("gap_time_minus_geom", lambda s: (s == 0).mean()),
        share_time_gt_geom=("gap_time_minus_geom", lambda s: (s > 0).mean()),
        share_time_lt_geom=("gap_time_minus_geom", lambda s: (s < 0).mean()),
    )
    .reset_index()
)
display(direction_summary)

display(daily_glare_flags.head(20))

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, direction, title in zip(
    axes,
    ["E", "W"],
    ["East-bound", "West-bound"],
):
    sub = daily_glare_flags[daily_glare_flags["face_direction"] == direction].copy()
    plot_df = (
        sub[["flagged_hours_time_window", "flagged_hours_geometry"]]
        .melt(var_name="rule", value_name="flagged_hours")
    )
    sns.histplot(
        data=plot_df,
        x="flagged_hours",
        hue="rule",
        multiple="dodge",
        shrink=0.8,
        discrete=True,
        ax=ax,
    )
    ax.set_title(f"{title}: flagged glare hours per day")
    ax.set_xlabel("Flagged hours per day")
    ax.set_ylabel("Number of days")

plt.suptitle("Daily glare-hour counts: time-window vs geometry flags", y=1.02)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "tight_fig_glare_flag_duration_diagnostic.png",
    dpi=150,
    bbox_inches="tight",
)
plt.show()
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
        if src.startswith("## Section 2b: Diagnostic - daily flagged glare hours under time-window vs geometry rules"):
            skip_next = True
            continue
        if "tight_fig_glare_flag_duration_diagnostic.png" in src:
            continue
        filtered.append(cell)
    nb.cells = filtered

    insert_at = None
    for idx, cell in enumerate(nb.cells):
        if getattr(cell, "source", "").startswith("## Section 3: Summary statistics"):
            insert_at = idx
            break

    if insert_at is None:
        raise RuntimeError("Could not find insertion point before Section 3")

    nb.cells.insert(insert_at, nbformat.v4.new_markdown_cell(SECTION_MD))
    nb.cells.insert(insert_at + 1, nbformat.v4.new_code_cell(SECTION_CODE))

    nbformat.write(nb, TARGET)
    print(f"Updated {TARGET}")


if __name__ == "__main__":
    main()

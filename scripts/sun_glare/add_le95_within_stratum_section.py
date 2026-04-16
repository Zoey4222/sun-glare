from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight_violation_rate_le95.ipynb"


SECTION_MD = """
## Section 7b: Within-stratum glare vs. non-glare comparisons

Compares `actual_glare == 1` vs. `actual_glare == 0` within the same
`Street`, `Hour`, and `face_direction` stratum, then averages those
within-stratum differences. This is a model-aligned descriptive check:
it reduces composition effects that can hide the adjusted regression pattern.
""".strip()


SECTION_CODE = """
def build_within_stratum_differences(data: pd.DataFrame) -> pd.DataFrame:
    sub = data[
        data["violation_rate"].notna()
        & data["Street"].notna()
        & data["Hour"].notna()
        & data["face_direction"].notna()
    ].copy()

    stratum_stats = (
        sub.groupby(["Street", "Hour", "face_direction", "actual_glare"])
        .agg(
            mean_violation_rate=("violation_rate", "mean"),
            n=("violation_rate", "size"),
        )
        .reset_index()
    )

    glare = stratum_stats[stratum_stats["actual_glare"] == 1].rename(
        columns={
            "mean_violation_rate": "mean_glare",
            "n": "n_glare",
        }
    )
    nonglare = stratum_stats[stratum_stats["actual_glare"] == 0].rename(
        columns={
            "mean_violation_rate": "mean_nonglare",
            "n": "n_nonglare",
        }
    )

    paired = glare.merge(
        nonglare,
        on=["Street", "Hour", "face_direction"],
        how="inner",
    )
    paired["diff_glare_minus_nonglare"] = (
        paired["mean_glare"] - paired["mean_nonglare"]
    )
    paired["pair_weight"] = paired["n_glare"] + paired["n_nonglare"]
    return paired.sort_values(["face_direction", "Hour", "Street"]).reset_index(drop=True)


within_strata = build_within_stratum_differences(df_tight)
print(f"Matched Street x Hour x direction strata: {len(within_strata):,}")
print(f"Mean within-stratum difference: {within_strata['diff_glare_minus_nonglare'].mean():.4f}")
print(
    "Weighted mean within-stratum difference: "
    f"{np.average(within_strata['diff_glare_minus_nonglare'], weights=within_strata['pair_weight']):.4f}"
)

direction_summary = (
    within_strata.groupby("face_direction")
    .apply(
        lambda g: pd.Series(
            {
                "matched_strata": len(g),
                "avg_diff": g["diff_glare_minus_nonglare"].mean(),
                "weighted_avg_diff": np.average(
                    g["diff_glare_minus_nonglare"],
                    weights=g["pair_weight"],
                ),
                "median_diff": g["diff_glare_minus_nonglare"].median(),
            }
        )
    )
    .reset_index()
)
display(direction_summary)
display(within_strata.head(20))

hour_summary = (
    within_strata.groupby(["face_direction", "Hour"])
    .apply(
        lambda g: pd.Series(
            {
                "matched_strata": len(g),
                "avg_diff": g["diff_glare_minus_nonglare"].mean(),
                "weighted_avg_diff": np.average(
                    g["diff_glare_minus_nonglare"],
                    weights=g["pair_weight"],
                ),
            }
        )
    )
    .reset_index()
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, direction, title in zip(
    axes,
    ["E", "W"],
    ["East-bound", "West-bound"],
):
    sub = hour_summary[hour_summary["face_direction"] == direction].copy()
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.plot(
        sub["Hour"],
        sub["avg_diff"],
        color="darkorange",
        marker="o",
        linewidth=2,
        label="Unweighted avg diff",
    )
    ax.plot(
        sub["Hour"],
        sub["weighted_avg_diff"],
        color="teal",
        marker="s",
        linewidth=2,
        label="Weighted avg diff",
    )
    ax.set_title(f"{title}: within-stratum glare effect")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Glare - Non-glare violation rate")
    ax.legend()

plt.suptitle("Within Street x Hour comparisons in glare-potential sample", y=1.02)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "tight_fig_within_stratum_glare_vs_nonglare.png",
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
        if src.startswith("## Section 7b: Within-stratum glare vs. non-glare comparisons"):
            skip_next = True
            continue
        if "tight_fig_within_stratum_glare_vs_nonglare.png" in src:
            continue
        filtered.append(cell)
    nb.cells = filtered

    insert_at = None
    for idx, cell in enumerate(nb.cells):
        if getattr(cell, "source", "").startswith("## Section 8: Count models"):
            insert_at = idx
            break

    if insert_at is None:
        raise RuntimeError("Could not find insertion point before Section 8")

    nb.cells.insert(insert_at, nbformat.v4.new_markdown_cell(SECTION_MD))
    nb.cells.insert(insert_at + 1, nbformat.v4.new_code_cell(SECTION_CODE))

    nbformat.write(nb, TARGET)
    print(f"Updated {TARGET}")


if __name__ == "__main__":
    main()

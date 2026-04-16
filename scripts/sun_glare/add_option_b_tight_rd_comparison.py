from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight.ipynb"


MARKDOWN_CELL = """
## Section 8b: Visualization - clear vs. not-clear days around sunrise and sunset

Comparison version of the RD-style figure from the main tight-weather notebook.
Uses 15-minute bins within +/- 120 minutes of sunrise (east-bound) and sunset
(west-bound), split by daily sky condition (`is_clear_day`).
""".strip()


CODE_CELL = """
def plot_clear_day_event_comparison(
    data: pd.DataFrame,
    direction: str,
    event: str,
    ax: plt.Axes,
) -> pd.DataFrame:
    sub = data[data["face_direction"] == direction].copy()
    event_col = "sunrise" if event == "sunrise" else "sunset"
    event_minutes = sub[event_col].dt.hour * 60 + sub[event_col].dt.minute
    sub["minutes_from_event"] = (sub["Hour"] * 60 + 30) - event_minutes
    rd_data = sub[sub["minutes_from_event"].between(-120, 120)].copy()

    bins = np.arange(-120, 121 + 15, 15)
    labels = [int((left + right) / 2) for left, right in zip(bins[:-1], bins[1:])]
    rd_data["minute_bin"] = pd.cut(
        rd_data["minutes_from_event"],
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=False,
    )

    plot_df = (
        rd_data.groupby(["minute_bin", "is_clear_day"], observed=False)["violation_rate"]
        .mean()
        .reset_index()
    )
    plot_df["minute_bin"] = pd.to_numeric(plot_df["minute_bin"], errors="coerce")
    plot_df["Sky"] = plot_df["is_clear_day"].map({1: "Clear day", 0: "Not clear day"})

    sns.lineplot(
        data=plot_df,
        x="minute_bin",
        y="violation_rate",
        hue="Sky",
        marker="o",
        linewidth=2,
        palette={"Clear day": "crimson", "Not clear day": "steelblue"},
        ax=ax,
    )
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title(f"{direction}-bound around {event.title()}")
    ax.set_xlabel(f"Minutes from {event.title()}")
    ax.set_ylabel("Avg Violation Rate (per 10k vehicles)")
    ax.legend(title="")
    return plot_df


fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
plot_clear_day_event_comparison(df_ew, "E", "sunrise", axes[0])
plot_clear_day_event_comparison(df_ew, "W", "sunset", axes[1])
plt.suptitle("Clear vs. Not-Clear Days Around Sunrise and Sunset", y=1.02)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "tight_fig_rd_clear_vs_notclear_day_comparison.png",
    dpi=150,
    bbox_inches="tight",
)
plt.show()
""".strip()


def main() -> None:
    nb = nbformat.read(TARGET, as_version=4)

    filtered_cells = []
    skip_next = False
    for cell in nb.cells:
        if skip_next:
            skip_next = False
            continue
        src = getattr(cell, "source", "")
        if "tight_fig_rd_clear_vs_notclear_day_comparison.png" in src:
            continue
        if "## Section 8b: Visualization - clear vs. not-clear days around sunrise and sunset" in src:
            skip_next = True
            continue
        filtered_cells.append(cell)
    nb.cells = filtered_cells

    insert_at = None
    for idx, cell in enumerate(nb.cells):
        if "## Section 9: Panel OLS with intersection fixed effects" in getattr(cell, "source", ""):
            insert_at = idx
            break

    if insert_at is None:
        raise RuntimeError("Could not find Section 9 insertion point in target notebook")

    nb.cells.insert(insert_at, nbformat.v4.new_markdown_cell(MARKDOWN_CELL))
    nb.cells.insert(insert_at + 1, nbformat.v4.new_code_cell(CODE_CELL))

    nbformat.write(nb, TARGET)
    print(f"Updated {TARGET}")


if __name__ == "__main__":
    main()

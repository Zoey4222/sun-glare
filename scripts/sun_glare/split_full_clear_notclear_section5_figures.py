from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "scripts" / "sun_glare" / "red_light_full_sun_glare_clear_vs_notclear_tight_wmo_le1.ipynb"


NEW_CODE = """
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, direction, title in zip(
    axes,
    ["E", "W"],
    ["East-bound", "West-bound"],
):
    sub = df_ew[(df_ew["face_direction"] == direction) & (df_ew["is_sun_glare"] == 1)].copy()
    daily_clear = sub[sub["is_clear_day"] == 1].groupby("Hour")["Total_Violations"].mean().reset_index()
    daily_not_clear = sub[sub["is_clear_day"] == 0].groupby("Hour")["Total_Violations"].mean().reset_index()

    ax.plot(daily_clear["Hour"], daily_clear["Total_Violations"], label="Daily clear glare", marker="o")
    ax.plot(daily_not_clear["Hour"], daily_not_clear["Total_Violations"], label="Daily not-clear glare", marker="s")
    ax.set_title(title)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average RLV count")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig2a_daily_clear_vs_notclear_within_glare_hours.png", dpi=150, bbox_inches="tight")
plt.show()


fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, direction, title in zip(
    axes,
    ["E", "W"],
    ["East-bound", "West-bound"],
):
    sub = df_ew[(df_ew["face_direction"] == direction) & (df_ew["is_sun_glare"] == 1)].copy()
    hourly_clear = sub[sub["is_clear_hour"] == 1].groupby("Hour")["Total_Violations"].mean().reset_index()
    hourly_not_clear = sub[sub["is_clear_hour"] == 0].groupby("Hour")["Total_Violations"].mean().reset_index()

    ax.plot(hourly_clear["Hour"], hourly_clear["Total_Violations"], label="Hourly clear glare", marker="^")
    ax.plot(hourly_not_clear["Hour"], hourly_not_clear["Total_Violations"], label="Hourly not-clear glare", marker="d")
    ax.set_title(title)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average RLV count")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fig2b_hourly_clear_vs_notclear_within_glare_hours.png", dpi=150, bbox_inches="tight")
plt.show()
""".strip()


def main() -> None:
    nb = nbformat.read(TARGET, as_version=4)
    cell = nb.cells[14]
    cell.source = NEW_CODE
    nbformat.write(nb, TARGET)
    print(f"Updated {TARGET}")


if __name__ == "__main__":
    main()

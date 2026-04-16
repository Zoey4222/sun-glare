from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight.ipynb"
TARGET = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight_cloudy_control.ipynb"


TITLE = """
# Sun Glare and Red-Light Violations — Option B (Tight Test, Cloudy-Hour Controls Only)

Variant of Option B Tight that uses only hourly `wmo_code_hourly == 3` cloudy/overcast
hours as the control group. Rain, snow, fog, and other non-clear non-cloudy weather
hours are excluded from the treated-vs-control comparison sample.
""".strip()


SECTION2_MD = """
## Section 2: Build tight sample with cloudy-hour-only controls

- **Sample**: `is_sun_glare == 1` (glare-potential hours, weather-independent)
- **Treatment**: `is_clear_hour == 1` — hourly WMO code indicates clear / mainly clear / partly cloudy during the glare hour
- **Control**: `wmo_code_hourly == 3` — hourly sky condition is cloudy / overcast during the same glare-potential hour
- **Excluded from sample**: rain, snow, fog, thunderstorms, and other hourly WMO codes outside the clear and cloudy groups

This keeps the comparison focused on clear-vs-cloudy sky conditions only, instead of pooling all non-clear weather into the control group.
""".strip()


SECTION2_CODE = """
wmo_hourly_num = pd.to_numeric(df_ew["wmo_code_hourly"], errors="coerce")
clear_hour_mask = df_ew["is_clear_hour"].eq(1)
cloudy_hour_mask = wmo_hourly_num.eq(3)

df_tight = df_ew[
    df_ew["is_sun_glare"].eq(1)
    & (clear_hour_mask | cloudy_hour_mask)
].copy()

df_tight["actual_glare"] = df_tight["is_clear_hour"].astype(int)
df_tight["Glare"] = df_tight["actual_glare"].map(
    {1: "Clear hour (glare)", 0: "Cloudy hour only (control)"}
)

print(f"Glare-potential rows kept: {len(df_tight):,}")
print(f"  actual_glare=1 (clear hour): {df_tight['actual_glare'].sum():,}")
print(f"  actual_glare=0 (cloudy hour only): {(df_tight['actual_glare'] == 0).sum():,}")

excluded_weather_rows = df_ew[
    df_ew["is_sun_glare"].eq(1)
    & ~(clear_hour_mask | cloudy_hour_mask)
]
print(f"Excluded glare-potential rows with other hourly weather codes: {len(excluded_weather_rows):,}")
print("\\nHourly WMO codes kept in analysis sample:")
print(pd.to_numeric(df_tight["wmo_code_hourly"], errors="coerce").value_counts(dropna=False).sort_index())

print("\\nCross-tab (rows=is_clear_hour, cols=actual_glare):")
display(pd.crosstab(df_tight["is_clear_hour"], df_tight["actual_glare"]))

print("\\nRows per direction:")
print(df_tight.groupby(["face_direction", "actual_glare"]).size().rename("n"))
""".strip()


SECTION7_MD = """
## Section 7: OLS regression

Treatment: `actual_glare` (= clear hour within glare-potential hours).
Control group: cloudy-only hours with hourly `wmo_code_hourly == 3`.
Rain, snow, fog, and other non-clear hourly weather states are excluded from the estimation sample.
`prec_hourly` is kept as an extra control, although the restricted sample should already reduce precipitation-driven comparisons.
""".strip()


SECTION8_MD = """
## Section 8: Count models (Poisson and Negative Binomial)

Traffic volume as offset. Control group is restricted to cloudy-only hours (`wmo_code_hourly == 3`), excluding rain/snow and other non-clear hourly weather codes.
""".strip()


SECTION8B_MD = """
## Section 8b: Improved count models

Improved specification of the count models for the cloudy-hour-control version of Option B Tight.
Adds fixed effects for direction and hour, and allows the `actual_glare`
effect to differ between east- and west-bound approaches.
IRRs (`exp(coef)`) are reported for easier interpretation.
""".strip()


def main() -> None:
    nb = nbformat.read(SOURCE, as_version=4)

    nb.cells[0].source = TITLE

    replacements = {
        5: SECTION2_MD,
        6: SECTION2_CODE,
        19: SECTION7_MD,
        21: SECTION8_MD,
        23: SECTION8B_MD,
    }
    for idx, new_source in replacements.items():
        if idx < len(nb.cells):
            nb.cells[idx].source = new_source

    for cell in nb.cells:
        src = getattr(cell, "source", "")
        if 'OUTPUT_DIR = PROJECT_ROOT / "outputs" / "option_b_tight"' in src:
            cell.source = src.replace(
                'OUTPUT_DIR = PROJECT_ROOT / "outputs" / "option_b_tight"',
                'OUTPUT_DIR = PROJECT_ROOT / "outputs" / "option_b_tight_cloudy_control"',
                1,
            )
            break

    nbformat.write(nb, TARGET)
    print(f"Wrote {TARGET}")


if __name__ == "__main__":
    main()

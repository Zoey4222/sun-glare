from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = ROOT / "scripts" / "sun_glare" / "red_light_full_sun_glare_analysis.ipynb"


def markdown_cell(text: str):
    return nbf.v4.new_markdown_cell(text)


def code_cell(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip() + "\n")


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        markdown_cell("# Full Red-Light Violations Sun Glare Analysis"),
        markdown_cell("## Section 0: Setup"),
        code_cell(
            """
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

            PROJECT_ROOT = Path.cwd().resolve().parents[1]
            DATA_DIR = PROJECT_ROOT / "data"
            OUTPUT_DIR = PROJECT_ROOT / "outputs" / "red_light_full"
            OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

            import sys
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))

            from scripts.sun_glare.glare_indicators import compute_glare_indicators, compute_sun_position
            from scripts.sun_glare.red_light_full_prep import load_red_light_with_weather
            """
        ),
        markdown_cell("## Section 1: Load, match, and aggregate violations"),
        code_cell(
            """
            df = load_red_light_with_weather(
                red_light_csv=str(DATA_DIR / "red_light_2017-06-05_2025-07-29.csv"),
                geojson_path=str(DATA_DIR / "intersection_spatial_data_2024-09-16.geojson"),
                weather_csv=str(DATA_DIR / "daily_weather.csv"),
                hourly_weather_csv=str(DATA_DIR / "hourly_weather.csv"),
                chunk_size=200000,
            )
            df = compute_sun_position(df)
            df = compute_glare_indicators(df)

            df_ew = df[df["face_direction"].isin(["E", "W"])].copy()
            df_ew["Hour"] = df_ew["Hour"].astype(int)
            df_ew["Intersection_id"] = df_ew["Intersection_id"].astype(int)
            print(f"Matched hourly rows: {len(df_ew):,}")
            print(f"Unique intersections: {df_ew['Intersection_id'].nunique():,}")
            print(f"Unique streets: {df_ew['Street'].nunique():,}")
            print(df_ew[["Total_Violations", "is_sun_glare", "is_sun_glare_clear", "is_sun_glare_clear_hourly"]].describe())
            """
        ),
        markdown_cell("## Section 2: Matching coverage"),
        code_cell(
            """
            coverage = (
                df_ew.groupby(["Street", "face_direction"])["Intersection_id"]
                .nunique()
                .reset_index(name="n_intersections")
                .sort_values(["Street", "face_direction"])
            )
            display(coverage.head(30))
            """
        ),
        markdown_cell("## Section 3: Average hourly counts by direction"),
        code_cell(
            """
            hourly_avg = (
                df_ew.groupby(["Hour", "face_direction"])["Total_Violations"]
                .mean()
                .reset_index()
            )

            fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
            for ax, direction, title in zip(
                axes,
                ["E", "W"],
                ["East-bound (Demo-aligned)", "West-bound (Demo-aligned)"],
            ):
                sub = hourly_avg[hourly_avg["face_direction"] == direction]
                ax.plot(sub["Hour"], sub["Total_Violations"], marker="o", linewidth=2)
                glare_hours = sorted(
                    df_ew[
                        (df_ew["face_direction"] == direction) & (df_ew["is_sun_glare"] == 1)
                    ]["Hour"].dropna().astype(int).unique()
                )
                for h in glare_hours:
                    ax.axvspan(h, h + 1, alpha=0.12, color="orange")
                ax.set_title(title)
                ax.set_xlabel("Hour of Day")
                ax.set_ylabel("Average RLV count")
                ax.set_xticks(range(0, 24, 2))
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "fig1_hourly_counts_by_direction.png", dpi=150, bbox_inches="tight")
            plt.show()
            """
        ),
        markdown_cell("## Section 4: Daily vs hourly weather filtered glare counts"),
        code_cell(
            """
            compare_rows = []
            for direction in ["E", "W"]:
                sub = df_ew[df_ew["face_direction"] == direction].copy()
                compare_rows.append(
                    {
                        "direction": direction,
                        "all_glare_hours": int(sub["is_sun_glare"].sum()),
                        "daily_clear_glare_hours": int(sub["is_sun_glare_clear"].sum()),
                        "hourly_clear_glare_hours": int(sub["is_sun_glare_clear_hourly"].sum()),
                    }
                )
            display(pd.DataFrame(compare_rows))
            """
        ),
        markdown_cell("## Section 5: Clear-hour counts and weather comparison plot"),
        code_cell(
            """
            fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
            for ax, direction, title in zip(
                axes,
                ["E", "W"],
                ["East-bound", "West-bound"],
            ):
                all_days = (
                    df_ew[df_ew["face_direction"] == direction]
                    .groupby("Hour")["Total_Violations"]
                    .mean()
                    .reset_index()
                )
                daily_clear = (
                    df_ew[(df_ew["face_direction"] == direction) & (df_ew["is_clear_day"] == 1)]
                    .groupby("Hour")["Total_Violations"]
                    .mean()
                    .reset_index()
                )
                hourly_clear = (
                    df_ew[(df_ew["face_direction"] == direction) & (df_ew["is_clear_hour"] == 1)]
                    .groupby("Hour")["Total_Violations"]
                    .mean()
                    .reset_index()
                )
                ax.plot(all_days["Hour"], all_days["Total_Violations"], label="All hours", marker="o")
                ax.plot(daily_clear["Hour"], daily_clear["Total_Violations"], label="Daily clear", marker="s")
                ax.plot(hourly_clear["Hour"], hourly_clear["Total_Violations"], label="Hourly clear", marker="^")
                ax.set_title(title)
                ax.set_xlabel("Hour of Day")
                ax.set_ylabel("Average RLV count")
                ax.set_xticks(range(0, 24, 2))
                ax.legend()
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "fig2_all_vs_daily_clear_vs_hourly_clear.png", dpi=150, bbox_inches="tight")
            plt.show()
            """
        ),
        markdown_cell("## Section 6: Distribution of counts in glare vs non-glare"),
        code_cell(
            """
            fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
            for ax, direction in zip(axes, ["E", "W"]):
                sub = df_ew[df_ew["face_direction"] == direction].copy()
                sub["Glare"] = sub["is_sun_glare"].map({1: "Glare", 0: "No Glare"})
                sns.boxplot(data=sub, x="Glare", y="Total_Violations", ax=ax)
                ax.set_title(f"{direction}-bound")
                ax.set_xlabel("")
                ax.set_ylabel("RLV count")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "fig3_boxplot_counts_glare_vs_noglare.png", dpi=150, bbox_inches="tight")
            plt.show()
            """
        ),
        markdown_cell("## Section 7: Statistical tests on counts"),
        code_cell(
            """
            test_rows = []
            for direction in ["E", "W"]:
                for track, col in [
                    ("All days", "is_sun_glare"),
                    ("Daily clear", "is_sun_glare_clear"),
                    ("Hourly clear", "is_sun_glare_clear_hourly"),
                ]:
                    sub = df_ew[df_ew["face_direction"] == direction].copy()
                    glare = sub[sub[col] == 1]["Total_Violations"]
                    no_glare = sub[sub[col] == 0]["Total_Violations"]
                    if len(glare) > 1 and len(no_glare) > 1:
                        t_stat, p_val = stats.ttest_ind(glare, no_glare, equal_var=False, nan_policy="omit")
                    else:
                        t_stat, p_val = np.nan, np.nan
                    test_rows.append(
                        {
                            "direction": direction,
                            "track": track,
                            "n_glare": len(glare),
                            "n_no_glare": len(no_glare),
                            "mean_glare": glare.mean(),
                            "mean_no_glare": no_glare.mean(),
                            "t_stat": t_stat,
                            "pvalue": p_val,
                        }
                    )
            test_results = pd.DataFrame(test_rows)
            display(test_results)
            """
        ),
        markdown_cell("## Section 8: Count models"),
        code_cell(
            """
            def fit_count_models(data: pd.DataFrame, label: str) -> pd.DataFrame:
                records = []
                formulas = {
                    "all_days": "Total_Violations ~ is_sun_glare + C(Hour) + C(face_direction) + is_wknd_holi + is_clear_day",
                    "daily_clear": "Total_Violations ~ is_sun_glare_clear + C(Hour) + C(face_direction) + is_wknd_holi",
                    "hourly_clear": "Total_Violations ~ is_sun_glare_clear_hourly + C(Hour) + C(face_direction) + is_wknd_holi",
                }
                for name, formula in formulas.items():
                    poisson = sm.GLM.from_formula(
                        formula,
                        data=data,
                        family=sm.families.Poisson(),
                    ).fit()
                    nb = sm.GLM.from_formula(
                        formula,
                        data=data,
                        family=sm.families.NegativeBinomial(),
                    ).fit()
                    key = "is_sun_glare" if name == "all_days" else ("is_sun_glare_clear" if name == "daily_clear" else "is_sun_glare_clear_hourly")
                    records.append(
                        {
                            "sample": label,
                            "track": name,
                            "poisson_coef": poisson.params.get(key, np.nan),
                            "poisson_pvalue": poisson.pvalues.get(key, np.nan),
                            "nb_coef": nb.params.get(key, np.nan),
                            "nb_pvalue": nb.pvalues.get(key, np.nan),
                            "nobs": int(poisson.nobs),
                        }
                    )
                return pd.DataFrame(records)

            count_summary = pd.concat(
                [
                    fit_count_models(df_ew, "Full sample"),
                    fit_count_models(df_ew[df_ew["is_daytime"] == 1], "Daytime only"),
                ],
                ignore_index=True,
            )
            display(count_summary)
            """
        ),
        markdown_cell("## Section 9: Save processed matched dataset"),
        code_cell(
            """
            output_csv = DATA_DIR / "red_light_hourly_matched_with_glare.csv"
            df_ew.to_csv(output_csv, index=False)
            print(f"Saved to {output_csv}")
            print(df_ew[["is_sun_glare", "is_sun_glare_clear", "is_sun_glare_clear_hourly", "face_direction"]].value_counts().head(20))
            """
        ),
    ]
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"Wrote notebook to {NOTEBOOK_PATH}")


if __name__ == "__main__":
    build_notebook()

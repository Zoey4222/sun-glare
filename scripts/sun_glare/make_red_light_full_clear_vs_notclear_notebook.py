from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts" / "sun_glare" / "red_light_full_sun_glare_analysis.ipynb"
TARGET = ROOT / "scripts" / "sun_glare" / "red_light_full_sun_glare_clear_vs_notclear.ipynb"


def code(text: str) -> str:
    return dedent(text).strip() + "\n"


def main() -> None:
    nb = nbformat.read(SOURCE, as_version=4)

    nb.cells[0].source = "# Full Red-Light Violations Sun Glare Analysis: Clear vs Not-Clear Glare"

    nb.cells[2].source = code(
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
        OUTPUT_DIR = PROJECT_ROOT / "outputs" / "red_light_full_clear_vs_notclear"
        OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

        import sys
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))

        from scripts.sun_glare.glare_indicators import compute_glare_indicators, compute_sun_position
        from scripts.sun_glare.red_light_full_prep import load_red_light_with_weather
        """
    )

    nb.cells[9].source = "## Section 4: Clear vs Not-Clear Counts Within Glare Hours"
    nb.cells[10].source = code(
        """
        compare_rows = []
        for direction in ["E", "W"]:
            sub = df_ew[(df_ew["face_direction"] == direction) & (df_ew["is_sun_glare"] == 1)].copy()
            compare_rows.append(
                {
                    "direction": direction,
                    "glare_hours_total": len(sub),
                    "daily_clear_glare_hours": int(sub["is_clear_day"].sum()),
                    "daily_not_clear_glare_hours": int((sub["is_clear_day"] == 0).sum()),
                    "hourly_clear_glare_hours": int(sub["is_clear_hour"].sum()),
                    "hourly_not_clear_glare_hours": int((sub["is_clear_hour"] == 0).sum()),
                    "mean_count_daily_clear": sub.loc[sub["is_clear_day"] == 1, "Total_Violations"].mean(),
                    "mean_count_daily_not_clear": sub.loc[sub["is_clear_day"] == 0, "Total_Violations"].mean(),
                    "mean_count_hourly_clear": sub.loc[sub["is_clear_hour"] == 1, "Total_Violations"].mean(),
                    "mean_count_hourly_not_clear": sub.loc[sub["is_clear_hour"] == 0, "Total_Violations"].mean(),
                }
            )
        display(pd.DataFrame(compare_rows))
        """
    )

    nb.cells[11].source = "## Section 5: Glare-Hour Counts by Weather Status"
    nb.cells[12].source = code(
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        for ax, direction, title in zip(
            axes,
            ["E", "W"],
            ["East-bound", "West-bound"],
        ):
            sub = df_ew[(df_ew["face_direction"] == direction) & (df_ew["is_sun_glare"] == 1)].copy()
            daily_clear = sub[sub["is_clear_day"] == 1].groupby("Hour")["Total_Violations"].mean().reset_index()
            daily_not_clear = sub[sub["is_clear_day"] == 0].groupby("Hour")["Total_Violations"].mean().reset_index()
            hourly_clear = sub[sub["is_clear_hour"] == 1].groupby("Hour")["Total_Violations"].mean().reset_index()
            hourly_not_clear = sub[sub["is_clear_hour"] == 0].groupby("Hour")["Total_Violations"].mean().reset_index()

            ax.plot(daily_clear["Hour"], daily_clear["Total_Violations"], label="Daily clear glare", marker="o")
            ax.plot(daily_not_clear["Hour"], daily_not_clear["Total_Violations"], label="Daily not-clear glare", marker="s")
            ax.plot(hourly_clear["Hour"], hourly_clear["Total_Violations"], label="Hourly clear glare", marker="^")
            ax.plot(hourly_not_clear["Hour"], hourly_not_clear["Total_Violations"], label="Hourly not-clear glare", marker="d")
            ax.set_title(title)
            ax.set_xlabel("Hour of Day")
            ax.set_ylabel("Average RLV count")
            ax.set_xticks(range(0, 24, 2))
            ax.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig2_clear_vs_notclear_within_glare_hours.png", dpi=150, bbox_inches="tight")
        plt.show()
        """
    )

    nb.cells[13].source = "## Section 6: Distribution of Counts in Clear vs Not-Clear Glare Hours"
    nb.cells[14].source = code(
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for ax, direction in zip(axes, ["E", "W"]):
            sub = df_ew[(df_ew["face_direction"] == direction) & (df_ew["is_sun_glare"] == 1)].copy()
            sub["DailyWeather"] = sub["is_clear_day"].map({1: "Clear glare", 0: "Not-clear glare"})
            sns.boxplot(data=sub, x="DailyWeather", y="Total_Violations", ax=ax)
            ax.set_title(f"{direction}-bound")
            ax.set_xlabel("")
            ax.set_ylabel("RLV count")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig3_boxplot_clear_vs_notclear_glare.png", dpi=150, bbox_inches="tight")
        plt.show()
        """
    )

    nb.cells[15].source = "## Section 7: Statistical Tests on Glare Hours"
    nb.cells[16].source = code(
        """
        test_rows = []
        for direction in ["E", "W"]:
            sub = df_ew[(df_ew["face_direction"] == direction) & (df_ew["is_sun_glare"] == 1)].copy()
            for track, weather_col in [("Daily weather", "is_clear_day"), ("Hourly weather", "is_clear_hour")]:
                clear = sub[sub[weather_col] == 1]["Total_Violations"]
                not_clear = sub[sub[weather_col] == 0]["Total_Violations"]
                if len(clear) > 1 and len(not_clear) > 1:
                    t_stat, p_val = stats.ttest_ind(clear, not_clear, equal_var=False, nan_policy="omit")
                    try:
                        u_stat, u_p = stats.mannwhitneyu(clear, not_clear, alternative="two-sided")
                    except ValueError:
                        u_stat, u_p = np.nan, np.nan
                else:
                    t_stat, p_val, u_stat, u_p = np.nan, np.nan, np.nan, np.nan
                test_rows.append(
                    {
                        "direction": direction,
                        "track": track,
                        "n_clear_glare": len(clear),
                        "n_not_clear_glare": len(not_clear),
                        "mean_clear_glare": clear.mean(),
                        "mean_not_clear_glare": not_clear.mean(),
                        "t_stat": t_stat,
                        "pvalue": p_val,
                        "mw_u": u_stat,
                        "mw_pvalue": u_p,
                    }
                )
        test_results = pd.DataFrame(test_rows)
        display(test_results)
        """
    )

    nb.cells[17].source = "## Section 8: Stronger Models Within Glare Hours"
    nb.cells[18].source = code(
        """
        glare_data = df_ew[df_ew["is_sun_glare"] == 1].copy()
        glare_data["any_violation"] = (glare_data["Total_Violations"] > 0).astype(int)
        glare_data["year_month"] = pd.to_datetime(glare_data["Date"]).dt.to_period("M").astype(str)

        def fit_binary_models(data: pd.DataFrame, label: str) -> pd.DataFrame:
            records = []
            formulas = {
                "daily_logit_fe": "any_violation ~ is_clear_day + C(Hour) + C(face_direction) + is_wknd_holi + C(Intersection_id) + C(year_month)",
                "hourly_logit_fe": "any_violation ~ is_clear_hour + C(Hour) + C(face_direction) + is_wknd_holi + C(Intersection_id) + C(year_month)",
            }
            for name, formula in formulas.items():
                model = smf.logit(formula, data=data).fit(disp=False)
                key = "is_clear_day" if "daily" in name else "is_clear_hour"
                records.append(
                    {
                        "sample": label,
                        "model_family": "Logit any_violation",
                        "track": name,
                        "coef": model.params.get(key, np.nan),
                        "pvalue": model.pvalues.get(key, np.nan),
                        "odds_ratio": np.exp(model.params.get(key, np.nan)),
                        "nobs": int(model.nobs),
                    }
                )
            return pd.DataFrame(records)

        def fit_count_models(data: pd.DataFrame, label: str) -> pd.DataFrame:
            records = []
            formulas = {
                "daily_clear_vs_notclear": "Total_Violations ~ is_clear_day + C(Hour) + C(face_direction) + is_wknd_holi",
                "hourly_clear_vs_notclear": "Total_Violations ~ is_clear_hour + C(Hour) + C(face_direction) + is_wknd_holi",
                "daily_clear_vs_notclear_fe": "Total_Violations ~ is_clear_day + C(Hour) + C(face_direction) + is_wknd_holi + C(Intersection_id) + C(year_month)",
                "hourly_clear_vs_notclear_fe": "Total_Violations ~ is_clear_hour + C(Hour) + C(face_direction) + is_wknd_holi + C(Intersection_id) + C(year_month)",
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
                key = "is_clear_day" if "daily" in name else "is_clear_hour"
                records.append(
                    {
                        "sample": label,
                        "model_family": "Count",
                        "track": name,
                        "poisson_coef": poisson.params.get(key, np.nan),
                        "poisson_pvalue": poisson.pvalues.get(key, np.nan),
                        "nb_coef": nb.params.get(key, np.nan),
                        "nb_pvalue": nb.pvalues.get(key, np.nan),
                        "nobs": int(poisson.nobs),
                    }
                )
            return pd.DataFrame(records)

        model_summary = pd.concat(
            [
                fit_binary_models(glare_data, "Full sample"),
                fit_binary_models(glare_data[glare_data["is_daytime"] == 1], "Daytime only"),
                fit_count_models(glare_data, "Full sample"),
                fit_count_models(glare_data[glare_data["is_daytime"] == 1], "Daytime only"),
            ],
            ignore_index=True,
        )
        display(model_summary)

        print("Interpretation guide:")
        print("- Logit odds_ratio > 1 means clear-glare hours are more likely to have any violation than not-clear glare hours.")
        print("- Positive Poisson/NB coefficients mean higher violation counts in clear-glare hours than not-clear glare hours.")
        """
    )

    nb.cells[19].source = "## Section 9: Save Processed Matched Dataset"
    nb.cells[20].source = code(
        """
        output_csv = DATA_DIR / "red_light_hourly_matched_with_glare_clear_vs_notclear.csv"
        df_ew.to_csv(output_csv, index=False)
        print(f"Saved to {output_csv}")
        print(
            df_ew[
                [
                    "is_sun_glare",
                    "is_clear_day",
                    "is_clear_hour",
                    "face_direction",
                ]
            ].value_counts().head(20)
        )
        """
    )

    nbformat.write(nb, TARGET)
    print(f"Wrote {TARGET}")


if __name__ == "__main__":
    main()

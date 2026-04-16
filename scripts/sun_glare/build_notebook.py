from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_analysis.ipynb"


def markdown_cell(text: str):
    return nbf.v4.new_markdown_cell(text)


def code_cell(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip() + "\n")


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        markdown_cell("# Sun Glare and Red-Light Violations Analysis"),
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
            from linearmodels.panel import PanelOLS
            from scipy import stats

            warnings.filterwarnings("ignore")
            sns.set_theme(style="whitegrid")

            PROJECT_ROOT = Path.cwd().resolve().parents[1]
            DATA_DIR = PROJECT_ROOT / "data"
            OUTPUT_DIR = PROJECT_ROOT / "outputs"
            OUTPUT_DIR.mkdir(exist_ok=True)

            import sys
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))

            from scripts.sun_glare.data_prep import load_and_merge
            from scripts.sun_glare.glare_indicators import compute_glare_indicators, compute_sun_position
            """
        ),
        markdown_cell("## Section 1: Load and prepare data"),
        code_cell(
            """
            df = load_and_merge(
                hourly_csv=str(DATA_DIR / "hourly_details_df_for_1kbuffer_intersectioin_atr.csv"),
                geojson_path=str(DATA_DIR / "intersection_spatial_data_2024-09-16.geojson"),
                weather_csv=str(DATA_DIR / "daily_weather.csv"),
                hourly_weather_csv=str(DATA_DIR / "hourly_weather.csv"),
            )
            df = compute_sun_position(df)
            df = compute_glare_indicators(df)

            df_ew = df[
                df["face_direction"].isin(["E", "W"])
                & df["Hour"].notna()
                & df["Intersection_id"].notna()
            ].copy()
            df_ew["Hour"] = df_ew["Hour"].astype(int)
            df_ew["Intersection_id"] = df_ew["Intersection_id"].astype(int)
            print(f"Total rows: {len(df_ew):,}")
            print(f"Unique intersections: {df_ew['Intersection_id'].nunique():,}")
            print(
                df_ew[
                    [
                        "is_sun_glare",
                        "is_sun_glare_clear",
                        "is_sun_glare_clear_hourly",
                        "is_clear_day",
                        "is_clear_hour",
                        "violation_rate",
                    ]
                ].describe()
            )
            """
        ),
        markdown_cell("## Section 2: Summary statistics table"),
        code_cell(
            """
            def build_summary_table(data: pd.DataFrame, glare_col: str, label: str) -> pd.DataFrame:
                records = []
                for direction in ["E", "W"]:
                    sub = data[(data["face_direction"] == direction) & data["violation_rate"].notna()].copy()
                    glare = sub[sub[glare_col] == 1]["violation_rate"]
                    no_glare = sub[sub[glare_col] == 0]["violation_rate"]
                    records.append(
                        {
                            "track": label,
                            "direction": direction,
                            "n_rows": len(sub),
                            "n_glare_hours": int((sub[glare_col] == 1).sum()),
                            "n_non_glare_hours": int((sub[glare_col] == 0).sum()),
                            "glare_mean": glare.mean(),
                            "glare_sd": glare.std(),
                            "no_glare_mean": no_glare.mean(),
                            "no_glare_sd": no_glare.std(),
                        }
                    )
                return pd.DataFrame(records)

            summary_table = pd.concat(
                [
                    build_summary_table(df_ew, "is_sun_glare", "All days"),
                    build_summary_table(df_ew[df_ew["is_clear_day"] == 1], "is_sun_glare_clear", "Clear days only"),
                    build_summary_table(df_ew[df_ew["is_clear_hour"] == 1], "is_sun_glare_clear_hourly", "Clear hours only"),
                ],
                ignore_index=True,
            )
            display(summary_table)
            """
        ),
        markdown_cell("## Section 3: Visualization - Fig 1"),
        code_cell(
            """
            hourly_avg = (
                df_ew.groupby(["Hour", "face_direction"], dropna=False)["violation_rate"]
                .mean()
                .reset_index()
            )

            fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
            for ax, direction, title in zip(
                axes,
                ["E", "W"],
                ["East-bound (Morning Glare)", "West-bound (PM Glare)"],
            ):
                sub = hourly_avg[hourly_avg["face_direction"] == direction]
                ax.plot(sub["Hour"], sub["violation_rate"], marker="o", linewidth=2)
                glare_hours = sorted(
                    df_ew[
                        (df_ew["face_direction"] == direction) & (df_ew["is_sun_glare"] == 1)
                    ]["Hour"].dropna().astype(int).unique()
                )
                for h in glare_hours:
                    ax.axvspan(h, h + 1, alpha=0.15, color="orange")
                ax.set_title(title)
                ax.set_xlabel("Hour of Day")
                ax.set_ylabel("Avg Violation Rate (per 10k vehicles)")
                ax.set_xticks(range(0, 24, 2))
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "fig1_hourly_violation_by_direction.png", dpi=150, bbox_inches="tight")
            plt.show()
            """
        ),
        markdown_cell("## Section 3b: Visualization - Fig 2"),
        code_cell(
            """
            fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
            for ax, direction, title in zip(
                axes,
                ["E", "W"],
                ["East-bound (Morning Glare)", "West-bound (PM Glare)"],
            ):
                all_days = (
                    df_ew[df_ew["face_direction"] == direction]
                    .groupby("Hour")["violation_rate"]
                    .mean()
                    .reset_index()
                )
                clear_days = (
                    df_ew[(df_ew["face_direction"] == direction) & (df_ew["is_clear_day"] == 1)]
                    .groupby("Hour")["violation_rate"]
                    .mean()
                    .reset_index()
                )
                ax.plot(all_days["Hour"], all_days["violation_rate"], marker="o", label="All days")
                ax.plot(clear_days["Hour"], clear_days["violation_rate"], marker="s", label="Clear days only")
                glare_hours = sorted(
                    df_ew[
                        (df_ew["face_direction"] == direction) & (df_ew["is_sun_glare"] == 1)
                    ]["Hour"].dropna().astype(int).unique()
                )
                for h in glare_hours:
                    ax.axvspan(h, h + 1, alpha=0.15, color="orange")
                ax.set_title(title)
                ax.set_xlabel("Hour of Day")
                ax.set_ylabel("Avg Violation Rate (per 10k vehicles)")
                ax.set_xticks(range(0, 24, 2))
                ax.legend()
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "fig2_clear_vs_all_overlay.png", dpi=150, bbox_inches="tight")
            plt.show()
            """
        ),
        markdown_cell("## Section 3c: Visualization - Fig 3"),
        code_cell(
            """
            clear_df = df_ew[df_ew["is_clear_day"] == 1].copy()

            fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
            for ax, direction, title in zip(
                axes,
                ["E", "W"],
                ["East-bound Clear Days", "West-bound Clear Days"],
            ):
                sub = clear_df[clear_df["face_direction"] == direction].copy()
                by_intersection = (
                    sub.groupby(["Intersection_id", "Hour"])["violation_rate"]
                    .mean()
                    .reset_index()
                )
                total_avg = (
                    sub.groupby("Hour")["violation_rate"]
                    .mean()
                    .reset_index()
                )
                for _, intersection_sub in by_intersection.groupby("Intersection_id"):
                    ax.plot(
                        intersection_sub["Hour"],
                        intersection_sub["violation_rate"],
                        color="gray",
                        alpha=0.18,
                        linewidth=1,
                    )
                ax.plot(
                    total_avg["Hour"],
                    total_avg["violation_rate"],
                    color="crimson",
                    linewidth=2.5,
                    marker="o",
                    label="Overall average",
                )
                glare_hours = sorted(
                    sub[sub["is_sun_glare"] == 1]["Hour"].dropna().astype(int).unique()
                )
                for h in glare_hours:
                    ax.axvspan(h, h + 1, alpha=0.12, color="orange")
                ax.set_title(title)
                ax.set_xlabel("Hour of Day")
                ax.set_ylabel("Avg Violation Rate (per 10k vehicles)")
                ax.set_xticks(range(0, 24, 2))
                ax.legend()
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "fig2b_clear_days_all_intersections_plus_total_avg.png", dpi=150, bbox_inches="tight")
            plt.show()
            """
        ),
        markdown_cell("## Section 3c: Visualization - New Fig 2 Clear Days Counts and Volume"),
        code_cell(
            """
            clear_counts = (
                df_ew[df_ew["is_clear_day"] == 1]
                .groupby(["Hour", "face_direction"])[["Total_Violations", "Total_Traffic_Volume"]]
                .mean()
                .reset_index()
            )

            fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
            for ax, direction, title in zip(
                axes,
                ["E", "W"],
                ["East-bound Clear Days", "West-bound Clear Days"],
            ):
                sub = clear_counts[clear_counts["face_direction"] == direction]
                ax2 = ax.twinx()
                line1 = ax.plot(
                    sub["Hour"],
                    sub["Total_Violations"],
                    color="firebrick",
                    marker="o",
                    linewidth=2,
                    label="Avg RLV count",
                )
                line2 = ax2.plot(
                    sub["Hour"],
                    sub["Total_Traffic_Volume"],
                    color="steelblue",
                    marker="s",
                    linewidth=2,
                    label="Avg traffic volume",
                )
                glare_hours = sorted(
                    df_ew[
                        (df_ew["face_direction"] == direction)
                        & (df_ew["is_clear_day"] == 1)
                        & (df_ew["is_sun_glare"] == 1)
                    ]["Hour"].dropna().astype(int).unique()
                )
                for h in glare_hours:
                    ax.axvspan(h, h + 1, alpha=0.12, color="orange")
                ax.set_title(title)
                ax.set_xlabel("Hour of Day")
                ax.set_ylabel("Avg RLV count", color="firebrick")
                ax2.set_ylabel("Avg traffic volume", color="steelblue")
                ax.set_xticks(range(0, 24, 2))
                lines = line1 + line2
                labels = [line.get_label() for line in lines]
                ax.legend(lines, labels, loc="upper left")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "fig2c_clear_days_rlv_counts_and_volume_dual_axis.png", dpi=150, bbox_inches="tight")
            plt.show()
            """
        ),
        markdown_cell("## Section 3d: Visualization - Fig 3"),
        code_cell(
            """
            from pathlib import Path
            import re

            street_output_dir = OUTPUT_DIR / "street_figures"
            street_output_dir.mkdir(exist_ok=True)

            clear_street_df = df_ew[df_ew["is_clear_day"] == 1].copy()
            unique_streets = sorted(clear_street_df["Street"].dropna().astype(str).unique())
            print(f"Unique streets on clear days: {len(unique_streets)}")

            def slugify(value: str) -> str:
                value = value.strip()
                value = re.sub(r"[^A-Za-z0-9]+", "_", value)
                value = value.strip("_")
                return value[:80] or "unknown_street"

            for street in unique_streets:
                street_sub = clear_street_df[clear_street_df["Street"].astype(str) == street].copy()
                if street_sub.empty:
                    continue

                street_counts = (
                    street_sub.groupby(["Hour", "face_direction"])[["Total_Violations", "Total_Traffic_Volume"]]
                    .mean()
                    .reset_index()
                )

                fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
                plotted = False
                for ax, direction, title in zip(
                    axes,
                    ["E", "W"],
                    [f"{street} - East-bound", f"{street} - West-bound"],
                ):
                    sub = street_counts[street_counts["face_direction"] == direction]
                    ax2 = ax.twinx()
                    if not sub.empty:
                        plotted = True
                        line1 = ax.plot(
                            sub["Hour"],
                            sub["Total_Violations"],
                            color="firebrick",
                            marker="o",
                            linewidth=2,
                            label="Avg RLV count",
                        )
                        line2 = ax2.plot(
                            sub["Hour"],
                            sub["Total_Traffic_Volume"],
                            color="steelblue",
                            marker="s",
                            linewidth=2,
                            label="Avg traffic volume",
                        )
                        glare_hours = sorted(
                            street_sub[
                                (street_sub["face_direction"] == direction)
                                & (street_sub["is_sun_glare"] == 1)
                            ]["Hour"].dropna().astype(int).unique()
                        )
                        for h in glare_hours:
                            ax.axvspan(h, h + 1, alpha=0.12, color="orange")
                        lines = line1 + line2
                        labels = [line.get_label() for line in lines]
                        ax.legend(lines, labels, loc="upper left")
                    ax.set_title(title)
                    ax.set_xlabel("Hour of Day")
                    ax.set_ylabel("Avg RLV count", color="firebrick")
                    ax2.set_ylabel("Avg traffic volume", color="steelblue")
                    ax.set_xticks(range(0, 24, 2))

                if plotted:
                    plt.tight_layout()
                    plt.savefig(
                        street_output_dir / f"fig2c_clear_days_{slugify(street)}_dual_axis.png",
                        dpi=150,
                        bbox_inches="tight",
                    )
                plt.close(fig)
            """
        ),
        markdown_cell("## Section 3d: Visualization - Fig 3"),
        code_cell(
            """
            fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
            for ax, direction in zip(axes, ["E", "W"]):
                sub = df_ew[df_ew["face_direction"] == direction].copy()
                sub["Glare"] = sub["is_sun_glare"].map({1: "Glare", 0: "No Glare"})
                sns.boxplot(data=sub, x="Glare", y="violation_rate", ax=ax)
                ax.set_title(f"{direction}-bound intersections")
                ax.set_xlabel("")
                ax.set_ylabel("Violation Rate (per 10k vehicles)")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "fig3_boxplots_glare_vs_noglare.png", dpi=150, bbox_inches="tight")
            plt.show()
            """
        ),
        markdown_cell("## Section 3e: Visualization - Fig 4"),
        code_cell(
            """
            plot_frames = []
            for label, subset in [("All hours", df_ew), ("Daytime only", df_ew[df_ew["is_daytime"] == 1])]:
                tmp = (
                    subset.groupby(["Hour", "face_direction"])["violation_rate"]
                    .mean()
                    .reset_index()
                )
                tmp["sample"] = label
                plot_frames.append(tmp)

            fig4 = pd.concat(plot_frames, ignore_index=True)
            fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
            for ax, direction, title in zip(axes, ["E", "W"], ["East-bound", "West-bound"]):
                sub = fig4[fig4["face_direction"] == direction]
                sns.lineplot(data=sub, x="Hour", y="violation_rate", hue="sample", marker="o", ax=ax)
                ax.set_title(title)
                ax.set_ylabel("Violation Rate (per 10k vehicles)")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "fig4_day_vs_night_comparison.png", dpi=150, bbox_inches="tight")
            plt.show()
            """
        ),
        markdown_cell("## Section 4: Statistical tests"),
        code_cell(
            """
            test_results = []
            for direction in ["E", "W"]:
                for track, col in [
                    ("All days", "is_sun_glare"),
                    ("Clear days", "is_sun_glare_clear"),
                    ("Clear hours", "is_sun_glare_clear_hourly"),
                ]:
                    sub = df_ew[(df_ew["face_direction"] == direction) & df_ew["violation_rate"].notna()].copy()
                    glare = sub[sub[col] == 1]["violation_rate"]
                    no_glare = sub[sub[col] == 0]["violation_rate"]
                    if len(glare) > 1 and len(no_glare) > 1:
                        t_stat, p_val = stats.ttest_ind(glare, no_glare, equal_var=False, nan_policy="omit")
                        try:
                            u_stat, u_p = stats.mannwhitneyu(glare, no_glare, alternative="two-sided")
                        except ValueError:
                            u_stat, u_p = np.nan, np.nan
                    else:
                        t_stat, p_val, u_stat, u_p = np.nan, np.nan, np.nan, np.nan
                    test_results.append(
                        {
                            "direction": direction,
                            "track": track,
                            "n_glare": len(glare),
                            "n_no_glare": len(no_glare),
                            "t_stat": t_stat,
                            "t_pvalue": p_val,
                            "mw_u": u_stat,
                            "mw_pvalue": u_p,
                        }
                    )
            test_results_df = pd.DataFrame(test_results)
            display(test_results_df)
            """
        ),
        markdown_cell("## Section 5: OLS regression"),
        code_cell(
            """
            def fit_ols_models(data: pd.DataFrame, label: str):
                models = {
                    "baseline": "violation_rate ~ is_sun_glare + C(Hour) + is_wknd_holi + is_clear_day",
                    "interaction": "violation_rate ~ is_sun_glare * face_direction + C(Hour) + is_wknd_holi + is_clear_day",
                }
                summaries = []
                fit_store = {}
                subset = data[data["violation_rate"].notna()].copy()
                for name, formula in models.items():
                    model = smf.ols(formula, data=subset).fit(cov_type="HC1")
                    fit_store[name] = model
                    coef_name = "is_sun_glare"
                    coef = model.params.get(coef_name, np.nan)
                    conf = model.conf_int().loc[coef_name] if coef_name in model.params.index else [np.nan, np.nan]
                    summaries.append(
                        {
                            "sample": label,
                            "model": name,
                            "coef_is_sun_glare": coef,
                            "ci_low": conf[0],
                            "ci_high": conf[1],
                            "pvalue": model.pvalues.get(coef_name, np.nan),
                            "nobs": int(model.nobs),
                            "r2": model.rsquared,
                        }
                    )
                return pd.DataFrame(summaries), fit_store

            ols_summary_full, ols_fits_full = fit_ols_models(df_ew, "Full 24-hour")
            ols_summary_day = fit_ols_models(df_ew[df_ew["is_daytime"] == 1], "Daytime only")[0]
            display(pd.concat([ols_summary_full, ols_summary_day], ignore_index=True))
            print(ols_fits_full["baseline"].summary())
            print(ols_fits_full["interaction"].summary())
            """
        ),
        markdown_cell("## Section 6: Count models (Poisson and Negative Binomial)"),
        code_cell(
            """
            def fit_count_models(data: pd.DataFrame, label: str) -> pd.DataFrame:
                sub = data[(data["Total_Traffic_Volume"] > 0) & data["Total_Violations"].notna()].copy()
                sub["offset_log_volume"] = np.log(sub["Total_Traffic_Volume"])
                records = []

                poisson_formula = "Total_Violations ~ is_sun_glare + is_wknd_holi + is_clear_day + C(Hour) + C(face_direction)"
                poisson_model = sm.GLM.from_formula(
                    poisson_formula,
                    data=sub,
                    family=sm.families.Poisson(),
                    offset=sub["offset_log_volume"],
                ).fit()
                records.append(
                    {
                        "sample": label,
                        "model": "Poisson",
                        "coef_is_sun_glare": poisson_model.params.get("is_sun_glare", np.nan),
                        "pvalue": poisson_model.pvalues.get("is_sun_glare", np.nan),
                        "aic": poisson_model.aic,
                        "nobs": int(poisson_model.nobs),
                    }
                )

                nb_formula = "Total_Violations ~ is_sun_glare + is_wknd_holi + is_clear_day + C(Hour) + C(face_direction)"
                nb_model = sm.GLM.from_formula(
                    nb_formula,
                    data=sub,
                    family=sm.families.NegativeBinomial(),
                    offset=sub["offset_log_volume"],
                ).fit()
                records.append(
                    {
                        "sample": label,
                        "model": "Negative Binomial",
                        "coef_is_sun_glare": nb_model.params.get("is_sun_glare", np.nan),
                        "pvalue": nb_model.pvalues.get("is_sun_glare", np.nan),
                        "aic": nb_model.aic,
                        "nobs": int(nb_model.nobs),
                    }
                )
                print(f"=== {label} Poisson ===")
                print(poisson_model.summary())
                print(f"=== {label} Negative Binomial ===")
                print(nb_model.summary())
                return pd.DataFrame(records)

            count_summary = pd.concat(
                [
                    fit_count_models(df_ew, "Full 24-hour"),
                    fit_count_models(df_ew[df_ew["is_daytime"] == 1], "Daytime only"),
                ],
                ignore_index=True,
            )
            display(count_summary)
            """
        ),
        markdown_cell("## Section 7: Intersection fixed effects OLS"),
        code_cell(
            """
            sub_fe = df_ew[df_ew["violation_rate"].notna()].copy()
            sub_fe["date_hour"] = pd.to_datetime(sub_fe["Date"]) + pd.to_timedelta(sub_fe["Hour"], unit="h")
            sub_fe = sub_fe.set_index(["Intersection_id", "date_hour"])

            fe_model = PanelOLS.from_formula(
                "violation_rate ~ is_sun_glare + is_wknd_holi + is_clear_day + EntityEffects",
                data=sub_fe,
                drop_absorbed=True,
                check_rank=False,
            ).fit(cov_type="clustered", cluster_entity=True)
            print(fe_model.summary)
            """
        ),
        markdown_cell("## Section 8: Average Treatment Effect (ATE) via DoWhy"),
        code_cell(
            """
            import dowhy
            from dowhy import CausalModel

            sub_ate = df_ew[
                [
                    "violation_rate",
                    "is_sun_glare",
                    "face_direction",
                    "Hour",
                    "is_wknd_holi",
                    "is_clear_day",
                    "sun_elevation",
                    "sun_azimuth",
                ]
            ].dropna()

            causal_model = CausalModel(
                data=sub_ate,
                treatment="is_sun_glare",
                outcome="violation_rate",
                common_causes=[
                    "Hour",
                    "face_direction",
                    "is_wknd_holi",
                    "is_clear_day",
                    "sun_elevation",
                    "sun_azimuth",
                ],
            )
            identified_estimand = causal_model.identify_effect()
            ate_estimate = causal_model.estimate_effect(
                identified_estimand,
                method_name="backdoor.linear_regression",
            )
            print(ate_estimate)
            """
        ),
        markdown_cell("## Section 9: Regression Discontinuity (RD) around sunrise and sunset"),
        code_cell(
            """
            def rd_analysis(data: pd.DataFrame, direction: str, event: str, output_name: str):
                sub = data[data["face_direction"] == direction].copy()
                event_col = "sunrise" if event == "sunrise" else "sunset"
                event_minutes = sub[event_col].dt.hour * 60 + sub[event_col].dt.minute
                sub["minutes_from_event"] = (sub["Hour"] * 60 + 30) - event_minutes
                rd_data = sub[sub["minutes_from_event"].between(-120, 120)].copy()
                rd_data["post_event"] = (rd_data["minutes_from_event"] >= 0).astype(int)

                bins = list(range(-120, 136, 15))
                rd_plot = (
                    rd_data.groupby(pd.cut(rd_data["minutes_from_event"], bins=bins))["violation_rate"]
                    .mean()
                )
                plt.figure(figsize=(10, 4))
                rd_plot.plot(kind="bar")
                plt.axvline(x=8, color="red", linestyle="--", label=event.title())
                plt.title(f"RD: Violation Rate Around {event.title()} ({direction}-bound intersections)")
                plt.ylabel("Violation Rate (per 10k vehicles)")
                plt.legend()
                plt.tight_layout()
                plt.savefig(OUTPUT_DIR / output_name, dpi=150, bbox_inches="tight")
                plt.show()

                rd_fit = smf.ols(
                    "violation_rate ~ post_event * minutes_from_event + is_wknd_holi",
                    data=rd_data,
                ).fit(cov_type="HC1")
                print(f"=== RD {direction} around {event} ===")
                display(
                    pd.DataFrame(
                        {
                            "coef": rd_fit.params,
                            "pvalue": rd_fit.pvalues,
                            "ci_low": rd_fit.conf_int()[0],
                            "ci_high": rd_fit.conf_int()[1],
                        }
                    )
                )
                return rd_fit

            rd_e = rd_analysis(df_ew, "E", "sunrise", "fig5_rd_sunrise.png")
            rd_w = rd_analysis(df_ew, "W", "sunset", "fig6_rd_sunset.png")
            """
        ),
        markdown_cell("## Section 10: Causal Forest (heterogeneous treatment effects)"),
        code_cell(
            """
            from econml.dml import CausalForestDML
            from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

            sub_cf = df_ew[
                [
                    "violation_rate",
                    "is_sun_glare",
                    "Hour",
                    "is_wknd_holi",
                    "is_clear_day",
                    "sun_elevation",
                ]
            ].dropna()

            Y = sub_cf["violation_rate"].to_numpy()
            T = sub_cf["is_sun_glare"].to_numpy()
            X = sub_cf[["Hour", "is_wknd_holi", "is_clear_day", "sun_elevation"]].to_numpy()

            cf = CausalForestDML(
                model_y=GradientBoostingRegressor(random_state=42),
                model_t=GradientBoostingClassifier(random_state=42),
                discrete_treatment=True,
                n_estimators=200,
                n_jobs=1,
                random_state=42,
            )
            cf.fit(Y, T, X=X)
            effects = cf.effect(X)
            print(f"Mean CATE: {effects.mean():.4f}, SD: {effects.std():.4f}")
            """
        ),
        markdown_cell("## Section 11: Falsification test (night-only placebo)"),
        code_cell(
            """
            placebo = df_ew[df_ew["is_daytime"] == 0].copy()
            placebo_results = []

            for direction in ["E", "W"]:
                sub = placebo[(placebo["face_direction"] == direction) & placebo["violation_rate"].notna()]
                glare = sub[sub["is_sun_glare"] == 1]["violation_rate"]
                no_glare = sub[sub["is_sun_glare"] == 0]["violation_rate"]
                if len(glare) > 1 and len(no_glare) > 1:
                    t_stat, p_val = stats.ttest_ind(glare, no_glare, equal_var=False, nan_policy="omit")
                else:
                    t_stat, p_val = np.nan, np.nan
                placebo_results.append(
                    {
                        "direction": direction,
                        "test": "Welch t-test",
                        "t_stat": t_stat,
                        "pvalue": p_val,
                        "n_glare": len(glare),
                        "n_no_glare": len(no_glare),
                    }
                )

            placebo_ols = smf.ols(
                "violation_rate ~ is_sun_glare + C(Hour) + is_wknd_holi + is_clear_day + C(face_direction)",
                data=placebo[placebo["violation_rate"].notna()],
            ).fit(cov_type="HC1")

            print("PLACEBO (night only)")
            display(pd.DataFrame(placebo_results))
            print(placebo_ols.summary())
            """
        ),
        markdown_cell("## Section 12: Save processed dataset"),
        code_cell(
            """
            output_csv = DATA_DIR / "hourly_with_glare_full.csv"
            df_ew.to_csv(output_csv, index=False)
            print(f"Saved to {output_csv}")
            print(f"Shape: {df_ew.shape}")
            print(
                df_ew[
                    [
                        "is_sun_glare",
                        "is_sun_glare_clear",
                        "is_sun_glare_clear_hourly",
                        "is_clear_day",
                        "is_clear_hour",
                        "face_direction",
                    ]
                ].value_counts()
            )
            """
        ),
        markdown_cell("## Final Summary"),
        code_cell(
            """
            final_summary = pd.concat(
                [
                    summary_table.assign(section="Summary statistics"),
                    test_results_df.assign(section="Welch and Mann-Whitney tests"),
                    pd.concat([ols_summary_full, ols_summary_day], ignore_index=True).assign(section="OLS models"),
                    count_summary.assign(section="Count models"),
                ],
                ignore_index=True,
                sort=False,
            )
            display(final_summary)
            """
        ),
    ]
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"Wrote notebook to {NOTEBOOK_PATH}")


if __name__ == "__main__":
    build_notebook()

from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "scripts" / "sun_glare" / "sun_glare_rlv_option_b_tight.ipynb"


SECTION_8B_MD = """
## Section 8b: Improved count models

Improved specification of the count models for Option B Tight.
Adds fixed effects for direction and hour, and allows the `actual_glare`
effect to differ between east- and west-bound approaches.
IRRs (`exp(coef)`) are reported for easier interpretation.
""".strip()


SECTION_8B_CODE = """
def fit_count_tight_improved(data: pd.DataFrame, label: str) -> pd.DataFrame:
    sub = data[
        (data["Total_Traffic_Volume"] > 0)
        & data["Total_Violations"].notna()
        & data["temp_hourly"].notna()
        & data["prec_hourly"].notna()
        & data["Street"].notna()
        & data["face_direction"].notna()
        & data["Hour"].notna()
    ].copy()
    sub["offset_log_volume"] = np.log(sub["Total_Traffic_Volume"])
    records = []

    formula = (
        "Total_Violations ~ actual_glare * C(face_direction) + "
        "is_wknd_holi + C(Hour) + temp_hourly + prec_hourly + C(Street)"
    )

    poisson_model = sm.GLM.from_formula(
        formula,
        data=sub,
        family=sm.families.Poisson(),
        offset=sub["offset_log_volume"],
    ).fit(cov_type="HC1")
    records.append({
        "sample": label,
        "model": "Poisson",
        "coef_actual_glare": poisson_model.params.get("actual_glare", np.nan),
        "irr_actual_glare": np.exp(poisson_model.params.get("actual_glare", np.nan)),
        "pvalue": poisson_model.pvalues.get("actual_glare", np.nan),
        "aic": poisson_model.aic,
        "nobs": int(poisson_model.nobs),
    })

    nb_model = smf.negativebinomial(
        formula,
        data=sub,
        offset=sub["offset_log_volume"],
    ).fit(disp=False, cov_type="HC1")
    records.append({
        "sample": label,
        "model": "Negative Binomial",
        "coef_actual_glare": nb_model.params.get("actual_glare", np.nan),
        "irr_actual_glare": np.exp(nb_model.params.get("actual_glare", np.nan)),
        "pvalue": nb_model.pvalues.get("actual_glare", np.nan),
        "aic": nb_model.aic,
        "nobs": int(nb_model.nobs),
        "alpha": nb_model.params.get("alpha", np.nan),
    })

    print(f"=== {label} Improved Poisson ===")
    print(poisson_model.summary())
    print(f"IRR(actual_glare): {np.exp(poisson_model.params.get('actual_glare', np.nan)):.4f}")
    print(f"=== {label} Improved Negative Binomial ===")
    print(nb_model.summary())
    print(f"IRR(actual_glare): {np.exp(nb_model.params.get('actual_glare', np.nan)):.4f}")
    return pd.DataFrame(records)


count_summary_improved = pd.concat([
    fit_count_tight_improved(df_tight, "All glare-potential hours"),
    fit_count_tight_improved(
        df_tight[df_tight["sun_elevation"] > 0],
        "Daytime glare-potential hours",
    ),
], ignore_index=True)
display(count_summary_improved)
""".strip()


def main() -> None:
    nb = nbformat.read(TARGET, as_version=4)

    for cell in nb.cells:
        src = getattr(cell, "source", "")
        if src.startswith("## Section 8b: Visualization - clear vs. not-clear days around sunrise and sunset"):
            cell.source = src.replace("## Section 8b:", "## Section 8c:", 1)

    filtered = []
    skip_next = False
    for cell in nb.cells:
        if skip_next:
            skip_next = False
            continue
        src = getattr(cell, "source", "")
        if src.startswith("## Section 8b: Improved count models"):
            skip_next = True
            continue
        if "count_summary_improved = pd.concat([" in src:
            continue
        filtered.append(cell)
    nb.cells = filtered

    insert_at = None
    for idx, cell in enumerate(nb.cells):
        if getattr(cell, "source", "").startswith("## Section 8c: Visualization - clear vs. not-clear days around sunrise and sunset"):
            insert_at = idx
            break

    if insert_at is None:
        raise RuntimeError("Could not find insertion point before Section 8c")

    nb.cells.insert(insert_at, nbformat.v4.new_markdown_cell(SECTION_8B_MD))
    nb.cells.insert(insert_at + 1, nbformat.v4.new_code_cell(SECTION_8B_CODE))

    nbformat.write(nb, TARGET)
    print(f"Updated {TARGET}")


if __name__ == "__main__":
    main()

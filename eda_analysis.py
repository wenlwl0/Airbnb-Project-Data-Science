"""Generate publication-ready EDA from the shared four-snapshot cohort."""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

import listing_churn_analysis as churn_analysis


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
EDA_DIR = OUTPUT_DIR / "eda"
OUTCOME_NAMES = {0: "Retained", 1: "Churned"}
OUTCOME_COLORS = churn_analysis.CLASS_COLORS
NA_VALUES = ["", " ", "NA", "N/A", "null", "None", "NaN", "nan"]

FEATURE_UNITS = {
    "age": "months (3 per observed snapshot)",
    "price": "currency per night",
    "amenity_count": "amenities",
    "host_tenure_days": "days",
    "first_review_age_days": "days",
    "last_review_age_days": "days",
    "availability_30": "days",
    "availability_60": "days",
    "availability_90": "days",
    "availability_365": "days",
    "number_of_reviews": "reviews",
    "number_of_reviews_ltm": "reviews in trailing year",
    "number_of_reviews_l30d": "reviews in trailing 30 days",
    "reviews_per_month": "reviews per month",
    "host_listings_count": "listings",
    "host_total_listings_count": "listings",
    "review_scores_rating": "score (0-5)",
}

NUMERIC_FEATURE_PRIORITY = [
    "age",
    "price",
    "availability_30",
    "availability_60",
    "availability_90",
    "availability_365",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "number_of_reviews_l30d",
    "reviews_per_month",
    "last_review_age_days",
    "first_review_age_days",
    "review_scores_rating",
    "host_listings_count",
    "host_total_listings_count",
    "host_tenure_days",
    "amenity_count",
    "minimum_nights",
    "maximum_nights",
    "estimated_occupancy_l365d",
    "estimated_revenue_l365d",
]

CATEGORICAL_FEATURES = [
    "neighbourhood_group_cleansed",
    "neighbourhood_cleansed",
    "room_type",
    "property_type",
    "host_is_superhost",
    "has_availability",
    "instant_bookable",
    "host_response_time",
]

AVAILABILITY_FEATURES = [
    "has_availability",
    "availability_30",
    "availability_60",
    "availability_90",
    "availability_365",
    "availability_eoy",
    "estimated_occupancy_l365d",
    "estimated_revenue_l365d",
    "minimum_nights",
    "maximum_nights",
    "instant_bookable",
]


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def _feature_missingness(
    features: pd.DataFrame,
    *,
    stage: str,
    population: str,
) -> list[dict[str, Any]]:
    sample_count = len(features)
    rows = []
    for column in features.columns:
        missing_count = int(features[column].isna().sum())
        rows.append(
            {
                "stage": stage,
                "population": population,
                "column": str(column),
                "sample_count": sample_count,
                "missing_count": missing_count,
                "missing_rate": missing_count / sample_count if sample_count else 0.0,
            },
        )
    return rows


def _snapshot_missingness_and_cleaning(
    cohort: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    raw_rows: list[dict[str, Any]] = []
    cleaned_rows: list[dict[str, Any]] = []
    snapshot_dimensions: list[dict[str, Any]] = []
    selected_plan = cohort[["id", "feature_snapshot"]]

    for month, path in churn_analysis.SNAPSHOT_FILES:
        if not path.is_file():
            raise FileNotFoundError(f"Required listing snapshot not found: {path}")
        source = pd.read_csv(
            path,
            dtype={"id": "string"},
            low_memory=False,
            na_values=NA_VALUES,
        )
        source.columns = [str(column).strip() for column in source.columns]
        source["id"] = source["id"].astype("string").str.strip()
        selected_ids = set(
            selected_plan.loc[selected_plan["feature_snapshot"] == month, "id"],
        )
        selected = source.loc[source["id"].isin(selected_ids)].copy()
        if len(selected) != len(selected_ids):
            raise RuntimeError(
                f"Selected rows from {month} do not match the cohort plan.",
            )
        snapshot_dimensions.append(
            {
                "snapshot": month,
                "source_file": path.name,
                "row_count": int(len(source)),
                "column_count": int(len(source.columns)),
                "eligible_selected_row_count": int(len(selected)),
            },
        )
        cleaned, cleaning_report = churn_analysis.clean_listing_snapshot(
            selected,
            snapshot_name=month,
        )
        if set(cleaned["id"]) != selected_ids:
            raise RuntimeError(
                f"Cleaning changed eligible listing IDs for {month}.",
            )
        cleaning_report["eligible_selected_row_count"] = int(len(selected))
        cleaning_report["post_cleaning_missing_cells"] = int(
            cleaned.isna().sum().sum(),
        )
        cleaning_report["pre_cleaning_missing_cells"] = int(
            selected.isna().sum().sum(),
        )

        for stage, frame, rows in (
            ("selected_raw", selected, raw_rows),
            ("after_cleaning", cleaned, cleaned_rows),
        ):
            row_count = len(frame)
            for column in sorted(set(selected.columns) | set(cleaned.columns)):
                column_present = column in frame.columns
                missing_count = (
                    int(frame[column].isna().sum())
                    if column_present
                    else row_count
                )
                rows.append(
                    {
                        "snapshot": month,
                        "stage": stage,
                        "column": column,
                        "column_present": column_present,
                        "eligible_selected_row_count": row_count,
                        "missing_count": missing_count,
                        "missing_rate": (
                            missing_count / row_count if row_count else 0.0
                        ),
                        "status": (
                            "column absent from snapshot"
                            if not column_present
                            else "present"
                        ),
                    },
                )

    return raw_rows, cleaned_rows, snapshot_dimensions


def _numeric_summary(
    features: pd.DataFrame,
    target: pd.Series,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in features.select_dtypes(include=["number"]).columns:
        for outcome in (0, 1):
            group_size = int(target.eq(outcome).sum())
            values = (
                pd.to_numeric(features.loc[target.eq(outcome), column], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            summary: dict[str, Any] = {
                "feature": str(column),
                "unit": FEATURE_UNITS.get(str(column), "source units"),
                "population": "eligible four-snapshot modeling cohort",
                "outcome": OUTCOME_NAMES[outcome],
                "cohort_n": group_size,
                "n_non_missing": int(values.size),
                "missing_n": int(group_size - values.size),
                "missing_rate": (
                    float((group_size - values.size) / group_size)
                    if group_size
                    else None
                ),
                "mean": None,
                "median": None,
                "std": None,
                "q1": None,
                "q3": None,
            }
            if not values.empty:
                summary.update(
                    {
                        "mean": float(values.mean()),
                        "median": float(values.median()),
                        "std": float(values.std(ddof=1)) if len(values) > 1 else None,
                        "q1": float(values.quantile(0.25)),
                        "q3": float(values.quantile(0.75)),
                    },
                )
            rows.append(summary)
    return pd.DataFrame(rows)


def _categorical_summary(
    features: pd.DataFrame,
    target: pd.Series,
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for column in CATEGORICAL_FEATURES:
        if column not in features:
            continue
        categories = features[column].astype("string").fillna("Missing")
        if column in {"host_is_superhost", "has_availability", "instant_bookable"}:
            categories = categories.replace(
                {"t": "Yes", "f": "No", "T": "Yes", "F": "No"},
            )
        summary = pd.DataFrame(
            {"category": categories, "churn": target.to_numpy(dtype=np.int8)},
        ).groupby("category", sort=False, dropna=False)["churn"].agg(
            listing_count="size",
            churned_count="sum",
            churn_rate="mean",
        )
        result[column] = [
            {
                "category": str(category),
                "listing_count": int(row["listing_count"]),
                "denominator": int(row["listing_count"]),
                "churned_count": int(row["churned_count"]),
                "retained_count": int(row["listing_count"] - row["churned_count"]),
                "churn_rate": float(row["churn_rate"]),
                "retained_rate": float(1 - row["churn_rate"]),
                "share_of_cohort": float(row["listing_count"] / len(features)),
            }
            for category, row in summary.iterrows()
        ]
    return result


def _correlation_analysis(
    features: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    numeric = features.select_dtypes(include=["number"])
    variable_columns = [
        column for column in numeric if numeric[column].nunique(dropna=True) > 1
    ]
    numeric = numeric[variable_columns]
    correlations = numeric.corr(method="pearson", min_periods=2)
    correlations.to_csv(EDA_DIR / "numeric_feature_correlations.csv")

    pairs: list[dict[str, Any]] = []
    for left, right in combinations(numeric.columns, 2):
        valid = numeric[left].notna() & numeric[right].notna()
        count = int(valid.sum())
        if count < 2:
            continue
        left_values = numeric.loc[valid, left]
        right_values = numeric.loc[valid, right]
        if left_values.nunique() < 2 or right_values.nunique() < 2:
            continue
        coefficient = left_values.corr(right_values)
        if pd.notna(coefficient):
            pairs.append(
                {
                    "feature_1": str(left),
                    "feature_2": str(right),
                    "pearson_r": float(coefficient),
                    "pairwise_n": count,
                },
            )
    pairs.sort(key=lambda item: (-abs(item["pearson_r"]), item["feature_1"]))
    pd.DataFrame(pairs).to_csv(EDA_DIR / "numeric_feature_correlation_pairs.csv", index=False)
    return correlations, pairs


def _archived_cross_snapshot_fill_audit() -> dict[str, Any] | None:
    """Summarize the archived fill log for leakage auditing only."""
    audit_path = ROOT / "ignore for now" / "dataset_fill_audit.csv"
    if not audit_path.is_file():
        return None
    audit = pd.read_csv(audit_path).fillna({"filled_from": ""})
    required = {"snapshot", "filled_count", "filled_from"}
    if not required.issubset(audit.columns):
        raise ValueError(
            f"Archived fill audit is missing columns: {required - set(audit.columns)}",
        )

    september_by_destination: dict[str, int] = {}
    september_source_rows = 0
    for _, row in audit.iterrows():
        for item in str(row["filled_from"]).split(";"):
            item = item.strip()
            if not item:
                continue
            source, raw_count = item.rsplit(":", 1)
            if source.strip() == "Sep 2026":
                destination = str(row["snapshot"])
                september_by_destination[destination] = (
                    september_by_destination.get(destination, 0) + int(raw_count)
                )
                september_source_rows += 1
    return {
        "audit_file": "ignore for now/dataset_fill_audit.csv",
        "audit_rows": int(len(audit)),
        "fields_with_reported_fills": int(audit["filled_count"].gt(0).sum()),
        "reported_cell_fills": int(audit["filled_count"].sum()),
        "september_sourced_fill_rows": september_source_rows,
        "september_sourced_values_by_destination_snapshot": september_by_destination,
        "september_sourced_value_count": int(sum(september_by_destination.values())),
    }


def _plot_numeric_distributions(
    features: pd.DataFrame,
    target: pd.Series,
) -> list[str]:
    available = [
        column for column in NUMERIC_FEATURE_PRIORITY
        if column in features and features[column].notna().any()
    ]
    available.extend(
        column
        for column in features.select_dtypes(include=["number"]).columns
        if column not in available
    )
    selected = available[:20]
    if not selected:
        return []

    rows = int(np.ceil(len(selected) / 2))
    figure, axes = plt.subplots(rows, 2, figsize=(13, rows * 3.2))
    flat_axes = np.asarray(axes).reshape(-1)
    for axis, column in zip(flat_axes, selected):
        distributions = []
        positions = []
        labels = []
        for outcome in (0, 1):
            values = pd.to_numeric(
                features.loc[target.eq(outcome), column],
                errors="coerce",
            ).dropna()
            if values.empty:
                continue
            distributions.append(values.to_numpy())
            positions.append(outcome + 1)
            labels.append(f"{OUTCOME_NAMES[outcome]}\nn={len(values):,}")
        box = axis.boxplot(
            distributions,
            positions=positions,
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#202124", "linewidth": 1.8},
        )
        for patch, outcome in zip(box["boxes"], (0, 1)):
            patch.set_facecolor(OUTCOME_COLORS[outcome])
            patch.set_alpha(0.72)
        axis.set_xticks(positions, labels)
        axis.set_title(f"{column} · {FEATURE_UNITS.get(column, 'source units')}")
        axis.set_ylabel(FEATURE_UNITS.get(column, "source units"))
        axis.grid(axis="y", alpha=0.22, linestyle="--")
        for outcome in (0, 1):
            values = pd.to_numeric(
                features.loc[target.eq(outcome), column],
                errors="coerce",
            ).dropna()
            if not values.empty:
                axis.text(
                    outcome + 1,
                    0.98,
                    f"median={values.median():,.2f}",
                    transform=axis.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=8,
                )
    for axis in flat_axes[len(selected):]:
        axis.axis("off")
    figure.suptitle(
        "Numerical distributions by September outcome · eligible four-snapshot cohort\n"
        "Boxes show the interquartile range and median; outlier markers are hidden.",
        fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    path = EDA_DIR / "numeric_distributions_by_outcome.png"
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)
    return ["/outputs/eda/numeric_distributions_by_outcome.png"]


def _plot_price_distribution(
    features: pd.DataFrame,
    target: pd.Series,
) -> str | None:
    if "price" not in features:
        return None
    values = pd.to_numeric(features["price"], errors="coerce").to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    lower, upper = np.quantile(finite, [0.01, 0.99])
    if lower == upper:
        lower, upper = float(finite.min()), float(finite.max())
    if lower == upper:
        lower -= 0.5
        upper += 0.5
    padding = (upper - lower) * 0.08
    grid = np.linspace(lower - padding, upper + padding, 400)
    figure, axis = plt.subplots(figsize=(9, 4.5))
    churn_analysis._draw_density_curves(
        axis,
        np.clip(values, lower, upper),
        target,
        grid,
    )
    axis.set_xlabel("Nightly price · displayed range: 1st–99th percentile")
    axis.set_ylabel("Within-outcome density")
    axis.set_title(
        "Nightly price by September outcome · eligible four-snapshot cohort\n"
        "Selected pre-September feature rows; dotted lines mark group medians",
    )
    axis.grid(alpha=0.22, linestyle="--")
    axis.legend(title="Outcome")
    figure.tight_layout()
    path = EDA_DIR / "price_churn_distribution.svg"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return "/outputs/eda/price_churn_distribution.svg"


def _plot_missingness(
    features: pd.DataFrame,
    target: pd.Series,
) -> str | None:
    available = [column for column in AVAILABILITY_FEATURES if column in features]
    if not available:
        return None
    rates = []
    for column in available:
        for outcome in (0, 1):
            group = features.loc[target.eq(outcome), column]
            rates.append(
                {
                    "feature": column,
                    "outcome": OUTCOME_NAMES[outcome],
                    "missing_rate": float(group.isna().mean()),
                    "missing_count": int(group.isna().sum()),
                    "denominator": int(len(group)),
                },
            )
    frame = pd.DataFrame(rates)
    frame.to_csv(EDA_DIR / "availability_missingness_by_outcome.csv", index=False)
    pivot = frame.pivot(index="feature", columns="outcome", values="missing_rate")
    figure, axis = plt.subplots(figsize=(11, max(4, len(available) * 0.45)))
    pivot.plot(
        kind="barh",
        ax=axis,
        color=[OUTCOME_COLORS[0], OUTCOME_COLORS[1]],
        width=0.78,
    )
    axis.set_xlabel("Missing values (% of outcome group)")
    axis.set_ylabel("")
    axis.set_title(
        "Availability / booking-feature missingness by outcome\n"
        "Selected pre-September rows; denominator is all eligible listings in each outcome group",
    )
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
    axis.grid(axis="x", alpha=0.22, linestyle="--")
    axis.legend(title="Outcome")
    figure.tight_layout()
    path = EDA_DIR / "availability_missingness_by_outcome.png"
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)
    return "/outputs/eda/availability_missingness_by_outcome.png"


def _plot_category_rates(
    categories: dict[str, list[dict[str, Any]]],
    overall_rate: float,
) -> list[str]:
    paths = []
    selected = [
        "neighbourhood_group_cleansed",
        "room_type",
        "property_type",
        "host_is_superhost",
        "has_availability",
        "instant_bookable",
        "neighbourhood_cleansed",
    ]
    for feature in selected:
        records = categories.get(feature)
        if not records:
            continue
        minimum_count = 100 if feature == "neighbourhood_cleansed" else 1
        supported = [row for row in records if row["listing_count"] >= minimum_count]
        supported.sort(key=lambda row: (row["churn_rate"], row["listing_count"]))
        if feature == "neighbourhood_cleansed" and len(supported) > 20:
            supported = supported[:10] + supported[-10:]
        if not supported:
            continue
        labels = [
            f"{row['category']} · n={row['listing_count']:,}"
            for row in supported
        ]
        rates = [row["churn_rate"] for row in supported]
        height = max(4.0, len(supported) * 0.34)
        figure, axis = plt.subplots(figsize=(11, height))
        axis.barh(
            labels,
            rates,
            color=OUTCOME_COLORS[1],
            alpha=0.82,
        )
        axis.axvline(
            overall_rate,
            color="#4b5563",
            linestyle="--",
            linewidth=1.4,
            label=f"Overall cohort {overall_rate:.1%}",
        )
        for position, row in enumerate(supported):
            axis.text(
                row["churn_rate"] + 0.004,
                position,
                f"{row['churn_rate']:.1%} ({row['churned_count']:,}/{row['denominator']:,})",
                va="center",
                fontsize=8,
            )
        axis.set_xlim(0, min(1.0, max(rates, default=0.0) + 0.12))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
        axis.set_xlabel("Churned share within category")
        axis.set_ylabel("")
        axis.set_title(
            f"September outcome by {feature.replace('_', ' ')}\n"
            "Eligible four-snapshot cohort; labels show category n and churned/denominator",
        )
        axis.grid(axis="x", alpha=0.22, linestyle="--")
        axis.legend()
        figure.tight_layout()
        filename = f"churn_by_{feature}.png"
        figure.savefig(EDA_DIR / filename, dpi=165, bbox_inches="tight")
        plt.close(figure)
        paths.append(f"/outputs/eda/{filename}")
    return paths


def _render_markdown(
    dashboard: dict[str, Any],
    numeric_summary: pd.DataFrame,
    categories: dict[str, list[dict[str, Any]]],
    correlations: list[dict[str, Any]],
) -> str:
    report = dashboard["cohort"]
    raw = dashboard["raw_snapshots"]
    pattern_rows = dashboard["listing_history"]["presence_patterns"]
    transition_rows = dashboard["transitions"]
    counts = dashboard["outcome_counts"]

    lines = [
        "# Exploratory Data Analysis",
        "",
        "## Scope and population",
        "",
        "This report was generated directly from the four source snapshots and the shared "
        "cohort builder; no prior dashboard statistics are read. Snapshot-level results "
        "are explicitly separated from the eligible modeling-cohort results. Churn means "
        "the listing ID is absent from the September 2026 snapshot; it does not establish "
        "booking status or confirmed permanent removal.",
        "",
        "### Original snapshot dimensions",
        "",
        "| Snapshot | Source file | Rows/listings | Columns |",
        "|---|---|---:|---:|",
    ]
    for row in raw:
        lines.append(
            f"| {row['snapshot']} | `{row['source_file']}` | "
            f"{row['row_count']:,} | {row['column_count']:,} |",
        )
    lines.extend(
        [
            "",
            "### Listing presence and cohort construction",
            "",
            "| Measure | Count | Denominator / definition |",
            "|---|---:|---|",
            f"| Unique listing IDs across snapshots | {report['unique_listing_count']:,} | Union of four snapshot ID sets |",
            f"| Disappeared then reappeared (excluded) | {report['reappeared_listings_excluded']:,} | Unique IDs with a presence gap followed by presence |",
            f"| First observed in September (excluded) | {report['september_only_listings_excluded']:,} | Present only in the final snapshot |",
            f"| Total excluded listings | {counts['excluded']:,} | Union less final eligible cohort |",
            f"| Final eligible cohort | {counts['eligible']:,} | Unique union less the two exclusion groups |",
            f"| Retained | {counts['retained']:,} | Present in September; retained cohort denominator {counts['eligible']:,} |",
            f"| Churned / absent in September | {counts['churned']:,} | Absent in September; retained cohort denominator {counts['eligible']:,} |",
            f"| Overall observed churn rate | {counts['churn_rate']:.2%} | {counts['churned']:,}/{counts['eligible']:,} eligible listings |",
            "",
            "The four-bit presence string is ordered Dec 2025, Mar 2026, Jun 2026, Sep 2026. "
            "Churned listings use their last observed pre-September row; retained listings "
            "use June 2026. Listings absent and subsequently present are excluded. The "
            "feature-date choice for churned listings is retrospective and outcome-conditioned; "
            "these data do not constitute a leakage-free prospective forecasting evaluation.",
            "",
            "#### Consecutive-snapshot transitions",
            "",
            "| From → to | Present in both | Absent from next snapshot | First observed in next | Returned after a gap |",
            "|---|---:|---:|---:|---:|",
        ],
    )
    for row in transition_rows:
        lines.append(
            f"| {row['from_month']} → {row['to_month']} | {row['present_in_both']:,} | "
            f"{row['disappeared_from_snapshot']:,} | {row['first_observed']:,} | "
            f"{row['returned_after_gap']:,} |",
        )
    lines.extend(
        [
            "",
            "#### Most common presence patterns",
            "",
            "| Pattern | Listing count | Share of unique IDs |",
            "|---|---:|---:|",
        ],
    )
    for row in pattern_rows[:20]:
        lines.append(
            f"| `{row['pattern']}` | {row['frequency']:,} | "
            f"{row['frequency'] / report['unique_listing_count']:.2%} |",
        )

    lines.extend(
        [
            "",
            "## Missingness and cleaning",
            "",
            "Raw-snapshot missingness is reported in `listing_churn_dashboard.json` at "
            "the snapshot/column level. The cohort missingness table distinguishes raw "
            "selected rows, post-cleaning values, derived features before model imputation, "
            "and model-transformed values after the training-fitted imputer. A column absent "
            "from a snapshot is reported as absent rather than treated as an observed source null.",
            "",
            "| Population / stage | Rows | Missing cells |",
            "|---|---:|---:|",
        ],
    )
    for row in dashboard["missingness"]["stage_totals"]:
        lines.append(
            f"| {row['stage']} | {row['row_count']:,} | {row['missing_cells']:,} |",
        )
    lines.extend(
        [
            "",
            "The availability audit compares missing-value rates within the retained and "
            "churned groups. Differences may reflect snapshot collection procedures, listing "
            "inactivity, or which pre-September row was selected. Availability fields and "
            "their missingness can act as outcome proxies under retrospective selection; "
            "association alone does not establish a causal or direct leakage mechanism.",
            "",
            "## Numerical features by outcome",
            "",
            "The downloadable `eda_summary.csv` reports observed-value sample sizes, cohort "
            "denominators, missing counts/rates, means, medians, sample standard deviations "
            "(ddof=1), and first/third quartiles for every numeric feature after the shared "
            "feature preparation and before model imputation. Missing values are excluded "
            "from each feature's descriptive statistics.",
            "",
            "| Feature | Outcome | n observed / cohort n | Mean | Median | Sample SD | Q1 | Q3 | Unit |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ],
    )
    priority = [name for name in NUMERIC_FEATURE_PRIORITY if name in set(numeric_summary["feature"])]
    selected_stats = numeric_summary[numeric_summary["feature"].isin(priority)]
    for _, row in selected_stats.iterrows():
        values = [row[name] for name in ("mean", "median", "std", "q1", "q3")]
        shown = ["—" if pd.isna(value) else f"{value:,.3f}" for value in values]
        lines.append(
            f"| `{row['feature']}` | {row['outcome']} | "
            f"{row['n_non_missing']:,}/{row['cohort_n']:,} | "
            f"{shown[0]} | {shown[1]} | {shown[2]} | {shown[3]} | {shown[4]} | "
            f"{row['unit']} |",
        )
    lines.extend(
        [
            "",
            "## Categorical and segment analyses",
            "",
            "Each category's churn rate is churned IDs divided by eligible cohort listings "
            "in that category; category counts and overall-cohort shares are retained in the "
            "dashboard JSON. Neighborhood rates use all observed neighborhoods in the JSON; "
            "the visualization displays neighborhoods with at least 100 listings.",
            "",
        ],
    )
    for feature in (
        "neighbourhood_group_cleansed",
        "room_type",
        "property_type",
        "host_is_superhost",
        "has_availability",
        "instant_bookable",
    ):
        records = categories.get(feature, [])
        if not records:
            continue
        lines.extend(
            [
                f"### {feature.replace('_', ' ').title()}",
                "",
                "| Category | n | Churned | Churn rate | Share of eligible cohort |",
                "|---|---:|---:|---:|---:|",
            ],
        )
        for row in sorted(records, key=lambda item: (-item["listing_count"], item["category"]))[:30]:
            lines.append(
                f"| {row['category']} | {row['listing_count']:,} | "
                f"{row['churned_count']:,} | {row['churn_rate']:.2%} | "
                f"{row['share_of_cohort']:.2%} |",
            )
        lines.append("")

    neighborhoods = categories.get("neighbourhood_cleansed", [])
    supported = [row for row in neighborhoods if row["listing_count"] >= 100]
    if supported:
        extremes = sorted(supported, key=lambda row: row["churn_rate"])
        lines.extend(
            [
                "### Neighborhoods (minimum n=100 for reported extremes)",
                "",
                "| Neighborhood | n | Churned | Churn rate |",
                "|---|---:|---:|---:|",
            ],
        )
        for row in extremes[:10] + extremes[-10:]:
            lines.append(
                f"| {row['category']} | {row['listing_count']:,} | "
                f"{row['churned_count']:,} | {row['churn_rate']:.2%} |",
            )
        lines.append("")

    lines.extend(
        [
            "Host portfolio size, Superhost status, review volume/frequency/recency, "
            "availability and booking characteristics are also summarized in the numeric "
            "feature table and dashboard. Amenity count is the parsed length of each source "
            "amenity list. Individual amenity indicators are described separately below.",
            "",
            "## Correlation",
            "",
            "Pearson correlations are calculated pairwise among numeric, non-imputed "
            "eligible-cohort predictors. Pairwise sample sizes are included in "
            "`outputs/eda/numeric_feature_correlation_pairs.csv`; constant or all-missing "
            "pairs are omitted.",
            "",
            "| Feature 1 | Feature 2 | Pearson r | Pairwise n |",
            "|---|---|---:|---:|",
        ],
    )
    for row in correlations[:20]:
        lines.append(
            f"| `{row['feature_1']}` | `{row['feature_2']}` | "
            f"{row['pearson_r']:.4f} | {row['pairwise_n']:,} |",
        )
    amenity = dashboard["amenities"]
    lines.extend(
        [
            "",
            "## Amenities",
            "",
            f"The eligible cohort contains {amenity['unique_amenity_count']:,} unique "
            f"normalized amenity labels. The existing amenity indicator output creates "
            f"{amenity['binary_indicator_count']:,} binary columns for amenities reported "
            f"by at least {amenity['minimum_listing_count']:,} eligible listings "
            f"(denominator: {counts['eligible']:,}). These indicators are for EDA; the "
            "primary random-forest feature table uses amenity count rather than the individual "
            "binary indicators.",
            "",
            "## Availability ablation and interpretation",
            "",
        ],
    )
    ablation = dashboard.get("availability_ablation") or {}
    if ablation:
        lines.extend(
            [
                f"On the same stratified host-group holdout and with identical Random Forest "
                f"settings, ROC-AUC was {ablation['with_feature_auc']:.4f} with "
                f"`has_availability` and {ablation['without_feature_auc']:.4f} without it "
                f"(difference {ablation['auc_difference']:+.4f}). The holdout has "
                f"{ablation['test_count']:,} listings "
                f"({ablation['test_churned_count']:,} churned; "
                f"{ablation['test_retained_count']:,} retained).",
                "",
                f"Missing `has_availability` occurs in "
                f"{ablation['missing_count_retained']:,}/{ablation['retained_count']:,} "
                f"retained rows ({ablation['missing_rate_retained']:.2%}) and "
                f"{ablation['missing_count_churned']:,}/{ablation['churned_count']:,} "
                f"churned rows ({ablation['missing_rate_churned']:.2%}). This is a risk "
                "audit rather than proof of direct target leakage. "
                "Feature-row timing is outcome-conditioned for churned listings, so the "
                "overall methodology remains retrospective, not leakage-free prospective forecasting.",
                "",
            ],
        )
    else:
        lines.extend(["Availability ablation results were not supplied.", ""])
    lines.extend(
        [
            "## Visualizations",
            "",
            "The dashboard includes the legacy feature-importance, geographic, host-portfolio, "
            "amenity, and listing-history visuals regenerated by `listing_churn_analysis.py`. "
            "Additional cohort-level charts are in `outputs/eda/`; the neural-network folder "
            "contains its separately regenerated descriptive charts. All class-comparison "
            "visuals use green for retained and red for churned listings.",
            "",
        ],
    )
    return "\n".join(lines)


def build_publication_eda(
    cohort: pd.DataFrame,
    cohort_report: dict[str, Any],
    listing_history: dict[str, Any],
    availability_ablation: dict[str, Any] | None = None,
    supplemental_eda: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write all EDA tables, charts, and factual summaries from the shared cohort."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    cohort = cohort.reset_index(drop=True)
    target = cohort["churn"].astype("int8").reset_index(drop=True)
    if cohort["id"].duplicated().any():
        raise RuntimeError("The EDA cohort contains duplicate listing IDs.")
    if len(cohort) != int(cohort_report["eligible_listing_count"]):
        raise RuntimeError("EDA cohort size does not match the shared cohort report.")

    # Keep the notebook's modeling input current, then verify its keys and labels.
    cleaned_path = ROOT / "Datasets" / "cleaned.csv"
    cohort.to_csv(cleaned_path, index=False, quoting=1)
    (ROOT / "Datasets" / "cleaned_cohort_report.json").write_text(
        json.dumps(_json_value(cohort_report), indent=2),
        encoding="utf-8",
    )
    saved = pd.read_csv(cleaned_path, dtype={"id": "string"}, low_memory=False)
    expected_labels = cohort[["id", "churn"]].copy()
    saved_labels = saved[["id", "churn"]].copy()
    expected_labels["id"] = expected_labels["id"].astype("string").str.strip()
    saved_labels["id"] = saved_labels["id"].astype("string").str.strip()
    expected_labels["churn"] = expected_labels["churn"].astype("int8")
    saved_labels["churn"] = saved_labels["churn"].astype("int8")
    expected_labels = expected_labels.sort_values("id").reset_index(drop=True)
    saved_labels = saved_labels.sort_values("id").reset_index(drop=True)
    if not expected_labels.equals(saved_labels):
        raise RuntimeError("Saved modeling data IDs/labels differ from the EDA cohort.")
    cohort_fingerprint = hashlib.sha256(
        "\n".join(
            f"{row.id}\t{int(row.churn)}"
            for row in expected_labels.itertuples(index=False)
        ).encode("utf-8"),
    ).hexdigest()

    raw_missingness, cleaned_missingness, raw_dimensions = (
        _snapshot_missingness_and_cleaning(cohort)
    )
    features = churn_analysis.prepare_features(cohort).reset_index(drop=True)
    if len(features) != len(target):
        raise RuntimeError("Feature engineering changed the EDA cohort row count.")
    numeric_summary = _numeric_summary(features, target)
    numeric_summary.to_csv(OUTPUT_DIR / "eda_summary.csv", index=False)
    categories = _categorical_summary(features, target)

    numeric_columns = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]
    train_indices, test_indices = churn_analysis.host_group_holdout_indices(
        target,
        churn_analysis.listing_host_groups(cohort),
        n_splits=4,
    )
    imputation_model = churn_analysis.build_churn_model(
        numeric_columns,
        categorical_columns,
    )
    preprocessor = imputation_model.named_steps["preprocessor"]
    training_matrix = preprocessor.fit_transform(features.iloc[train_indices])
    test_matrix = preprocessor.transform(features.iloc[test_indices])

    def unresolved_missing_count(matrix: Any) -> int:
        if hasattr(matrix, "data") and not isinstance(matrix, np.ndarray):
            values = matrix.data
        else:
            values = np.asarray(matrix)
        return int((~np.isfinite(values)).sum())

    train_missing_after = unresolved_missing_count(training_matrix)
    test_missing_after = unresolved_missing_count(test_matrix)
    if train_missing_after or test_missing_after:
        raise RuntimeError("Model preprocessing left missing/non-finite values.")

    before_model_imputation = _feature_missingness(
        features,
        stage="before_model_imputation",
        population="eligible four-snapshot modeling cohort",
    )
    missingness_stage_totals = [
        {
            "stage": "Selected raw rows before cleaning",
            "row_count": int(len(cohort)),
            "missing_cells": int(sum(row["missing_count"] for row in raw_missingness)),
        },
        {
            "stage": "Selected rows after snapshot cleaning (no imputation)",
            "row_count": int(len(cohort)),
            "missing_cells": int(sum(row["missing_count"] for row in cleaned_missingness)),
        },
        {
            "stage": "Engineered cohort features before model imputation",
            "row_count": int(len(features)),
            "missing_cells": int(sum(row["missing_count"] for row in before_model_imputation)),
        },
        {
            "stage": "Training-fitted model transformation: unresolved missing/non-finite",
            "row_count": int(len(cohort)),
            "missing_cells": train_missing_after + test_missing_after,
        },
    ]

    correlations, correlation_pairs = _correlation_analysis(features)
    correlation_image = None
    if not correlations.empty:
        chart_features = [
            column
            for column in features[numeric_columns]
            .var()
            .sort_values(ascending=False)
            .index
            if column in correlations.index
        ][:25]
        matrix = correlations.loc[chart_features, chart_features]
        figure, axis = plt.subplots(
            figsize=(max(9, len(chart_features) * 0.42), max(8, len(chart_features) * 0.38)),
        )
        image = axis.imshow(matrix.fillna(0), cmap="RdBu_r", vmin=-1, vmax=1)
        axis.set_xticks(range(len(chart_features)), chart_features, rotation=90, fontsize=7)
        axis.set_yticks(range(len(chart_features)), chart_features, fontsize=7)
        axis.set_title(
            "Pearson correlations · numeric eligible-cohort features\n"
            "Pairwise complete observations; matrix shows up to 25 highest-variance features",
        )
        figure.colorbar(image, ax=axis, shrink=0.78, label="Pearson r")
        figure.tight_layout()
        figure.savefig(EDA_DIR / "numeric_feature_correlations.png", dpi=170)
        plt.close(figure)
        correlation_image = "/outputs/eda/numeric_feature_correlations.png"

    numeric_images = _plot_numeric_distributions(features, target)
    price_image = _plot_price_distribution(features, target)
    missingness_image = _plot_missingness(features, target)
    category_images = _plot_category_rates(categories, float(target.mean()))

    amenity_indicators, amenity_rankings, unique_amenity_count = (
        churn_analysis.build_amenity_indicators(
            cohort["id"],
            cohort["amenities"],
            target,
        )
    )
    amenity_path = OUTPUT_DIR / "listing_amenity_indicators.csv"
    amenity_indicators.to_csv(amenity_path, index=False)
    amenity_count = len(amenity_indicators.columns) - 2
    cleaning_summary = cohort_report.get("cleaning", [])
    raw_missing_count = int(sum(row["missing_count"] for row in raw_missingness))
    cleaned_missing_count = int(sum(row["missing_count"] for row in cleaned_missingness))
    archived_fill_audit = _archived_cross_snapshot_fill_audit()
    denominator_by_outcome = {
        OUTCOME_NAMES[outcome]: int(target.eq(outcome).sum())
        for outcome in (0, 1)
    }

    dashboard: dict[str, Any] = {
        "population": {
            "raw_snapshot_eda": "Each complete original source snapshot",
            "modeling_cohort_eda": (
                "Eligible listing IDs from the union of all four snapshots, "
                "after reappearance and September-only exclusions"
            ),
            "feature_selection": (
                "Churned: last observed pre-September row; retained: June 2026 row"
            ),
            "outcome_definition": "churn=1 iff listing ID is absent in September 2026",
        },
        "raw_snapshots": raw_dimensions,
        "listing_history": listing_history,
        "transitions": (
            supplemental_eda["lifecycle"]["transitions"]
            if supplemental_eda
            else []
        ),
        "cohort": cohort_report,
        "outcome_counts": {
            "eligible": int(len(cohort)),
            "excluded": int(
                cohort_report["unique_listing_count"]
                - cohort_report["eligible_listing_count"],
            ),
            "retained": denominator_by_outcome["Retained"],
            "churned": denominator_by_outcome["Churned"],
            "churn_rate": float(target.mean()),
        },
        "missingness": {
            "raw_selected_rows_by_snapshot": raw_missingness,
            "after_cleaning_by_snapshot": cleaned_missingness,
            "before_model_imputation": before_model_imputation,
            "stage_totals": missingness_stage_totals,
            "explanation": (
                "Snapshot-cleaning preserves eligible rows and does not impute. "
                "Model imputers are fit on host-group training rows and applied "
                "to their holdout rows; no cross-snapshot value filling is used."
            ),
        },
        "numerical_features": numeric_summary.to_dict(orient="records"),
        "categorical_features": categories,
        "correlation": {
            "method": "Pearson, pairwise complete observations",
            "pairs": correlation_pairs,
            "matrix_csv": "/outputs/eda/numeric_feature_correlations.csv",
            "pair_csv": "/outputs/eda/numeric_feature_correlation_pairs.csv",
            "chart": correlation_image,
        },
        "availability_ablation": availability_ablation,
        "amenities": {
            "unique_amenity_count": int(unique_amenity_count),
            "minimum_listing_count": churn_analysis.MIN_AMENITY_LISTINGS,
            "binary_indicator_count": int(amenity_count),
            "indicator_listing_count": int(len(amenity_indicators)),
            "indicator_csv": "/outputs/listing_amenity_indicators.csv",
            "amenity_churn_rates": amenity_rankings,
        },
        "visualizations": {
            "numerical_distributions": numeric_images,
            "price_distribution": price_image,
            "availability_missingness": missingness_image,
            "category_churn_rates": category_images,
        },
        "cohort_saved_modeling_dataset": {
            "path": "Datasets/cleaned.csv",
            "row_count": int(len(saved)),
            "ids_and_churn_labels_match_eda": True,
            "sorted_id_churn_sha256": cohort_fingerprint,
        },
        "cleaning_reports": cleaning_summary,
    }
    dashboard = _json_value(dashboard)

    report_path = OUTPUT_DIR / "eda_report.md"
    report_path.write_text(
        _render_markdown(dashboard, numeric_summary, categories, correlation_pairs),
        encoding="utf-8",
    )

    data_preparation_lines = [
        "# Data Preparation Summary",
        "",
        "## Source and cohort selection",
        "",
        "Four original listing snapshots are read directly: December 2025, March 2026, "
        "June 2026, and September 2026. IDs are matched as trimmed strings. The target is "
        "ID absence in September. Listings with a presence gap followed by reappearance "
        "and listings first observed in September are excluded. Retained listings use "
        "June predictors; churned listings use the last observed pre-September row. The "
        "shared implementation is `listing_churn_analysis.build_modeling_cohort`, used "
        "by feature engineering, the churn analysis, and this EDA.",
        "",
        "This selected feature date for churned listings is retrospective and "
        "outcome-conditioned. It may leak outcome timing and must not be described as a "
        "leakage-free prospective forecast. Absence from the snapshot is not proof of "
        "booking, unavailability, or permanent removal.",
        "",
        f"Eligible rows: {len(cohort):,}; retained: {denominator_by_outcome['Retained']:,}; "
        f"churned: {denominator_by_outcome['Churned']:,}; observed churn rate: "
        f"{target.mean():.2%}.",
        "",
        "Feature-row counts by selected predictor snapshot:",
        "",
        "| Selected feature snapshot | Eligible rows |",
        "|---|---:|",
    ]
    for snapshot, count in sorted(
        cohort["feature_snapshot"].value_counts().items(),
        key=lambda item: next(
            index
            for index, (month, _) in enumerate(churn_analysis.SNAPSHOT_FILES)
            if month == item[0]
        ),
    ):
        data_preparation_lines.append(f"| {snapshot} | {int(count):,} |")
    data_preparation_lines.extend(
        [
            "",
            "## Cleaning actually applied",
            "",
            "For selected feature rows, `clean_listing_snapshot` trims column names and "
            "string values; normalizes empty/`nan`/`None` strings to missing; removes exact "
            "duplicate rows; drops missing IDs and keeps the first row for duplicate IDs; "
            "converts listed numeric fields (including currency-formatted price), percent "
            "fields, and date fields; and replaces infinities with missing values. Invalid "
            "latitude/longitude, nights values outside 1–3650, review scores outside 0–5, "
            "and non-positive prices are set to missing rather than deleting the listing. "
            "The cleaning implementation does not globally fill missing values.",
            "",
            "| Selected feature snapshot | Selected rows | Exact duplicate rows removed | Invalid IDs removed | Duplicate IDs removed |",
            "|---|---:|---:|---:|---:|",
        ],
    )
    for row in cleaning_summary:
        data_preparation_lines.append(
            f"| {row['snapshot']} | {row['input_row_count']:,} | "
            f"{row['duplicate_rows_removed']:,} | {row['invalid_ids_removed']:,} | "
            f"{row['duplicate_ids_removed']:,} |",
        )
    data_preparation_lines.extend(
        [
            "",
            "Counts below are actual per-snapshot conversions/outlier values identified "
            "in the selected cohort; a zero-count field is omitted.",
            "",
            "| Snapshot | Cleaning action | Field | Count set/coerced |",
            "|---|---|---|---:|",
        ],
    )
    cleaning_event_count = 0
    for row in cleaning_summary:
        for action_key, action_label in (
            ("numeric_coercions", "Unparseable numeric value coerced to missing"),
            ("outliers_set_to_missing", "Outlier set to missing"),
        ):
            for feature, count in row.get(action_key, {}).items():
                if count:
                    data_preparation_lines.append(
                        f"| {row['snapshot']} | {action_label} | `{feature}` | {count:,} |",
                    )
                    cleaning_event_count += 1
    if not cleaning_event_count:
        data_preparation_lines.append(
            "| All selected snapshots | No numeric coercions/outliers recorded | — | 0 |",
        )
    data_preparation_lines.extend(
        [
            "",
            "## Missing-value treatment and temporal-leakage audit",
            "",
            f"Selected raw rows contain {raw_missing_count:,} missing cells; after the "
            f"cleaning rules above the selected rows contain {cleaned_missing_count:,}. "
            f"The prepared predictor matrix has "
            f"{missingness_stage_totals[2]['missing_cells']:,} missing cells before "
            "model-specific imputation. Snapshot/column missingness is available in "
            "`listing_churn_dashboard.json` and distinguishes columns absent from a "
            "snapshot from columns present with nulls.",
            "",
            "No cross-snapshot value transfer or forward/backward fill is performed by "
            "the current modeling pipeline. The file named "
            "`Missingness_Analysis_After_Filling_With_ListingIDMatch.py` is a diagnostic "
            "of source-snapshot nulls/schema differences; it does not fill values. "
            "Consequently it cannot introduce cross-snapshot temporal leakage. Numeric "
            "imputation is fit inside each model's training partition, not before the "
            "host-group split.",
            "",
            "### Archived cross-snapshot fills (historical audit only)",
            *(
                [
                    f"The archived `{archived_fill_audit['audit_file']}` contains "
                    f"{archived_fill_audit['audit_rows']:,} snapshot/column rows and "
                    f"reports {archived_fill_audit['reported_cell_fills']:,} cell fills "
                    f"({archived_fill_audit['fields_with_reported_fills']:,} rows with "
                    "fills). It records "
                    f"{archived_fill_audit['september_sourced_value_count']:,} values "
                    "sourced from September 2026 and inserted into earlier snapshots: "
                    + ", ".join(
                        f"{snapshot} {count:,}"
                        for snapshot, count in sorted(
                            archived_fill_audit[
                                "september_sourced_values_by_destination_snapshot"
                            ].items(),
                        )
                    )
                    + ". Such archived fills contain future information relative to "
                    "the earlier feature snapshots and must not be used for prospective "
                    "prediction or temporal evaluation.",
                    "This archived log is consulted only to document historical "
                    "procedure. It is not used to compute current cohort statistics or "
                    "model inputs. The current pipeline reads the selected raw snapshot "
                    "row per listing and performs no cross-snapshot filling.",
                ]
                if archived_fill_audit
                else [
                    "No archived cross-snapshot fill audit was found. The current "
                    "pipeline itself performs no cross-snapshot filling."
                ]
            ),
            "",
            "The primary Random Forest imputes numeric values with the training-fold "
            "median and adds numeric missingness indicators. Categorical values are "
            "imputed to the literal `Missing` category. In the 4-fold stratified "
            "host-group holdout, preprocessor output contained "
            f"{train_missing_after + test_missing_after:,} non-finite values after "
            "transformation (training n={len(train_indices):,}; test n={len(test_indices):,}).",
            "",
            "The decision-tree notebook separately uses a training-fitted numeric "
            "median imputer and a training-fitted categorical most-frequent imputer; "
            "unseen test categories are ignored by its one-hot encoder. The neural-network "
            "pipeline uses median numeric imputation with missingness indicators and a "
            "`Missing` categorical value, followed by one-hot encoding. Its neural-network "
            "and logistic-regression inputs are standardized using a scaler fit on training "
            "hosts only. The clustering branch uses a median imputer and standardizes "
            "numeric data for descriptive clustering; this is not used as a prospective "
            "predictive evaluation.",
            "",
            (
                "The availability audit reports missingness separately by outcome and "
                "compares Random Forest ROC-AUC with and without `has_availability` on "
                "the same stratified host-group holdout and settings. "
                + (
                    f"Observed ROC-AUC: {availability_ablation['with_feature_auc']:.4f} "
                    f"with the field and "
                    f"{availability_ablation['without_feature_auc']:.4f} without it "
                    f"(difference {availability_ablation['auc_difference']:+.4f}; "
                    f"test n={availability_ablation['test_count']:,}). "
                    if availability_ablation
                    else "AUC ablation values were not supplied. "
                )
                + "The selected observation date remains outcome-conditioned for "
                "churned listings, so this ablation identifies sensitivity, not a "
                "fully leakage-free score."
            ),
            "",
            "## Feature engineering",
            "",
            "`age` counts three months for each observed snapshot from first appearance "
            "through the selected feature snapshot, inclusive. The list fields "
            "`amenities` and `host_verifications` become their parsed list lengths "
            "(`amenity_count` and `host_verification_count`). Dates `host_since`, "
            "`first_review`, and `last_review` become day differences from the latest "
            "`last_scraped` date in that listing's selected source snapshot. Percent "
            "suffixes are removed from host response/acceptance rates; price currency "
            "symbols and commas are removed before numeric conversion. Non-predictor "
            "identifiers, target/snapshot metadata, URLs, text descriptions, host identity "
            "and calendar scrape metadata are excluded from the primary feature table.",
            "",
            "All prepared numeric and categorical predictors are used by the primary "
            "Random Forest; the top-20 feature list only controls reporting and does not "
            "select the model's training variables. Amenity indicators are generated for "
            "EDA only: an amenity becomes a binary column if it occurs in at least "
            f"{churn_analysis.MIN_AMENITY_LISTINGS:,} eligible listings. The cohort "
            f"contains {unique_amenity_count:,} unique normalized amenity labels and "
            f"{amenity_count:,} such indicators.",
            "",
            "## Encoding, scaling, and model-specific feature selection",
            "",
            "The primary Random Forest uses one-hot encoding for categorical columns, "
            "groups categories with fewer than 25 training examples as infrequent, and "
            "uses `handle_unknown='infrequent_if_exist'`. It has 300 trees, "
            "`min_samples_leaf=10`, `class_weight='balanced_subsample'`, random state 42, "
            "and no feature scaling. The model's host-group holdout is stratified and "
            "uses the first split from a 4-split `StratifiedGroupKFold`.",
            "",
            "In `02_modeling.ipynb`, numeric columns with at least one training observation "
            "and categorical columns with 1–100 observed training categories are retained. "
            "Categorical variables use one-hot encoding (`handle_unknown='ignore'`, "
            "`min_frequency=25`); the decision tree does not scale features. Its existing "
            "algorithms, hyperparameters, tuning grid, threshold selection, and evaluation "
            "procedure are not changed by this EDA update.",
            "",
            "The neural-network and logistic-regression branch uses one-hot encoding with "
            "drop-first, unknown-category ignore, and minimum frequency 25, then standardizes "
            "the encoded matrix with a training-fitted `StandardScaler`. These pipelines "
            "remain separate from the primary Random Forest and notebook decision tree; "
            "their current modeling settings are unchanged.",
            "",
        ],
    )
    (OUTPUT_DIR / "data_preparation_summary.md").write_text(
        "\n".join(data_preparation_lines),
        encoding="utf-8",
    )

    return dashboard


def main() -> None:
    churn_analysis.main()


if __name__ == "__main__":
    main()

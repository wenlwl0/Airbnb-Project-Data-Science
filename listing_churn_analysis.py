"""Rank listing churn predictors and chart class-normalized feature distributions."""

from __future__ import annotations

import ast
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
from scipy.stats import gaussian_kde
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
BASELINE_PATH = ROOT / "Datasets" / "listings_dec25.csv"
FOLLOWUP_PATH = ROOT / "Datasets" / "listings_sep26.csv"
SNAPSHOT_FILES = [
    ("Dec 2025", BASELINE_PATH),
    ("Mar 2026", ROOT / "Datasets" / "listings_march26.csv"),
    ("Jun 2026", ROOT / "Datasets" / "listings_june26.csv"),
    ("Sep 2026", FOLLOWUP_PATH),
]
OUTPUT_DIR = ROOT / "outputs"
RANDOM_STATE = 42
MIN_AMENITY_LISTINGS = 100

NON_PREDICTOR_COLUMNS = {
    "id",
    "churn",
    "feature_snapshot",
    "feature_reference_date",
    "presence_pattern",
    "listing_url",
    "scrape_id",
    "last_scraped",
    "source",
    "name",
    "description",
    "neighborhood_overview",
    "picture_url",
    "host_id",
    "host_url",
    "host_profile_id",
    "host_profile_url",
    "host_name",
    "host_about",
    "host_location",
    "host_thumbnail_url",
    "host_picture_url",
    "calendar_updated",
    "calendar_last_scraped",
    "license",
}
PERCENT_COLUMNS = {"host_response_rate", "host_acceptance_rate"}
DATE_COLUMNS = {"host_since", "first_review", "last_review"}
LIST_COLUMNS = {"amenities", "host_verifications"}
LIST_FEATURE_NAMES = {
    "amenities": "amenity_count",
    "host_verifications": "host_verification_count",
}
CLASS_NAMES = {0: "Retained", 1: "Churned"}
CLASS_COLORS = {0: "#2F9D68", 1: "#E45756"}

NUMERIC_COLUMNS = {
    "host_listings_count",
    "host_total_listings_count",
    "accommodates",
    "bathrooms",
    "bathrooms_number",
    "bedrooms",
    "beds",
    "price",
    "minimum_nights",
    "maximum_nights",
    "minimum_minimum_nights",
    "maximum_minimum_nights",
    "minimum_maximum_nights",
    "maximum_maximum_nights",
    "minimum_nights_avg_ntm",
    "maximum_nights_avg_ntm",
    "calendar_updated",
    "availability_30",
    "availability_60",
    "availability_90",
    "availability_365",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "number_of_reviews_l30d",
    "availability_eoy",
    "number_of_reviews_ly",
    "estimated_occupancy_l365d",
    "estimated_revenue_l365d",
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value",
    "reviews_per_month",
    "latitude",
    "longitude",
}


def _list_length(value: object) -> float:
    if not isinstance(value, str):
        return np.nan
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return np.nan
    return float(len(parsed)) if isinstance(parsed, (list, tuple, set)) else np.nan


def _amenity_key(value: str) -> str:
    return value.strip().casefold()


def build_churn_cohort_plan(
    snapshot_ids: dict[str, pd.Series],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Choose one pre-September feature snapshot for each eligible listing."""
    snapshot_names = [month for month, _ in SNAPSHOT_FILES]
    if set(snapshot_ids) != set(snapshot_names):
        raise ValueError(
            "Listing IDs are required for all four configured snapshots."
        )

    ids_by_snapshot: list[set[str]] = []
    for month in snapshot_names:
        ids = snapshot_ids[month].astype("string").str.strip()
        if ids.isna().any() or ids.eq("").any():
            raise ValueError(f"{month} snapshot contains missing listing IDs.")
        if ids.duplicated().any():
            raise ValueError(f"{month} snapshot contains duplicate listing IDs.")
        ids_by_snapshot.append(set(ids))

    all_ids = set.union(*ids_by_snapshot)
    records: list[dict[str, object]] = []
    reappeared_count = 0
    september_only_count = 0

    for listing_id in sorted(all_ids):
        pattern = tuple(int(listing_id in ids) for ids in ids_by_snapshot)
        seen_present = False
        absent_after_presence = False
        reappeared = False
        for is_present in pattern:
            if is_present:
                if absent_after_presence:
                    reappeared = True
                    break
                seen_present = True
            elif seen_present:
                absent_after_presence = True

        if reappeared:
            reappeared_count += 1
            continue
        if pattern[-1] and not any(pattern[:-1]):
            september_only_count += 1
            continue

        churn = int(not pattern[-1])
        first_present = pattern.index(1)
        feature_index = (
            max(index for index, value in enumerate(pattern[:-1]) if value)
            if churn
            else len(snapshot_names) - 2
        )
        records.append(
            {
                "id": listing_id,
                "presence_pattern": "".join(map(str, pattern)),
                "feature_snapshot": snapshot_names[feature_index],
                "churn": churn,
                "age": 3 * (feature_index - first_present + 1),
            }
        )

    plan = pd.DataFrame.from_records(
        records,
        columns=["id", "presence_pattern", "feature_snapshot", "churn", "age"],
    )
    if plan.empty:
        raise ValueError("No eligible listings remain after cohort filtering.")

    feature_snapshot_counts = {
        month: int(count)
        for month, count in plan["feature_snapshot"].value_counts().items()
    }
    report: dict[str, object] = {
        "unique_listing_count": len(all_ids),
        "reappeared_listings_excluded": reappeared_count,
        "september_only_listings_excluded": september_only_count,
        "eligible_listing_count": len(plan),
        "churned_listing_count": int(plan["churn"].sum()),
        "retained_listing_count": int((plan["churn"] == 0).sum()),
        "feature_snapshot_counts": feature_snapshot_counts,
        "age_definition": (
            "Three months per observed snapshot from first appearance through "
            "the selected feature snapshot, inclusive."
        ),
    }
    return plan, report


def build_modeling_cohort() -> tuple[pd.DataFrame, dict[str, object]]:
    """Load selected pre-September listing rows and attach the shared target."""
    snapshot_ids: dict[str, pd.Series] = {}
    for month, path in SNAPSHOT_FILES:
        if not path.is_file():
            raise FileNotFoundError(f"Required listing snapshot not found: {path}")
        listing_ids = pd.read_csv(
            path,
            usecols=["id"],
            dtype={"id": "string"},
        )["id"].str.strip()
        snapshot_ids[month] = listing_ids

    plan, report = build_churn_cohort_plan(snapshot_ids)
    selected_rows: list[pd.DataFrame] = []
    cleaning_reports: list[dict[str, object]] = []

    for month, path in SNAPSHOT_FILES:
        month_plan = plan.loc[plan["feature_snapshot"] == month]
        selected_ids = set(month_plan["id"])
        if not selected_ids:
            continue

        snapshot = pd.read_csv(
            path,
            dtype={"id": "string"},
            low_memory=False,
        )
        snapshot.columns = [str(column).strip() for column in snapshot.columns]
        snapshot["id"] = snapshot["id"].astype("string").str.strip()
        reference_date = (
            pd.to_datetime(snapshot["last_scraped"], errors="coerce").max()
            if "last_scraped" in snapshot
            else pd.NaT
        )
        selected = snapshot.loc[snapshot["id"].isin(selected_ids)].copy()
        del snapshot
        cleaned, cleaning_report = clean_listing_snapshot(
            selected,
            snapshot_name=month,
        )
        cleaned["feature_snapshot"] = month
        cleaned["feature_reference_date"] = reference_date
        selected_rows.append(cleaned)
        cleaning_reports.append(cleaning_report)

    cohort = pd.concat(
        [
            frame.dropna(axis="columns", how="all")
            for frame in selected_rows
        ],
        ignore_index=True,
    )
    cohort = cohort.merge(
        plan,
        on=["id", "feature_snapshot"],
        how="left",
        validate="one_to_one",
    )
    if cohort["churn"].isna().any() or len(cohort) != len(plan):
        raise RuntimeError("Selected feature rows do not match the cohort plan.")

    report["cleaning"] = cleaning_reports
    return cohort, report


def listing_host_groups(data: pd.DataFrame) -> pd.Series:
    """Return host groups, falling back to listing IDs when host IDs are absent."""
    listing_ids = data["id"].astype("string")
    if "host_id" not in data:
        return "listing:" + listing_ids
    host_ids = data["host_id"].astype("string").str.strip()
    valid_host_ids = host_ids.notna() & host_ids.ne("")
    return ("host:" + host_ids).where(valid_host_ids, "listing:" + listing_ids)


def host_group_holdout_indices(
    target: pd.Series,
    groups: pd.Series,
    *,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Create one stratified holdout fold with hosts kept on one side."""
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    train_indices, test_indices = next(
        splitter.split(np.zeros(len(target)), target, groups)
    )
    return train_indices, test_indices


def clean_listing_snapshot(
    data: pd.DataFrame,
    *,
    snapshot_name: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Clean a listing snapshot while preserving rows for missing-value imputation."""
    original_row_count = len(data)
    cleaned = data.copy()
    cleaned.columns = [str(column).strip() for column in cleaned.columns]

    duplicate_row_count = int(cleaned.duplicated().sum())
    if duplicate_row_count:
        cleaned = cleaned.drop_duplicates().copy()

    invalid_id_count = 0
    duplicate_id_count = 0
    if "id" in cleaned:
        cleaned["id"] = cleaned["id"].astype("string").str.strip().replace("", pd.NA)
        invalid_id_count = int(cleaned["id"].isna().sum())
        duplicate_id_count = int(cleaned["id"].duplicated(keep="first").sum())
        cleaned = cleaned.loc[cleaned["id"].notna()].copy()
        cleaned = cleaned.drop_duplicates(subset=["id"], keep="first")
    else:
        raise ValueError(f"{snapshot_name} snapshot is missing the required id column.")

    object_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in object_columns:
        if column == "id":
            continue
        normalized = (
            cleaned[column]
            .astype("string")
            .str.strip()
            .replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA})
        )
        cleaned[column] = normalized.astype(object).where(normalized.notna(), np.nan)

    coerced_counts: dict[str, int] = {}
    for column in NUMERIC_COLUMNS & set(cleaned.columns):
        if column == "calendar_updated":
            continue
        original_missing = int(cleaned[column].isna().sum())
        if column == "price":
            values = cleaned[column].astype("string").str.replace(
                r"[$,\s]",
                "",
                regex=True,
            )
        else:
            values = cleaned[column]
        converted = pd.to_numeric(values, errors="coerce")
        coercion_count = int(converted.isna().sum() - original_missing)
        if coercion_count > 0:
            coerced_counts[column] = max(coercion_count, 0)
        cleaned[column] = converted

    for column in PERCENT_COLUMNS & set(cleaned.columns):
        cleaned[column] = pd.to_numeric(
            cleaned[column].astype("string").str.rstrip("%"),
            errors="coerce",
        )

    for column in DATE_COLUMNS & set(cleaned.columns):
        cleaned[column] = pd.to_datetime(cleaned[column], errors="coerce")

    outlier_counts: dict[str, int] = {}

    if "latitude" in cleaned:
        invalid = cleaned["latitude"].notna() & (
            cleaned["latitude"].lt(-90) | cleaned["latitude"].gt(90)
        )
        outlier_counts["latitude"] = int(invalid.sum())
        cleaned.loc[invalid, "latitude"] = np.nan

    if "longitude" in cleaned:
        invalid = cleaned["longitude"].notna() & (
            cleaned["longitude"].lt(-180) | cleaned["longitude"].gt(180)
        )
        outlier_counts["longitude"] = int(invalid.sum())
        cleaned.loc[invalid, "longitude"] = np.nan

    nights_columns = {
        column
        for column in cleaned.columns
        if "nights" in column
    }
    for column in nights_columns:
        if pd.api.types.is_numeric_dtype(cleaned[column]):
            invalid = cleaned[column].notna() & (
                cleaned[column].lt(1) | cleaned[column].gt(3650)
            )
            outlier_counts[column] = int(invalid.sum())
            cleaned.loc[invalid, column] = np.nan

    for column in [
        "review_scores_rating",
        "review_scores_accuracy",
        "review_scores_cleanliness",
        "review_scores_checkin",
        "review_scores_communication",
        "review_scores_location",
        "review_scores_value",
    ]:
        if column in cleaned:
            invalid = cleaned[column].notna() & (
                cleaned[column].lt(0) | cleaned[column].gt(5)
            )
            outlier_counts[column] = int(invalid.sum())
            cleaned.loc[invalid, column] = np.nan

    if "price" in cleaned:
        invalid = cleaned["price"].notna() & cleaned["price"].le(0)
        outlier_counts["price"] = int(invalid.sum())
        cleaned.loc[invalid, "price"] = np.nan

    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)

    report = {
        "snapshot": snapshot_name,
        "input_row_count": original_row_count,
        "cleaned_row_count": len(cleaned),
        "duplicate_rows_removed": duplicate_row_count,
        "invalid_ids_removed": invalid_id_count,
        "duplicate_ids_removed": duplicate_id_count,
        "numeric_coercions": coerced_counts,
        "outliers_set_to_missing": outlier_counts,
    }
    return cleaned, report


def build_amenity_indicators(
    listing_ids: pd.Series,
    amenity_values: pd.Series,
    target: pd.Series,
) -> tuple[pd.DataFrame, list[dict[str, object]], int]:
    listing_amenities: list[set[str]] = []
    amenity_labels: dict[str, str] = {}
    frequencies: Counter[str] = Counter()

    for row_index, value in enumerate(amenity_values):
        if not isinstance(value, str):
            raise ValueError(f"Missing amenity list at cohort row {row_index}.")
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError) as error:
            raise ValueError(
                f"Invalid amenity list at cohort row {row_index}.",
            ) from error
        if not isinstance(parsed, (list, tuple, set)) or not all(
            isinstance(item, str) for item in parsed
        ):
            raise ValueError(
                f"Unexpected amenity-list format at cohort row {row_index}.",
            )

        normalized = {
            _amenity_key(item)
            for item in parsed
            if item.strip()
        }
        listing_amenities.append(normalized)
        frequencies.update(normalized)
        for item in parsed:
            if item.strip():
                amenity_labels.setdefault(_amenity_key(item), item.strip())

    eligible_amenities = sorted(
        amenity for amenity, count in frequencies.items()
        if count >= MIN_AMENITY_LISTINGS
    )
    column_names: dict[str, str] = {}
    used_columns: set[str] = set()
    for amenity in eligible_amenities:
        normalized_label = unicodedata.normalize(
            "NFKD",
            amenity_labels[amenity],
        ).encode("ascii", "ignore").decode("ascii").lower()
        slug = re.sub(r"[^a-z0-9]+", "_", normalized_label).strip("_")
        base_name = f"amenity__{slug or 'other'}"
        column_name = base_name
        suffix = 2
        while column_name in used_columns:
            column_name = f"{base_name}_{suffix}"
            suffix += 1
        used_columns.add(column_name)
        column_names[amenity] = column_name

    indicator_columns = {
        column_names[amenity]: np.fromiter(
            (amenity in listing for listing in listing_amenities),
            dtype=np.int8,
            count=len(listing_amenities),
        )
        for amenity in eligible_amenities
    }
    indicators = pd.DataFrame(
        {
            "listing_id": listing_ids.astype("string").to_numpy(),
            "churned_by_sep2026": target.to_numpy(dtype=np.int8),
            **indicator_columns,
        },
    )

    chart_rows: list[dict[str, object]] = []
    for amenity in eligible_amenities:
        column_name = column_names[amenity]
        present_count = int(indicators[column_name].sum())
        churned_count = int(
            indicators.loc[target == 1, column_name].sum(),
        )
        churn_rate = churned_count / present_count
        chart_rows.append(
            {
                "amenity": amenity_labels[amenity],
                "column": column_name,
                "listing_count": present_count,
                "churned_count": churned_count,
                "churn_rate": churn_rate,
            },
        )

    chart_rows.sort(
        key=lambda row: (
            -float(row["churn_rate"]),
            -int(row["listing_count"]),
            str(row["amenity"]).casefold(),
        ),
    )
    return indicators, chart_rows, len(frequencies)


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    if "feature_reference_date" in data:
        reference_date = pd.to_datetime(
            data["feature_reference_date"],
            errors="coerce",
        )
    else:
        reference_date = pd.to_datetime(
            data["last_scraped"],
            errors="coerce",
        ).max()
    features = data.drop(
        columns=[column for column in NON_PREDICTOR_COLUMNS if column in data],
    ).copy()

    for column in LIST_COLUMNS & set(features.columns):
        features[LIST_FEATURE_NAMES[column]] = features.pop(column).map(_list_length)

    for column in DATE_COLUMNS & set(features.columns):
        parsed = pd.to_datetime(features.pop(column), errors="coerce")
        feature_name = {
            "host_since": "host_tenure_days",
            "first_review": "first_review_age_days",
            "last_review": "last_review_age_days",
        }[column]
        features[feature_name] = (reference_date - parsed).dt.days.astype(float)

    for column in PERCENT_COLUMNS & set(features.columns):
        features[column] = pd.to_numeric(
            features[column].astype("string").str.rstrip("%"),
            errors="coerce",
        )

    if "price" in features:
        features["price"] = pd.to_numeric(
            features["price"].astype("string").str.replace(r"[$,]", "", regex=True),
            errors="coerce",
        )

    features = features.replace([np.inf, -np.inf], np.nan)
    return features.dropna(axis="columns", how="all")


def build_churn_model(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ],
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=25,
                ),
            ),
        ],
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=10,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ],
    )


def _aggregate_feature_importance(
    transformed_names: np.ndarray,
    importances: np.ndarray,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> pd.Series:
    totals: dict[str, float] = {}
    for transformed_name, importance in zip(transformed_names, importances):
        if transformed_name.startswith("numeric__missingindicator_"):
            original_name = transformed_name.removeprefix(
                "numeric__missingindicator_",
            )
        elif transformed_name.startswith("numeric__"):
            original_name = transformed_name.removeprefix("numeric__")
        elif transformed_name.startswith("categorical__"):
            encoded_name = transformed_name.removeprefix("categorical__")
            original_name = next(
                (
                    column
                    for column in sorted(
                        categorical_columns,
                        key=len,
                        reverse=True,
                    )
                    if encoded_name.startswith(f"{column}_")
                ),
                "",
            )
        else:
            original_name = ""

        if not original_name or (
            original_name not in numeric_columns
            and original_name not in categorical_columns
        ):
            raise RuntimeError(
                f"Unable to map transformed feature {transformed_name!r}.",
            )
        totals[original_name] = totals.get(original_name, 0.0) + float(importance)

    return pd.Series(totals, dtype=float).sort_values(ascending=False)


def build_descriptive_statistics(
    features: pd.DataFrame,
    target: pd.Series,
    top_features: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict[str, object]:
    numeric_feature_names = [
        feature
        for feature in top_features.index
        if feature in numeric_columns
    ][:10]
    feature_labels = {
        "availability_365": ("Availability in next 365 days", "days"),
        "availability_90": ("Availability in next 90 days", "days"),
        "availability_60": ("Availability in next 60 days", "days"),
        "amenity_count": ("Number of amenities", "count"),
        "last_review_age_days": ("Days since last review", "days"),
        "first_review_age_days": ("Days since first review", "days"),
        "host_acceptance_rate": ("Host acceptance rate", "percent"),
        "host_response_rate": ("Host response rate", "percent"),
        "host_tenure_days": ("Host tenure", "days"),
        "number_of_reviews": ("Number of reviews", "count"),
        "host_total_listings_count": ("Host total listings", "count"),
        "host_listings_count": ("Host listings", "count"),
        "reviews_per_month": ("Reviews per month", "reviews_per_month"),
        "price": ("Nightly price", "currency"),
    }

    numeric_summaries: list[dict[str, object]] = []
    for feature in numeric_feature_names:
        group_summaries: dict[str, dict[str, object]] = {}
        for outcome, label in ((0, "retained"), (1, "disappeared")):
            values = (
                pd.to_numeric(
                    features.loc[target == outcome, feature],
                    errors="coerce",
                )
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if values.empty:
                group_summaries[label] = {
                    "count": 0,
                    "mean": None,
                    "q1": None,
                    "median": None,
                    "q3": None,
                }
            else:
                quartiles = values.quantile([0.25, 0.5, 0.75])
                group_summaries[label] = {
                    "count": int(values.size),
                    "mean": float(values.mean()),
                    "q1": float(quartiles.loc[0.25]),
                    "median": float(quartiles.loc[0.5]),
                    "q3": float(quartiles.loc[0.75]),
                }

        label, unit = feature_labels.get(
            feature,
            (feature.replace("_", " ").capitalize(), "value"),
        )
        numeric_summaries.append(
            {
                "feature": feature,
                "label": label,
                "unit": unit,
                "importance": float(top_features.loc[feature]),
                "retained": group_summaries["retained"],
                "disappeared": group_summaries["disappeared"],
                "mean_difference": (
                    group_summaries["disappeared"]["mean"]
                    - group_summaries["retained"]["mean"]
                    if group_summaries["disappeared"]["mean"] is not None
                    and group_summaries["retained"]["mean"] is not None
                    else None
                ),
                "median_difference": (
                    group_summaries["disappeared"]["median"]
                    - group_summaries["retained"]["median"]
                    if group_summaries["disappeared"]["median"] is not None
                    and group_summaries["retained"]["median"] is not None
                    else None
                ),
            },
        )

    overall_churn_rate = float(target.mean())
    category_candidates = [
        "has_availability",
        "instant_bookable",
        "host_response_time",
        "room_type",
        "neighbourhood_group_cleansed",
        "host_is_superhost",
    ]
    categorical_summaries: list[dict[str, object]] = []
    for feature in category_candidates:
        if feature not in categorical_columns:
            continue
        feature_importance = (
            float(top_features.loc[feature])
            if feature in top_features.index
            else None
        )
        values = features[feature].astype("string").fillna("Missing")
        if feature in {"has_availability", "instant_bookable"}:
            values = values.replace({"t": "Yes", "f": "No"})
        summary = pd.DataFrame(
            {"category": values, "disappeared": target.to_numpy()},
        ).groupby("category", sort=False)["disappeared"].agg(
            listing_count="size",
            disappeared_count="sum",
            churn_rate="mean",
        )
        supported = summary[summary["listing_count"] >= 100].sort_values(
            ["churn_rate", "listing_count"],
            ascending=[False, False],
        )
        for category, row in supported.iterrows():
            rate = float(row["churn_rate"])
            categorical_summaries.append(
                {
                    "feature": feature,
                    "label": feature.replace("_", " ").capitalize(),
                    "importance": feature_importance,
                    "category": str(category),
                    "listing_count": int(row["listing_count"]),
                    "churned_count": int(row["disappeared_count"]),
                    "churn_rate": rate,
                    "retained_rate": 1.0 - rate,
                    "difference_from_overall_pp": (
                        rate - overall_churn_rate
                    ) * 100,
                },
            )

    return {
        "overall_churn_rate": overall_churn_rate,
        "minimum_category_listing_count": 100,
        "numeric_features": numeric_summaries,
        "categorical_segments": categorical_summaries,
    }


def build_one_hot_encoding_summary(
    categorical_columns: list[str],
    encoder: OneHotEncoder,
    importance: pd.Series,
) -> dict[str, object]:
    encoded_feature_names = encoder.get_feature_names_out(
        categorical_columns,
    ).tolist()
    encoded_features = []
    for column_index, feature in enumerate(categorical_columns):
        prefix = f"{feature}_"
        feature_names = [
            name for name in encoded_feature_names if name.startswith(prefix)
        ]
        if not feature_names:
            raise RuntimeError(
                f"No one-hot output columns found for {feature!r}.",
            )
        encoded_features.append(
            {
                "feature": feature,
                "category_count": len(encoder.categories_[column_index]),
                "encoded_column_count": len(feature_names),
                "importance": float(importance.get(feature, 0.0)),
                "example_columns": feature_names[:5],
            },
        )

    encoded_features.sort(
        key=lambda item: (-float(item["importance"]), str(item["feature"])),
    )
    return {
        "minimum_category_frequency": 25,
        "features": encoded_features,
    }


def _distribution_groups(
    values: pd.Series,
    numeric: bool,
) -> tuple[pd.Series, list[str]]:
    if numeric and values.nunique(dropna=True) > 8:
        bins = pd.qcut(values, q=8, duplicates="drop")
        labels = bins.astype("string").fillna("Missing")
        levels = [str(interval) for interval in bins.cat.categories]
        if values.isna().any():
            levels.append("Missing")
        return labels, levels

    labels = values.astype("string").fillna("Missing")
    non_missing = labels[labels != "Missing"]
    top_values = non_missing.value_counts().head(8).index.tolist()
    grouped = labels.where(labels.isin(top_values) | (labels == "Missing"), "Other")
    levels = top_values.copy()
    if (grouped == "Other").any():
        levels.append("Other")
    if (grouped == "Missing").any():
        levels.append("Missing")
    return grouped, levels


def _draw_density_curves(
    axis: plt.Axes,
    values: np.ndarray,
    target: pd.Series,
    grid: np.ndarray,
    categorical: bool = False,
) -> None:
    for class_value in (0, 1):
        class_values = values[target.to_numpy() == class_value]
        class_values = class_values[np.isfinite(class_values)]
        if class_values.size == 0:
            continue
        class_count = class_values.size
        class_median = float(np.median(class_values))
        sample = class_values
        if sample.size > 5000:
            sample = np.random.default_rng(
                RANDOM_STATE + class_value,
            ).choice(sample, size=5000, replace=False)

        if np.unique(sample).size == 1:
            bandwidth = (grid[-1] - grid[0]) * (0.18 if categorical else 0.03)
            standardized = (grid - sample[0]) / bandwidth
            density = np.exp(-0.5 * standardized**2) / (
                bandwidth * np.sqrt(2 * np.pi)
            )
        else:
            estimator = gaussian_kde(
                sample,
                bw_method=0.25 if categorical else None,
            )
            density = estimator(grid)
        axis.plot(
            grid,
            density,
            color=CLASS_COLORS[class_value],
            linewidth=2,
            label=f"{CLASS_NAMES[class_value]} (n={class_count:,})",
        )
        if not categorical:
            axis.axvline(
                class_median,
                color=CLASS_COLORS[class_value],
                linewidth=1.2,
                linestyle=":",
                alpha=0.9,
            )
        axis.fill_between(
            grid,
            density,
            color=CLASS_COLORS[class_value],
            alpha=0.3,
        )


def _add_feature_density(
    axis: plt.Axes,
    feature: str,
    values: pd.Series,
    target: pd.Series,
    importance: float,
    numeric: bool,
) -> None:
    if numeric and values.nunique(dropna=True) > 8:
        x_values = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        finite = x_values[np.isfinite(x_values)]
        if finite.size == 0:
            axis.set_title(f"{feature} (no observed values)")
            return
        lower, upper = np.quantile(finite, [0.01, 0.99])
        if lower == upper:
            lower, upper = finite.min(), finite.max()
        if lower == upper:
            lower -= 0.5
            upper += 0.5
        padding = (upper - lower) * 0.08
        grid = np.linspace(lower - padding, upper + padding, 400)
        x_values = np.clip(x_values, lower, upper)
        categorical = False
        axis.set_xlabel(f"{feature} (1st–99th percentile range)")
    else:
        categories, levels = _distribution_groups(values, numeric=False)
        level_positions = {level: index for index, level in enumerate(levels)}
        x_values = categories.map(level_positions).to_numpy(dtype=float)
        grid = np.linspace(-0.6, len(levels) - 0.4, 400)
        categorical = True
        tick_labels = []
        for level in levels:
            label = str(level).replace("$", "USD ")
            tick_labels.append(
                f"{label[:37]}…" if len(label) > 40 else label,
            )
        axis.set_xticks(
            np.arange(len(levels)),
            tick_labels,
            rotation=35,
            ha="right",
        )
        axis.set_xlabel(f"{feature} (top categories; remaining grouped)")

    _draw_density_curves(axis, x_values, target, grid, categorical)
    axis.set_title(
        f"{feature} (importance {importance:.2%})",
        fontsize=10,
    )
    axis.set_ylabel("Density")
    axis.grid(alpha=0.25, linestyle="--")
    axis.legend(fontsize=8, loc="upper left", title="Status")


def _add_amenity_density(
    axis: plt.Axes,
    amenity: dict[str, object],
    indicators: pd.DataFrame,
    target: pd.Series,
) -> None:
    x_values = indicators[str(amenity["column"])].to_numpy(dtype=float)
    grid = np.linspace(-0.3, 1.3, 400)
    _draw_density_curves(axis, x_values, target, grid, categorical=True)
    axis.set_title(
        f"Distribution of {amenity['amenity']} (binary indicator)",
        fontsize=10,
    )
    axis.set_xlabel(
        f"Amenity indicator · churn among listings with amenity: "
        f"{float(amenity['churn_rate']):.1%}"
    )
    axis.set_xticks([0, 1], ["Does not have", "Has amenity"])
    axis.set_ylabel("Density")
    axis.grid(alpha=0.25, linestyle="--")
    axis.legend(fontsize=8, loc="upper left", title="Status")


def build_geography_analysis(
    baseline: pd.DataFrame,
    target: pd.Series,
    output_dir: Path,
) -> dict[str, object]:
    required = {
        "latitude",
        "longitude",
        "neighbourhood_group_cleansed",
        "neighbourhood_cleansed",
        "room_type",
        "host_is_superhost",
        "has_availability",
    }
    missing_columns = required - set(baseline.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required geography analysis columns: "
            f"{sorted(missing_columns)}",
        )

    geography_dir = output_dir / "geography"
    geography_dir.mkdir(exist_ok=True)
    data = baseline.copy()
    data["disappeared"] = target.to_numpy(dtype=np.int8)
    data["latitude"] = pd.to_numeric(data["latitude"], errors="coerce")
    data["longitude"] = pd.to_numeric(data["longitude"], errors="coerce")
    data = data.dropna(subset=["latitude", "longitude"])
    data["neighbourhood_group_cleansed"] = data[
        "neighbourhood_group_cleansed"
    ].fillna("Unknown")
    data["neighbourhood_cleansed"] = data["neighbourhood_cleansed"].fillna(
        "Unknown",
    )
    data["room_type"] = data["room_type"].fillna("Unknown")
    data["host_is_superhost"] = data["host_is_superhost"].fillna("Unknown")
    data["has_availability"] = data["has_availability"].fillna("Missing")

    overall_rate = float(data["disappeared"].mean())
    coordinate_chart_path = geography_dir / "listing_locations.png"
    figure, axis = plt.subplots(figsize=(9, 9))
    for class_value in (0, 1):
        subset = data[data["disappeared"] == class_value]
        axis.scatter(
            subset["longitude"],
            subset["latitude"],
            s=5,
            alpha=0.22,
            color=CLASS_COLORS[class_value],
            label=f"{CLASS_NAMES[class_value]} (n={len(subset):,})",
            linewidths=0,
            rasterized=True,
        )
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    axis.set_title("Listing locations by outcome · selected snapshot → Sep 2026")
    axis.grid(alpha=0.2, linestyle="--")
    axis.legend(loc="upper left", title="Status")
    figure.tight_layout()
    figure.savefig(coordinate_chart_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    hex_chart_path = geography_dir / "spatial_churn_rate.png"
    figure, axis = plt.subplots(figsize=(9, 9))
    mesh = axis.hexbin(
        data["longitude"],
        data["latitude"],
        C=data["disappeared"],
        reduce_C_function=np.mean,
        gridsize=42,
        mincnt=25,
        cmap="YlOrRd",
        vmin=0,
        vmax=0.6,
        linewidths=0.15,
        edgecolors="#ffffff",
    )
    displayed_cell_rates = np.asarray(mesh.get_array(), dtype=float)
    if displayed_cell_rates.size == 0:
        raise ValueError("No map cells meet the minimum spatial listing count.")
    lowest_cell_rate = float(displayed_cell_rates.min())
    highest_cell_rate = float(displayed_cell_rates.max())
    displayed_cell_count = int(displayed_cell_rates.size)
    colorbar = figure.colorbar(mesh, ax=axis, shrink=0.82)
    colorbar.set_label("Eligible listings absent in Sep 2026 (%)")
    colorbar.set_ticks(np.arange(0, 0.61, 0.1))
    colorbar.set_ticklabels([f"{value:.0%}" for value in np.arange(0, 0.61, 0.1)])
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    axis.set_title(
        "Spatial churn rate by location\n"
        f"Only cells with at least 25 cohort listings · city rate {overall_rate:.1%}",
    )
    axis.grid(alpha=0.18, linestyle="--")
    figure.tight_layout()
    figure.savefig(hex_chart_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    borough_summary = (
        data.groupby("neighbourhood_group_cleansed")["disappeared"]
        .agg(listing_count="size", disappeared_count="sum", churn_rate="mean")
        .sort_values("churn_rate", ascending=False)
    )
    borough_chart_path = geography_dir / "borough_churn_rate.png"
    figure, axis = plt.subplots(figsize=(10, 5))
    ordered_boroughs = borough_summary.sort_values("churn_rate")
    axis.barh(
        ordered_boroughs.index,
        ordered_boroughs["churn_rate"] * 100,
        color=[
            CLASS_COLORS[1] if rate > overall_rate
            else CLASS_COLORS[0]
            for rate in ordered_boroughs["churn_rate"]
        ],
    )
    axis.axvline(
        overall_rate * 100,
        color="#344054",
        linestyle="--",
        linewidth=1.5,
        label=f"Citywide {overall_rate:.1%}",
    )
    for position, (_, row) in enumerate(ordered_boroughs.iterrows()):
        axis.text(
            row["churn_rate"] * 100 + 0.35,
            position,
            f"{row['churn_rate']:.1%} · {int(row['listing_count']):,} listings",
            va="center",
            fontsize=9,
        )
    axis.set_xlim(0, max(ordered_boroughs["churn_rate"] * 100) + 10)
    axis.set_xlabel("Eligible selected-cohort listings absent by Sep 2026 (%)")
    axis.set_title("Listing disappearance rate by borough")
    axis.grid(axis="x", alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(borough_chart_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    neighborhood_summary = (
        data.groupby("neighbourhood_cleansed")["disappeared"]
        .agg(listing_count="size", disappeared_count="sum", churn_rate="mean")
    )
    supported_neighborhoods = neighborhood_summary[
        neighborhood_summary["listing_count"] >= 100
    ]
    top_neighborhoods = supported_neighborhoods.sort_values(
        "churn_rate",
        ascending=False,
    ).head(10)
    low_neighborhoods = supported_neighborhoods.sort_values(
        "churn_rate",
    ).head(10)
    selected_neighborhoods = pd.concat(
        [top_neighborhoods, low_neighborhoods],
    ).loc[lambda frame: ~frame.index.duplicated(keep="first")]
    neighborhood_chart_path = geography_dir / "neighborhood_churn_rate.png"
    figure, axis = plt.subplots(figsize=(11, 9))
    ordered_neighborhoods = selected_neighborhoods.sort_values("churn_rate")
    axis.barh(
        ordered_neighborhoods.index,
        ordered_neighborhoods["churn_rate"] * 100,
        color=[
            CLASS_COLORS[1] if rate > overall_rate
            else CLASS_COLORS[0]
            for rate in ordered_neighborhoods["churn_rate"]
        ],
    )
    axis.axvline(
        overall_rate * 100,
        color="#344054",
        linestyle="--",
        linewidth=1.5,
        label=f"Citywide {overall_rate:.1%}",
    )
    for position, (_, row) in enumerate(ordered_neighborhoods.iterrows()):
        axis.text(
            row["churn_rate"] * 100 + 0.35,
            position,
            f"{row['churn_rate']:.1%} · n={int(row['listing_count']):,}",
            va="center",
            fontsize=8,
        )
    axis.set_xlim(0, max(ordered_neighborhoods["churn_rate"] * 100) + 12)
    axis.set_xlabel("Eligible selected-cohort listings absent by Sep 2026 (%)")
    axis.set_title(
        "Neighborhoods with highest and lowest disappearance rates\n"
        "Only neighborhoods with at least 100 cohort listings"
    )
    axis.grid(axis="x", alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(neighborhood_chart_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    room_type_summary = (
        data.groupby("room_type")["disappeared"]
        .agg(listing_count="size", disappeared_count="sum", churn_rate="mean")
        .sort_values("churn_rate", ascending=False)
    )
    borough_room_summary = (
        data.groupby(["neighbourhood_group_cleansed", "room_type"])["disappeared"]
        .agg(listing_count="size", disappeared_count="sum", churn_rate="mean")
        .reset_index()
    )
    main_room_types = ["Entire home/apt", "Private room", "Shared room"]
    plotted_room_types = [
        room_type
        for room_type in main_room_types
        if room_type in set(borough_room_summary["room_type"])
    ]
    room_chart_path = geography_dir / "borough_room_type_churn.png"
    figure, axis = plt.subplots(figsize=(11, 6))
    borough_order = borough_summary.index.tolist()
    x = np.arange(len(borough_order))
    width = 0.8 / max(len(plotted_room_types), 1)
    for index, room_type in enumerate(plotted_room_types):
        group = (
            borough_room_summary[
                borough_room_summary["room_type"] == room_type
            ]
            .set_index("neighbourhood_group_cleansed")
            .reindex(borough_order)
        )
        rates = group["churn_rate"].to_numpy(dtype=float) * 100
        counts = group["listing_count"].fillna(0).to_numpy(dtype=float)
        axis.bar(
            x + (index - (len(plotted_room_types) - 1) / 2) * width,
            rates,
            width,
            label=room_type,
            color=("#5975A4", "#E45756", "#72B7A2")[index],
        )
        for position, (rate, count) in enumerate(zip(rates, counts)):
            if count >= 100:
                axis.text(
                    x[position] + (index - (len(plotted_room_types) - 1) / 2) * width,
                    rate + 0.8,
                    f"n={int(count):,}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )
    axis.set_xticks(x, borough_order)
    axis.axhline(
        overall_rate * 100,
        color="#344054",
        linestyle="--",
        linewidth=1.3,
        label=f"Citywide {overall_rate:.1%}",
    )
    axis.set_ylabel("Baseline listings absent by Sep 2026 (%)")
    axis.set_title("Disappearance by borough and room type")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(room_chart_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    superhost_summary = (
        data.groupby("host_is_superhost")["disappeared"]
        .agg(listing_count="size", disappeared_count="sum", churn_rate="mean")
    )
    availability_summary = (
        data.groupby("has_availability")["disappeared"]
        .agg(listing_count="size", disappeared_count="sum", churn_rate="mean")
    )

    def records(summary: pd.DataFrame, name: str) -> list[dict[str, object]]:
        return [
            {
                name: str(index),
                "listing_count": int(row["listing_count"]),
                "disappeared_count": int(row["disappeared_count"]),
                "churn_rate": float(row["churn_rate"]),
            }
            for index, row in summary.iterrows()
        ]

    borough_records = records(borough_summary, "borough")
    room_type_records = records(room_type_summary, "room_type")
    superhost_records = records(superhost_summary, "superhost_status")
    availability_records = records(availability_summary, "availability_status")
    borough_room_records = [
        {
            "borough": str(row["neighbourhood_group_cleansed"]),
            "room_type": str(row["room_type"]),
            "listing_count": int(row["listing_count"]),
            "disappeared_count": int(row["disappeared_count"]),
            "churn_rate": float(row["churn_rate"]),
        }
        for _, row in borough_room_summary.iterrows()
    ]

    highest_borough = borough_summary.iloc[0]
    highest_borough_name = str(borough_summary.index[0])
    lowest_borough = borough_summary.iloc[-1]
    lowest_borough_name = str(borough_summary.index[-1])
    high_neighborhoods = records(
        top_neighborhoods,
        "neighborhood",
    )
    low_neighborhood_records = records(low_neighborhoods, "neighborhood")
    brooklyn_room = borough_room_summary[
        borough_room_summary["neighbourhood_group_cleansed"] == "Brooklyn"
    ].set_index("room_type")
    room_type_factors: list[str] = []
    for room_type in ("Private room", "Shared room", "Entire home/apt"):
        if room_type in room_type_summary.index:
            row = room_type_summary.loc[room_type]
            room_type_factors.append(
                f"{room_type}: {row['churn_rate']:.1%} "
                f"({int(row['disappeared_count']):,}/{int(row['listing_count']):,})",
            )
    brooklyn_room_comparison = None
    if {"Private room", "Entire home/apt"}.issubset(brooklyn_room.index):
        brooklyn_room_comparison = {
            "private_room_rate": float(
                brooklyn_room.loc["Private room", "churn_rate"],
            ),
            "private_room_count": int(
                brooklyn_room.loc["Private room", "listing_count"],
            ),
            "entire_home_rate": float(
                brooklyn_room.loc["Entire home/apt", "churn_rate"],
            ),
            "entire_home_count": int(
                brooklyn_room.loc["Entire home/apt", "listing_count"],
            ),
        }

    highest_neighborhood = top_neighborhoods.iloc[0]
    highest_neighborhood_name = str(top_neighborhoods.index[0])
    lowest_neighborhood = low_neighborhoods.iloc[0]
    lowest_neighborhood_name = str(low_neighborhoods.index[0])
    citywide_room_summary = room_type_summary
    highest_room_type = citywide_room_summary.iloc[0]
    highest_room_type_name = str(citywide_room_summary.index[0])
    lowest_room_type = citywide_room_summary.iloc[-1]
    lowest_room_type_name = str(citywide_room_summary.index[-1])

    geography_captions = {
        "coordinate_chart": (
            f"The map plots all {len(data):,} coordinate-valid eligible cohort "
            f"listings, including {int(data['disappeared'].sum()):,} that were "
            f"absent in September ({overall_rate:.1%}). "
            "For Airbnb, the overlapping dots indicate citywide supply "
            "concentration, so compare normalized local rates before "
            "prioritizing an area."
        ),
        "spatial_churn_chart": (
            f"Across {displayed_cell_count:,} displayed cells with at least "
            f"25 listings, disappearance rates range from "
            f"{lowest_cell_rate:.1%} to {highest_cell_rate:.1%}, versus "
            f"{overall_rate:.1%} citywide. "
            "Higher-rate clusters can guide neighborhood-level retention "
            "research, but cell patterns may reflect listing mix or snapshot "
            "coverage rather than a location-driven cause."
        ),
        "borough_chart": (
            f"{highest_borough_name} is highest at "
            f"{highest_borough['churn_rate']:.1%} "
            f"({int(highest_borough['disappeared_count']):,}/"
            f"{int(highest_borough['listing_count']):,}), while "
            f"{lowest_borough_name} is lowest at "
            f"{lowest_borough['churn_rate']:.1%} "
            f"({int(lowest_borough['disappeared_count']):,}/"
            f"{int(lowest_borough['listing_count']):,}); citywide is "
            f"{overall_rate:.1%}. "
            "Airbnb can use this gap to prioritize borough-level supply "
            "reviews, while validating whether differences persist after "
            "accounting for listing type and data completeness."
        ),
        "neighborhood_chart": (
            f"Among neighborhoods with at least 100 listings, "
            f"{highest_neighborhood_name} is highest at "
            f"{highest_neighborhood['churn_rate']:.1%} "
            f"(n={int(highest_neighborhood['listing_count']):,}) and "
            f"{lowest_neighborhood_name} is lowest at "
            f"{lowest_neighborhood['churn_rate']:.1%} "
            f"(n={int(lowest_neighborhood['listing_count']):,}). "
            "These areas are candidates for local market and host-feedback "
            "reviews, but rates can be volatile in smaller neighborhoods and "
            "do not identify why listings disappeared."
        ),
        "borough_room_type_chart": (
            f"Citywide, {highest_room_type_name.lower()} listings have the "
            f"highest rate ({highest_room_type['churn_rate']:.1%}; "
            f"n={int(highest_room_type['listing_count']):,}) and "
            f"{lowest_room_type_name.lower()} listings the lowest "
            f"({lowest_room_type['churn_rate']:.1%}; "
            f"n={int(lowest_room_type['listing_count']):,}). "
            + (
                f"In Brooklyn, private rooms are at "
                f"{brooklyn_room_comparison['private_room_rate']:.1%} "
                f"(n={brooklyn_room_comparison['private_room_count']:,}) "
                f"versus {brooklyn_room_comparison['entire_home_rate']:.1%} "
                "for entire homes "
                f"(n={brooklyn_room_comparison['entire_home_count']:,}), "
                "so Airbnb should compare host support and supply strategies "
                "by segment rather than borough alone."
                if brooklyn_room_comparison
                else "For Airbnb, segmenting supply and host support by room "
                "type may be more informative than borough-only averages."
            )
        ),
    }

    missing_availability = availability_summary.loc["Missing"]
    superhost_yes = superhost_summary.loc["t"]
    superhost_no = superhost_summary.loc["f"]
    observations = [
        (
            f"{highest_borough_name} has the highest borough rate "
            f"({highest_borough['churn_rate']:.1%}; "
            f"{int(highest_borough['disappeared_count']):,} of "
            f"{int(highest_borough['listing_count']):,} listings), while "
            f"{lowest_borough_name} has the lowest "
            f"({lowest_borough['churn_rate']:.1%}; "
            f"{int(lowest_borough['listing_count']):,} listings). "
            f"The citywide rate is {overall_rate:.1%}."
        ),
        (
            "Neighborhood rates also vary substantially. The highest "
            "supported rates are in "
            + ", ".join(
                f"{row['neighborhood']} ({row['churn_rate']:.1%}, "
                f"n={row['listing_count']:,})"
                for row in high_neighborhoods[:4]
            )
            + ". Rates are shown only for neighborhoods with at least "
            "100 cohort listings."
        ),
        (
            "Listing mix is a plausible contributor: "
            + "; ".join(room_type_factors)
            + "."
            + (
                f" Within Brooklyn, private rooms have a "
                f"{brooklyn_room_comparison['private_room_rate']:.1%} rate "
                f"(n={brooklyn_room_comparison['private_room_count']:,}) "
                f"versus "
                f"{brooklyn_room_comparison['entire_home_rate']:.1%} for "
                "entire homes "
                f"(n={brooklyn_room_comparison['entire_home_count']:,}), "
                "so the room-type relationship is also present within a "
                "large borough."
                if brooklyn_room_comparison
                else ""
            )
        ),
        (
            f"Data completeness is a major caveat: "
            f"{int(missing_availability['disappeared_count']):,} of "
            f"{int(missing_availability['listing_count']):,} listings with "
            "missing `has_availability` values are absent in the follow-up "
            f"({missing_availability['churn_rate']:.1%}). This may reflect "
            "listing status or snapshot coverage, rather than a geographic "
            "or causal effect."
        ),
        (
            f"Superhost status is associated with a lower observed "
            f"disappearance rate ({superhost_yes['churn_rate']:.1%}, "
            f"n={int(superhost_yes['listing_count']):,}) than non-superhost "
            f"listings ({superhost_no['churn_rate']:.1%}, "
            f"n={int(superhost_no['listing_count']):,}); this is an "
            "association and may reflect other differences in listing mix."
        ),
    ]

    return {
        "overall_churn_rate": overall_rate,
        "coordinate_listing_count": int(len(data)),
        "coordinate_chart": "/outputs/geography/listing_locations.png",
        "spatial_churn_chart": "/outputs/geography/spatial_churn_rate.png",
        "borough_chart": "/outputs/geography/borough_churn_rate.png",
        "neighborhood_chart": "/outputs/geography/neighborhood_churn_rate.png",
        "borough_room_type_chart": "/outputs/geography/borough_room_type_churn.png",
        "minimum_neighborhood_count": 100,
        "minimum_spatial_cell_count": 25,
        "boroughs": borough_records,
        "neighborhoods_highest": high_neighborhoods,
        "neighborhoods_lowest": low_neighborhood_records,
        "room_types": room_type_records,
        "borough_room_types": borough_room_records,
        "superhost_status": superhost_records,
        "availability_status": availability_records,
    }


def build_listing_presence_history(output_dir: Path) -> dict[str, object]:
    snapshot_ids: list[set[str]] = []
    snapshot_counts: list[dict[str, object]] = []
    snapshot_missingness: list[dict[str, object]] = []
    snapshot_cleaning_reports: list[dict[str, object]] = []
    for month, path in SNAPSHOT_FILES:
        if not path.is_file():
            raise FileNotFoundError(f"Required listing snapshot not found: {path}")
        column_names = pd.read_csv(path, nrows=0).columns.tolist()
        missing_counts = pd.Series(0, index=column_names, dtype="int64")
        ids: set[str] = set()
        row_count = 0
        for chunk in pd.read_csv(
            path,
            chunksize=5000,
            dtype={"id": "string"},
        ):
            listing_id_column = chunk["id"]
            if listing_id_column.isna().any():
                raise ValueError(
                    f"Snapshot {path.name} contains missing listing IDs.",
                )
            duplicate_ids = set(listing_id_column) & ids
            if listing_id_column.duplicated().any() or duplicate_ids:
                raise ValueError(
                    f"Snapshot {path.name} contains duplicate listing IDs.",
                )
            ids.update(listing_id_column)
            missing_counts = missing_counts.add(
                chunk.isna().sum(),
                fill_value=0,
            ).astype("int64")
            row_count += len(chunk)

        if not row_count:
            raise ValueError(f"Snapshot {path.name} contains no rows.")
        snapshot_ids.append(ids)
        snapshot_counts.append({
            "month": month,
            "listing_count": len(ids),
            "row_count": row_count,
            "column_count": len(column_names),
        })
        snapshot_missingness.append(
            {
                "month": month,
                "row_count": row_count,
                "columns": [
                    {
                        "column": column,
                        "missing_count": int(missing_counts[column]),
                        "missing_rate": (
                            float(missing_counts[column] / row_count)
                        ),
                    }
                    for column in column_names
                ],
            },
        )
        _, cleaning_report = clean_listing_snapshot(
            pd.read_csv(path, dtype={"id": "string"}),
            snapshot_name=month,
        )
        snapshot_cleaning_reports.append(cleaning_report)

    disappearance_intervals = [
        {
            "from_month": SNAPSHOT_FILES[index][0],
            "to_month": SNAPSHOT_FILES[index + 1][0],
            "from_count": len(snapshot_ids[index]),
            "disappeared_count": len(
                snapshot_ids[index] - snapshot_ids[index + 1],
            ),
            "disappeared_rate": (
                len(snapshot_ids[index] - snapshot_ids[index + 1])
                / len(snapshot_ids[index])
            ),
        }
        for index in range(len(snapshot_ids) - 1)
    ]
    disappearance_intervals.append(
        {
            "from_month": SNAPSHOT_FILES[0][0],
            "to_month": SNAPSHOT_FILES[-1][0],
            "from_count": len(snapshot_ids[0]),
            "disappeared_count": len(snapshot_ids[0] - snapshot_ids[-1]),
            "disappeared_rate": (
                len(snapshot_ids[0] - snapshot_ids[-1])
                / len(snapshot_ids[0])
            ),
        },
    )

    all_listing_ids = set.union(*snapshot_ids)
    if not all_listing_ids:
        raise ValueError("No listing IDs were found in the four snapshots.")

    def appeared_then_returned(pattern: tuple[int, ...]) -> bool:
        return any(
            pattern[start] == 1
            and any(
                pattern[gap] == 0
                and any(pattern[return_index] == 1 for return_index in range(gap + 1, len(pattern)))
                for gap in range(start + 1, len(pattern) - 1)
            )
            for start in range(len(pattern) - 2)
        )

    pattern_counts: Counter[str] = Counter()
    reappeared_count = 0
    had_gap_count = 0
    returned_by_interval = [0] * max(0, len(snapshot_ids) - 2)

    for listing_id in all_listing_ids:
        pattern = tuple(int(listing_id in ids) for ids in snapshot_ids)
        pattern_text = "".join(str(value) for value in pattern)
        has_gap = any(
            pattern[index] == 1
            and pattern[index + 1] == 0
            for index in range(len(pattern) - 1)
        )
        returned = appeared_then_returned(pattern)
        pattern_counts[pattern_text] += 1
        had_gap_count += int(has_gap)
        reappeared_count += int(returned)
        for transition_index in range(len(snapshot_ids) - 2):
            if (
                pattern[transition_index] == 1
                and pattern[transition_index + 1] == 0
                and any(
                    pattern[index] == 1
                    for index in range(transition_index + 2, len(pattern))
                )
            ):
                returned_by_interval[transition_index] += 1

    pattern_summary = [
        {
            "pattern": pattern,
            "frequency": count,
            "reappeared_after_gap": int(appeared_then_returned(
                tuple(int(value) for value in pattern),
            )),
        }
        for pattern, count in sorted(
            pattern_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]
    output_dir.mkdir(exist_ok=True)
    history_path = output_dir / "listing_presence_patterns.csv"
    pd.DataFrame(
        [
            {
                "presence_pattern": item["pattern"],
                "listing_frequency": item["frequency"],
            }
            for item in pattern_summary
        ],
    ).to_csv(history_path, index=False, quoting=csv.QUOTE_MINIMAL)

    return {
        "months": [month for month, _ in SNAPSHOT_FILES],
        "snapshots": snapshot_counts,
        "column_missingness": snapshot_missingness,
        "cleaning": snapshot_cleaning_reports,
        "disappearance_intervals": disappearance_intervals,
        "unique_listing_count": len(all_listing_ids),
        "disappeared_then_reappeared_count": reappeared_count,
        "disappeared_then_reappeared_share": (
            reappeared_count / len(all_listing_ids)
        ),
        "listings_with_observed_gap_count": had_gap_count,
        "reappeared_share_of_gap_listings": (
            reappeared_count / had_gap_count if had_gap_count else 0.0
        ),
        "reappeared_by_disappearance_interval": [
            {
                "interval": (
                    f"{SNAPSHOT_FILES[index][0]}→"
                    f"{SNAPSHOT_FILES[index + 1][0]}"
                ),
                "returned_in_later_snapshot_count": count,
            }
            for index, count in enumerate(returned_by_interval)
        ],
        "presence_patterns": pattern_summary,
        "csv_path": "/outputs/listing_presence_patterns.csv",
        "csv_file": history_path.name,
    }


def build_supplemental_eda(
    baseline: pd.DataFrame,
    target: pd.Series,
) -> dict[str, object]:
    snapshot_ids: list[set[str]] = []
    for _, path in SNAPSHOT_FILES:
        ids = pd.read_csv(
            path,
            usecols=["id"],
            dtype={"id": "string"},
        )["id"]
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError(f"Snapshot {path.name} has invalid listing IDs.")
        snapshot_ids.append(set(ids))

    lifecycle_transitions: list[dict[str, object]] = []
    previously_observed: set[str] = set()
    for index in range(len(snapshot_ids) - 1):
        before = snapshot_ids[index]
        after = snapshot_ids[index + 1]
        appeared = after - before
        returned = appeared & previously_observed
        lifecycle_transitions.append(
            {
                "from_month": SNAPSHOT_FILES[index][0],
                "to_month": SNAPSHOT_FILES[index + 1][0],
                "present_in_both": len(before & after),
                "disappeared_from_snapshot": len(before - after),
                "first_observed": len(appeared - returned),
                "returned_after_gap": len(returned),
            },
        )
        previously_observed.update(before)

    host_data = baseline[["id", "host_id"]].copy()
    host_data["disappeared"] = target.to_numpy(dtype=np.int8)
    if host_data["host_id"].isna().any():
        host_data["host_id"] = host_data["host_id"].fillna("Missing host ID")
    host_summary = host_data.groupby("host_id", sort=False).agg(
        listing_count=("id", "size"),
        disappeared_count=("disappeared", "sum"),
    )
    host_summary["outcome"] = np.select(
        [
            host_summary["disappeared_count"].eq(0),
            host_summary["disappeared_count"].eq(
                host_summary["listing_count"],
            ),
        ],
        ["All observed in Sep", "None observed in Sep"],
        default="Some absent in Sep",
    )
    portfolio_summary: list[dict[str, object]] = []
    for portfolio, group in host_summary.groupby(
        "listing_count",
        sort=True,
    ):
        portfolio_listings = int(group["listing_count"].sum())
        disappeared_listings = int(group["disappeared_count"].sum())
        portfolio_summary.append(
            {
                "listings_per_host": int(portfolio),
                "host_count": int(len(group)),
                "listing_count": portfolio_listings,
                "disappeared_listing_count": disappeared_listings,
                "listing_disappearance_rate": (
                    disappeared_listings / portfolio_listings
                ),
                "hosts_with_any_disappeared": int(
                    group["disappeared_count"].gt(0).sum(),
                ),
                "host_disappearance_rate": float(
                    group["disappeared_count"].gt(0).mean(),
                ),
            },
        )
    host_outcomes = [
        {
            "outcome": str(outcome),
            "host_count": int(count),
            "share_of_hosts": float(count / len(host_summary)),
        }
        for outcome in (
            "All observed in Sep",
            "Some absent in Sep",
            "None observed in Sep",
        )
        for count in [int(host_summary["outcome"].eq(outcome).sum())]
    ]

    availability_data = baseline[["has_availability"]].copy()
    availability_data["disappeared"] = target.to_numpy(dtype=np.int8)
    availability_data["status"] = (
        availability_data["has_availability"]
        .map({"t": "Reported available", "f": "Reported unavailable"})
        .fillna("Missing")
    )
    availability_summary = (
        availability_data.groupby("status", sort=False)
        .agg(
            listing_count=("disappeared", "size"),
            disappeared_count=("disappeared", "sum"),
            disappearance_rate=("disappeared", "mean"),
        )
        .reset_index()
    )
    availability_missingness = [
        {
            "outcome": outcome,
            "listing_count": int((target == outcome_value).sum()),
            "missing_has_availability": int(
                (
                    availability_data["status"].eq("Missing")
                    & target.eq(outcome_value).to_numpy()
                ).sum(),
            ),
            "missing_share": float(
                (
                    availability_data["status"].eq("Missing")
                    & target.eq(outcome_value).to_numpy()
                ).sum()
                / (target == outcome_value).sum()
            ),
        }
        for outcome, outcome_value in (("Retained in Sep", 0), ("Absent in Sep", 1))
    ]

    price_data = baseline[
        ["id", "price", "room_type", "neighbourhood_group_cleansed"]
    ].copy()
    price_data["disappeared"] = target.to_numpy(dtype=np.int8)
    price_data["price"] = pd.to_numeric(
        price_data["price"]
        .astype("string")
        .str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )
    price_data = price_data.dropna(subset=["price"]).copy()
    if price_data.empty:
        raise ValueError("No cohort listing prices are available for adjusted EDA.")
    price_data["log_price"] = np.log1p(price_data["price"])
    price_data["room_type"] = price_data["room_type"].fillna("Unknown").astype(str)
    price_data["borough"] = price_data["neighbourhood_group_cleansed"].fillna(
        "Unknown",
    ).astype(str)
    price_band_labels = [
        "Q1 · lowest",
        "Q2",
        "Q3",
        "Q4 · highest",
    ]
    price_data["price_band"] = pd.qcut(
        price_data["price"],
        q=4,
        labels=price_band_labels,
        duplicates="drop",
    )
    price_bands = [
        {
            "price_band": str(label),
            "minimum_price": float(group["price"].min()),
            "median_price": float(group["price"].median()),
            "maximum_price": float(group["price"].max()),
            "listing_count": int(len(group)),
        }
        for label, group in price_data.groupby("price_band", observed=True)
    ]

    model_features = ["log_price", "room_type", "borough"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("price", StandardScaler(), ["log_price"]),
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                ["room_type", "borough"],
            ),
        ],
    )
    adjusted_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=1000, solver="liblinear"),
            ),
        ],
    )
    adjusted_model.fit(price_data[model_features], price_data["disappeared"])

    minimum_adjusted_cell_count = 50
    observed_cells = price_data.groupby(
        ["price_band", "borough", "room_type"],
        observed=True,
        sort=False,
    ).agg(
        listing_count=("disappeared", "size"),
        disappeared_count=("disappeared", "sum"),
        observed_disappearance_rate=("disappeared", "mean"),
    )
    adjusted_cells: list[dict[str, object]] = []
    price_medians = {
        row["price_band"]: row["median_price"] for row in price_bands
    }
    for (price_band, borough, room_type), cell in observed_cells.iterrows():
        if int(cell["listing_count"]) < minimum_adjusted_cell_count:
            continue
        prediction = adjusted_model.predict_proba(
            pd.DataFrame(
                {
                    "log_price": [
                        float(np.log1p(price_medians[str(price_band)])),
                    ],
                    "room_type": [str(room_type)],
                    "borough": [str(borough)],
                },
            ),
        )[0, 1]
        adjusted_cells.append(
            {
                "price_band": str(price_band),
                "borough": str(borough),
                "room_type": str(room_type),
                "listing_count": int(cell["listing_count"]),
                "disappeared_count": int(cell["disappeared_count"]),
                "observed_disappearance_rate": float(
                    cell["observed_disappearance_rate"],
                ),
                "adjusted_disappearance_rate": float(prediction),
            },
        )
    adjusted_cells.sort(
        key=lambda row: (
            price_band_labels.index(str(row["price_band"])),
            str(row["borough"]),
            str(row["room_type"]),
        ),
    )

    return {
        "interpretation_note": (
            "Snapshot absence measures whether a listing ID was observed in "
            "a later dataset. It does not show whether the listing was "
            "booked, available for particular dates, or removed permanently."
        ),
        "lifecycle": {
            "transitions": lifecycle_transitions,
            "definition_note": (
                "First observed and returned counts describe IDs appearing "
                "in the current snapshot after being absent from the previous "
                "one; they do not prove a new listing or reactivation."
            ),
        },
        "host_portfolio": {
            "portfolio_size_definition": (
                "Exact number of eligible listing IDs per host; no "
                "portfolio-size ranges are combined."
            ),
            "exact_portfolio_sizes": portfolio_summary,
            "host_outcomes": host_outcomes,
            "host_count": int(len(host_summary)),
        },
        "adjusted_risk_matrix": {
            "feature_snapshot": (
                "Selected pre-September snapshot: June for retained listings, "
                "last observed snapshot for churned listings."
            ),
            "followup_month": "Sep 2026",
            "model_sample_count": int(len(price_data)),
            "minimum_cell_count": minimum_adjusted_cell_count,
            "adjustment_note": (
                "Logistic-regression estimates jointly account for log "
                "price, room type, and borough using the selected "
                "pre-September feature row. Each cell estimate is "
                "at the median price for its price quartile. These are "
                "descriptive associations, not causal effects."
            ),
            "price_bands": price_bands,
            "cells": adjusted_cells,
        },
        "availability_audit": {
            "feature_snapshot": (
                "Selected pre-September snapshot for each listing."
            ),
            "followup_month": "Sep 2026",
            "field": "has_availability",
            "status_counts": [
                {
                    "status": str(row["status"]),
                    "listing_count": int(row["listing_count"]),
                    "disappeared_count": int(row["disappeared_count"]),
                    "disappearance_rate": float(
                        row["disappearance_rate"],
                    ),
                }
                for _, row in availability_summary.iterrows()
            ],
            "missing_by_outcome": availability_missingness,
        },
    }


def main() -> None:
    cohort, cohort_report = build_modeling_cohort()
    cohort = cohort.reset_index(drop=True)
    target = cohort["churn"].astype("int8")
    amenity_indicators, amenity_rankings, unique_amenity_count = (
        build_amenity_indicators(
            cohort["id"],
            cohort["amenities"],
            target,
        )
    )
    features = prepare_features(cohort).reset_index(drop=True)
    numeric_columns = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]

    if not numeric_columns and not categorical_columns:
        raise ValueError("No usable predictor columns remain after preparation.")

    model = build_churn_model(numeric_columns, categorical_columns)

    train_indices, test_indices = host_group_holdout_indices(
        target,
        listing_host_groups(cohort),
        n_splits=4,
    )
    x_train = features.iloc[train_indices]
    x_test = features.iloc[test_indices]
    y_train = target.iloc[train_indices]
    y_test = target.iloc[test_indices]
    model.fit(x_train, y_train)
    predictions = model.predict_proba(x_test)[:, 1]
    auc = roc_auc_score(y_test, predictions)
    availability_feature_present = "has_availability" in features.columns
    if not availability_feature_present:
        raise ValueError(
            "The prepared cohort features do not contain has_availability.",
        )
    numeric_without_availability = [
        column for column in numeric_columns if column != "has_availability"
    ]
    categorical_without_availability = [
        column for column in categorical_columns if column != "has_availability"
    ]
    model_without_availability = build_churn_model(
        numeric_without_availability,
        categorical_without_availability,
    )
    model_without_availability.fit(
        x_train.drop(columns=["has_availability"]),
        y_train,
    )
    predictions_without_availability = model_without_availability.predict_proba(
        x_test.drop(columns=["has_availability"]),
    )[:, 1]
    auc_without_availability = float(
        roc_auc_score(y_test, predictions_without_availability),
    )

    fitted_preprocessor = model.named_steps["preprocessor"]
    transformed_names = fitted_preprocessor.get_feature_names_out()
    classifier = model.named_steps["classifier"]
    importance = _aggregate_feature_importance(
        transformed_names,
        classifier.feature_importances_,
        numeric_columns,
        categorical_columns,
    )
    top_features = importance.head(20)
    descriptive_statistics = build_descriptive_statistics(
        features,
        target,
        top_features,
        numeric_columns,
        categorical_columns,
    )
    categorical_encoder = (
        model.named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .named_steps["onehot"]
    )
    one_hot_summary = build_one_hot_encoding_summary(
        categorical_columns,
        categorical_encoder,
        importance,
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    listing_history = build_listing_presence_history(OUTPUT_DIR)
    supplemental_eda = build_supplemental_eda(cohort, target)
    availability_missingness = {
        item["outcome"]: item
        for item in supplemental_eda["availability_audit"]["missing_by_outcome"]
    }
    retained_missing = availability_missingness["Retained in Sep"]
    absent_missing = availability_missingness["Absent in Sep"]
    supplemental_eda["availability_leakage"] = {
        "feature": "has_availability",
        "feature_snapshot": (
            "Selected pre-September snapshot: June for retained listings; "
            "last observed snapshot for churned listings."
        ),
        "target_snapshot": "Sep 2026",
        "target_definition": (
            "Listing ID absent from the September snapshot, not booked "
            "nights or confirmed listing removal."
        ),
        "direct_temporal_leakage_assessment": (
            "has_availability is read before the September outcome. However, "
            "the selected feature snapshot for churned listings is chosen "
            "using their later disappearance time. This retrospective "
            "selection can leak outcome timing and must not be interpreted "
            "as a prospective next-quarter validation."
        ),
        "proxy_or_collection_leakage_assessment": (
            "Potentially high: missing availability metadata is strongly "
            "associated with whether an ID is observed in September and may "
            "encode scrape coverage or collection behavior."
        ),
        "holdout_auc_with_feature": float(auc),
        "holdout_auc_without_feature": auc_without_availability,
        "holdout_auc_difference": (
            float(auc - auc_without_availability)
            if auc_without_availability is not None
            else None
        ),
        "missing_rate_retained": float(retained_missing["missing_share"]),
        "missing_rate_absent": float(absent_missing["missing_share"]),
        "train_test_split": (
            "Same stratified 4-fold host-group holdout and Random Forest "
            "settings for both AUC values."
        ),
        "recommendation": (
            "Treat the current result as a proxy-risk warning, not proven "
            "target leakage. Validate field timing and scrape missingness; "
            "report performance with and without this feature. Build a "
            "time-aligned prospective cohort before using predictions."
        ),
    }
    geography_analysis = build_geography_analysis(
        cohort,
        target,
        OUTPUT_DIR,
    )
    importance_path = OUTPUT_DIR / "listing_churn_top20_importance.png"
    all_importance_path = OUTPUT_DIR / "listing_churn_all_importance.png"
    report_path = OUTPUT_DIR / "listing_churn_top20_relationships.pdf"
    relationship_dir = OUTPUT_DIR / "listing_churn_density"
    relationship_dir.mkdir(exist_ok=True)
    amenity_chart_dir = OUTPUT_DIR / "listing_amenity_density"
    amenity_chart_dir.mkdir(exist_ok=True)
    relationship_charts: list[dict[str, object]] = []
    amenity_indicators_path = OUTPUT_DIR / "listing_amenity_indicators.csv"
    amenity_indicators.to_csv(amenity_indicators_path, index=False)
    for rank, amenity in enumerate(amenity_rankings[:20], start=1):
        figure, axis = plt.subplots(figsize=(8, 4))
        _add_amenity_density(
            axis,
            amenity,
            amenity_indicators,
            target,
        )
        figure.tight_layout()
        chart_path = amenity_chart_dir / f"{rank:02d}.png"
        figure.savefig(chart_path, dpi=160, bbox_inches="tight")
        plt.close(figure)
        amenity["image"] = f"/outputs/listing_amenity_density/{rank:02d}.png"

    ranked = top_features.sort_values()
    figure, axis = plt.subplots(figsize=(11, 9))
    axis.barh(ranked.index, ranked.to_numpy(), color="#4C78A8")
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.set_xlabel("Share of total random-forest impurity importance")
    axis.set_title(
        "Top 20 Listing Churn Features\n"
        "Selected pre-September features → September 2026 outcome"
    )
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(importance_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    ranked_all = importance.sort_values()
    figure, axis = plt.subplots(
        figsize=(11, max(9, len(importance) * 0.32)),
    )
    axis.barh(ranked_all.index, ranked_all.to_numpy(), color="#4C78A8")
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.set_xlabel("Share of total random-forest impurity importance")
    axis.set_title(
        "All Listing Churn Features\n"
        "Selected pre-September features → September 2026 outcome"
    )
    axis.tick_params(axis="y", labelsize=8)
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(all_importance_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    for rank, (feature, feature_importance) in enumerate(
        top_features.items(),
        start=1,
    ):
        figure, axis = plt.subplots(figsize=(11, 4.5))
        _add_feature_density(
            axis,
            feature,
            features[feature],
            target,
            feature_importance,
            feature in numeric_columns,
        )
        figure.tight_layout()
        chart_path = relationship_dir / f"{rank:02d}.png"
        figure.savefig(chart_path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        relationship_charts.append(
            {
                "rank": rank,
                "feature": feature,
                "importance": float(feature_importance),
                "image": f"/outputs/listing_churn_density/{rank:02d}.png",
            },
        )

    with PdfPages(report_path) as report:
        for start in range(0, len(top_features), 5):
            page_features = top_features.iloc[start : start + 5]
            figure, axes = plt.subplots(3, 2, figsize=(15, 12))
            flat_axes = axes.flatten()
            for axis, (feature, feature_importance) in zip(
                flat_axes,
                page_features.items(),
            ):
                _add_feature_density(
                    axis,
                    feature,
                    features[feature],
                    target,
                    feature_importance,
                    feature in numeric_columns,
                )

            for axis in flat_axes[len(page_features) :]:
                axis.axis("off")
                axis.text(
                    0.02,
                    0.95,
                    "Curves show class-normalized feature distributions. "
                    "Shaded areas highlight overlap.",
                    va="top",
                    wrap=True,
                    fontsize=11,
                )
                axis.text(
                    0.02,
                    0.75,
                    f"Model holdout ROC AUC: {auc:.3f}\n"
                    f"Eligible cohort listings: {len(cohort):,}\n"
                    f"Retained: {(target == 0).sum():,}\n"
                    f"Absent by September: {(target == 1).sum():,}",
                    va="top",
                    fontsize=11,
                )

            figure.suptitle(
                f"Feature distributions by churn outcome "
                f"(features {start + 1}–{start + len(page_features)} of 20)\n"
                "Selected pre-September features → September 2026; "
                "red = churned, "
                "green = retained",
                fontsize=14,
            )
            figure.tight_layout(rect=(0, 0, 1, 0.94))
            report.savefig(figure, bbox_inches="tight")
            plt.close(figure)

    from eda_analysis import build_publication_eda

    missingness_by_outcome = {
        row["outcome"]: row
        for row in supplemental_eda["availability_audit"]["missing_by_outcome"]
    }
    publication_eda = build_publication_eda(
        cohort,
        cohort_report,
        listing_history,
        availability_ablation={
            "with_feature_auc": float(auc),
            "without_feature_auc": float(auc_without_availability),
            "auc_difference": float(auc - auc_without_availability),
            "missing_rate_retained": float(
                missingness_by_outcome["Retained in Sep"]["missing_share"],
            ),
            "missing_rate_churned": float(
                missingness_by_outcome["Absent in Sep"]["missing_share"],
            ),
            "missing_count_retained": int(
                missingness_by_outcome["Retained in Sep"]["missing_has_availability"],
            ),
            "missing_count_churned": int(
                missingness_by_outcome["Absent in Sep"]["missing_has_availability"],
            ),
            "retained_count": int((target == 0).sum()),
            "churned_count": int((target == 1).sum()),
            "test_count": int(len(y_test)),
            "test_churned_count": int(y_test.sum()),
            "test_retained_count": int((y_test == 0).sum()),
            "train_count": int(len(y_train)),
            "split": (
                "First split from StratifiedGroupKFold(n_splits=4, "
                "shuffle=True, random_state=42); hosts are kept on one side."
            ),
            "model_settings": (
                "RandomForestClassifier(n_estimators=300, min_samples_leaf=10, "
                "class_weight='balanced_subsample', random_state=42, n_jobs=-1)"
            ),
        },
        supplemental_eda=supplemental_eda,
    )
    dashboard_data_path = OUTPUT_DIR / "listing_churn_dashboard.json"
    dashboard_data = {
        "cohort_count": int(len(cohort)),
        "cohort_definition": cohort_report,
        "excluded_count": int(
            cohort_report["unique_listing_count"]
            - cohort_report["eligible_listing_count"],
        ),
        "retained_count": int((target == 0).sum()),
        "churned_count": int((target == 1).sum()),
        "overall_churn_rate": float(target.mean()),
        "holdout_auc": float(auc),
        "cleaning": cohort_report["cleaning"],
        "geography": geography_analysis,
        "listing_history": listing_history,
        "supplemental_eda": supplemental_eda,
        "descriptive_statistics": descriptive_statistics,
        "one_hot_encoding": one_hot_summary,
        "importance_image": "/outputs/listing_churn_top20_importance.png",
        "all_importance_image": "/outputs/listing_churn_all_importance.png",
        "relationship_charts": relationship_charts,
        "amenity_minimum_listing_count": MIN_AMENITY_LISTINGS,
        "amenity_unique_label_count": unique_amenity_count,
        "amenity_indicator_column_count": len(amenity_indicators.columns) - 2,
        "amenity_indicator_csv": "/outputs/listing_amenity_indicators.csv",
        "amenity_churn_rankings": amenity_rankings[:20],
        "publication_eda": publication_eda,
    }
    with dashboard_data_path.open("w", encoding="utf-8") as file:
        json.dump(dashboard_data, file, indent=2)

    print(f"Eligible listings after cohort filtering: {len(cohort):,}")
    print(
        "Excluded reappearing listings: "
        f"{cohort_report['reappeared_listings_excluded']:,}; "
        "September-only listings: "
        f"{cohort_report['september_only_listings_excluded']:,}"
    )
    print(f"Retained in September 2026: {(target == 0).sum():,}")
    print(f"Absent in September 2026: {(target == 1).sum():,}")
    print(f"Holdout ROC AUC: {auc:.3f}")
    print("Top 20 features:")
    print(top_features.to_string(float_format=lambda value: f"{value:.4%}"))
    print(f"Saved importance chart: {importance_path}")
    print(f"Saved all-feature importance chart: {all_importance_path}")
    print(f"Saved relationship charts: {report_path}")
    print(f"Saved dashboard data: {dashboard_data_path}")
    print(
        f"Saved geography charts for {geography_analysis['coordinate_listing_count']:,} "
        "coordinate-valid listings.",
    )
    print(
        f"Saved presence history for {listing_history['unique_listing_count']:,} "
        f"listing IDs, including "
        f"{listing_history['disappeared_then_reappeared_count']:,} that "
        "disappeared then reappeared.",
    )
    print(
        f"Saved {len(amenity_indicators.columns) - 2} binary amenity columns "
        f"for {len(amenity_indicators):,} listings: {amenity_indicators_path}",
    )


if __name__ == "__main__":
    main()

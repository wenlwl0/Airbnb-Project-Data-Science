"""Analyze whether listing descriptions predict September disappearance."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import listing_churn_analysis as churn_analysis


ROOT = Path(__file__).resolve().parent
BASELINE_SNAPSHOTS = (
    ("Dec 2025", ROOT / "Datasets" / "listings_dec25.csv"),
    ("Mar 2026", ROOT / "Datasets" / "listings_march26.csv"),
    ("Jun 2026", ROOT / "Datasets" / "listings_june26.csv"),
)
SEPTEMBER_PATH = ROOT / "Datasets" / "listings_sep26.csv"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "text_analysis"
RANDOM_STATE = 42


def _validated_ids(values: pd.Series, snapshot_name: str) -> pd.Series:
    ids = values.astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any():
        raise ValueError(f"{snapshot_name} snapshot contains missing listing IDs.")
    if ids.duplicated().any():
        raise ValueError(f"{snapshot_name} snapshot contains duplicate listing IDs.")
    return ids


def build_baseline_followup_cohort(
    baseline_data: pd.DataFrame,
    september_ids: pd.Series,
    *,
    baseline_name: str,
) -> pd.DataFrame:
    """Label baseline listings by whether their IDs are absent in September."""
    required_columns = {"id", "host_id", "description"}
    missing_columns = required_columns - set(baseline_data.columns)
    if missing_columns:
        raise ValueError(
            f"{baseline_name} snapshot is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )

    cohort = baseline_data.copy()
    cohort["id"] = _validated_ids(cohort["id"], baseline_name)
    followup_ids = _validated_ids(september_ids, "September")
    cohort["churn"] = (~cohort["id"].isin(set(followup_ids))).astype("int8")
    return cohort


def _build_model(
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
    include_text: bool,
) -> Pipeline:
    transformers: list[tuple[str, object, object]] = []
    if include_text:
        transformers.append(
            (
                "text",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=10,
                    max_df=0.95,
                    max_features=20_000,
                    sublinear_tf=True,
                ),
                "description",
            )
        )
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                SimpleImputer(strategy="median", add_indicator=True),
                numeric_columns,
            )
        )
    if categorical_columns:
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
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )
    if not transformers:
        raise ValueError("No usable text or structured predictor columns found.")

    preprocessor = ColumnTransformer(
        transformers=transformers,
        sparse_threshold=1.0,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2_000,
                    random_state=RANDOM_STATE,
                    solver="liblinear",
                ),
            ),
        ]
    )


def _metrics(
    model_name: str,
    y_test: pd.Series,
    probabilities: np.ndarray,
) -> dict[str, object]:
    return {
        "model": model_name,
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
    }


def _top_text_coefficients(
    model: Pipeline,
    model_name: str,
    fold: int,
) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    vectorizer = preprocessor.named_transformers_.get("text")
    if vectorizer is None:
        return pd.DataFrame(
            columns=["model", "fold", "direction", "term", "coefficient"]
        )

    terms = vectorizer.get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0][: len(terms)]
    ranked = pd.DataFrame(
        {
            "term": terms,
            "coefficient": coefficients,
        }
    )
    return pd.concat(
        [
            ranked.nsmallest(30, "coefficient").assign(
                model=model_name,
                fold=fold,
                direction="lower_absence_association",
            ),
            ranked.nlargest(30, "coefficient").assign(
                model=model_name,
                fold=fold,
                direction="higher_absence_association",
            ),
        ],
        ignore_index=True,
    )[["model", "fold", "direction", "term", "coefficient"]]


def _cross_validated_text_terms(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    baseline_snapshot: str,
) -> pd.DataFrame:
    splitter = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    fold_tables: list[pd.DataFrame] = []
    for fold, (fit_indices, _) in enumerate(
        splitter.split(x_train, y_train, groups_train),
        start=1,
    ):
        fold_x = x_train.iloc[fit_indices]
        fold_y = y_train.iloc[fit_indices]
        model = _build_model(
            numeric_columns=[],
            categorical_columns=[],
            include_text=True,
        )
        model.fit(fold_x[["description"]], fold_y)
        coefficients = _top_text_coefficients(model, "text_only", fold)
        coefficients.insert(0, "baseline_snapshot", baseline_snapshot)
        fold_tables.append(coefficients)
    return pd.concat(fold_tables, ignore_index=True)


def _analyze_baseline(
    baseline_snapshot: str,
    baseline_path: Path,
    september_ids: pd.Series,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    baseline_data = pd.read_csv(
        baseline_path,
        dtype={"id": "string", "host_id": "string"},
        low_memory=False,
    )
    cohort = build_baseline_followup_cohort(
        baseline_data,
        september_ids,
        baseline_name=baseline_snapshot,
    )
    if cohort["churn"].nunique() != 2:
        raise ValueError(
            f"{baseline_snapshot}-to-September cohort must contain both "
            "outcome classes."
        )

    cohort, _ = churn_analysis.clean_listing_snapshot(
        cohort,
        snapshot_name=baseline_snapshot,
    )
    cohort = cohort.reset_index(drop=True)
    cohort["description"] = (
        cohort["description"].astype("string").fillna("").astype(str)
    )
    structured = churn_analysis.prepare_features(cohort).reset_index(drop=True)
    structured["description"] = cohort["description"]
    numeric_columns = [
        column
        for column in structured.select_dtypes(include=["number"]).columns
        if column != "churn"
    ]
    categorical_columns = [
        column
        for column in structured.columns
        if column not in numeric_columns and column not in {"description", "churn"}
    ]
    target = cohort["churn"].astype("int8")
    train_indices, test_indices = churn_analysis.host_group_holdout_indices(
        target,
        churn_analysis.listing_host_groups(cohort),
        n_splits=4,
    )
    x_train = structured.iloc[train_indices]
    x_test = structured.iloc[test_indices]
    y_train = target.iloc[train_indices]
    y_test = target.iloc[test_indices]

    model_specs = (
        ("structured_only", False),
        ("text_only", True),
        ("combined", True),
    )
    results: list[dict[str, object]] = []
    for model_name, include_text in model_specs:
        model = _build_model(
            numeric_columns=numeric_columns if model_name != "text_only" else [],
            categorical_columns=(
                categorical_columns if model_name != "text_only" else []
            ),
            include_text=include_text,
        )
        if model_name == "structured_only":
            model.fit(
                x_train.drop(columns=["description"]),
                y_train,
            )
            probabilities = model.predict_proba(
                x_test.drop(columns=["description"]),
            )[:, 1]
        elif model_name == "text_only":
            model.fit(x_train[["description"]], y_train)
            probabilities = model.predict_proba(x_test[["description"]])[:, 1]
        else:
            model.fit(x_train, y_train)
            probabilities = model.predict_proba(x_test)[:, 1]
        results.append(
            {
                "baseline_snapshot": baseline_snapshot,
                "cohort_count": len(cohort),
                "absence_rate": float(target.mean()),
                "train_count": len(train_indices),
                "test_count": len(test_indices),
                **_metrics(model_name, y_test, probabilities),
            }
        )

    groups = churn_analysis.listing_host_groups(cohort)
    fold_coefficients = _cross_validated_text_terms(
        x_train,
        y_train,
        groups.iloc[train_indices].reset_index(drop=True),
        baseline_snapshot,
    )
    return results, fold_coefficients


def run_analysis(output_dir: Path = DEFAULT_OUTPUT_DIR) -> pd.DataFrame:
    """Compare December, March, and June baseline snapshots against September."""
    for _, path in (*BASELINE_SNAPSHOTS, ("Sep 2026", SEPTEMBER_PATH)):
        if not path.is_file():
            raise FileNotFoundError(f"Required listing snapshot not found: {path}")

    september_ids = pd.read_csv(
        SEPTEMBER_PATH,
        usecols=["id"],
        dtype={"id": "string"},
    )["id"]
    results: list[dict[str, object]] = []
    coefficient_tables: list[pd.DataFrame] = []
    for baseline_snapshot, baseline_path in BASELINE_SNAPSHOTS:
        baseline_results, fold_coefficients = _analyze_baseline(
            baseline_snapshot,
            baseline_path,
            september_ids,
        )
        results.extend(baseline_results)
        coefficient_tables.append(fold_coefficients)

    fold_coefficients = pd.concat(coefficient_tables, ignore_index=True)
    term_stability = (
        fold_coefficients.groupby(
            ["baseline_snapshot", "model", "direction", "term"],
            as_index=False,
        )
        .agg(
            fold_count=("fold", "nunique"),
            mean_top_fold_coefficient=("coefficient", "mean"),
        )
    )
    term_stability = pd.concat(
        [
            term_stability.loc[
                term_stability["direction"] == "higher_absence_association"
            ].sort_values(
                [
                    "baseline_snapshot",
                    "model",
                    "fold_count",
                    "mean_top_fold_coefficient",
                ],
                ascending=[True, True, False, False],
            ),
            term_stability.loc[
                term_stability["direction"] == "lower_absence_association"
            ].sort_values(
                [
                    "baseline_snapshot",
                    "model",
                    "fold_count",
                    "mean_top_fold_coefficient",
                ],
                ascending=[True, True, False, True],
            ),
        ],
        ignore_index=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    results_frame = pd.DataFrame(results)
    results_frame.to_csv(output_dir / "model_comparison.csv", index=False)
    fold_coefficients.to_csv(
        output_dir / "text_term_coefficients_by_fold.csv",
        index=False,
    )
    term_stability.to_csv(
        output_dir / "text_term_stability.csv",
        index=False,
    )

    print("BASELINE DESCRIPTION -> SEPTEMBER LISTING PRESENCE")
    print("=" * 52)
    print("\nHeld-out model comparison")
    print(
        results_frame.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )
    print(f"\nResults: {output_dir}")
    return results_frame


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare December, March, and June listing descriptions as "
            "predictors of absence from the September snapshot."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for model metrics and ranked TF-IDF terms.",
    )
    return parser


def main() -> None:
    args = parse_args().parse_args()
    run_analysis(args.output_dir.resolve())


if __name__ == "__main__":
    main()

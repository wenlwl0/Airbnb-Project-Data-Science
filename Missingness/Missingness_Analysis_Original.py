"""Print a terminal comparison of missing values before and after filling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
RAW_DIR = PROJECT_ROOT / "Datasets"
FILLED_DIR = RAW_DIR / "filled_datasets"
SNAPSHOTS = (
    ("Dec 2025", "listings_dec25.csv", "listings_dec25_filled.csv"),
    ("Mar 2026", "listings_march26.csv", "listings_march26_filled.csv"),
    ("Jun 2026", "listings_june26.csv", "listings_june26_filled.csv"),
    ("Sep 2026", "listings_sep26.csv", "listings_sep26_filled.csv"),
)
NA_VALUES = ["", " ", "NA", "N/A", "null", "None", "NaN", "nan"]


def read_missing_counts(path: Path) -> tuple[list[str], pd.Series, int]:
    """Count missing values by column without loading the entire CSV at once."""
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset not found: {path}")

    columns = [str(column).strip() for column in pd.read_csv(path, nrows=0).columns]
    missing_counts = pd.Series(0, index=columns, dtype="int64")
    row_count = 0
    for chunk in pd.read_csv(
        path,
        chunksize=5000,
        dtype="string",
        na_values=NA_VALUES,
        keep_default_na=True,
    ):
        chunk.columns = [str(column).strip() for column in chunk.columns]
        missing_counts = missing_counts.add(
            chunk.isna().sum(),
            fill_value=0,
        ).astype("int64")
        row_count += len(chunk)

    return columns, missing_counts, row_count


def main() -> None:
    before_metrics: dict[str, tuple[list[str], pd.Series, int]] = {}
    after_metrics: dict[str, tuple[list[str], pd.Series, int]] = {}

    for name, raw_filename, filled_filename in SNAPSHOTS:
        before_metrics[name] = read_missing_counts(RAW_DIR / raw_filename)
        after_metrics[name] = read_missing_counts(FILLED_DIR / filled_filename)

    total_before = 0
    total_after_comparable = 0
    missing_pairs_before = 0
    missing_pairs_after = 0
    all_null_pairs_before = 0
    all_null_pairs_after = 0
    raw_columns: set[str] = set()
    filled_columns: set[str] = set()
    raw_null_columns: set[str] = set()
    filled_null_columns: set[str] = set()
    raw_all_null_columns: set[str] = set()
    filled_all_null_columns: set[str] = set()
    new_column_nulls = 0
    per_snapshot: list[tuple[str, int, int, int, float]] = []
    column_details: dict[str, list[dict[str, str]]] = {}

    for name, _, _ in SNAPSHOTS:
        raw_names, raw_counts, raw_rows = before_metrics[name]
        filled_names, filled_counts, filled_rows = after_metrics[name]
        if raw_rows != filled_rows:
            raise ValueError(
                f"{name} row count changed: raw={raw_rows}, filled={filled_rows}."
            )

        raw_set = set(raw_names)
        filled_set = set(filled_names)
        missing_from_filled = raw_set - filled_set
        if missing_from_filled:
            raise ValueError(
                f"{name} filled dataset is missing original columns: "
                f"{', '.join(sorted(missing_from_filled))}"
            )

        newly_added = filled_set - raw_set
        detail_rows: list[dict[str, str]] = []
        for column in sorted(raw_set | filled_set):
            raw_present = column in raw_set
            filled_present = column in filled_set
            raw_missing = int(raw_counts[column]) if raw_present else None
            filled_missing = int(filled_counts[column]) if filled_present else None
            if (
                raw_missing == 0
                and filled_missing == 0
                and raw_present
                and filled_present
            ):
                continue

            if raw_missing is None:
                change = "new column"
                raw_rate = "ABSENT"
            else:
                change = f"{raw_missing - filled_missing:+,}"
                raw_rate = f"{raw_missing / raw_rows:.3%}" if raw_rows else "N/A"
            detail_rows.append(
                {
                    "column": column,
                    "raw_missing": (
                        f"{raw_missing:,}" if raw_missing is not None else "ABSENT"
                    ),
                    "raw_rate": raw_rate,
                    "filled_missing": (
                        f"{filled_missing:,}"
                        if filled_missing is not None
                        else "ABSENT"
                    ),
                    "filled_rate": (
                        f"{filled_missing / filled_rows:.3%}"
                        if filled_missing is not None and filled_rows
                        else "N/A"
                    ),
                    "net_fewer": change,
                }
            )
        column_details[name] = detail_rows

        raw_columns.update(raw_set)
        filled_columns.update(filled_set)

        raw_subset = raw_counts.reindex(raw_names)
        filled_subset = filled_counts.reindex(raw_names)
        before_total = int(raw_subset.sum())
        after_total = int(filled_subset.sum())
        reduction = before_total - after_total
        improvement_rate = reduction / before_total if before_total else 0.0
        per_snapshot.append(
            (name, before_total, after_total, reduction, improvement_rate)
        )

        total_before += before_total
        total_after_comparable += after_total
        missing_pairs_before += int((raw_subset > 0).sum())
        missing_pairs_after += int((filled_subset > 0).sum())
        all_null_pairs_before += int((raw_subset == raw_rows).sum())
        all_null_pairs_after += int((filled_subset == filled_rows).sum())
        raw_null_columns.update(raw_subset.index[raw_subset > 0])
        filled_null_columns.update(filled_subset.index[filled_subset > 0])
        raw_all_null_columns.update(raw_subset.index[raw_subset == raw_rows])
        filled_all_null_columns.update(
            filled_subset.index[filled_subset == filled_rows]
        )
        new_column_nulls += int(filled_counts.reindex(sorted(newly_added)).sum())

    reduced = total_before - total_after_comparable
    reduction_rate = reduced / total_before if total_before else 0.0
    raw_columns_by_snapshot = {
        name: set(metrics[0]) for name, metrics in before_metrics.items()
    }
    filled_columns_by_snapshot = {
        name: set(metrics[0]) for name, metrics in after_metrics.items()
    }
    raw_schema_mismatch_count = sum(
        any(column not in columns for columns in raw_columns_by_snapshot.values())
        for column in raw_columns
    )
    filled_schema_mismatch_count = sum(
        any(column not in columns for columns in filled_columns_by_snapshot.values())
        for column in filled_columns
    )

    print("MISSING-DATA COMPARISON: RAW vs FILLED")
    print("=" * 43)
    print(
        "Missing cells in columns originally present: "
        f"{total_before:,} -> {total_after_comparable:,}"
    )
    print(f"Net reduction: {reduced:,} ({reduction_rate:.1%})")
    print(
        "Snapshot/column pairs with any missing values: "
        f"{missing_pairs_before} -> {missing_pairs_after}"
    )
    print(
        "Snapshot/column pairs entirely null: "
        f"{all_null_pairs_before} -> {all_null_pairs_after}"
    )
    print(
        "Distinct columns with nulls in at least one snapshot: "
        f"{len(raw_null_columns)} -> {len(filled_null_columns)}"
    )
    print(
        "Columns absent from at least one snapshot: "
        f"{raw_schema_mismatch_count} -> {filled_schema_mismatch_count}"
    )
    print(
        "Entirely-null columns in at least one snapshot: "
        f"{len(raw_all_null_columns)} -> {len(filled_all_null_columns)}"
    )

    print("\nBY SNAPSHOT (only columns present in each raw snapshot)")
    print(
        f"{'Snapshot':<12}{'Before':>14}{'After':>14}"
        f"{'Fewer nulls':>16}{'Improvement':>15}"
    )
    for name, before, after, snapshot_reduced, snapshot_rate in per_snapshot:
        print(
            f"{name:<12}{before:>14,}{after:>14,}"
            f"{snapshot_reduced:>16,}{snapshot_rate:>14.1%}"
        )

    print("\nMISSINGNESS BY SNAPSHOT AND COLUMN")
    for name, _, _ in SNAPSHOTS:
        print(f"\n{name}")
        details = column_details[name]
        if not details:
            print("No missing values or schema differences.")
        else:
            print(pd.DataFrame(details).to_string(index=False))

    print(
        "\nSchema note: the filled snapshots now share "
        f"{len(filled_columns)} columns (raw union: {len(raw_columns)})."
    )
    if new_column_nulls:
        print(
            "Null cells in columns newly added to a snapshot are excluded "
            f"from the like-for-like totals: {new_column_nulls:,}."
        )
    print("\nThis comparison is printed to the terminal; no report files were written.")


if __name__ == "__main__":
    main()

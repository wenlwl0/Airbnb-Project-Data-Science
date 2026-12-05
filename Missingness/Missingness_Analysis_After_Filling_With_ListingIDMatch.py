"""Analyze missing values and column consistency in the filled listing datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "Datasets" / "filled_datasets"
DEFAULT_OUTPUT_DIR = DEFAULT_DATASET_DIR / "analysis"
SNAPSHOTS = (
    ("Dec 2025", "listings_dec25_filled.csv"),
    ("Mar 2026", "listings_march26_filled.csv"),
    ("Jun 2026", "listings_june26_filled.csv"),
    ("Sep 2026", "listings_sep26_filled.csv"),
)
NA_VALUES = ["", " ", "NA", "N/A", "null", "None", "NaN", "nan"]


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze null values and schema consistency in filled datasets."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing the four filled listing CSVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where analysis tables and summary are written.",
    )
    return parser


def main() -> None:
    args = parse_args().parse_args()
    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    snapshot_columns: dict[str, list[str]] = {}
    snapshot_row_counts: dict[str, int] = {}
    snapshot_missing_counts: dict[str, pd.Series] = {}

    for snapshot_name, filename in SNAPSHOTS:
        path = dataset_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required filled snapshot not found: {path}")

        columns = [
            str(column).strip()
            for column in pd.read_csv(path, nrows=0).columns
        ]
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

        snapshot_columns[snapshot_name] = columns
        snapshot_row_counts[snapshot_name] = row_count
        snapshot_missing_counts[snapshot_name] = missing_counts

    all_columns = sorted(
        set().union(*(set(columns) for columns in snapshot_columns.values()))
    )
    null_rows: list[dict[str, object]] = []
    mismatch_rows: list[dict[str, object]] = []

    for snapshot_name, _ in SNAPSHOTS:
        row_count = snapshot_row_counts[snapshot_name]
        columns = set(snapshot_columns[snapshot_name])
        missing_counts = snapshot_missing_counts[snapshot_name]
        for column in all_columns:
            if column not in columns:
                null_rows.append(
                    {
                        "snapshot": snapshot_name,
                        "row_count": row_count,
                        "column": column,
                        "missing_count": None,
                        "missing_rate": None,
                        "status": "column absent",
                    }
                )
                continue

            missing_count = int(missing_counts[column])
            if missing_count == 0:
                continue
            missing_rate = missing_count / row_count if row_count else 0.0
            null_rows.append(
                {
                    "snapshot": snapshot_name,
                    "row_count": row_count,
                    "column": column,
                    "missing_count": missing_count,
                    "missing_rate": missing_rate,
                    "status": (
                        "present but entirely null"
                        if missing_count == row_count
                        else "present with some nulls"
                    ),
                }
            )

    for column in all_columns:
        present_in = [
            name
            for name, _ in SNAPSHOTS
            if column in snapshot_columns[name]
        ]
        absent_from = [
            name
            for name, _ in SNAPSHOTS
            if column not in snapshot_columns[name]
        ]
        entirely_null_in = [
            name
            for name, _ in SNAPSHOTS
            if column in snapshot_columns[name]
            and snapshot_row_counts[name] > 0
            and snapshot_missing_counts[name][column] == snapshot_row_counts[name]
        ]
        if absent_from or entirely_null_in:
            mismatch_rows.append(
                {
                    "column": column,
                    "present_count": len(present_in),
                    "present_in": ", ".join(present_in),
                    "absent_count": len(absent_from),
                    "absent_from": ", ".join(absent_from),
                    "entirely_null_count": len(entirely_null_in),
                    "entirely_null_in": ", ".join(entirely_null_in),
                }
            )

    null_table = pd.DataFrame(
        null_rows,
        columns=[
            "snapshot",
            "row_count",
            "column",
            "missing_count",
            "missing_rate",
            "status",
        ],
    )
    if not null_table.empty:
        null_table = null_table.sort_values(
            ["missing_rate", "snapshot", "column"],
            ascending=[False, True, True],
            na_position="last",
        )

    mismatch_table = pd.DataFrame(
        mismatch_rows,
        columns=[
            "column",
            "present_count",
            "present_in",
            "absent_count",
            "absent_from",
            "entirely_null_count",
            "entirely_null_in",
        ],
    )
    if not mismatch_table.empty:
        mismatch_table = mismatch_table.sort_values(
            ["absent_count", "entirely_null_count", "column"],
            ascending=[False, False, True],
        )

    null_path = output_dir / "filled_dataset_null_analysis.csv"
    mismatch_path = output_dir / "filled_dataset_column_mismatch_analysis.csv"
    summary_path = output_dir / "filled_dataset_analysis_summary.json"
    null_table.to_csv(null_path, index=False)
    mismatch_table.to_csv(mismatch_path, index=False)

    summary = {
        "snapshots": [
            {
                "name": name,
                "filename": filename,
                "row_count": snapshot_row_counts[name],
                "column_count": len(snapshot_columns[name]),
            }
            for name, filename in SNAPSHOTS
        ],
        "union_column_count": len(all_columns),
        "common_column_count": sum(
            all(column in snapshot_columns[name] for name, _ in SNAPSHOTS)
            for column in all_columns
        ),
        "snapshot_columns_with_nulls": len(null_table),
        "columns_absent_or_entirely_null_in_any_snapshot": len(mismatch_table),
        "remaining_null_cells": int(null_table["missing_count"].sum()),
    }
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("FILLED DATASET MISSINGNESS ANALYSIS")
    print("=" * 36)
    for snapshot in summary["snapshots"]:
        print(
            f"- {snapshot['name']}: {snapshot['row_count']:,} rows, "
            f"{snapshot['column_count']} columns"
        )
    print(
        f"Columns shared by all snapshots: {summary['common_column_count']} "
        f"of {summary['union_column_count']}"
    )
    print(f"Remaining null cells: {summary['remaining_null_cells']:,}")
    print(
        "Snapshot/column pairs with nulls: "
        f"{summary['snapshot_columns_with_nulls']}"
    )
    print(
        "Columns absent or entirely null in any snapshot: "
        f"{summary['columns_absent_or_entirely_null_in_any_snapshot']}"
    )
    if not mismatch_table.empty:
        print("\nAbsent or entirely-null columns:")
        print(
            mismatch_table[
                ["column", "absent_from", "entirely_null_in"]
            ].to_string(index=False)
        )

    print("\nAnalysis tables:")
    print(f"- {null_path}")
    print(f"- {mismatch_path}")
    print(f"- {summary_path}")


if __name__ == "__main__":
    main()

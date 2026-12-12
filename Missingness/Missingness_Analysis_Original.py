"""Analyze missing values and column consistency in the original listing datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "Datasets"
SNAPSHOTS = (
    ("Dec 2025", "listings_dec25.csv"),
    ("Mar 2026", "listings_march26.csv"),
    ("Jun 2026", "listings_june26.csv"),
    ("Sep 2026", "listings_sep26.csv"),
)
NA_VALUES = ["", " ", "NA", "N/A", "null", "None", "NaN", "nan"]


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze null values and schema consistency in the original datasets."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing the four original listing CSVs.",
    )
    return parser


def main() -> None:
    args = parse_args().parse_args()
    dataset_dir = args.dataset_dir.resolve()

    snapshot_columns: dict[str, list[str]] = {}
    snapshot_row_counts: dict[str, int] = {}
    snapshot_missing_counts: dict[str, pd.Series] = {}

    for snapshot_name, filename in SNAPSHOTS:
        path = dataset_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required original snapshot not found: {path}")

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
            null_rows.append(
                {
                    "snapshot": snapshot_name,
                    "row_count": row_count,
                    "column": column,
                    "missing_count": missing_count,
                    "missing_rate": missing_count / row_count if row_count else 0.0,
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

    print("ORIGINAL DATASET MISSINGNESS ANALYSIS")
    print("=" * 39)
    for snapshot_name, filename in SNAPSHOTS:
        print(
            f"- {snapshot_name}: {snapshot_row_counts[snapshot_name]:,} rows, "
            f"{len(snapshot_columns[snapshot_name])} columns "
            f"({filename})"
        )
    print(f"\nUnion of columns: {len(all_columns)}")
    common_count = sum(
        all(column in snapshot_columns[name] for name, _ in SNAPSHOTS)
        for column in all_columns
    )
    print(f"Columns shared by all snapshots: {common_count}")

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
    print("\nMISSING VALUES BY SNAPSHOT AND COLUMN")
    if null_table.empty:
        print("No missing values found.")
    else:
        display = null_table.copy()
        display["missing_rate"] = display["missing_rate"].map(
            lambda rate: f"{rate:.3%}" if pd.notna(rate) else "N/A"
        )
        print(display.to_string(index=False))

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
    print("\nCOLUMNS ABSENT OR ENTIRELY NULL")
    if mismatch_table.empty:
        print("None")
    else:
        print(
            mismatch_table[
                ["column", "absent_from", "entirely_null_in"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()

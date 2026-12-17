"""Analyze missing values in the original Airbnb listing datasets.

This module intentionally does not create or fill derived dataset copies.
"""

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
        description="Analyze missing values in the four original listing snapshots."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing the original listing CSV files.",
    )
    return parser


def main() -> None:
    args = parse_args().parse_args()
    dataset_dir = args.dataset_dir.resolve()

    snapshot_frames: dict[str, pd.DataFrame] = {}
    for snapshot_name, filename in SNAPSHOTS:
        path = dataset_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required original snapshot not found: {path}")
        snapshot_frames[snapshot_name] = pd.read_csv(
            path,
            dtype="string",
            na_values=NA_VALUES,
            keep_default_na=True,
        )

    all_columns = sorted(
        set().union(*(set(frame.columns) for frame in snapshot_frames.values()))
    )
    null_rows: list[dict[str, object]] = []

    print("ORIGINAL SNAPSHOT NULL ANALYSIS (NO VALUE FILLING)")
    print("=" * 49)
    for snapshot_name, frame in snapshot_frames.items():
        row_count = len(frame)
        for column in all_columns:
            if column not in frame.columns:
                null_rows.append(
                    {
                        "snapshot": snapshot_name,
                        "column": column,
                        "missing_count": None,
                        "missing_rate": None,
                        "status": "column absent",
                    }
                )
                continue
            missing_count = int(frame[column].isna().sum())
            if missing_count:
                null_rows.append(
                    {
                        "snapshot": snapshot_name,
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
        print(
            f"- {snapshot_name}: {row_count:,} rows, "
            f"{len(frame.columns)} columns"
        )

    print(f"\nUnion of columns: {len(all_columns)}")
    common_columns = sum(
        all(column in frame.columns for frame in snapshot_frames.values())
        for column in all_columns
    )
    print(f"Columns shared by all snapshots: {common_columns}")

    null_table = pd.DataFrame(
        null_rows,
        columns=["snapshot", "column", "missing_count", "missing_rate", "status"],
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
    print(
        "\nThis script is a source-data diagnostic only; it does not fill or "
        "transfer values between snapshots."
    )

if __name__ == "__main__":
    main()

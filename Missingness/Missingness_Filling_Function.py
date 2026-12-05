"""Analyze and fill missing listing snapshot values across matching listing IDs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "Datasets"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "Datasets"

SNAPSHOTS = (
    ("Dec 2025", "listings_dec25.csv"),
    ("Mar 2026", "listings_march26.csv"),
    ("Jun 2026", "listings_june26.csv"),
    ("Sep 2026", "listings_sep26.csv"),
)

NA_VALUES = ["", " ", "NA", "N/A", "null", "None", "NaN", "nan"]


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare and fill missing values in the four Airbnb listing snapshots."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing the listing CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the downloadable CSV tables are written.",
    )
    return parser


def fill_snapshot_missing_values(
    snapshot_frames: dict[str, pd.DataFrame],
    all_columns: list[str],
) -> tuple[dict[str, pd.DataFrame], list[dict[str, object]]]:
    """Fill null cells from the nearest snapshot for the same listing ID."""
    snapshot_names = [name for name, _ in SNAPSHOTS]
    snapshot_positions = {
        name: position for position, name in enumerate(snapshot_names)
    }

    indexed_frames: dict[str, pd.DataFrame] = {}
    for snapshot_name in snapshot_names:
        frame = snapshot_frames[snapshot_name]
        if "id" not in frame.columns:
            raise ValueError(f"{snapshot_name} snapshot is missing the id column.")
        if frame["id"].isna().any():
            raise ValueError(f"{snapshot_name} snapshot contains missing listing IDs.")
        if frame["id"].duplicated().any():
            raise ValueError(f"{snapshot_name} snapshot contains duplicate listing IDs.")
        indexed_frames[snapshot_name] = frame.set_index("id", drop=True)

    filled_frames: dict[str, pd.DataFrame] = {}
    audit_rows: list[dict[str, object]] = []

    for target_name in snapshot_names:
        original = snapshot_frames[target_name]
        target = original.copy()
        added_columns = set(all_columns) - set(target.columns)
        for column in sorted(added_columns):
            target[column] = pd.NA

        target_position = snapshot_positions[target_name]
        donor_names = sorted(
            (name for name in snapshot_names if name != target_name),
            key=lambda name: (
                abs(snapshot_positions[name] - target_position),
                snapshot_positions[name],
            ),
        )

        for column in all_columns:
            missing_before = target[column].isna()
            missing_count = int(missing_before.sum())
            donor_counts = {name: 0 for name in donor_names}

            if missing_count:
                for donor_name in donor_names:
                    donor_frame = indexed_frames[donor_name]
                    if column not in donor_frame.columns:
                        continue

                    donor_values = donor_frame[column].reindex(target["id"])
                    donor_values.index = target.index
                    fill_mask = target[column].isna() & donor_values.notna()
                    fill_count = int(fill_mask.sum())
                    if not fill_count:
                        continue

                    target[column] = target[column].astype(object)
                    target.loc[fill_mask, column] = donor_values.loc[fill_mask]
                    donor_counts[donor_name] = fill_count

            filled_count = sum(donor_counts.values())
            if missing_count:
                audit_rows.append(
                    {
                        "snapshot": target_name,
                        "column": column,
                        "column_added": column in added_columns,
                        "missing_before": missing_count,
                        "filled_count": filled_count,
                        "remaining_missing": int(target[column].isna().sum()),
                        "filled_from": "; ".join(
                            f"{name}: {count}"
                            for name, count in donor_counts.items()
                            if count
                        ),
                    }
                )

        filled_frames[target_name] = target

    return filled_frames, audit_rows


def main() -> None:
    parser = parse_args()
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    snapshot_frames: dict[str, pd.DataFrame] = {}
    snapshot_row_counts: dict[str, int] = {}
    snapshot_column_counts: dict[str, int] = {}

    for snapshot_name, filename in SNAPSHOTS:
        path = dataset_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required listing snapshot not found: {path}")

        frame = pd.read_csv(
            path,
            dtype="string",
            na_values=NA_VALUES,
            keep_default_na=True,
        )
        frame.columns = [str(column).strip() for column in frame.columns]
        snapshot_frames[snapshot_name] = frame
        snapshot_row_counts[snapshot_name] = len(frame)
        snapshot_column_counts[snapshot_name] = len(frame.columns)

    all_columns = sorted(
        set().union(*(set(frame.columns) for frame in snapshot_frames.values()))
    )
    filled_frames, fill_audit_rows = fill_snapshot_missing_values(
        snapshot_frames,
        all_columns,
    )

    null_rows: list[dict[str, object]] = []
    mismatched_rows: list[dict[str, object]] = []

    for snapshot_name, frame in snapshot_frames.items():
        row_count = snapshot_row_counts[snapshot_name]
        for column in all_columns:
            if column not in frame.columns:
                missing_count = None
                missing_rate = None
                status = "column absent"
            else:
                missing_count = int(frame[column].isna().sum())
                missing_rate = float(missing_count / row_count) if row_count else 0.0
                if missing_count == 0:
                    status = "present and non-null"
                elif missing_count == row_count:
                    status = "present but entirely null"
                else:
                    status = "present with some nulls"

            null_rows.append(
                {
                    "snapshot": snapshot_name,
                    "row_count": row_count,
                    "column": column,
                    "missing_count": missing_count,
                    "missing_rate": missing_rate,
                    "status": status,
                }
            )

    for column in all_columns:
        present_in = [
            snapshot_name
            for snapshot_name, frame in snapshot_frames.items()
            if column in frame.columns
        ]
        absent_from = [
            snapshot_name
            for snapshot_name, frame in snapshot_frames.items()
            if column not in frame.columns
        ]
        entirely_null_in = [
            snapshot_name
            for snapshot_name, frame in snapshot_frames.items()
            if column in frame.columns
            and len(frame) > 0
            and int(frame[column].isna().sum()) == len(frame)
        ]
        mismatched_rows.append(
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

    null_columns = pd.DataFrame(null_rows)
    mismatch_columns = pd.DataFrame(mismatched_rows)

    null_columns_output = null_columns[
        null_columns["status"].isin(
            {"present with some nulls", "present but entirely null"}
        )
    ].copy()
    null_columns_output = null_columns_output.sort_values(
        ["missing_rate", "snapshot", "column"],
        ascending=[False, True, True],
        na_position="last",
    )

    mismatch_output = mismatch_columns[
        (mismatch_columns["absent_count"] > 0)
        | (mismatch_columns["entirely_null_count"] > 0)
    ].copy()
    mismatch_output = mismatch_output.sort_values(
        ["absent_count", "entirely_null_count", "column"],
        ascending=[False, False, True],
    )

    null_output_path = output_dir / "dataset_null_analysis.csv"
    mismatch_output_path = output_dir / "dataset_column_mismatch_analysis.csv"
    fill_audit_path = output_dir / "dataset_fill_audit.csv"
    filled_datasets_dir = output_dir / "filled_datasets"
    filled_datasets_dir.mkdir(parents=True, exist_ok=True)
    null_columns_output.to_csv(null_output_path, index=False)
    mismatch_output.to_csv(mismatch_output_path, index=False)
    pd.DataFrame(fill_audit_rows).to_csv(fill_audit_path, index=False)
    filled_dataset_paths: list[Path] = []
    for snapshot_name, filename in SNAPSHOTS:
        output_path = filled_datasets_dir / filename.replace(".csv", "_filled.csv")
        filled_frames[snapshot_name].to_csv(
            output_path,
            index=False,
            quoting=csv.QUOTE_ALL,
        )
        filled_dataset_paths.append(output_path)

    summary = {
        "snapshots": [
            {
                "name": snapshot_name,
                "filename": filename,
                "row_count": snapshot_row_counts[snapshot_name],
                "column_count": snapshot_column_counts[snapshot_name],
            }
            for snapshot_name, filename in SNAPSHOTS
        ],
        "universe_column_count": len(all_columns),
        "common_column_count": sum(
            1
            for column in all_columns
            if all(column in frame.columns for frame in snapshot_frames.values())
        ),
        "null_rows_in_report": len(null_columns_output),
        "mismatched_or_entirely_null_columns": len(mismatch_output),
    }

    print("AIRBNB LISTING DATASET NULL AND COLUMN ANALYSIS")
    print("=" * 48)
    print("\nSNAPSHOT SIZES")
    for snapshot in summary["snapshots"]:
        print(
            f"- {snapshot['name']}: {snapshot['row_count']:,} rows, "
            f"{snapshot['column_count']} columns"
        )
    print(
        "\nSCHEMA SUMMARY\n"
        "Columns across all snapshots: "
        f"{summary['universe_column_count']}; "
        f"shared by all four: {summary['common_column_count']}"
    )
    print("\nCOLUMNS ABSENT OR ENTIRELY NULL IN AT LEAST ONE SNAPSHOT")
    if mismatch_output.empty:
        print("None")
    else:
        print(
            mismatch_output[
                [
                    "column",
                    "absent_from",
                    "entirely_null_in",
                ]
            ].to_string(index=False)
        )

    print("\nNULL COUNTS BY SNAPSHOT")
    if null_columns_output.empty:
        print("No null values found.")
    else:
        display_nulls = null_columns_output[
            [
                "snapshot",
                "column",
                "missing_count",
                "row_count",
                "missing_rate",
                "status",
            ]
        ].copy()
        display_nulls["missing_rate"] = display_nulls["missing_rate"].map(
            lambda rate: f"{rate:.1%}"
        )
        print(display_nulls.to_string(index=False))

    print("\nDOWNLOADABLE TABLES")
    print(f"- Null values: {null_output_path}")
    print(f"- Column mismatches: {mismatch_output_path}")
    print("\nFILLED DATASET COPIES (ORIGINALS UNCHANGED)")
    for output_path in filled_dataset_paths:
        print(f"- {output_path}")
    print(f"- Fill audit: {fill_audit_path}")
    print(
        "Cells filled from matching listing IDs: "
        f"{sum(int(row['filled_count']) for row in fill_audit_rows):,}"
    )


if __name__ == "__main__":
    main()


from pathlib import Path
from collections import Counter

import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_ROOT / "reports"

SUMMARY_FILE = REPORT_DIR / "anomaly_summary.csv"
RECORDS_FILE = REPORT_DIR / "anomaly_records.csv"

BATCH_SIZE = 50_000

# Anomaly thresholds
CRS_ELAPSED_THRESHOLD = 0
DELAY_THRESHOLD = 1000
EARLY_ARRIVAL_THRESHOLD = -120

ANOMALY_COLUMNS = [
    "CRSElapsedTime",
    "DepDelay",
    "ArrDelay",
]


# ============================================================
# 2. INITIALIZATION
# ============================================================

def initialize():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(PROCESSED_DIR.glob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found in: {PROCESSED_DIR}"
        )

    print("=" * 65)
    print("FLIGHT DATA ANOMALY INVESTIGATION")
    print("=" * 65)

    print(f"Project directory : {PROJECT_ROOT}")
    print(f"Processed directory: {PROCESSED_DIR}")
    print(f"Monthly files found: {len(parquet_files)}")
    print(f"Batch size         : {BATCH_SIZE:,}")

    return parquet_files


# ============================================================
# 3. ANOMALY DETECTION
# ============================================================

def detect_anomalies(df):

    # Convert numerical columns safely.
    for column in ANOMALY_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    conditions = {
        "CRSElapsedTime <= 0": (
            df["CRSElapsedTime"] <= CRS_ELAPSED_THRESHOLD
        ),

        "DepDelay > 1000": (
            df["DepDelay"] > DELAY_THRESHOLD
        ),

        "ArrDelay > 1000": (
            df["ArrDelay"] > DELAY_THRESHOLD
        ),

        "ArrDelay < -120": (
            df["ArrDelay"] < EARLY_ARRIVAL_THRESHOLD
        ),
    }

    return conditions


# ============================================================
# 4. MAIN INVESTIGATION
# ============================================================

def investigate():

    parquet_files = initialize()

    anomaly_counts = Counter()

    total_records_scanned = 0
    total_suspicious_records = 0

    # Prevent accidental mixing with previous reports.
    if RECORDS_FILE.exists():
        RECORDS_FILE.unlink()

    first_write = True

    for file_number, parquet_path in enumerate(
        parquet_files, start=1
    ):

        print("\n" + "-" * 65)
        print(
            f"Processing file {file_number}/{len(parquet_files)}:"
        )
        print(parquet_path.name)

        parquet_file = pq.ParquetFile(parquet_path)

        available_columns = parquet_file.schema.names

        missing_columns = [
            column
            for column in ANOMALY_COLUMNS
            if column not in available_columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns in {parquet_path.name}: "
                f"{missing_columns}"
            )

        file_rows_scanned = 0
        file_suspicious_records = 0

        # Read the Parquet file in memory-efficient batches.
        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE
        ):

            df = batch.to_pandas()

            batch_size = len(df)

            total_records_scanned += batch_size
            file_rows_scanned += batch_size

            # Preserve the original row position in this file.
            df.insert(
                0,
                "SourceRowNumber",
                range(
                    file_rows_scanned - batch_size + 1,
                    file_rows_scanned + 1
                )
            )

            df.insert(
                0,
                "SourceFile",
                parquet_path.name
            )

            # Identify anomalies.
            conditions = detect_anomalies(df)

            # Count each anomaly independently.
            for anomaly_name, condition in conditions.items():

                anomaly_counts[anomaly_name] += int(
                    condition.sum()
                )

            # Identify records having at least one anomaly.
            suspicious_mask = pd.Series(
                False,
                index=df.index
            )

            anomaly_flags = pd.Series(
                "",
                index=df.index,
                dtype="object"
            )

            for anomaly_name, condition in conditions.items():

                suspicious_mask |= condition

                anomaly_flags.loc[condition] = (
                    anomaly_flags.loc[condition]
                    .apply(
                        lambda existing:
                        f"{existing}; {anomaly_name}"
                        if existing else anomaly_name
                    )
                )

            suspicious_df = df.loc[
                suspicious_mask
            ].copy()

            if not suspicious_df.empty:

                suspicious_df.insert(
                    0,
                    "AnomalyFlags",
                    anomaly_flags.loc[
                        suspicious_mask
                    ].values
                )

                suspicious_count = len(suspicious_df)

                total_suspicious_records += suspicious_count
                file_suspicious_records += suspicious_count

                # Export immediately instead of retaining
                # all suspicious records in RAM.
                suspicious_df.to_csv(
                    RECORDS_FILE,
                    mode="w" if first_write else "a",
                    header=first_write,
                    index=False
                )

                first_write = False

        print(
            f"Rows scanned       : {file_rows_scanned:,}"
        )

        print(
            f"Suspicious records : {file_suspicious_records:,}"
        )

    # ========================================================
    # 5. GENERATE SUMMARY REPORT
    # ========================================================

    summary_rows = []

    anomaly_descriptions = {
        "CRSElapsedTime <= 0":
            "Scheduled flight duration is zero or negative",

        "DepDelay > 1000":
            "Departure delay exceeds 1000 minutes",

        "ArrDelay > 1000":
            "Arrival delay exceeds 1000 minutes",

        "ArrDelay < -120":
            "Arrival occurred more than 120 minutes early",
    }

    for anomaly_name, count in anomaly_counts.items():

        summary_rows.append({
            "Anomaly": anomaly_name,
            "Description": anomaly_descriptions[anomaly_name],
            "RecordCount": count,
            "PercentageOfDataset": (
                count / total_records_scanned * 100
                if total_records_scanned else 0
            )
        })

    summary_rows.append({
        "Anomaly": "TOTAL_UNIQUE_SUSPICIOUS_RECORDS",
        "Description": (
            "Unique records having at least one anomaly"
        ),
        "RecordCount": total_suspicious_records,
        "PercentageOfDataset": (
            total_suspicious_records /
            total_records_scanned * 100
            if total_records_scanned else 0
        )
    })

    summary_rows.append({
        "Anomaly": "TOTAL_RECORDS_SCANNED",
        "Description": "Total processed dataset records scanned",
        "RecordCount": total_records_scanned,
        "PercentageOfDataset": 100.0
    })

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False
    )

    # ========================================================
    # 6. FINAL OUTPUT
    # ========================================================

    print("\n" + "=" * 65)
    print("ANOMALY INVESTIGATION COMPLETED")
    print("=" * 65)

    print(f"Total records scanned: {total_records_scanned:,}")

    print(
        f"Unique suspicious records: "
        f"{total_suspicious_records:,}"
    )

    print("\nAnomaly counts:")

    for anomaly_name, count in anomaly_counts.items():

        print(f"{anomaly_name}: {count:,}")

    print("\nReports generated:")

    print(f"Summary: {SUMMARY_FILE}")
    print(f"Records: {RECORDS_FILE}")

    print("\nNo records have been deleted or modified.")
    print("Investigation only.")


# ============================================================
# 7. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    investigate()

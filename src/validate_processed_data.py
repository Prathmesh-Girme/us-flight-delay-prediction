
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 50000

REQUIRED_COLUMNS = [
    "FlightDate",
    "ArrDelay",
    "ArrDel15",
    "Reporting_Airline",
    "Origin",
    "Dest"
]


# --------------------------------------------------
# 2. FIND PARQUET FILES
# --------------------------------------------------

parquet_files = sorted(PROCESSED_DIR.glob("*.parquet"))

print("\n======================================")
print("PROCESSED DATASET VALIDATION")
print("======================================")

print(f"Parquet files found: {len(parquet_files)}")

if len(parquet_files) != 48:
    print("WARNING: Expected 48 monthly files.")

if not parquet_files:
    raise FileNotFoundError(
        f"No Parquet files found in: {PROCESSED_DIR}"
    )


# --------------------------------------------------
# 3. VALIDATION VARIABLES
# --------------------------------------------------

monthly_results = []

missing_results = {}

reference_columns = None

total_rows = 0
total_delayed = 0
total_not_delayed = 0
total_invalid_labels = 0
total_missing_arrdelay = 0

global_min_date = None
global_max_date = None


# --------------------------------------------------
# 4. PROCESS EACH PARQUET FILE
# --------------------------------------------------

for file_path in parquet_files:

    print(f"\nValidating: {file_path.name}")

    parquet_file = pq.ParquetFile(file_path)

    file_rows = 0
    file_delayed = 0
    file_not_delayed = 0
    file_invalid_labels = 0
    file_missing_arrdelay = 0

    file_min_date = None
    file_max_date = None

    file_missing = {}

    # Check column names
    columns = parquet_file.schema_arrow.names

    if reference_columns is None:
        reference_columns = columns

    schema_match = set(columns) == set(reference_columns)

    required_missing = [
        col for col in REQUIRED_COLUMNS
        if col not in columns
    ]

    if required_missing:
        raise ValueError(
            f"Required columns missing in {file_path.name}: "
            f"{required_missing}"
        )

    # Read data in batches
    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE
    ):

        df = batch.to_pandas()

        rows = len(df)

        file_rows += rows

        # Count missing values
        null_counts = df.isna().sum()

        for column, count in null_counts.items():

            file_missing[column] = (
                file_missing.get(column, 0) + int(count)
            )

        # Check arrival delay target
        arr_delay = pd.to_numeric(
            df["ArrDelay"],
            errors="coerce"
        )

        arr_labels = pd.to_numeric(
            df["ArrDel15"],
            errors="coerce"
        )

        file_missing_arrdelay += int(
            arr_delay.isna().sum()
        )

        file_delayed += int(
            (arr_labels == 1).sum()
        )

        file_not_delayed += int(
            (arr_labels == 0).sum()
        )

        file_invalid_labels += int(
            (~arr_labels.isin([0, 1])).sum()
        )

        # Check date range
        dates = pd.to_datetime(
            df["FlightDate"],
            errors="coerce"
        ).dropna()

        if not dates.empty:

            batch_min = dates.min()
            batch_max = dates.max()

            if file_min_date is None or batch_min < file_min_date:
                file_min_date = batch_min

            if file_max_date is None or batch_max > file_max_date:
                file_max_date = batch_max

    # Update overall totals
    total_rows += file_rows
    total_delayed += file_delayed
    total_not_delayed += file_not_delayed
    total_invalid_labels += file_invalid_labels
    total_missing_arrdelay += file_missing_arrdelay

    for column, count in file_missing.items():

        missing_results[column] = (
            missing_results.get(column, 0) + count
        )

    if file_min_date is not None:

        if global_min_date is None or file_min_date < global_min_date:
            global_min_date = file_min_date

    if file_max_date is not None:

        if global_max_date is None or file_max_date > global_max_date:
            global_max_date = file_max_date

    # Monthly report
    monthly_results.append({

        "File": file_path.name,
        "Rows": file_rows,
        "Schema_Match": schema_match,
        "Delayed_Flights": file_delayed,
        "Non_Delayed_Flights": file_not_delayed,
        "Invalid_Labels": file_invalid_labels,
        "Missing_ArrDelay": file_missing_arrdelay,
        "Min_Date": file_min_date,
        "Max_Date": file_max_date

    })

    print(f"Rows: {file_rows:,}")
    print(f"Delayed: {file_delayed:,}")
    print(f"Non-delayed: {file_not_delayed:,}")
    print(f"Invalid labels: {file_invalid_labels:,}")
    print("Validation completed.")


# --------------------------------------------------
# 5. SAVE VALIDATION REPORTS
# --------------------------------------------------

monthly_df = pd.DataFrame(monthly_results)

monthly_report_path = (
    REPORT_DIR / "monthly_validation_report.csv"
)

monthly_df.to_csv(
    monthly_report_path,
    index=False
)


missing_df = pd.DataFrame(
    list(missing_results.items()),
    columns=["Column", "Missing_Values"]
)

missing_report_path = (
    REPORT_DIR / "column_missing_values_report.csv"
)

missing_df.to_csv(
    missing_report_path,
    index=False
)


# --------------------------------------------------
# 6. FINAL SUMMARY
# --------------------------------------------------

print("\n======================================")
print("OVERALL VALIDATION SUMMARY")
print("======================================")

print(f"Files processed: {len(monthly_results)}")
print(f"Total records: {total_rows:,}")

print(f"Delayed flights: {total_delayed:,}")
print(f"Non-delayed flights: {total_not_delayed:,}")

print(f"Invalid labels: {total_invalid_labels:,}")
print(f"Missing ArrDelay: {total_missing_arrdelay:,}")

if total_rows > 0:

    print(
        "Delayed flight percentage:",
        round(total_delayed / total_rows * 100, 2),
        "%"
    )

print(f"Date range: {global_min_date} to {global_max_date}")

print(
    "All monthly schemas match:",
    monthly_df["Schema_Match"].all()
)

print("\nReports saved successfully:")
print(monthly_report_path)
print(missing_report_path)

print("\n======================================")
print("VALIDATION FINISHED")
print("======================================")

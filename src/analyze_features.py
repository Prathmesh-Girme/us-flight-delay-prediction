
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 50000

EXPECTED_FILES = 48

TIME_COLUMNS = [
    "CRSDepTime",
    "CRSArrTime",
    "DepTime",
    "WheelsOff"
]

NUMERIC_COLUMNS = [
    "Year",
    "Quarter",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "DepTime",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
    "TaxiOut",
    "WheelsOff",
    "ArrDelay",
    "ArrDel15",
    "Cancelled",
    "Diverted"
]

CATEGORICAL_COLUMNS = [
    "Reporting_Airline",
    "Origin",
    "Dest"
]

REQUIRED_COLUMNS = (
    NUMERIC_COLUMNS
    + CATEGORICAL_COLUMNS
    + ["FlightDate"]
)


# ==================================================
# 2. HELPER FUNCTION: VALIDATE HHMM TIMES
# ==================================================

def invalid_hhmm_count(series):

    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    # Ignore missing values here.
    # They are counted separately.
    values = values.dropna()

    # Valid values must be whole numbers.
    whole_number = values == values.round()

    # Convert HHMM to hour and minute.
    hour = values // 100
    minute = values % 100

    valid = (
        whole_number
        & (values >= 0)
        & (values <= 2400)
        & (minute >= 0)
        & (minute < 60)
        & (hour <= 23)
    )

    # 2400 is a special valid midnight representation.
    valid = valid | (values == 2400)

    return int((~valid).sum())


# ==================================================
# 3. INITIALIZE AUDIT VARIABLES
# ==================================================

parquet_files = sorted(
    PROCESSED_DIR.glob("*.parquet")
)

if not parquet_files:
    raise FileNotFoundError(
        f"No Parquet files found in {PROCESSED_DIR}"
    )

print("\n======================================")
print("FEATURE QUALITY AUDIT")
print("======================================")

print(f"Files found: {len(parquet_files)}")

if len(parquet_files) != EXPECTED_FILES:
    print(
        f"WARNING: Expected {EXPECTED_FILES} files."
    )

# Global statistics
stats = {}

for column in NUMERIC_COLUMNS:
    stats[column] = {
        "min": None,
        "max": None,
        "missing": 0
    }

for column in TIME_COLUMNS:
    stats[column]["invalid"] = 0

stats["DepDelay"]["extreme_low"] = 0
stats["DepDelay"]["extreme_high"] = 0

stats["ArrDelay"]["extreme_low"] = 0
stats["ArrDelay"]["extreme_high"] = 0

stats["Distance"]["non_positive"] = 0
stats["CRSElapsedTime"]["non_positive"] = 0
stats["TaxiOut"]["negative"] = 0

stats["DepDel15"]["invalid_labels"] = 0
stats["ArrDel15"]["invalid_labels"] = 0

stats["Cancelled"]["unexpected_values"] = 0
stats["Diverted"]["unexpected_values"] = 0

category_values = {
    column: set()
    for column in CATEGORICAL_COLUMNS
}

total_rows = 0
invalid_dates = 0

global_min_date = None
global_max_date = None

monthly_results = []

reference_columns = None


# ==================================================
# 4. PROCESS EACH MONTHLY PARQUET FILE
# ==================================================

for file_index, file_path in enumerate(
    parquet_files,
    start=1
):

    print(
        f"\n[{file_index}/{len(parquet_files)}] "
        f"Analyzing {file_path.name}"
    )

    parquet_file = pq.ParquetFile(file_path)

    columns = parquet_file.schema_arrow.names

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {file_path.name}: "
            f"{missing_columns}"
        )

    # Compare column names and physical types.
    current_schema = {
        field.name: str(field.type)
        for field in parquet_file.schema_arrow
    }

    if reference_columns is None:
        reference_columns = current_schema

    schema_match = (
        current_schema == reference_columns
    )

    if not schema_match:
        print("WARNING: Schema/type mismatch detected.")

    file_rows = 0
    file_invalid_dates = 0

    # Read in batches to control RAM usage.
    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE
    ):

        df = batch.to_pandas()

        rows = len(df)

        file_rows += rows
        total_rows += rows

        # ------------------------------------------
        # NUMERIC COLUMN STATISTICS
        # ------------------------------------------

        for column in NUMERIC_COLUMNS:

            values = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            missing_count = int(
                values.isna().sum()
            )

            stats[column]["missing"] += missing_count

            clean_values = values.dropna()

            if not clean_values.empty:

                batch_min = clean_values.min()
                batch_max = clean_values.max()

                if (
                    stats[column]["min"] is None
                    or batch_min < stats[column]["min"]
                ):
                    stats[column]["min"] = batch_min

                if (
                    stats[column]["max"] is None
                    or batch_max > stats[column]["max"]
                ):
                    stats[column]["max"] = batch_max

        # ------------------------------------------
        # TIME VALIDATION
        # ------------------------------------------

        for column in TIME_COLUMNS:

            stats[column]["invalid"] += (
                invalid_hhmm_count(df[column])
            )

        # ------------------------------------------
        # DELAY OUTLIER FLAGS
        # ------------------------------------------

        dep_delay = pd.to_numeric(
            df["DepDelay"],
            errors="coerce"
        )

        arr_delay = pd.to_numeric(
            df["ArrDelay"],
            errors="coerce"
        )

        stats["DepDelay"]["extreme_low"] += int(
            (dep_delay < -120).sum()
        )

        stats["DepDelay"]["extreme_high"] += int(
            (dep_delay > 1000).sum()
        )

        stats["ArrDelay"]["extreme_low"] += int(
            (arr_delay < -120).sum()
        )

        stats["ArrDelay"]["extreme_high"] += int(
            (arr_delay > 1000).sum()
        )

        # ------------------------------------------
        # DISTANCE AND DURATION CHECKS
        # ------------------------------------------

        distance = pd.to_numeric(
            df["Distance"],
            errors="coerce"
        )

        elapsed = pd.to_numeric(
            df["CRSElapsedTime"],
            errors="coerce"
        )

        taxi_out = pd.to_numeric(
            df["TaxiOut"],
            errors="coerce"
        )

        stats["Distance"]["non_positive"] += int(
            (distance <= 0).sum()
        )

        stats["CRSElapsedTime"]["non_positive"] += int(
            (elapsed <= 0).sum()
        )

        stats["TaxiOut"]["negative"] += int(
            (taxi_out < 0).sum()
        )

        # ------------------------------------------
        # CLASSIFICATION LABEL CHECKS
        # ------------------------------------------

        for column in ["DepDel15", "ArrDel15"]:

            labels = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            invalid_count = int(
                (~labels.isin([0, 1])).sum()
            )

            stats[column]["invalid_labels"] += (
                invalid_count
            )

        # ------------------------------------------
        # CANCELLED / DIVERTED CHECK
        # ------------------------------------------

        cancelled = pd.to_numeric(
            df["Cancelled"],
            errors="coerce"
        )

        diverted = pd.to_numeric(
            df["Diverted"],
            errors="coerce"
        )

        stats["Cancelled"]["unexpected_values"] += int(
            (cancelled != 0).sum()
        )

        stats["Diverted"]["unexpected_values"] += int(
            (diverted != 0).sum()
        )

        # ------------------------------------------
        # DATE VALIDATION
        # ------------------------------------------

        dates = pd.to_datetime(
            df["FlightDate"],
            errors="coerce"
        )

        invalid_count = int(dates.isna().sum())

        file_invalid_dates += invalid_count
        invalid_dates += invalid_count

        valid_dates = dates.dropna()

        if not valid_dates.empty:

            batch_min = valid_dates.min()
            batch_max = valid_dates.max()

            if (
                global_min_date is None
                or batch_min < global_min_date
            ):
                global_min_date = batch_min

            if (
                global_max_date is None
                or batch_max > global_max_date
            ):
                global_max_date = batch_max

        # ------------------------------------------
        # CATEGORICAL VALUES
        # ------------------------------------------

        for column in CATEGORICAL_COLUMNS:

            unique_values = (
                df[column]
                .dropna()
                .astype(str)
                .unique()
            )

            category_values[column].update(
                unique_values
            )

    # Monthly summary
    monthly_results.append({

        "File": file_path.name,
        "Rows": file_rows,
        "Schema_And_Types_Match": schema_match,
        "Invalid_Dates": file_invalid_dates

    })

    print(f"Rows processed: {file_rows:,}")
    print("File audit completed.")


# ==================================================
# 5. CREATE FEATURE QUALITY REPORT
# ==================================================

report_rows = []

for column, values in stats.items():

    report_rows.append({

        "Column": column,
        "Minimum": values["min"],
        "Maximum": values["max"],
        "Missing_Values": values["missing"],
        "Invalid_HHMM": values.get("invalid", 0),
        "Extreme_Low": values.get("extreme_low", 0),
        "Extreme_High": values.get("extreme_high", 0),
        "Non_Positive": values.get("non_positive", 0),
        "Negative": values.get("negative", 0),
        "Invalid_Labels": values.get("invalid_labels", 0),
        "Unexpected_Values": values.get("unexpected_values", 0)

    })

feature_report = pd.DataFrame(report_rows)

feature_report_path = (
    REPORT_DIR / "feature_quality_report.csv"
)

feature_report.to_csv(
    feature_report_path,
    index=False
)


# ==================================================
# 6. CREATE CATEGORICAL SUMMARY
# ==================================================

category_report = pd.DataFrame([

    {
        "Column": column,
        "Unique_Values": len(values),
        "Sample_Values": ", ".join(
            sorted(values)[:20]
        )
    }

    for column, values in category_values.items()

])

category_report_path = (
    REPORT_DIR / "categorical_summary.csv"
)

category_report.to_csv(
    category_report_path,
    index=False
)


# ==================================================
# 7. CREATE MONTHLY AUDIT REPORT
# ==================================================

monthly_df = pd.DataFrame(monthly_results)

monthly_report_path = (
    REPORT_DIR / "monthly_feature_audit.csv"
)

monthly_df.to_csv(
    monthly_report_path,
    index=False
)


# ==================================================
# 8. FINAL SUMMARY
# ==================================================

print("\n======================================")
print("FEATURE QUALITY AUDIT SUMMARY")
print("======================================")

print(f"Files processed: {len(monthly_results)}")
print(f"Total records: {total_rows:,}")

print(f"Invalid dates: {invalid_dates:,}")

print(
    f"Date range: {global_min_date} "
    f"to {global_max_date}"
)

print("\nCategorical unique counts:")

for column, values in category_values.items():

    print(
        f"{column}: {len(values)} unique values"
    )

print("\nImportant quality checks:")

print(
    "Invalid arrival labels:",
    stats["ArrDel15"]["invalid_labels"]
)

print(
    "Invalid departure labels:",
    stats["DepDel15"]["invalid_labels"]
)

print(
    "Invalid scheduled departure times:",
    stats["CRSDepTime"]["invalid"]
)

print(
    "Invalid scheduled arrival times:",
    stats["CRSArrTime"]["invalid"]
)

print(
    "Invalid actual departure times:",
    stats["DepTime"]["invalid"]
)

print(
    "Invalid wheels-off times:",
    stats["WheelsOff"]["invalid"]
)

print(
    "Non-positive distances:",
    stats["Distance"]["non_positive"]
)

print(
    "Negative taxi-out durations:",
    stats["TaxiOut"]["negative"]
)

print("\nReports saved:")

print(feature_report_path)
print(category_report_path)
print(monthly_report_path)

print("\n======================================")
print("FEATURE AUDIT FINISHED")
print("======================================")

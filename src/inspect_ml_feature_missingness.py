
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"

PRE_FEATURES = [
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "Month",
    "DayOfWeek",
    "DayofMonth",
    "FlightDate"
]

POST_FEATURES = [
    "DepDelay",
    "DepTime",
    "TaxiOut",
    "WheelsOff"
]

TARGETS = [
    "ArrDelay",
    "ArrDel15"
]

COLUMNS = list(dict.fromkeys(
    PRE_FEATURES + POST_FEATURES + TARGETS
))

files = sorted(
    file_path
    for file_path in DATA_DIR.glob("*.parquet")
    if file_path.name.startswith(("2022_", "2023_", "2024_"))
)

missing_totals = {
    column: 0
    for column in COLUMNS
}

row_totals = {
    column: 0
    for column in COLUMNS
}

print("=" * 65)
print("ML FEATURE MISSINGNESS INSPECTION")
print("=" * 65)

print("Training files:", len(files))

if len(files) != 36:
    raise ValueError("Expected 36 training files.")

for file_path in files:

    print("Processing:", file_path.name)

    df = pd.read_parquet(
        file_path,
        columns=COLUMNS
    )

    for column in COLUMNS:

        missing_totals[column] += int(
            df[column].isna().sum()
        )

        row_totals[column] += len(df)

    del df

results = []

for column in COLUMNS:

    total = row_totals[column]
    missing = missing_totals[column]

    results.append({
        "Feature": column,
        "Total_Rows": total,
        "Missing_Count": missing,
        "Missing_Percentage": round(
            missing / total * 100, 4
        )
    })

result_df = pd.DataFrame(results)

report_path = (
    PROJECT_DIR / "reports"
    / "ml_training_feature_missingness.csv"
)

result_df.to_csv(report_path, index=False)

print("\n" + "=" * 65)
print("MISSINGNESS RESULTS")
print("=" * 65)

print(
    result_df.to_string(index=False)
)

print("\nReport saved:", report_path)
print("\nInspection completed.")

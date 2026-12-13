
from pathlib import Path
from collections import Counter
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"

TIME_COLUMNS = [
    "CRSDepTime",
    "CRSArrTime",
    "DepTime",
    "WheelsOff"
]

files = sorted(
    p for p in DATA_DIR.glob("*.parquet")
    if p.name.startswith(("2022_", "2023_", "2024_"))
)

if len(files) != 36:
    raise ValueError("Expected 36 training files.")

def is_valid_hhmm(value):
    if pd.isna(value):
        return False

    try:
        number = float(value)
    except (ValueError, TypeError):
        return False

    if not number.is_integer():
        return False

    number = int(number)

    # 2400 is valid BTS midnight notation.
    if number == 2400:
        return True

    if number < 0 or number > 2359:
        return False

    hour = number // 100
    minute = number % 100

    return hour <= 23 and minute <= 59

invalid_counts = Counter()
invalid_value_counts = {
    col: Counter() for col in TIME_COLUMNS
}
invalid_examples = []
total_rows = 0

print("=" * 65)
print("CORRECTED HHMM TIME VALIDITY INSPECTION")
print("=" * 65)

for file_path in files:

    print("Processing:", file_path.name)

    df = pd.read_parquet(
        file_path,
        columns=[
            "FlightDate",
            "Reporting_Airline",
            "Origin",
            "Dest"
        ] + TIME_COLUMNS
    )

    total_rows += len(df)

    for column in TIME_COLUMNS:

        invalid_mask = ~df[column].apply(is_valid_hhmm)
        invalid_rows = df.loc[invalid_mask]

        invalid_counts[column] += len(invalid_rows)

        for value, count in invalid_rows[column].value_counts().items():
            invalid_value_counts[column][str(value)] += int(count)

        if not invalid_rows.empty:

            sample = invalid_rows.head(10)

            for _, row in sample.iterrows():
                invalid_examples.append({
                    "Source_Parquet": file_path.name,
                    "Feature": column,
                    "FlightDate": row["FlightDate"],
                    "Reporting_Airline": row["Reporting_Airline"],
                    "Origin": row["Origin"],
                    "Dest": row["Dest"],
                    "Invalid_Value": row[column]
                })

    del df

summary = []

for column in TIME_COLUMNS:

    invalid = invalid_counts[column]

    summary.append({
        "Feature": column,
        "Total_Rows": total_rows,
        "Invalid_Count": invalid,
        "Valid_Count": total_rows - invalid,
        "Invalid_Percentage": round(
            invalid / total_rows * 100, 6
        )
    })

summary_df = pd.DataFrame(summary)

value_rows = []

for column in TIME_COLUMNS:
    for value, count in invalid_value_counts[column].most_common():
        value_rows.append({
            "Feature": column,
            "Invalid_Value": value,
            "Count": count
        })

value_df = pd.DataFrame(value_rows)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

summary_path = REPORT_DIR / "ml_hhmm_validity_summary_v2.csv"
values_path = REPORT_DIR / "ml_hhmm_invalid_value_counts_v2.csv"
examples_path = REPORT_DIR / "ml_hhmm_invalid_examples_v2.csv"

summary_df.to_csv(summary_path, index=False)
value_df.to_csv(values_path, index=False)

pd.DataFrame(invalid_examples).to_csv(
    examples_path, index=False
)

print("\n" + "=" * 65)
print("CORRECTED HHMM VALIDITY SUMMARY")
print("=" * 65)
print(summary_df.to_string(index=False))

print("\nInvalid value frequencies:")
if value_df.empty:
    print("No invalid values found.")
else:
    print(value_df.to_string(index=False))

print("\nReports saved:")
print(summary_path)
print(values_path)
print(examples_path)

print("\nCorrected inspection completed.")

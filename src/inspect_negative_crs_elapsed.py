
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"

COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "DepDelay",
    "ArrDelay",
    "ArrDel15"
]

files = sorted(
    p for p in DATA_DIR.glob("*.parquet")
    if p.name.startswith(("2022_", "2023_", "2024_"))
)

if len(files) != 36:
    raise ValueError("Expected 36 training files.")

matches = []

print("=" * 65)
print("NEGATIVE SCHEDULED ELAPSED TIME INVESTIGATION")
print("=" * 65)

for file_path in files:
    df = pd.read_parquet(file_path, columns=COLUMNS)

    invalid = df[df["CRSElapsedTime"] < 0]

    if not invalid.empty:
        print(
            f"{file_path.name}: "
            f"{len(invalid)} negative records"
        )

        invalid = invalid.copy()
        invalid["Source_Parquet"] = file_path.name
        matches.append(invalid)

    del df

if matches:
    result = pd.concat(matches, ignore_index=True)
else:
    result = pd.DataFrame(columns=COLUMNS + ["Source_Parquet"])

output_path = REPORT_DIR / "ml_negative_crs_elapsed_records.csv"
result.to_csv(output_path, index=False)

print("\nTotal negative records:", len(result))

if not result.empty:
    print("\nRecord details:")
    print(result.to_string(index=False))

print("\nReport saved:", output_path)
print("\nInvestigation completed.")

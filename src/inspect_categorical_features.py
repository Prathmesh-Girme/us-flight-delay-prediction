
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"

CATEGORICAL_COLUMNS = [
    "Reporting_Airline",
    "Origin",
    "Dest"
]

category_values = {
    column: set()
    for column in CATEGORICAL_COLUMNS
}

missing_counts = {
    column: 0
    for column in CATEGORICAL_COLUMNS
}

row_counts = {
    column: 0
    for column in CATEGORICAL_COLUMNS
}

files = sorted(DATA_DIR.glob("*.parquet"))

print("=" * 65)
print("FULL DATASET CATEGORICAL FEATURE INSPECTION")
print("=" * 65)
print("Monthly files found:", len(files))

if len(files) != 48:
    raise ValueError("Expected exactly 48 monthly Parquet files.")

for file_path in files:

    print(f"\nProcessing: {file_path.name}")

    df = pd.read_parquet(
        file_path,
        columns=CATEGORICAL_COLUMNS
    )

    for column in CATEGORICAL_COLUMNS:

        category_values[column].update(
            df[column].dropna().unique().tolist()
        )

        missing_counts[column] += int(
            df[column].isna().sum()
        )

        row_counts[column] += len(df)

    del df

print("\n" + "=" * 65)
print("FINAL CATEGORICAL SUMMARY")
print("=" * 65)

for column in CATEGORICAL_COLUMNS:

    print(f"\nFeature: {column}")
    print("Total rows:", f"{row_counts[column]:,}")
    print("Unique categories:", len(category_values[column]))
    print("Missing values:", f"{missing_counts[column]:,}")

    print("Category values:")
    print(sorted(category_values[column]))

print("\nInspection completed successfully.")

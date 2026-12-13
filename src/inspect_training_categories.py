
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

total_rows = 0

files = sorted(
    file_path
    for file_path in DATA_DIR.glob("*.parquet")
    if file_path.name.startswith(("2022_", "2023_", "2024_"))
)

print("=" * 65)
print("TRAINING-PERIOD CATEGORICAL INSPECTION")
print("=" * 65)

print("Training files:", len(files))

if len(files) != 36:
    raise ValueError("Expected 36 training-period files.")

for file_path in files:

    print("Processing:", file_path.name)

    df = pd.read_parquet(
        file_path,
        columns=CATEGORICAL_COLUMNS
    )

    total_rows += len(df)

    for column in CATEGORICAL_COLUMNS:

        category_values[column].update(
            df[column].dropna().unique().tolist()
        )

        missing_counts[column] += int(
            df[column].isna().sum()
        )

    del df

print("\n" + "=" * 65)
print("TRAINING-PERIOD RESULTS")
print("=" * 65)

print("Total training records:", f"{total_rows:,}")

for column in CATEGORICAL_COLUMNS:

    print(f"\nFeature: {column}")
    print("Unique categories:", len(category_values[column]))
    print("Missing values:", f"{missing_counts[column]:,}")
    print("Categories:", sorted(category_values[column]))

print("\nTraining-period inspection completed.")

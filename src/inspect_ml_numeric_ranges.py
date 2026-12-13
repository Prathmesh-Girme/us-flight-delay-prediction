
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"

NUMERIC_COLUMNS = [
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "Month",
    "DayOfWeek",
    "DayofMonth",
    "DepDelay",
    "DepTime",
    "TaxiOut",
    "WheelsOff",
    "ArrDelay"
]

files = sorted(
    p for p in DATA_DIR.glob("*.parquet")
    if p.name.startswith(("2022_", "2023_", "2024_"))
)

stats = {
    col: {
        "count": 0,
        "missing": 0,
        "minimum": float("inf"),
        "maximum": float("-inf"),
        "negative": 0,
        "zero": 0
    }
    for col in NUMERIC_COLUMNS
}

print("=" * 65)
print("ML NUMERIC FEATURE RANGE INSPECTION")
print("=" * 65)

if len(files) != 36:
    raise ValueError("Expected 36 training files.")

for file_path in files:

    print("Processing:", file_path.name)

    parquet = pd.read_parquet(
        file_path,
        columns=NUMERIC_COLUMNS
    )

    for col in NUMERIC_COLUMNS:

        values = pd.to_numeric(
            parquet[col],
            errors="coerce"
        )

        valid = values.dropna()

        if valid.empty:
            continue

        stats[col]["count"] += len(valid)
        stats[col]["missing"] += int(values.isna().sum())

        stats[col]["minimum"] = min(
            stats[col]["minimum"],
            float(valid.min())
        )

        stats[col]["maximum"] = max(
            stats[col]["maximum"],
            float(valid.max())
        )

        stats[col]["negative"] += int(
            (valid < 0).sum()
        )

        stats[col]["zero"] += int(
            (valid == 0).sum()
        )

    del parquet

print("\n" + "=" * 65)
print("NUMERIC SUMMARY")
print("=" * 65)

for col, result in stats.items():

    print(f"\nFeature: {col}")
    print("Valid values:", f"{result['count']:,}")
    print("Missing:", f"{result['missing']:,}")
    print("Minimum:", result["minimum"])
    print("Maximum:", result["maximum"])
    print("Negative values:", f"{result['negative']:,}")
    print("Zero values:", f"{result['zero']:,}")

print("\nNumeric range inspection completed.")

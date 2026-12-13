
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"

FEATURES = [
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "DepDelay",
    "DepTime",
    "TaxiOut",
    "WheelsOff",
    "ArrDelay"
]

SAMPLE_FRACTION = 0.01
RANDOM_STATE = 42

files = sorted(
    p for p in DATA_DIR.glob("*.parquet")
    if p.name.startswith(("2022_", "2023_", "2024_"))
)

if len(files) != 36:
    raise ValueError(f"Expected 36 training files, found {len(files)}")

exact_stats = {
    col: {
        "rows": 0,
        "missing": 0,
        "minimum": float("inf"),
        "maximum": float("-inf")
    }
    for col in FEATURES
}

samples = {col: [] for col in FEATURES}

print("=" * 70)
print("NUMERICAL FEATURE DISTRIBUTION ANALYSIS")
print("=" * 70)
print("Files:", len(files))
print("Sample fraction:", SAMPLE_FRACTION * 100, "%")

for file_index, file_path in enumerate(files, start=1):

    print(f"\n[{file_index}/36] Processing {file_path.name}")

    df = pd.read_parquet(
        file_path,
        columns=FEATURES
    )

    for col in FEATURES:

        series = pd.to_numeric(df[col], errors="coerce")
        stats = exact_stats[col]

        stats["rows"] += len(series)
        stats["missing"] += int(series.isna().sum())

        if series.notna().any():

            stats["minimum"] = min(
                stats["minimum"],
                float(series.min())
            )

            stats["maximum"] = max(
                stats["maximum"],
                float(series.max())
            )

            sampled = series.dropna().sample(
                frac=SAMPLE_FRACTION,
                random_state=RANDOM_STATE
            )

            if not sampled.empty:
                samples[col].append(sampled.to_numpy())

    del df

results = []

for col in FEATURES:

    stats = exact_stats[col]

    if samples[col]:
        values = np.concatenate(samples[col]).astype(float)

        results.append({
            "Feature": col,
            "Total_Rows": stats["rows"],
            "Missing_Count": stats["missing"],
            "Exact_Min": stats["minimum"],
            "P1_Sampled": np.percentile(values, 1),
            "P5_Sampled": np.percentile(values, 5),
            "P25_Sampled": np.percentile(values, 25),
            "Median_Sampled": np.percentile(values, 50),
            "P75_Sampled": np.percentile(values, 75),
            "P95_Sampled": np.percentile(values, 95),
            "P99_Sampled": np.percentile(values, 99),
            "Mean_Sampled": np.mean(values),
            "Std_Sampled": np.std(values),
            "Exact_Max": stats["maximum"],
            "Sample_Size": len(values)
        })

summary = pd.DataFrame(results)

output_path = REPORT_DIR / "ml_numeric_feature_distributions.csv"
summary.to_csv(output_path, index=False)

print("\n" + "=" * 70)
print("NUMERICAL DISTRIBUTION SUMMARY")
print("=" * 70)

print(summary.round(3).to_string(index=False))

print("\nReport saved:")
print(output_path)

print("\nAnalysis completed successfully.")

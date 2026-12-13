
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Delay categories in minutes
BINS = [
    -np.inf, -60, -30, -15, 0, 15, 30,
    60, 120, 240, 600, np.inf
]

LABELS = [
    "Earlier than -60",
    "-60 to -30",
    "-30 to -15",
    "-15 to 0",
    "0 to 14",
    "15 to 29",
    "30 to 59",
    "60 to 119",
    "120 to 239",
    "240 to 599",
    "600 or more"
]

files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError("No monthly Parquet files found.")

print("=" * 65)
print("EDA - ARRIVAL DELAY DISTRIBUTION")
print("=" * 65)

overall_count = 0
overall_sum = 0.0
overall_sum_sq = 0.0
overall_min = np.inf
overall_max = -np.inf

overall_bins = np.zeros(len(LABELS), dtype=np.int64)
yearly_results = []

for index, file_path in enumerate(files, start=1):
    df = pd.read_parquet(file_path, columns=["ArrDelay"])
    values = pd.to_numeric(df["ArrDelay"], errors="coerce").dropna()

    if values.empty:
        print(f"[{index}/{len(files)}] {file_path.name}: no values")
        continue

    arr = values.to_numpy(dtype=np.float64)

    count = len(arr)
    total_sum = float(np.sum(arr))
    total_sum_sq = float(np.sum(arr * arr))

    counts, _ = np.histogram(arr, bins=BINS)
    overall_bins += counts

    year = int(file_path.stem.split("_")[0])

    overall_count += count
    overall_sum += total_sum
    overall_sum_sq += total_sum_sq
    overall_min = min(overall_min, float(arr.min()))
    overall_max = max(overall_max, float(arr.max()))

    yearly_results.append({
        "Year": year,
        "Count": count,
        "Sum": total_sum,
        "Sum_Squared": total_sum_sq,
        "Minimum": float(arr.min()),
        "Maximum": float(arr.max()),
        "Early_Arrivals": int((arr < 0).sum()),
        "On_Time_0_to_14": int(((arr >= 0) & (arr < 15)).sum()),
        "Delayed_15_or_more": int((arr >= 15).sum())
    })

    print(
        f"[{index:02d}/{len(files)}] {file_path.name} "
        f"| Rows: {count:,} "
        f"| Min: {arr.min():.0f} "
        f"| Max: {arr.max():.0f}"
    )

if overall_count == 0:
    raise ValueError("No valid ArrDelay values found.")

overall_mean = overall_sum / overall_count

# Population standard deviation
variance = (overall_sum_sq / overall_count) - (overall_mean ** 2)
overall_std = np.sqrt(max(variance, 0))

print("\n" + "=" * 65)
print("OVERALL ARRIVAL DELAY STATISTICS")
print("=" * 65)

print(f"Total records       : {overall_count:,}")
print(f"Minimum delay       : {overall_min:.2f} minutes")
print(f"Maximum delay       : {overall_max:.2f} minutes")
print(f"Mean delay          : {overall_mean:.2f} minutes")
print(f"Std deviation       : {overall_std:.2f} minutes")

print("\n" + "=" * 65)
print("OVERALL DELAY CATEGORIES")
print("=" * 65)

distribution_rows = []

for label, count in zip(LABELS, overall_bins):
    percentage = count / overall_count * 100

    distribution_rows.append({
        "Delay_Category": label,
        "Flight_Count": int(count),
        "Percentage": round(percentage, 2)
    })

    print(
        f"{label:20s}: {count:>12,} "
        f"({percentage:6.2f}%)"
    )

distribution_df = pd.DataFrame(distribution_rows)
distribution_df.to_csv(
    REPORT_DIR / "eda_arrival_delay_distribution.csv",
    index=False
)

# Aggregate monthly results into yearly statistics
yearly_df = pd.DataFrame(yearly_results)

yearly_summary = (
    yearly_df.groupby("Year", as_index=False)
    .agg({
        "Count": "sum",
        "Sum": "sum",
        "Sum_Squared": "sum",
        "Early_Arrivals": "sum",
        "On_Time_0_to_14": "sum",
        "Delayed_15_or_more": "sum",
        "Minimum": "min",
        "Maximum": "max"
    })
)

yearly_summary["Mean_Delay"] = (
    yearly_summary["Sum"] / yearly_summary["Count"]
).round(2)

yearly_summary["Std_Deviation"] = np.sqrt(
    (
        yearly_summary["Sum_Squared"] /
        yearly_summary["Count"]
    ) - yearly_summary["Mean_Delay"] ** 2
).round(2)

yearly_summary["Early_Arrival_Percentage"] = (
    yearly_summary["Early_Arrivals"] /
    yearly_summary["Count"] * 100
).round(2)

yearly_summary["Delayed_15_Plus_Percentage"] = (
    yearly_summary["Delayed_15_or_more"] /
    yearly_summary["Count"] * 100
).round(2)

yearly_summary.drop(
    columns=["Sum", "Sum_Squared"],
    inplace=True
)

yearly_summary.to_csv(
    REPORT_DIR / "eda_yearly_arrival_delay_statistics.csv",
    index=False
)

print("\n" + "=" * 65)
print("YEARLY ARRIVAL DELAY STATISTICS")
print("=" * 65)

print(yearly_summary.to_string(index=False))

print("\nReports saved:")
print(REPORT_DIR / "eda_arrival_delay_distribution.csv")
print(REPORT_DIR / "eda_yearly_arrival_delay_statistics.csv")

print("\nArrival delay distribution analysis completed.")

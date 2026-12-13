
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# TARGET ANALYSIS
# --------------------------------------------------
print("=" * 65)
print("EDA - TARGET VARIABLE ANALYSIS")
print("=" * 65)

files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError(f"No Parquet files found in {DATA_DIR}")

monthly_results = []

total_flights = 0
total_delayed = 0
total_not_delayed = 0
total_missing = 0
total_unexpected = 0

for index, file_path in enumerate(files, start=1):

    # Read only the target column from one monthly file
    df = pd.read_parquet(
        file_path,
        columns=["ArrDel15"]
    )

    target = df["ArrDel15"]

    delayed = int((target == 1).sum())
    not_delayed = int((target == 0).sum())
    missing = int(target.isna().sum())
    unexpected = int((~target.isin([0, 1]) & target.notna()).sum())

    total = len(target)

    delay_percentage = (
        delayed / total * 100 if total > 0 else 0
    )

    # Extract year and month from filename
    year, month = file_path.stem.split("_")

    monthly_results.append({
        "Year": int(year),
        "Month": int(month),
        "File": file_path.name,
        "Total_Flights": total,
        "Not_Delayed": not_delayed,
        "Delayed": delayed,
        "Missing_Target": missing,
        "Unexpected_Target": unexpected,
        "Delay_Percentage": round(delay_percentage, 2)
    })

    total_flights += total
    total_delayed += delayed
    total_not_delayed += not_delayed
    total_missing += missing
    total_unexpected += unexpected

    print(
        f"[{index:02d}/{len(files)}] {file_path.name} "
        f"| Flights: {total:,} "
        f"| Delayed: {delayed:,} "
        f"| Delay: {delay_percentage:.2f}%"
    )

# --------------------------------------------------
# MONTHLY REPORT
# --------------------------------------------------
monthly_df = pd.DataFrame(monthly_results)

monthly_report = REPORT_DIR / "eda_monthly_target_analysis.csv"
monthly_df.to_csv(monthly_report, index=False)

# --------------------------------------------------
# YEARLY REPORT
# --------------------------------------------------
yearly_df = (
    monthly_df.groupby("Year", as_index=False)
    .agg({
        "Total_Flights": "sum",
        "Not_Delayed": "sum",
        "Delayed": "sum",
        "Missing_Target": "sum",
        "Unexpected_Target": "sum"
    })
)

yearly_df["Delay_Percentage"] = (
    yearly_df["Delayed"] / yearly_df["Total_Flights"] * 100
).round(2)

yearly_report = REPORT_DIR / "eda_yearly_target_analysis.csv"
yearly_df.to_csv(yearly_report, index=False)

# --------------------------------------------------
# OVERALL SUMMARY
# --------------------------------------------------
overall_delay_percentage = (
    total_delayed / total_flights * 100
    if total_flights > 0 else 0
)

print("\n" + "=" * 65)
print("OVERALL TARGET DISTRIBUTION")
print("=" * 65)

print(f"Total flights       : {total_flights:,}")
print(f"Not delayed (0)     : {total_not_delayed:,}")
print(f"Delayed (1)         : {total_delayed:,}")
print(f"Missing targets     : {total_missing:,}")
print(f"Unexpected targets  : {total_unexpected:,}")
print(f"Delay percentage    : {overall_delay_percentage:.2f}%")

print("\n" + "=" * 65)
print("YEAR-WISE TARGET DISTRIBUTION")
print("=" * 65)

print(yearly_df.to_string(index=False))

print("\n" + "=" * 65)
print("REPORTS SAVED")
print("=" * 65)

print(monthly_report)
print(yearly_report)

print("\nTarget analysis completed.")

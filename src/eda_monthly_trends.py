
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError("No monthly Parquet files found.")

monthly_results = []

print("=" * 65)
print("EDA - MONTHLY AND SEASONAL TRENDS")
print("=" * 65)

for index, file_path in enumerate(files, start=1):

    df = pd.read_parquet(
        file_path,
        columns=["ArrDelay", "ArrDel15"]
    )

    delay = pd.to_numeric(df["ArrDelay"], errors="coerce").dropna()
    target = df.loc[delay.index, "ArrDel15"]

    arr = delay.to_numpy(dtype=np.float64)

    year, month = map(int, file_path.stem.split("_"))

    total = len(arr)
    delayed = int((target == 1).sum())

    # Check target consistency with the regression target
    delay_rule_count = int((arr >= 15).sum())

    if delayed != delay_rule_count:
        raise ValueError(
            f"Target mismatch in {file_path.name}: "
            f"ArrDel15={delayed:,}, ArrDelay>=15={delay_rule_count:,}"
        )

    monthly_results.append({
        "Year": year,
        "Month": month,
        "File": file_path.name,
        "Total_Flights": total,
        "Delayed_Flights": delayed,
        "Delay_Percentage": round(delayed / total * 100, 2),
        "Mean_Arrival_Delay": round(float(np.mean(arr)), 2),
        "Median_Arrival_Delay": round(float(np.median(arr)), 2),
        "P90_Arrival_Delay": round(float(np.percentile(arr, 90)), 2),
        "Maximum_Arrival_Delay": float(np.max(arr))
    })

    print(
        f"[{index:02d}/{len(files)}] {file_path.name} "
        f"| Flights: {total:,} "
        f"| Delayed: {delayed / total * 100:.2f}% "
        f"| Mean delay: {np.mean(arr):.2f} min"
    )

monthly_df = pd.DataFrame(monthly_results)

# Save chronological monthly results
monthly_path = REPORT_DIR / "eda_monthly_trends.csv"
monthly_df.to_csv(monthly_path, index=False)

# Aggregate all four years by calendar month.
# Use weighted rates, not an unweighted average of percentages.
seasonal_df = (
    monthly_df.groupby("Month", as_index=False)
    .agg({
        "Total_Flights": "sum",
        "Delayed_Flights": "sum",
        "Mean_Arrival_Delay": "mean",
        "Median_Arrival_Delay": "mean",
        "P90_Arrival_Delay": "mean"
    })
)

seasonal_df["Delay_Percentage"] = (
    seasonal_df["Delayed_Flights"] /
    seasonal_df["Total_Flights"] * 100
).round(2)

seasonal_df["Mean_Arrival_Delay"] = (
    seasonal_df["Mean_Arrival_Delay"].round(2)
)

seasonal_df["Median_Arrival_Delay"] = (
    seasonal_df["Median_Arrival_Delay"].round(2)
)

seasonal_df["P90_Arrival_Delay"] = (
    seasonal_df["P90_Arrival_Delay"].round(2)
)

seasonal_path = REPORT_DIR / "eda_seasonal_trends.csv"
seasonal_df.to_csv(seasonal_path, index=False)

print("\n" + "=" * 65)
print("SEASONAL SUMMARY (2022-2025)")
print("=" * 65)

print(seasonal_df.to_string(index=False))

print("\nReports saved:")
print(monthly_path)
print(seasonal_path)

print("\nMonthly and seasonal trend analysis completed.")

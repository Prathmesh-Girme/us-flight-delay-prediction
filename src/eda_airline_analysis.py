
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError("No monthly Parquet files found.")

# Accumulate compact airline-level statistics
overall_parts = []
yearly_parts = []

print("=" * 65)
print("EDA - AIRLINE-WISE DELAY ANALYSIS")
print("=" * 65)

for index, file_path in enumerate(files, start=1):

    df = pd.read_parquet(
        file_path,
        columns=["Reporting_Airline", "ArrDel15", "ArrDelay"]
    )

    df["ArrDelay"] = pd.to_numeric(
        df["ArrDelay"], errors="coerce"
    )

    df = df.dropna(
        subset=["Reporting_Airline", "ArrDelay", "ArrDel15"]
    )

    # Verify classification/regression target consistency
    mismatch = (
        (df["ArrDel15"] == 1) != (df["ArrDelay"] >= 15)
    ).sum()

    if mismatch:
        raise ValueError(
            f"Target mismatch in {file_path.name}: {mismatch}"
        )

    year = int(file_path.stem.split("_")[0])

    df["Year"] = year

    grouped = (
        df.groupby("Reporting_Airline", observed=True)
        .agg(
            Total_Flights=("ArrDelay", "size"),
            Delayed_Flights=("ArrDel15", "sum"),
            Delay_Sum=("ArrDelay", "sum"),
            Maximum_Delay=("ArrDelay", "max")
        )
        .reset_index()
    )

    grouped["Year"] = year
    overall_parts.append(grouped)

    yearly_parts.append(grouped.copy())

    print(
        f"[{index:02d}/{len(files)}] {file_path.name} "
        f"| Airlines found: {len(grouped)}"
    )

# --------------------------------------------------
# OVERALL AIRLINE SUMMARY
# --------------------------------------------------
all_data = pd.concat(overall_parts, ignore_index=True)

overall = (
    all_data.groupby("Reporting_Airline", as_index=False)
    .agg({
        "Total_Flights": "sum",
        "Delayed_Flights": "sum",
        "Delay_Sum": "sum",
        "Maximum_Delay": "max"
    })
)

overall["Delay_Percentage"] = (
    overall["Delayed_Flights"] /
    overall["Total_Flights"] * 100
).round(2)

overall["Mean_Arrival_Delay"] = (
    overall["Delay_Sum"] /
    overall["Total_Flights"]
).round(2)

overall = overall.drop(columns=["Delay_Sum"])

overall = overall.sort_values(
    "Delay_Percentage", ascending=False
)

overall_path = REPORT_DIR / "eda_airline_summary.csv"
overall.to_csv(overall_path, index=False)

# --------------------------------------------------
# YEARLY AIRLINE SUMMARY
# --------------------------------------------------
yearly_data = pd.concat(yearly_parts, ignore_index=True)

yearly = (
    yearly_data.groupby(
        ["Year", "Reporting_Airline"],
        as_index=False
    )
    .agg({
        "Total_Flights": "sum",
        "Delayed_Flights": "sum",
        "Delay_Sum": "sum",
        "Maximum_Delay": "max"
    })
)

yearly["Delay_Percentage"] = (
    yearly["Delayed_Flights"] /
    yearly["Total_Flights"] * 100
).round(2)

yearly["Mean_Arrival_Delay"] = (
    yearly["Delay_Sum"] /
    yearly["Total_Flights"]
).round(2)

yearly = yearly.drop(columns=["Delay_Sum"])

yearly_path = REPORT_DIR / "eda_airline_yearly_summary.csv"
yearly.to_csv(yearly_path, index=False)

# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------
print("\n" + "=" * 65)
print("OVERALL AIRLINE PERFORMANCE")
print("=" * 65)

print(overall.to_string(index=False))

# Avoid ranking airlines with very small sample sizes
MIN_FLIGHTS = 50000

eligible = overall[
    overall["Total_Flights"] >= MIN_FLIGHTS
].copy()

print("\n" + "=" * 65)
print(f"HIGHEST DELAY RATES (MINIMUM {MIN_FLIGHTS:,} FLIGHTS)")
print("=" * 65)

print(
    eligible.sort_values(
        "Delay_Percentage", ascending=False
    ).head(10).to_string(index=False)
)

print("\n" + "=" * 65)
print(f"LOWEST DELAY RATES (MINIMUM {MIN_FLIGHTS:,} FLIGHTS)")
print("=" * 65)

print(
    eligible.sort_values(
        "Delay_Percentage", ascending=True
    ).head(10).to_string(index=False)
)

print("\n" + "=" * 65)
print("YEARLY AIRLINE SUMMARY")
print("=" * 65)

print(yearly.to_string(index=False))

print("\nReports saved:")
print(overall_path)
print(yearly_path)

print("\nAirline analysis completed.")

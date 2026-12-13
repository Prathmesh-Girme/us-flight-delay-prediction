
from pathlib import Path
import pandas as pd

# ============================================================
# TIME-BASED FLIGHT DELAY ANALYSIS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed" / "monthly"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    "Year",
    "Month",
    "DayOfWeek",
    "CRSDepTime",
    "DepDel15",
]

print("=" * 65)
print("TIME-BASED FLIGHT DELAY ANALYSIS")
print("=" * 65)

files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError(f"No Parquet files found in {DATA_DIR}")

print(f"Monthly files found: {len(files)}")

hourly_results = []
weekday_results = []

for file_number, file_path in enumerate(files, start=1):
    print(f"[{file_number}/{len(files)}] Processing {file_path.name}")

    df = pd.read_parquet(file_path, columns=COLUMNS)

    # Validate scheduled departure time.
    # CRSDepTime is stored as HHMM, e.g. 1430 = 14:30.
    time_values = pd.to_numeric(
        df["CRSDepTime"],
        errors="coerce"
    )

    valid_time = (
        time_values.notna()
        & time_values.between(0, 2359)
        & ((time_values % 100) < 60)
    )

    # Extract scheduled departure hour.
    df["Scheduled_Departure_Hour"] = pd.NA

    df.loc[valid_time, "Scheduled_Departure_Hour"] = (
        time_values.loc[valid_time] // 100
    ).astype("int8")

    df["Scheduled_Departure_Hour"] = (
        df["Scheduled_Departure_Hour"].astype("Int8")
    )

    # Validate weekday values.
    valid_weekday = df["DayOfWeek"].between(1, 7)

    # Validate target labels.
    if not df["DepDel15"].dropna().isin([0, 1]).all():
        raise ValueError(
            f"Unexpected DepDel15 values in {file_path.name}"
        )

    # --------------------------------------------------------
    # HOURLY ANALYSIS
    # --------------------------------------------------------

    hourly = (
        df[df["Scheduled_Departure_Hour"].notna()]
        .groupby(
            ["Year", "Scheduled_Departure_Hour"],
            observed=True
        )
        .agg(
            Total_Flights=("DepDel15", "count"),
            Delayed_Flights=("DepDel15", "sum"),
        )
        .reset_index()
    )

    hourly_results.append(hourly)

    # --------------------------------------------------------
    # DAY-OF-WEEK ANALYSIS
    # --------------------------------------------------------

    weekday = (
        df[valid_weekday]
        .groupby(
            ["Year", "DayOfWeek"],
            observed=True
        )
        .agg(
            Total_Flights=("DepDel15", "count"),
            Delayed_Flights=("DepDel15", "sum"),
        )
        .reset_index()
    )

    weekday_results.append(weekday)

    del df, hourly, weekday

# ============================================================
# COMBINE MONTHLY RESULTS
# ============================================================

print("\nCombining time-based statistics...")

hourly_all = pd.concat(hourly_results, ignore_index=True)
weekday_all = pd.concat(weekday_results, ignore_index=True)

# Overall hourly statistics.
hourly_overall = (
    hourly_all.groupby("Scheduled_Departure_Hour")
    .agg(
        Total_Flights=("Total_Flights", "sum"),
        Delayed_Flights=("Delayed_Flights", "sum"),
    )
    .reset_index()
)

hourly_yearly = (
    hourly_all.groupby(
        ["Year", "Scheduled_Departure_Hour"]
    )
    .agg(
        Total_Flights=("Total_Flights", "sum"),
        Delayed_Flights=("Delayed_Flights", "sum"),
    )
    .reset_index()
)

# Overall weekday statistics.
weekday_overall = (
    weekday_all.groupby("DayOfWeek")
    .agg(
        Total_Flights=("Total_Flights", "sum"),
        Delayed_Flights=("Delayed_Flights", "sum"),
    )
    .reset_index()
)

weekday_yearly = (
    weekday_all.groupby(["Year", "DayOfWeek"])
    .agg(
        Total_Flights=("Total_Flights", "sum"),
        Delayed_Flights=("Delayed_Flights", "sum"),
    )
    .reset_index()
)

# ============================================================
# CALCULATE DELAY PERCENTAGES
# ============================================================

def add_percentage(data):
    data["Delay_Percentage"] = (
        data["Delayed_Flights"]
        / data["Total_Flights"].replace(0, pd.NA)
        * 100
    )
    return data


hourly_overall = add_percentage(hourly_overall)
hourly_yearly = add_percentage(hourly_yearly)

weekday_overall = add_percentage(weekday_overall)
weekday_yearly = add_percentage(weekday_yearly)

# ============================================================
# ADD READABLE LABELS
# ============================================================

weekday_names = {
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
    7: "Sunday",
}

weekday_overall["Day_Name"] = (
    weekday_overall["DayOfWeek"].map(weekday_names)
)

weekday_yearly["Day_Name"] = (
    weekday_yearly["DayOfWeek"].map(weekday_names)
)

# Monday-Friday = Weekday; Saturday-Sunday = Weekend.
weekday_overall["Day_Type"] = (
    weekday_overall["DayOfWeek"]
    .map(lambda day: "Weekend" if day in [6, 7] else "Weekday")
)

weekday_yearly["Day_Type"] = (
    weekday_yearly["DayOfWeek"]
    .map(lambda day: "Weekend" if day in [6, 7] else "Weekday")
)

# ============================================================
# WEEKDAY VS WEEKEND ANALYSIS
# ============================================================

weekend_overall = (
    weekday_overall.groupby("Day_Type")
    .agg(
        Total_Flights=("Total_Flights", "sum"),
        Delayed_Flights=("Delayed_Flights", "sum"),
    )
    .reset_index()
)

weekend_yearly = (
    weekday_yearly.groupby(["Year", "Day_Type"])
    .agg(
        Total_Flights=("Total_Flights", "sum"),
        Delayed_Flights=("Delayed_Flights", "sum"),
    )
    .reset_index()
)

weekend_overall = add_percentage(weekend_overall)
weekend_yearly = add_percentage(weekend_yearly)

# ============================================================
# SAVE REPORTS
# ============================================================

reports = {
    "eda_hourly_delay_analysis.csv": hourly_overall,
    "eda_hourly_delay_yearly.csv": hourly_yearly,
    "eda_weekday_delay_analysis.csv": weekday_overall,
    "eda_weekday_delay_yearly.csv": weekday_yearly,
    "eda_weekend_vs_weekday.csv": weekend_overall,
    "eda_weekend_vs_weekday_yearly.csv": weekend_yearly,
}

for filename, data in reports.items():
    data.to_csv(REPORT_DIR / filename, index=False)

# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)
print("OVERALL HOURLY DEPARTURE DELAY ANALYSIS")
print("=" * 65)

print(
    hourly_overall.sort_values("Scheduled_Departure_Hour")
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\n" + "=" * 65)
print("DAY-OF-WEEK DEPARTURE DELAY ANALYSIS")
print("=" * 65)

print(
    weekday_overall.sort_values("DayOfWeek")
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\n" + "=" * 65)
print("WEEKDAY VS WEEKEND")
print("=" * 65)

print(
    weekend_overall.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\n" + "=" * 65)
print("YEARLY WEEKDAY VS WEEKEND")
print("=" * 65)

print(
    weekend_yearly.sort_values(
        ["Year", "Day_Type"]
    ).to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\n" + "=" * 65)
print("REPORTS SAVED")
print("=" * 65)

for filename in reports:
    print(f"reports/{filename}")

print("\nTime-based analysis completed successfully.")

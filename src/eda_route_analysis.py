
from pathlib import Path
import pandas as pd

# ============================================================
# ROUTE-WISE DELAY ANALYSIS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed" / "monthly"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_COLUMNS = [
    "Year",
    "Origin",
    "Dest",
    "DepDel15",
    "DepDelay",
    "ArrDel15",
    "ArrDelay",
]

MIN_ROUTE_FLIGHTS = 5000

print("=" * 65)
print("ROUTE-WISE DELAY ANALYSIS")
print("=" * 65)

files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError(f"No Parquet files found in {DATA_DIR}")

print(f"Monthly files found: {len(files)}")

monthly_results = []

for file_number, file_path in enumerate(files, start=1):
    print(f"[{file_number}/{len(files)}] Processing {file_path.name}")

    df = pd.read_parquet(
        file_path,
        columns=CHUNK_COLUMNS
    )

    # Validate departure target consistency where delay is available.
    valid_dep = df["DepDelay"].notna() & df["DepDel15"].notna()

    expected_dep = (df.loc[valid_dep, "DepDelay"] >= 15).astype("int8")

    if not (
        expected_dep.to_numpy()
        == df.loc[valid_dep, "DepDel15"].to_numpy()
    ).all():
        raise ValueError(
            f"Departure target mismatch found in {file_path.name}"
        )

    # Validate arrival target consistency.
    valid_arr = df["ArrDelay"].notna() & df["ArrDel15"].notna()

    expected_arr = (df.loc[valid_arr, "ArrDelay"] >= 15).astype("int8")

    if not (
        expected_arr.to_numpy()
        == df.loc[valid_arr, "ArrDel15"].to_numpy()
    ).all():
        raise ValueError(
            f"Arrival target mismatch found in {file_path.name}"
        )

    # Group each direction separately.
    grouped = (
        df.groupby(["Year", "Origin", "Dest"], observed=True)
        .agg(
            Total_Flights=("Origin", "size"),

            Dep_Target_Observations=("DepDel15", "count"),
            Dep_Delayed_Flights=("DepDel15", "sum"),
            Dep_Delay_Observations=("DepDelay", "count"),
            Dep_Delay_Minutes_Sum=("DepDelay", "sum"),
            Max_Departure_Delay=("DepDelay", "max"),

            Arr_Target_Observations=("ArrDel15", "count"),
            Arr_Delayed_Flights=("ArrDel15", "sum"),
            Arr_Delay_Observations=("ArrDelay", "count"),
            Arr_Delay_Minutes_Sum=("ArrDelay", "sum"),
            Max_Arrival_Delay=("ArrDelay", "max"),
        )
        .reset_index()
    )

    monthly_results.append(grouped)

    del df, grouped

# ============================================================
# COMBINE MONTHLY RESULTS
# ============================================================

print("\nCombining monthly route statistics...")

all_data = pd.concat(monthly_results, ignore_index=True)

# Overall route statistics: combine all years.
overall = (
    all_data.groupby(["Origin", "Dest"], observed=True)
    .agg(
        Total_Flights=("Total_Flights", "sum"),

        Dep_Target_Observations=("Dep_Target_Observations", "sum"),
        Dep_Delayed_Flights=("Dep_Delayed_Flights", "sum"),
        Dep_Delay_Observations=("Dep_Delay_Observations", "sum"),
        Dep_Delay_Minutes_Sum=("Dep_Delay_Minutes_Sum", "sum"),
        Max_Departure_Delay=("Max_Departure_Delay", "max"),

        Arr_Target_Observations=("Arr_Target_Observations", "sum"),
        Arr_Delayed_Flights=("Arr_Delayed_Flights", "sum"),
        Arr_Delay_Observations=("Arr_Delay_Observations", "sum"),
        Arr_Delay_Minutes_Sum=("Arr_Delay_Minutes_Sum", "sum"),
        Max_Arrival_Delay=("Max_Arrival_Delay", "max"),
    )
    .reset_index()
)

# Yearly route statistics.
yearly = (
    all_data.groupby(["Year", "Origin", "Dest"], observed=True)
    .agg(
        Total_Flights=("Total_Flights", "sum"),

        Dep_Target_Observations=("Dep_Target_Observations", "sum"),
        Dep_Delayed_Flights=("Dep_Delayed_Flights", "sum"),
        Dep_Delay_Observations=("Dep_Delay_Observations", "sum"),
        Dep_Delay_Minutes_Sum=("Dep_Delay_Minutes_Sum", "sum"),
        Max_Departure_Delay=("Max_Departure_Delay", "max"),

        Arr_Target_Observations=("Arr_Target_Observations", "sum"),
        Arr_Delayed_Flights=("Arr_Delayed_Flights", "sum"),
        Arr_Delay_Observations=("Arr_Delay_Observations", "sum"),
        Arr_Delay_Minutes_Sum=("Arr_Delay_Minutes_Sum", "sum"),
        Max_Arrival_Delay=("Max_Arrival_Delay", "max"),
    )
    .reset_index()
)

# ============================================================
# CALCULATE FINAL METRICS
# ============================================================

def add_delay_metrics(data):
    data["Departure_Delay_Percentage"] = (
        data["Dep_Delayed_Flights"]
        / data["Dep_Target_Observations"].replace(0, pd.NA)
        * 100
    )

    data["Arrival_Delay_Percentage"] = (
        data["Arr_Delayed_Flights"]
        / data["Arr_Target_Observations"].replace(0, pd.NA)
        * 100
    )

    data["Mean_Departure_Delay"] = (
        data["Dep_Delay_Minutes_Sum"]
        / data["Dep_Delay_Observations"].replace(0, pd.NA)
    )

    data["Mean_Arrival_Delay"] = (
        data["Arr_Delay_Minutes_Sum"]
        / data["Arr_Delay_Observations"].replace(0, pd.NA)
    )

    data["Route"] = data["Origin"] + " -> " + data["Dest"]

    return data


overall = add_delay_metrics(overall)
yearly = add_delay_metrics(yearly)

# ============================================================
# SAVE REPORTS
# ============================================================

overall.to_csv(
    REPORT_DIR / "eda_route_summary.csv",
    index=False
)

yearly.to_csv(
    REPORT_DIR / "eda_route_yearly_summary.csv",
    index=False
)

# ============================================================
# DISPLAY IMPORTANT RESULTS
# ============================================================

eligible = overall[
    overall["Total_Flights"] >= MIN_ROUTE_FLIGHTS
].copy()

print("\n" + "=" * 65)
print("OVERALL ROUTE ANALYSIS")
print("=" * 65)

print(f"Unique routes found: {len(overall):,}")
print(
    f"Routes with at least {MIN_ROUTE_FLIGHTS:,} flights: "
    f"{len(eligible):,}"
)

def show_ranking(data, metric, heading, ascending=False):
    print(f"\n{heading}")

    result = data.sort_values(
        metric,
        ascending=ascending
    ).head(10)

    columns = [
        "Route",
        "Total_Flights",
        metric,
        "Mean_Departure_Delay",
        "Mean_Arrival_Delay",
    ]

    print(
        result[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )


show_ranking(
    eligible,
    "Departure_Delay_Percentage",
    "TOP 10 ROUTES BY DEPARTURE DELAY %",
)

show_ranking(
    eligible,
    "Departure_Delay_Percentage",
    "BOTTOM 10 ROUTES BY DEPARTURE DELAY %",
    ascending=True
)

show_ranking(
    eligible,
    "Arrival_Delay_Percentage",
    "TOP 10 ROUTES BY ARRIVAL DELAY %",
)

show_ranking(
    eligible,
    "Arrival_Delay_Percentage",
    "BOTTOM 10 ROUTES BY ARRIVAL DELAY %",
    ascending=True
)

print("\n" + "=" * 65)
print("REPORTS SAVED")
print("=" * 65)
print("reports/eda_route_summary.csv")
print("reports/eda_route_yearly_summary.csv")
print("\nRoute-wise analysis completed successfully.")

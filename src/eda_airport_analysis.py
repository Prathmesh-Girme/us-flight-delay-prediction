
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/monthly")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

MIN_FLIGHTS = 10000

print("=" * 70)
print("EDA - ORIGIN AND DESTINATION AIRPORT ANALYSIS")
print("=" * 70)

origin_parts = []
destination_parts = []

files = sorted(DATA_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError("No monthly Parquet files found.")


for index, file in enumerate(files, start=1):

    df = pd.read_parquet(
        file,
        columns=[
            "Origin",
            "Dest",
            "DepDel15",
            "DepDelay",
            "ArrDel15",
            "ArrDelay"
        ]
    )

    # Validate classification targets
    dep_valid = df["DepDelay"].notna()
    arr_valid = df["ArrDelay"].notna()

    dep_check = (
        df.loc[dep_valid, "DepDel15"]
        == (df.loc[dep_valid, "DepDelay"] >= 15)
    ).all()

    arr_check = (
        df.loc[arr_valid, "ArrDel15"]
        == (df.loc[arr_valid, "ArrDelay"] >= 15)
    ).all()

    if not dep_check or not arr_check:
        raise ValueError(
            f"Delay target mismatch found in {file.name}"
        )

    year = int(file.name[:4])

    # -----------------------------------------
    # ORIGIN AIRPORT: DEPARTURE PERFORMANCE
    # -----------------------------------------

    origin = (
        df.groupby("Origin", observed=True)
        .agg(
            Total_Flights=("DepDel15", "size"),
            Delayed_Flights=("DepDel15", "sum"),
            Delay_Minutes_Sum=("DepDelay", "sum"),
            Delay_Observations=("DepDelay", "count"),
            Maximum_Delay=("DepDelay", "max")
        )
        .reset_index()
        .rename(columns={"Origin": "Airport"})
    )

    origin["Year"] = year
    origin_parts.append(origin)

    # -----------------------------------------
    # DESTINATION AIRPORT: ARRIVAL PERFORMANCE
    # -----------------------------------------

    destination = (
        df.groupby("Dest", observed=True)
        .agg(
            Total_Flights=("ArrDel15", "size"),
            Delayed_Flights=("ArrDel15", "sum"),
            Delay_Minutes_Sum=("ArrDelay", "sum"),
            Delay_Observations=("ArrDelay", "count"),
            Maximum_Delay=("ArrDelay", "max")
        )
        .reset_index()
        .rename(columns={"Dest": "Airport"})
    )

    destination["Year"] = year
    destination_parts.append(destination)

    print(
        f"[{index:02d}/{len(files)}] {file.name} | "
        f"Origin airports: {origin['Airport'].nunique()} | "
        f"Destination airports: {destination['Airport'].nunique()}"
    )


# -----------------------------------------
# COMBINE MONTHLY AIRPORT STATISTICS
# -----------------------------------------

def combine_airport_data(parts):

    combined = pd.concat(parts, ignore_index=True)

    # Overall airport statistics
    summary = (
        combined.groupby("Airport", observed=True)
        .agg(
            Total_Flights=("Total_Flights", "sum"),
            Delayed_Flights=("Delayed_Flights", "sum"),
            Delay_Minutes_Sum=("Delay_Minutes_Sum", "sum"),
            Delay_Observations=("Delay_Observations", "sum"),
            Maximum_Delay=("Maximum_Delay", "max")
        )
        .reset_index()
    )

    summary["Delay_Percentage"] = (
        summary["Delayed_Flights"]
        / summary["Total_Flights"] * 100
    )

    summary["Mean_Delay"] = (
        summary["Delay_Minutes_Sum"]
        / summary["Delay_Observations"]
    )

    summary = summary[
        [
            "Airport",
            "Total_Flights",
            "Delayed_Flights",
            "Delay_Percentage",
            "Mean_Delay",
            "Maximum_Delay"
        ]
    ]

    summary = summary.sort_values(
        "Delay_Percentage",
        ascending=False
    )

    # Year-wise airport statistics
    yearly = (
        combined.groupby(
            ["Year", "Airport"],
            observed=True
        )
        .agg(
            Total_Flights=("Total_Flights", "sum"),
            Delayed_Flights=("Delayed_Flights", "sum"),
            Delay_Minutes_Sum=("Delay_Minutes_Sum", "sum"),
            Delay_Observations=("Delay_Observations", "sum"),
            Maximum_Delay=("Maximum_Delay", "max")
        )
        .reset_index()
    )

    yearly["Delay_Percentage"] = (
        yearly["Delayed_Flights"]
        / yearly["Total_Flights"] * 100
    )

    yearly["Mean_Delay"] = (
        yearly["Delay_Minutes_Sum"]
        / yearly["Delay_Observations"]
    )

    yearly = yearly[
        [
            "Year",
            "Airport",
            "Total_Flights",
            "Delayed_Flights",
            "Delay_Percentage",
            "Mean_Delay",
            "Maximum_Delay"
        ]
    ]

    yearly = yearly.sort_values(
        ["Year", "Delay_Percentage"],
        ascending=[True, False]
    )

    return summary, yearly


# -----------------------------------------
# GENERATE ORIGIN AND DESTINATION REPORTS
# -----------------------------------------

origin_summary, origin_yearly = combine_airport_data(
    origin_parts
)

destination_summary, destination_yearly = combine_airport_data(
    destination_parts
)


# -----------------------------------------
# SAVE REPORTS
# -----------------------------------------

origin_summary.to_csv(
    REPORT_DIR / "eda_origin_airport_summary.csv",
    index=False
)

origin_yearly.to_csv(
    REPORT_DIR / "eda_origin_airport_yearly_summary.csv",
    index=False
)

destination_summary.to_csv(
    REPORT_DIR / "eda_destination_airport_summary.csv",
    index=False
)

destination_yearly.to_csv(
    REPORT_DIR / "eda_destination_airport_yearly_summary.csv",
    index=False
)


# -----------------------------------------
# DISPLAY TOP AND BOTTOM AIRPORTS
# -----------------------------------------

def display_rankings(title, data):

    eligible = data[
        data["Total_Flights"] >= MIN_FLIGHTS
    ]

    columns = [
        "Airport",
        "Total_Flights",
        "Delayed_Flights",
        "Delay_Percentage",
        "Mean_Delay",
        "Maximum_Delay"
    ]

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print("\nHIGHEST DELAY RATES")

    print(
        eligible.sort_values(
            "Delay_Percentage",
            ascending=False
        ).head(10)[columns].to_string(index=False)
    )

    print("\nLOWEST DELAY RATES")

    print(
        eligible.sort_values(
            "Delay_Percentage",
            ascending=True
        ).head(10)[columns].to_string(index=False)
    )

    print(
        f"\nAirports meeting minimum "
        f"{MIN_FLIGHTS:,} flights: {len(eligible)}"
    )


display_rankings(
    "ORIGIN AIRPORT - DEPARTURE DELAYS",
    origin_summary
)

display_rankings(
    "DESTINATION AIRPORT - ARRIVAL DELAYS",
    destination_summary
)


# -----------------------------------------
# COMPLETION
# -----------------------------------------

print("\nReports saved:")
print(REPORT_DIR / "eda_origin_airport_summary.csv")
print(REPORT_DIR / "eda_origin_airport_yearly_summary.csv")
print(REPORT_DIR / "eda_destination_airport_summary.csv")
print(REPORT_DIR / "eda_destination_airport_yearly_summary.csv")

print("\nAirport analysis completed successfully.")

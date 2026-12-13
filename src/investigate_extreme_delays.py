
from pathlib import Path

import pandas as pd


# ============================================================
# EXTREME FLIGHT DELAY INVESTIGATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "reports" / "anomaly_records.csv"
SUMMARY_FILE = PROJECT_DIR / "reports" / "extreme_delay_summary.csv"
SAMPLE_FILE = PROJECT_DIR / "reports" / "extreme_delay_sample.csv"

THRESHOLD = 1000
RANDOM_STATE = 42
RANDOM_SAMPLE_PER_YEAR = 5
TOP_RECORDS = 10


def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def find_year(df):
    """Find or derive the flight year."""

    if "Year" in df.columns:
        year = pd.to_numeric(df["Year"], errors="coerce")

        if year.notna().any():
            return year

    if "FlightDate" in df.columns:
        dates = pd.to_datetime(
            df["FlightDate"], errors="coerce"
        )
        return dates.dt.year

    raise ValueError(
        "Cannot identify flight year. "
        "Expected a Year or FlightDate column."
    )


def delay_statistics(df, group_name, group_value):
    """Calculate descriptive statistics for both delay columns."""

    rows = []

    for column in ["DepDelay", "ArrDelay"]:

        values = pd.to_numeric(
            df[column], errors="coerce"
        ).dropna()

        if values.empty:
            continue

        rows.append({
            "Section": group_name,
            "Group": str(group_value),
            "Metric": column,
            "Records": len(values),
            "Mean": round(values.mean(), 2),
            "Median": round(values.median(), 2),
            "Minimum": round(values.min(), 2),
            "Maximum": round(values.max(), 2),
            "P95": round(values.quantile(0.95), 2)
        })

    return rows


def main():

    print_header("EXTREME FLIGHT DELAY INVESTIGATION")

    # --------------------------------------------------------
    # 1. Check input file
    # --------------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    print(f"Input file: {INPUT_FILE}")

    df = pd.read_csv(
        INPUT_FILE,
        low_memory=False
    )

    print(f"Records loaded: {len(df):,}")

    required_columns = [
        "DepDelay",
        "ArrDelay",
        "Reporting_Airline"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # --------------------------------------------------------
    # 2. Prepare analysis columns
    # --------------------------------------------------------

    df["DepDelay"] = pd.to_numeric(
        df["DepDelay"], errors="coerce"
    )

    df["ArrDelay"] = pd.to_numeric(
        df["ArrDelay"], errors="coerce"
    )

    df["_Year"] = find_year(df)

    df["_DepExtreme"] = df["DepDelay"] > THRESHOLD
    df["_ArrExtreme"] = df["ArrDelay"] > THRESHOLD

    # --------------------------------------------------------
    # 3. Identify extreme delay categories
    # --------------------------------------------------------

    both = df["_DepExtreme"] & df["_ArrExtreme"]

    dep_only = df["_DepExtreme"] & ~df["_ArrExtreme"]

    arr_only = ~df["_DepExtreme"] & df["_ArrExtreme"]

    extreme = df["_DepExtreme"] | df["_ArrExtreme"]

    print_header("EXTREME DELAY CATEGORY COUNTS")

    category_counts = {
        "Both_Dep_and_Arr": int(both.sum()),
        "Dep_Only": int(dep_only.sum()),
        "Arr_Only": int(arr_only.sum()),
        "Total_Unique_Extreme_Records": int(extreme.sum())
    }

    for category, count in category_counts.items():
        print(f"{category:<40} {count:>10,}")

    # --------------------------------------------------------
    # 4. Generate overall statistics
    # --------------------------------------------------------

    summary_rows = []

    summary_rows.extend(
        delay_statistics(
            df.loc[extreme],
            "Overall",
            "All_Extreme_Records"
        )
    )

    # --------------------------------------------------------
    # 5. Generate year-wise statistics
    # --------------------------------------------------------

    print_header("YEAR-WISE EXTREME DELAY STATISTICS")

    for year, group in df.loc[extreme].groupby("_Year"):

        print(f"Year {year}: {len(group):,} records")

        summary_rows.extend(
            delay_statistics(
                group,
                "Year",
                year
            )
        )

    # --------------------------------------------------------
    # 6. Generate airline-wise statistics
    # --------------------------------------------------------

    print_header("AIRLINE-WISE EXTREME DELAY STATISTICS")

    airline_groups = df.loc[extreme].groupby(
        "Reporting_Airline"
    )

    for airline, group in airline_groups:

        print(
            f"{str(airline):<15} "
            f"{len(group):>10,} records"
        )

        summary_rows.extend(
            delay_statistics(
                group,
                "Airline",
                airline
            )
        )

    # --------------------------------------------------------
    # 7. Add category counts to summary report
    # --------------------------------------------------------

    for category, count in category_counts.items():

        summary_rows.append({
            "Section": "Category_Count",
            "Group": category,
            "Metric": "Record_Count",
            "Records": count,
            "Mean": None,
            "Median": None,
            "Minimum": None,
            "Maximum": None,
            "P95": None
        })

    summary_df = pd.DataFrame(summary_rows)

    SUMMARY_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False
    )

    print(f"\nSummary saved: {SUMMARY_FILE}")

    # --------------------------------------------------------
    # 8. Select representative extreme-delay records
    # --------------------------------------------------------

    extreme_df = df.loc[extreme].copy()

    selected_parts = []

    # Ten largest departure delays
    top_dep = extreme_df.nlargest(
        TOP_RECORDS, "DepDelay"
    ).copy()

    top_dep["Sample_Reason"] = "Top_10_DepDelay"

    selected_parts.append(top_dep)

    # Ten largest arrival delays
    top_arr = extreme_df.nlargest(
        TOP_RECORDS, "ArrDelay"
    ).copy()

    top_arr["Sample_Reason"] = "Top_10_ArrDelay"

    selected_parts.append(top_arr)

    # Five random records per year
    for year, group in extreme_df.groupby("_Year"):

        sample_count = min(
            RANDOM_SAMPLE_PER_YEAR,
            len(group)
        )

        random_sample = group.sample(
            n=sample_count,
            random_state=RANDOM_STATE
        ).copy()

        random_sample["Sample_Reason"] = (
            f"Random_Sample_{year}"
        )

        selected_parts.append(random_sample)

    samples = pd.concat(
        selected_parts,
        ignore_index=True
    )

    # --------------------------------------------------------
    # 9. Remove duplicate selections
    # --------------------------------------------------------

    # Prefer a flight-identification key when available.
    candidate_keys = [
        "FlightDate",
        "Reporting_Airline",
        "Flight_Number_Reporting_Airline",
        "Origin",
        "Dest",
        "CRSDepTime"
    ]

    key_columns = [
        col for col in candidate_keys
        if col in samples.columns
    ]

    if key_columns:

        samples["_DedupKey"] = (
            samples[key_columns]
            .astype("string")
            .fillna("<NA>")
            .agg("|".join, axis=1)
        )

    else:

        # Fallback: identify exact duplicate rows.
        original_columns = list(df.columns)

        samples["_DedupKey"] = pd.util.hash_pandas_object(
            samples[original_columns].astype("string"),
            index=False
        ).astype("string")

    # Preserve every reason a flight was selected.
    samples["Sample_Reason"] = (
        samples.groupby("_DedupKey")["Sample_Reason"]
        .transform(
            lambda values: "; ".join(
                sorted(set(values))
            )
        )
    )

    samples = samples.drop_duplicates(
        subset="_DedupKey"
    ).copy()

    samples.drop(
        columns=["_DedupKey"],
        inplace=True
    )

    # Remove internal analysis columns.
    samples.drop(
        columns=[
            "_Year",
            "_DepExtreme",
            "_ArrExtreme"
        ],
        inplace=True,
        errors="ignore"
    )

    # --------------------------------------------------------
    # 10. Save sample report
    # --------------------------------------------------------

    samples.to_csv(
        SAMPLE_FILE,
        index=False
    )

    print_header("SAMPLE REPORT")

    print(f"Unique sample records: {len(samples)}")
    print(f"Expected maximum: 40")

    print("\nSample distribution:")

    print(
        samples["Sample_Reason"]
        .value_counts()
        .to_string()
    )

    print(f"\nSample saved: {SAMPLE_FILE}")

    print_header("INVESTIGATION REPORT GENERATION COMPLETED")

    print("Generated files:")
    print(SUMMARY_FILE)
    print(SAMPLE_FILE)


if __name__ == "__main__":
    main()

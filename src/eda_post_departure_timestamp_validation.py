
"""
EDA 4.11 - Post-Departure Feature Availability
and Timestamp Validation

Project: US Flight Delay Prediction
Period: 2022-2024 only
Processing: One monthly Parquet file at a time
Batch size: 50,000

Original Parquet files are read-only.
"""

from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Admin\Documents\Flight-Delay-Prediction"
)

DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"

YEARS = range(2022, 2025)
BATCH_SIZE = 50_000

MAX_MISMATCH_EXAMPLES = 100

# A 12-hour or larger clock-derived departure delay
# is considered ambiguous using HHMM values alone.
MAX_UNAMBIGUOUS_DELAY_MINUTES = 720

# Taxi-out above six hours is flagged as unusual.
# It is NOT automatically removed.
UNUSUAL_TAXI_OUT_MINUTES = 360

REQUIRED_COLUMNS = [
    "CRSDepTime",
    "DepTime",
    "WheelsOff",
    "DepDelay",
    "TaxiOut",
    "DepDelayMinutes",
    "DepDel15",
]

TIME_COLUMNS = [
    "CRSDepTime",
    "DepTime",
    "WheelsOff",
]

COMPARISON_FIELDS = [
    "DepDelay",
    "TaxiOut",
    "DepDelayMinutes",
    "DepDel15",
]


# ============================================================
# 2. HHMM CONVERSION
# ============================================================

def parse_hhmm(values):
    """
    Convert HHMM clock values into minutes after midnight.

    Valid examples:
        0000 -> 0
        0545 -> 345
        1340 -> 820
        2359 -> 1439
        2400 -> 0 (midnight convention)

    Invalid examples:
        1260
        2460
        -100
        9999
        12.5

    Returns:
        minutes: integer array, -1 for invalid/missing
        missing: Boolean array
        invalid: Boolean array
    """

    series = pd.Series(values)

    numeric = pd.to_numeric(
        series, errors="coerce"
    ).to_numpy(dtype=float)

    missing = (
        series.isna().to_numpy()
        | (
            series.astype("string")
            .str.strip()
            .eq("")
            .fillna(False)
            .to_numpy()
        )
    )

    finite = np.isfinite(numeric)

    integer = np.zeros(len(numeric), dtype=bool)
    integer[finite] = (
        numeric[finite] == np.floor(numeric[finite])
    )

    hhmm = np.zeros(len(numeric), dtype=np.int64)
    hhmm[finite] = numeric[finite].astype(np.int64)

    hours = hhmm // 100
    minutes_part = hhmm % 100

    valid = (
        finite
        & integer
        & (
            (
                (hours >= 0)
                & (hours <= 23)
                & (minutes_part >= 0)
                & (minutes_part <= 59)
            )
            | (hhmm == 2400)
        )
    )

    result = np.full(len(numeric), -1, dtype=np.int64)

    result[valid] = (
        hours[valid] * 60 + minutes_part[valid]
    )

    # 2400 represents midnight.
    result[valid & (hhmm == 2400)] = 0

    invalid = ~missing & ~valid

    return result, missing, invalid


# ============================================================
# 3. NUMERIC CONVERSION
# ============================================================

def numeric_array(values):

    return pd.to_numeric(
        pd.Series(values),
        errors="coerce"
    ).to_numpy(dtype=float)


# ============================================================
# 4. COMPARISON STATISTICS
# ============================================================

def empty_comparison():

    return {
        "eligible": 0,
        "exact": 0,
        "within_1_minute": 0,
        "mismatch": 0,
        "recorded_missing": 0,
    }


def compare_values(
    field,
    derived,
    recorded,
    eligible_mask,
    filename,
    row_numbers,
    comparison_stats,
    mismatch_examples,
):

    stats = comparison_stats[field]

    recorded_missing = ~np.isfinite(recorded)

    stats["recorded_missing"] += int(
        np.sum(eligible_mask & recorded_missing)
    )

    valid = (
        eligible_mask
        & np.isfinite(derived)
        & np.isfinite(recorded)
    )

    differences = np.zeros(len(derived), dtype=float)

    differences[valid] = (
        derived[valid] - recorded[valid]
    )

    exact = valid & (differences == 0)

    within_one = (
        valid
        & (np.abs(differences) <= 1)
    )

    mismatch = valid & (differences != 0)

    stats["eligible"] += int(np.sum(valid))
    stats["exact"] += int(np.sum(exact))
    stats["within_1_minute"] += int(np.sum(within_one))
    stats["mismatch"] += int(np.sum(mismatch))

    # Save a limited number of mismatch examples.
    remaining = (
        MAX_MISMATCH_EXAMPLES
        - len(mismatch_examples[field])
    )

    if remaining > 0:

        indices = np.flatnonzero(mismatch)[:remaining]

        for idx in indices:

            mismatch_examples[field].append({
                "file": filename,
                "row_number": int(row_numbers[idx]),
                "field": field,
                "derived_value": float(derived[idx]),
                "bts_recorded_value": float(recorded[idx]),
                "difference": float(differences[idx]),
            })


# ============================================================
# 5. MAIN PROCESSING
# ============================================================

def main():

    print("=" * 72)
    print("EDA 4.11 - POST-DEPARTURE TIMESTAMP VALIDATION")
    print("=" * 72)

    print("Project:", PROJECT_DIR)
    print("Data:", DATA_DIR)
    print("Period: 2022-2024")
    print("Batch size:", f"{BATCH_SIZE:,}")
    print()

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Monthly data directory not found: {DATA_DIR}"
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Explicitly construct the 36 expected files.
    files = []

    for year in YEARS:

        for month in range(1, 13):

            path = DATA_DIR / (
                f"{year}_{month:02d}.parquet"
            )

            if not path.exists():
                raise FileNotFoundError(
                    f"Expected monthly file missing: {path}"
                )

            files.append(path)

    if len(files) != 36:
        raise RuntimeError(
            f"Expected 36 files, found {len(files)}"
        )

    print("Monthly files found:", len(files))
    print()

    total_rows = 0

    monthly_results = []

    comparison_stats = {
        field: empty_comparison()
        for field in COMPARISON_FIELDS
    }

    mismatch_examples = {
        field: []
        for field in COMPARISON_FIELDS
    }

    overall_quality = {
        "depdelay_clock_ambiguous": 0,
        "recorded_depdelay_over_12h": 0,
        "taxiout_recorded_over_12h": 0,
        "unusual_derived_taxiout": 0,
        "negative_derived_taxiout": 0,
    }

    # --------------------------------------------------------
    # Process one monthly file at a time.
    # --------------------------------------------------------

    for file_number, file_path in enumerate(files, start=1):

        filename = file_path.name

        print("-" * 72)
        print(
            f"[{file_number}/36] Processing {filename}"
        )

        parquet_file = pq.ParquetFile(file_path)

        available_columns = parquet_file.schema.names

        # Case-insensitive column lookup.
        column_lookup = {
            name.lower(): name
            for name in available_columns
        }

        missing_columns = [
            name
            for name in REQUIRED_COLUMNS
            if name.lower() not in column_lookup
        ]

        if missing_columns:

            raise ValueError(
                f"{filename} is missing required columns: "
                f"{missing_columns}"
            )

        actual_columns = [
            column_lookup[name.lower()]
            for name in REQUIRED_COLUMNS
        ]

        monthly = {
            "file": filename,
            "rows": 0,
            "missing_CRSDepTime": 0,
            "invalid_CRSDepTime": 0,
            "missing_DepTime": 0,
            "invalid_DepTime": 0,
            "missing_WheelsOff": 0,
            "invalid_WheelsOff": 0,
            "valid_departure_pairs": 0,
            "valid_taxiout_pairs": 0,
            "depdelay_clock_ambiguous": 0,
            "recorded_depdelay_over_12h": 0,
            "taxiout_recorded_over_12h": 0,
            "unusual_derived_taxiout": 0,
            "negative_derived_taxiout": 0,
        }

        for field in COMPARISON_FIELDS:

            for key in comparison_stats[field]:

                monthly[f"{field}_{key}"] = 0

        row_offset = 0

        # Read only the seven required columns.
        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=actual_columns,
        ):

            df = batch.to_pandas()

            n = len(df)

            row_numbers = (
                row_offset + np.arange(1, n + 1)
            )

            row_offset += n

            monthly["rows"] += n

            # ----------------------------------------------
            # Parse the three clock-time fields.
            # ----------------------------------------------

            scheduled, sched_missing, sched_invalid = (
                parse_hhmm(
                    df[column_lookup["crsdeptime"]]
                )
            )

            actual, actual_missing, actual_invalid = (
                parse_hhmm(
                    df[column_lookup["deptime"]]
                )
            )

            wheels_off, wheels_missing, wheels_invalid = (
                parse_hhmm(
                    df[column_lookup["wheelsoff"]]
                )
            )

            monthly["missing_CRSDepTime"] += int(
                np.sum(sched_missing)
            )

            monthly["invalid_CRSDepTime"] += int(
                np.sum(sched_invalid)
            )

            monthly["missing_DepTime"] += int(
                np.sum(actual_missing)
            )

            monthly["invalid_DepTime"] += int(
                np.sum(actual_invalid)
            )

            monthly["missing_WheelsOff"] += int(
                np.sum(wheels_missing)
            )

            monthly["invalid_WheelsOff"] += int(
                np.sum(wheels_invalid)
            )

            # ----------------------------------------------
            # Read BTS recorded values.
            # ----------------------------------------------

            bts_depdelay = numeric_array(
                df[column_lookup["depdelay"]]
            )

            bts_taxiout = numeric_array(
                df[column_lookup["taxiout"]]
            )

            bts_depdelay_minutes = numeric_array(
                df[column_lookup["depdelayminutes"]]
            )

            bts_depdel15 = numeric_array(
                df[column_lookup["depdel15"]]
            )

            # ----------------------------------------------
            # A. Independently derive DepDelay.
            # ----------------------------------------------

            valid_departure = (
                (scheduled >= 0)
                & (actual >= 0)
            )

            derived_depdelay = np.full(
                n, np.nan, dtype=float
            )

            raw_difference = (
                actual.astype(float)
                - scheduled.astype(float)
            )

            # BTS-style nearest-day clock adjustment.
            adjusted_difference = raw_difference.copy()

            adjusted_difference[
                adjusted_difference > 720
            ] -= 1440

            adjusted_difference[
                adjusted_difference < -720
            ] += 1440

            derived_depdelay[
                valid_departure
            ] = adjusted_difference[valid_departure]

            monthly["valid_departure_pairs"] += int(
                np.sum(valid_departure)
            )

            # A 12-hour or larger difference is ambiguous.
            ambiguous_delay = (
                valid_departure
                & (
                    np.abs(derived_depdelay) >= 720
                )
            )

            monthly["depdelay_clock_ambiguous"] += int(
                np.sum(ambiguous_delay)
            )

            # Also identify recorded delays whose elapsed
            # duration cannot be recovered from clock fields.
            recorded_long_delay = (
                np.isfinite(bts_depdelay)
                & (np.abs(bts_depdelay) >= 720)
            )

            monthly["recorded_depdelay_over_12h"] += int(
                np.sum(recorded_long_delay)
            )

            overall_quality[
                "depdelay_clock_ambiguous"
            ] += int(np.sum(ambiguous_delay))

            overall_quality[
                "recorded_depdelay_over_12h"
            ] += int(np.sum(recorded_long_delay))

            # Only compare when the clock difference and
            # recorded BTS delay are unambiguous.
            depdelay_eligible = (
                valid_departure
                & ~ambiguous_delay
                & np.isfinite(bts_depdelay)
                & ~recorded_long_delay
            )

            compare_values(
                "DepDelay",
                derived_depdelay,
                bts_depdelay,
                depdelay_eligible,
                filename,
                row_numbers,
                comparison_stats,
                mismatch_examples,
            )

            # ----------------------------------------------
            # B. Independently derive TaxiOut.
            # ----------------------------------------------

            valid_taxiout = (
                (actual >= 0)
                & (wheels_off >= 0)
            )

            derived_taxiout = np.full(
                n, np.nan, dtype=float
            )

            taxi_difference = (
                wheels_off.astype(float)
                - actual.astype(float)
            )

            negative_taxi = (
                valid_taxiout
                & (taxi_difference < 0)
            )

            # Midnight crossing adjustment.
            taxi_difference[
                negative_taxi
            ] += 1440

            derived_taxiout[
                valid_taxiout
            ] = taxi_difference[valid_taxiout]

            monthly["valid_taxiout_pairs"] += int(
                np.sum(valid_taxiout)
            )

            # Negative after midnight adjustment should
            # never occur, but report it if encountered.
            negative_after_adjustment = (
                valid_taxiout
                & (taxi_difference < 0)
            )

            monthly["negative_derived_taxiout"] += int(
                np.sum(negative_after_adjustment)
            )

            # Flag unusual taxi-out without deleting it.
            unusual_taxi = (
                valid_taxiout
                & (
                    derived_taxiout
                    > UNUSUAL_TAXI_OUT_MINUTES
                )
            )

            monthly["unusual_derived_taxiout"] += int(
                np.sum(unusual_taxi)
            )

            recorded_long_taxi = (
                np.isfinite(bts_taxiout)
                & (np.abs(bts_taxiout) >= 720)
            )

            monthly["taxiout_recorded_over_12h"] += int(
                np.sum(recorded_long_taxi)
            )

            overall_quality[
                "taxiout_recorded_over_12h"
            ] += int(np.sum(recorded_long_taxi))

            overall_quality[
                "unusual_derived_taxiout"
            ] += int(np.sum(unusual_taxi))

            overall_quality[
                "negative_derived_taxiout"
            ] += int(np.sum(negative_after_adjustment))

            taxi_eligible = (
                valid_taxiout
                & np.isfinite(bts_taxiout)
                & ~recorded_long_taxi
            )

            compare_values(
                "TaxiOut",
                derived_taxiout,
                bts_taxiout,
                taxi_eligible,
                filename,
                row_numbers,
                comparison_stats,
                mismatch_examples,
            )

            # ----------------------------------------------
            # C. Derive DepDelayMinutes.
            # ----------------------------------------------

            derived_depdelay_minutes = np.full(
                n, np.nan, dtype=float
            )

            derived_depdelay_minutes[
                depdelay_eligible
            ] = np.maximum(
                derived_depdelay[depdelay_eligible],
                0
            )

            compare_values(
                "DepDelayMinutes",
                derived_depdelay_minutes,
                bts_depdelay_minutes,
                depdelay_eligible,
                filename,
                row_numbers,
                comparison_stats,
                mismatch_examples,
            )

            # ----------------------------------------------
            # D. Derive DepDel15.
            # ----------------------------------------------

            derived_depdel15 = np.full(
                n, np.nan, dtype=float
            )

            derived_depdel15[
                depdelay_eligible
            ] = (
                derived_depdelay[depdelay_eligible] >= 15
            ).astype(float)

            depdel15_eligible = (
                depdelay_eligible
                & np.isfinite(bts_depdel15)
                & np.isin(bts_depdel15, [0, 1])
            )

            compare_values(
                "DepDel15",
                derived_depdel15,
                bts_depdel15,
                depdel15_eligible,
                filename,
                row_numbers,
                comparison_stats,
                mismatch_examples,
            )

        # ----------------------------------------------------
        # End of monthly file.
        # ----------------------------------------------------

        total_rows += monthly["rows"]

        for field in COMPARISON_FIELDS:

            for key in comparison_stats[field]:

                monthly_key = f"{field}_{key}"

                monthly[monthly_key] = (
                    comparison_stats[field][key]
                    - sum(
                        previous.get(monthly_key, 0)
                        for previous in monthly_results
                    )
                )

        monthly_results.append(monthly)

        print(
            f"Rows processed: {monthly['rows']:,}"
        )

        print(
            "Valid departure pairs:",
            f"{monthly['valid_departure_pairs']:,}"
        )

        print(
            "Valid taxi-out pairs:",
            f"{monthly['valid_taxiout_pairs']:,}"
        )

        print(
            "Unusual derived taxi-out:",
            f"{monthly['unusual_derived_taxiout']:,}"
        )

        print("Completed:", filename)

        del df
        del parquet_file

    # ========================================================
    # 6. CREATE COMPARISON SUMMARY
    # ========================================================

    comparison_rows = []

    for field in COMPARISON_FIELDS:

        stats = comparison_stats[field]

        eligible = stats["eligible"]

        exact_rate = (
            stats["exact"] / eligible * 100
            if eligible else 0
        )

        within_rate = (
            stats["within_1_minute"] / eligible * 100
            if eligible else 0
        )

        comparison_rows.append({

            "field": field,
            "eligible_records": eligible,
            "exact_matches": stats["exact"],
            "within_1_minute": stats["within_1_minute"],
            "mismatches": stats["mismatch"],
            "recorded_missing": stats["recorded_missing"],
            "exact_agreement_pct": exact_rate,
            "within_1_minute_agreement_pct": within_rate,

        })

    comparison_df = pd.DataFrame(comparison_rows)

    monthly_df = pd.DataFrame(monthly_results)

    mismatch_rows = []

    for field in COMPARISON_FIELDS:

        mismatch_rows.extend(
            mismatch_examples[field]
        )

    mismatch_df = pd.DataFrame(
        mismatch_rows,
        columns=[
            "file",
            "row_number",
            "field",
            "derived_value",
            "bts_recorded_value",
            "difference",
        ]
    )

    # ========================================================
    # 7. SAVE REPORTS
    # ========================================================

    monthly_path = (
        REPORT_DIR
        / "eda_4_11_monthly_summary.csv"
    )

    comparison_path = (
        REPORT_DIR
        / "eda_4_11_comparison_summary.csv"
    )

    mismatch_path = (
        REPORT_DIR
        / "eda_4_11_mismatch_examples.csv"
    )

    markdown_path = (
        REPORT_DIR
        / "eda_4_11_timestamp_validation_report.md"
    )

    monthly_df.to_csv(
        monthly_path,
        index=False,
        encoding="utf-8-sig"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False,
        encoding="utf-8-sig"
    )

    mismatch_df.to_csv(
        mismatch_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 8. MARKDOWN REPORT
    # ========================================================

    report = []

    report.append(
        "# EDA 4.11 - Post-Departure Feature Availability "
        "and Timestamp Validation"
    )

    report.append("")

    report.append("## Processing details")
    report.append("")
    report.append("- Period: 2022-2024")
    report.append("- Monthly files: 36")
    report.append(f"- Total rows: {total_rows:,}")
    report.append(f"- Batch size: {BATCH_SIZE:,}")
    report.append("- Original Parquet files modified: No")
    report.append("- Time representation: HHMM")
    report.append("")

    report.append("## Comparison results")
    report.append("")
    report.append(
        comparison_df.to_markdown(index=False)
    )

    report.append("")

    report.append("## Timestamp quality findings")
    report.append("")

    report.append(
        f"- Ambiguous clock-derived departure delays: "
        f"{overall_quality['depdelay_clock_ambiguous']:,}"
    )

    report.append(
        f"- Recorded departure delays of 12 hours or more: "
        f"{overall_quality['recorded_depdelay_over_12h']:,}"
    )

    report.append(
        f"- Recorded taxi-out values of 12 hours or more: "
        f"{overall_quality['taxiout_recorded_over_12h']:,}"
    )

    report.append(
        f"- Derived taxi-out values above "
        f"{UNUSUAL_TAXI_OUT_MINUTES} minutes: "
        f"{overall_quality['unusual_derived_taxiout']:,}"
    )

    report.append(
        f"- Negative derived taxi-out after adjustment: "
        f"{overall_quality['negative_derived_taxiout']:,}"
    )

    report.append("")

    report.append("## Calculation conventions")
    report.append("")

    report.append(
        "- HHMM values were converted to minutes after midnight."
    )

    report.append(
        "- 2400 was interpreted as midnight."
    )

    report.append(
        "- Departure delay used nearest-day clock normalization."
    )

    report.append(
        "- Taxi-out used midnight-crossing adjustment."
    )

    report.append(
        "- DepDelayMinutes was derived as max(DepDelay, 0)."
    )

    report.append(
        "- DepDel15 was derived as DepDelay >= 15."
    )

    report.append(
        "- Ambiguous 12-hour-or-greater departure delays "
        "were excluded from departure-delay-dependent comparisons."
    )

    report.append("")

    report.append("## Important limitations")
    report.append("")

    report.append(
        "HHMM clock fields do not contain the complete actual "
        "departure date. Therefore, multi-day delays cannot be "
        "independently reconstructed from these clock fields alone."
    )

    report.append(
        "The nearest-day convention is used for ordinary "
        "clock-time validation. It does not establish the "
        "actual elapsed duration of extreme delays."
    )

    report.append(
        "This investigation validates historical record "
        "consistency. It does not establish real-time airline "
        "feed publication latency or prove when information "
        "was received by a live prediction system."
    )

    report.append("")

    report.append("## Feature availability interpretation")
    report.append("")

    report.append(
        "- CRSDepTime is available before departure."
    )

    report.append(
        "- DepTime is an actual gate departure timestamp."
    )

    report.append(
        "- WheelsOff identifies the takeoff event."
    )

    report.append(
        "- DepDelay, TaxiOut, DepDelayMinutes and DepDel15 "
        "can be derived from departure-event information "
        "when the required timestamps and definitions are valid."
    )

    report.append(
        "- Historical consistency does not independently "
        "prove live operational data availability at wheels-off."
    )

    report.append("")

    report.append("## Output files")
    report.append("")
    report.append(f"- `{monthly_path.name}`")
    report.append(f"- `{comparison_path.name}`")
    report.append(f"- `{mismatch_path.name}`")

    markdown_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    # ========================================================
    # 9. FINAL CMD SUMMARY
    # ========================================================

    print()
    print("=" * 72)
    print("EDA 4.11 COMPLETED")
    print("=" * 72)

    print("Total monthly files:", len(files))
    print("Total rows:", f"{total_rows:,}")

    print()
    print("COMPARISON RESULTS")

    for _, row in comparison_df.iterrows():

        print()
        print(row["field"])

        print(
            "Eligible:",
            f"{row['eligible_records']:,}"
        )

        print(
            "Exact matches:",
            f"{row['exact_matches']:,}"
        )

        print(
            "Within 1 minute:",
            f"{row['within_1_minute']:,}"
        )

        print(
            "Mismatches:",
            f"{row['mismatches']:,}"
        )

        print(
            "Exact agreement:",
            f"{row['exact_agreement_pct']:.4f}%"
        )

        print(
            "Within 1 minute agreement:",
            f"{row['within_1_minute_agreement_pct']:.4f}%"
        )

    print()
    print("QUALITY FLAGS")

    for key, value in overall_quality.items():

        print(f"{key}: {value:,}")

    print()
    print("REPORTS CREATED")

    print(monthly_path)
    print(comparison_path)
    print(mismatch_path)
    print(markdown_path)

    print()
    print("=" * 72)
    print("Please inspect the reports before proceeding.")
    print("=" * 72)


# ============================================================
# 10. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print()
        print("EDA 4.11 FAILED")
        print("Error:", str(error))

        raise


from pathlib import Path
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd


# ============================================================
# EDA 4.11 - DST-AWARE MISMATCH DIAGNOSTIC
#
# Scope:
#   Only the 48 confirmed mismatch flight records.
#
# Important:
#   The actual calendar date is inferred from the clock times.
#   A difference of more than 3 hours earlier than schedule
#   is treated as a possible next-day departure.
#   This is a diagnostic heuristic, NOT proof of actual date.
#
#   Ambiguous/nonexistent local times are flagged, not guessed.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_CSV = (
    PROJECT_DIR
    / "reports"
    / "eda_4_11_mismatch_original_records.csv"
)

OUTPUT_CSV = (
    PROJECT_DIR
    / "reports"
    / "eda_4_11_dst_mismatch_diagnostic.csv"
)

UTC = timezone.utc

# Airport -> IANA time zone.
# These are the origin airports in the 48 mismatch records.
AIRPORT_TIMEZONES = {
    "ATL": "America/New_York",
    "BZN": "America/Denver",
    "CLT": "America/New_York",
    "DEN": "America/Denver",
    "DFW": "America/Chicago",
    "DRO": "America/Denver",
    "DSM": "America/Chicago",
    "DTW": "America/Detroit",
    "EWR": "America/New_York",
    "FAI": "America/Anchorage",
    "JFK": "America/New_York",
    "LAX": "America/Los_Angeles",
    "LGA": "America/New_York",
    "MIA": "America/New_York",
    "MSP": "America/Chicago",
    "ONT": "America/Los_Angeles",
    "PHL": "America/New_York",
    "RSW": "America/New_York",
    "SFO": "America/Los_Angeles",
    "SLC": "America/Denver",
    "SNA": "America/Los_Angeles",
    "TPA": "America/New_York",
}

# A clock difference smaller than this is treated as a
# possible early departure on the scheduled date.
# A larger negative difference is treated as a possible
# next-calendar-day departure.
NEXT_DAY_THRESHOLD_MINUTES = 180


def parse_hhmm(value):
    """Convert a BTS HHMM value to minutes after midnight."""

    if pd.isna(value):
        return None

    try:
        number = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None

    if number == 2400:
        return 0

    if number < 0 or number > 2359:
        return None

    hour = number // 100
    minute = number % 100

    if hour > 23 or minute > 59:
        return None

    return hour * 60 + minute


def check_local_time(naive_datetime, timezone_object):
    """
    Determine whether a local datetime is:
      - normal
      - ambiguous (clock repeats during fall-back)
      - nonexistent (clock skips during spring-forward)

    Uses UTC round trips for both fold values.
    """

    valid_offsets = set()

    for fold_value in (0, 1):
        aware = naive_datetime.replace(
            tzinfo=timezone_object,
            fold=fold_value,
        )

        utc_value = aware.astimezone(UTC)
        round_trip = utc_value.astimezone(
            timezone_object
        ).replace(tzinfo=None)

        if round_trip == naive_datetime:
            valid_offsets.add(aware.utcoffset())

    if len(valid_offsets) == 0:
        return "nonexistent"

    if len(valid_offsets) > 1:
        return "ambiguous"

    return "normal"


def main():

    print("=" * 68)
    print("EDA 4.11 - DST-AWARE MISMATCH DIAGNOSTIC")
    print("=" * 68)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_CSV}"
        )

    data = pd.read_csv(INPUT_CSV)

    required_columns = [
        "source_file",
        "source_row_index_zero_based",
        "row_number_interpretation",
        "FlightDate",
        "Origin",
        "CRSDepTime",
        "DepTime",
        "DepDelay",
        "DepDelayMinutes",
        "DepDel15",
        "TaxiOut",
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Keep only the confirmed one-based extraction.
    data = data[
        data["row_number_interpretation"] == "one_based"
    ].copy()

    # One row per original flight record.
    data = data.drop_duplicates(
        subset=[
            "source_file",
            "source_row_index_zero_based",
        ]
    ).copy()

    print(f"Confirmed original records: {len(data):,}")

    if len(data) != 48:
        raise ValueError(
            "Expected 48 distinct records, "
            f"but found {len(data)}. Stop and investigate."
        )

    output_records = []

    for row in data.itertuples(index=False):

        record = row._asdict()

        origin = str(record["Origin"]).strip().upper()

        if origin not in AIRPORT_TIMEZONES:
            raise ValueError(
                f"No timezone mapping for origin airport: {origin}"
            )

        timezone_name = AIRPORT_TIMEZONES[origin]

        try:
            airport_timezone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise RuntimeError(
                "IANA timezone data is unavailable on this system.\n"
                "Run this command in CMD:\n"
                "python -m pip install tzdata\n"
                "Then run this script again."
            ) from exc

        flight_date = pd.to_datetime(
            record["FlightDate"],
            errors="coerce",
        )

        scheduled_minutes = parse_hhmm(
            record["CRSDepTime"]
        )

        actual_minutes = parse_hhmm(
            record["DepTime"]
        )

        result = {
            "source_file": record["source_file"],
            "source_row_index_zero_based": (
                record["source_row_index_zero_based"]
            ),
            "FlightDate": record["FlightDate"],
            "Reporting_Airline": record.get(
                "Reporting_Airline"
            ),
            "Origin": origin,
            "Dest": record.get("Dest"),
            "timezone": timezone_name,
            "CRSDepTime": record["CRSDepTime"],
            "DepTime": record["DepTime"],
            "BTS_DepDelay": record["DepDelay"],
            "BTS_DepDelayMinutes": record["DepDelayMinutes"],
            "BTS_DepDel15": record["DepDel15"],
            "BTS_TaxiOut": record["TaxiOut"],
            "scheduled_actual_clock_difference": None,
            "inferred_actual_date_offset_days": None,
            "scheduled_local_time_status": None,
            "actual_local_time_status": None,
            "wall_clock_elapsed_minutes": None,
            "timezone_adjustment_minutes": None,
            "DST_aware_derived_DepDelay": None,
            "derived_DepDelayMinutes": None,
            "derived_DepDel15": None,
            "DepDelay_difference_vs_BTS": None,
            "DepDelay_exact_match": None,
            "diagnostic_status": None,
        }

        if (
            pd.isna(flight_date)
            or scheduled_minutes is None
            or actual_minutes is None
        ):
            result["diagnostic_status"] = (
                "missing_or_invalid_date_or_time"
            )
            output_records.append(result)
            continue

        flight_date = flight_date.date()

        # Convert clock values into local wall-clock datetimes.
        scheduled_local = (
            datetime.combine(flight_date, datetime.min.time())
            + timedelta(minutes=scheduled_minutes)
        )

        raw_clock_difference = (
            actual_minutes - scheduled_minutes
        )

        # Infer whether actual departure happened on the
        # scheduled date or the following calendar date.
        #
        # This rule is deliberately visible because HHMM alone
        # cannot prove the actual calendar date.
        if raw_clock_difference < -NEXT_DAY_THRESHOLD_MINUTES:
            actual_date_offset = 1
            inference_rule = "next_day_by_clock_gap"
        else:
            actual_date_offset = 0
            inference_rule = "same_day_by_clock_rule"

        actual_local = (
            datetime.combine(
                flight_date + timedelta(days=actual_date_offset),
                datetime.min.time(),
            )
            + timedelta(minutes=actual_minutes)
        )

        scheduled_status = check_local_time(
            scheduled_local,
            airport_timezone,
        )

        actual_status = check_local_time(
            actual_local,
            airport_timezone,
        )

        result["scheduled_actual_clock_difference"] = (
            raw_clock_difference
        )

        result["inferred_actual_date_offset_days"] = (
            actual_date_offset
        )

        result["scheduled_local_time_status"] = (
            scheduled_status
        )

        result["actual_local_time_status"] = (
            actual_status
        )

        result["date_inference_rule"] = inference_rule

        if (
            scheduled_status != "normal"
            or actual_status != "normal"
        ):
            result["diagnostic_status"] = (
                "ambiguous_or_nonexistent_local_time"
            )
            output_records.append(result)
            continue

        scheduled_aware = scheduled_local.replace(
            tzinfo=airport_timezone
        )

        actual_aware = actual_local.replace(
            tzinfo=airport_timezone
        )

        scheduled_utc = scheduled_aware.astimezone(UTC)
        actual_utc = actual_aware.astimezone(UTC)

        elapsed_minutes = int(
            (
                actual_utc - scheduled_utc
            ).total_seconds() / 60
        )

        wall_elapsed_minutes = int(
            (
                actual_local - scheduled_local
            ).total_seconds() / 60
        )

        timezone_adjustment = (
            elapsed_minutes - wall_elapsed_minutes
        )

        derived_depdelay = elapsed_minutes
        derived_depdelay_minutes = max(
            derived_depdelay,
            0,
        )
        derived_depdel15 = int(
            derived_depdelay >= 15
        )

        try:
            bts_depdelay = int(
                float(record["DepDelay"])
            )
            depdelay_difference = (
                derived_depdelay - bts_depdelay
            )
            exact_match = (
                derived_depdelay == bts_depdelay
            )
        except (TypeError, ValueError):
            bts_depdelay = None
            depdelay_difference = None
            exact_match = None

        result["wall_clock_elapsed_minutes"] = (
            wall_elapsed_minutes
        )

        result["timezone_adjustment_minutes"] = (
            timezone_adjustment
        )

        result["DST_aware_derived_DepDelay"] = (
            derived_depdelay
        )

        result["derived_DepDelayMinutes"] = (
            derived_depdelay_minutes
        )

        result["derived_DepDel15"] = derived_depdel15

        result["DepDelay_difference_vs_BTS"] = (
            depdelay_difference
        )

        result["DepDelay_exact_match"] = exact_match

        result["diagnostic_status"] = "calculated"

        output_records.append(result)

    result_df = pd.DataFrame(output_records)

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    calculated = result_df[
        result_df["diagnostic_status"] == "calculated"
    ].copy()

    ambiguous = result_df[
        result_df["diagnostic_status"]
        == "ambiguous_or_nonexistent_local_time"
    ]

    exact_matches = int(
        calculated["DepDelay_exact_match"]
        .fillna(False)
        .sum()
    )

    print()
    print("=" * 68)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 68)

    print(f"Original flight records: {len(result_df):,}")
    print(f"Successfully calculated: {len(calculated):,}")
    print(f"Ambiguous/nonexistent times: {len(ambiguous):,}")

    if len(calculated):
        print(
            f"Exact DepDelay matches: "
            f"{exact_matches:,}/{len(calculated):,}"
        )

        print(
            "Exact agreement percentage: "
            f"{100 * exact_matches / len(calculated):.4f}%"
        )

        print()
        print("Timezone adjustment counts:")

        print(
            calculated["timezone_adjustment_minutes"]
            .value_counts(dropna=False)
            .sort_index()
            .to_string()
        )

        print()
        print("DepDelay difference distribution:")

        print(
            calculated["DepDelay_difference_vs_BTS"]
            .value_counts(dropna=False)
            .sort_index()
            .to_string()
        )

    print()
    print("Diagnostic CSV saved:")
    print(OUTPUT_CSV)

    print()
    print(
        "IMPORTANT: Actual calendar dates were inferred "
        "from HHMM values. Review the inference rule and "
        "ambiguous cases before using this method on the "
        "full dataset."
    )

    print()
    print("DST MISMATCH DIAGNOSTIC COMPLETED")


if __name__ == "__main__":
    main()

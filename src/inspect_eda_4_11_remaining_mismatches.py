
from pathlib import Path
import pandas as pd

# ============================================================
# EDA 4.11 - REMAINING MISMATCH INSPECTION
# Reads existing reports only. Does not modify source datasets.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"

EXAMPLES_FILE = REPORT_DIR / "eda_4_11_mismatch_examples.csv"
RECORDS_FILE = REPORT_DIR / "eda_4_11_mismatch_original_records.csv"

CASES = [
    ("2022-08", "DepDelay", "YX", "EWR", "IND", -7, -4),
    ("2023-03", "DepDelay", "G4", "DSM", "AZA", 78, 96),
    ("2023-11", "DepDelay", "OO", "DRO", "DEN", 13, 18),
    ("2024-05", "DepDelay", "YX", "LGA", "CMH", 284, 282),
    ("2022-11", "DepDelay", "DL", "FAI", "SEA", None, 61),
    ("2024-01", "TaxiOut", "AA", "PHL", "PIT", 178, 184),
    ("2024-02", "TaxiOut", "AA", "BZN", "ORD", 163, 181),
    ("2024-05", "TaxiOut", "AA", "TPA", "ORD", 165, 188),
    ("2024-06", "TaxiOut", "AA", "EWR", "ORD", 174, 198),
]


def normalize(value):
    return str(value).strip().upper()


def main():
    print("=" * 75)
    print("EDA 4.11 - REMAINING MISMATCH INVESTIGATION")
    print("=" * 75)

    if not EXAMPLES_FILE.exists():
        raise FileNotFoundError(EXAMPLES_FILE)

    if not RECORDS_FILE.exists():
        raise FileNotFoundError(RECORDS_FILE)

    examples = pd.read_csv(EXAMPLES_FILE)
    records = pd.read_csv(RECORDS_FILE)

    print("\n1. MISMATCH EXAMPLES CSV SCHEMA")
    print("-" * 75)
    print(list(examples.columns))

    print("\n2. ORIGINAL RECORDS CSV SCHEMA")
    print("-" * 75)
    print(list(records.columns))

    # Identify available columns without assuming their names.
    example_required = {
        "file", "row_number", "field",
        "derived_value", "bts_recorded_value"
    }

    missing = example_required - set(examples.columns)

    if missing:
        raise ValueError(
            f"Missing expected mismatch columns: {sorted(missing)}"
        )

    required_record_columns = {
        "FlightDate", "Reporting_Airline", "Origin", "Dest"
    }

    missing_records = required_record_columns - set(records.columns)

    if missing_records:
        raise ValueError(
            f"Missing original-record columns: {sorted(missing_records)}"
        )

    records["_parsed_date"] = pd.to_datetime(
        records["FlightDate"], errors="coerce"
    )

    print("\n3. INSPECTING THE NINE REMAINING CASES")
    print("=" * 75)

    for month, field, airline, origin, dest, derived, bts in CASES:

        print(f"\n{'-' * 75}")
        print(
            f"CASE: {month} | {field} | "
            f"{airline} | {origin} -> {dest}"
        )
        print(f"Expected derived value: {derived}")
        print(f"BTS recorded value:     {bts}")

        # Find matching mismatch-example rows.
        file_mask = examples["file"].astype(str).str.contains(
            month, regex=False, na=False
        )

        field_mask = (
            examples["field"].astype(str).str.strip() == field
        )

        candidates = examples[file_mask & field_mask].copy()

        if derived is not None:
            candidates = candidates[
                pd.to_numeric(
                    candidates["derived_value"], errors="coerce"
                ).eq(derived)
                &
                pd.to_numeric(
                    candidates["bts_recorded_value"], errors="coerce"
                ).eq(bts)
            ]
        else:
            candidates = candidates[
                pd.to_numeric(
                    candidates["bts_recorded_value"], errors="coerce"
                ).eq(bts)
            ]

        print("\nMismatch-example candidates:")

        if candidates.empty:
            print("No exact candidate found using the expected values.")
            print("All mismatch entries for this month and field:")
            print(
                examples[file_mask & field_mask].to_string(index=False)
            )
        else:
            print(candidates.to_string(index=False))

        # Independently locate the original flight record.
        date_mask = records["_parsed_date"].dt.strftime(
            "%Y-%m"
        ).eq(month)

        airline_mask = records["Reporting_Airline"].apply(
            normalize
        ).eq(airline)

        origin_mask = records["Origin"].apply(
            normalize
        ).eq(origin)

        dest_mask = records["Dest"].apply(
            normalize
        ).eq(dest)

        matched = records[
            date_mask & airline_mask & origin_mask & dest_mask
        ].copy()

        print("\nMatching original BTS records:")

        if matched.empty:
            print("No matching record found.")
        else:
            print(matched.drop(
                columns=["_parsed_date"]
            ).to_string(index=False))

            print(f"\nMatching record count: {len(matched)}")

    print("\n" + "=" * 75)
    print("INSPECTION COMPLETED")
    print("No Parquet files or existing reports were modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()

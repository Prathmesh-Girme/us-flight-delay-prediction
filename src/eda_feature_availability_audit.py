
"""
EDA 4.9 - Feature Availability and Data Leakage Audit

Scans Parquet schemas for 2022-2024 only.
Does not load full datasets into memory.

Outputs:
1. eda_feature_availability_audit.csv
2. eda_feature_schema_by_month.csv
"""

from pathlib import Path
import sys
import pandas as pd
import pyarrow.parquet as pq


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"

YEARS = range(2022, 2025)
MONTHS = range(1, 13)


def normalize(name):
    return "".join(
        c.lower() for c in name if c.isalnum()
    )


# Target fields: never predictors.
TARGET_FIELDS = {
    "arrdelay",
    "arrdel15",
}

# Arrival outcomes and arrival-related information:
# forbidden in both prediction stages.
ARRIVAL_LEAKAGE_FIELDS = {
    "arrtime",
    "arrdelayminutes",
    "arrivaldelaygroups",
    "arrivaldelaygroup",
    "wheels on",
    "wheelson",
    "taxiin",
    "carrierdelay",
    "weatherdelay",
    "nasdelay",
    "securitydelay",
    "lateaircraftdelay",
}

# Actual departure information:
# unavailable before departure, potentially usable afterward.
POST_DEPARTURE_ONLY_FIELDS = {
    "deptime",
    "depdelay",
    "depdelayminutes",
    "depdel15",
    "taxiout",
    "wheelsoff",
}

# Explicitly excluded operational/outcome fields.
ALWAYS_FORBIDDEN_FIELDS = {
    "cancelled",
    "cancellationcode",
    "diverted",
}

# Candidate fields known to be scheduled or available
# before departure, subject to business-meaning review.
KNOWN_PRE_DEPARTURE_CANDIDATES = {
    "year",
    "quarter",
    "month",
    "dayofmonth",
    "dayofweek",
    "flightdate",
    "crsdeptime",
    "crsarrtime",
    "crselapsedtime",
    "distance",
    "reportingairline",
    "opuniqueCarrier".lower(),
    "origin",
    "dest",
    "originairportid",
    "destairportid",
    "originairportseqid",
    "destairportseqid",
    "originairport",
    "destairport",
    "flightnumber",
    "tailnumber",
}


def classify_feature(column):

    key = normalize(column)

    if key in TARGET_FIELDS:

        return (
            "TARGET_ONLY",
            "TARGET_ONLY",
            "Never use as a predictor."
        )

    if key in ARRIVAL_LEAKAGE_FIELDS:

        return (
            "FORBIDDEN",
            "FORBIDDEN",
            "Arrival outcome, arrival operation, or delay-cause information."
        )

    if key in ALWAYS_FORBIDDEN_FIELDS:

        return (
            "FORBIDDEN",
            "FORBIDDEN",
            "Cancellation/diversion outcome information."
        )

    if key in POST_DEPARTURE_ONLY_FIELDS:

        return (
            "FORBIDDEN",
            "POST_DEPARTURE_CANDIDATE",
            "Actual departure information; unavailable before departure."
        )

    if key in KNOWN_PRE_DEPARTURE_CANDIDATES:

        return (
            "PRE_DEPARTURE_CANDIDATE",
            "POST_DEPARTURE_CANDIDATE",
            "Scheduled or identifying information; verify availability and meaning."
        )

    return (
        "MANUAL_REVIEW",
        "MANUAL_REVIEW",
        "Not covered by explicit rules; inspect meaning and availability."
    )


def main():

    print("=" * 65)
    print("EDA 4.9 - FEATURE AVAILABILITY AND LEAKAGE AUDIT")
    print("=" * 65)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    monthly_files = []

    for year in YEARS:
        for month in MONTHS:

            path = DATA_DIR / f"{year}_{month:02d}.parquet"

            if not path.exists():

                print(f"\nERROR: Missing file: {path}")
                sys.exit(1)

            monthly_files.append(path)

    print(f"\nTraining files found: {len(monthly_files)}")
    print("Training period: 2022-2024")
    print("2025 excluded")
    print("Reading Parquet metadata only; no full data loading.")

    # Store each column's monthly availability and types.
    column_records = {}

    for number, filepath in enumerate(monthly_files, 1):

        print(
            f"\n[{number}/{len(monthly_files)}] "
            f"Inspecting {filepath.name}"
        )

        parquet = pq.ParquetFile(filepath)
        schema = parquet.schema_arrow

        for field in schema:

            column = field.name
            dtype = str(field.type)

            if column not in column_records:

                column_records[column] = {
                    "Column": column,
                    "Months_Present": 0,
                    "Data_Types": set(),
                    "Monthly_Files": []
                }

            record = column_records[column]

            record["Months_Present"] += 1
            record["Data_Types"].add(dtype)
            record["Monthly_Files"].append(filepath.name)

        print(f"Columns in file: {len(schema.names)}")

    # --------------------------------------------------------
    # Build detailed schema report.
    # --------------------------------------------------------

    schema_rows = []

    for column, record in column_records.items():

        pre_status, post_status, reason = classify_feature(
            column
        )

        schema_rows.append({

            "Column": column,

            "Months_Present": record["Months_Present"],

            "Total_Months": len(monthly_files),

            "Present_In_All_Months": (
                record["Months_Present"] == len(monthly_files)
            ),

            "Data_Types": " | ".join(
                sorted(record["Data_Types"])
            ),

            "Pre_Departure_Status": pre_status,

            "Post_Departure_Status": post_status,

            "Reason": reason
        })

    audit_df = pd.DataFrame(schema_rows)

    audit_df = audit_df.sort_values(
        by="Column"
    )

    audit_path = (
        REPORT_DIR / "eda_feature_availability_audit.csv"
    )

    audit_df.to_csv(
        audit_path,
        index=False
    )

    # --------------------------------------------------------
    # Build monthly schema report.
    # --------------------------------------------------------

    schema_rows = []

    for column, record in column_records.items():

        for filename in record["Monthly_Files"]:

            schema_rows.append({

                "Monthly_File": filename,

                "Column": column
            })

    schema_df = pd.DataFrame(schema_rows)

    schema_path = (
        REPORT_DIR / "eda_feature_schema_by_month.csv"
    )

    schema_df.to_csv(
        schema_path,
        index=False
    )

    # --------------------------------------------------------
    # Summary.
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("AUDIT SUMMARY")
    print("=" * 65)

    print(f"\nMonthly files inspected: {len(monthly_files)}")
    print(f"Unique columns discovered: {len(audit_df)}")

    print("\nPre-departure classification:")

    print(
        audit_df["Pre_Departure_Status"]
        .value_counts()
        .to_string()
    )

    print("\nPost-departure classification:")

    print(
        audit_df["Post_Departure_Status"]
        .value_counts()
        .to_string()
    )

    print("\nColumns not present in every month:")

    inconsistent = audit_df[
        ~audit_df["Present_In_All_Months"]
    ]

    if inconsistent.empty:
        print("None")

    else:
        print(
            inconsistent[
                ["Column", "Months_Present", "Total_Months"]
            ].to_string(index=False)
        )

    print("\nColumns with inconsistent data types:")

    inconsistent_types = audit_df[
        audit_df["Data_Types"].str.contains(r"\|", regex=True)
    ]

    if inconsistent_types.empty:
        print("None")

    else:
        print(
            inconsistent_types[
                ["Column", "Data_Types"]
            ].to_string(index=False)
        )

    print("\nPotential predictor columns requiring manual review:")

    manual = audit_df[
        audit_df["Pre_Departure_Status"] == "MANUAL_REVIEW"
    ]

    if manual.empty:
        print("None")

    else:
        print(
            manual[
                ["Column", "Reason"]
            ].to_string(index=False)
        )

    print("\nReports saved:")
    print(audit_path)
    print(schema_path)

    print("\nEDA 4.9 AUDIT COMPLETED")


if __name__ == "__main__":
    main()

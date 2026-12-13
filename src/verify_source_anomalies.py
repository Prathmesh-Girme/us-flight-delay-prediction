
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


# ---------------------------------------------------------
# 1. Project paths and settings
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"

ANOMALY_FILE = REPORTS_DIR / "anomaly_records.csv"

OUTPUT_MATCHES = REPORTS_DIR / "source_verification_matches.csv"
OUTPUT_SUMMARY = REPORTS_DIR / "source_verification_summary.csv"

CHUNK_SIZE = 50_000

# These are the six records we are investigating.
TARGET_MONTHS = {
    "2022_1",
    "2022_10",
    "2022_12",
    "2023_3",
    "2025_11",
}

# Fields required to identify the original record.
MATCH_COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "Distance",
]

# Fields selected during our original data preparation.
CHECK_COLUMNS = [
    "Year",
    "Quarter",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepTime",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
    "TaxiOut",
    "WheelsOff",
    "CRSArrTime",
    "ArrDelay",
    "ArrDel15",
    "Cancelled",
    "Diverted",
    "CRSElapsedTime",
    "Distance",
]

NUMERIC_MATCH_COLUMNS = [
    "CRSDepTime",
    "CRSArrTime",
    "Distance",
]


# ---------------------------------------------------------
# 2. Normalization helpers
# ---------------------------------------------------------

def normalize_date(series):
    """Convert dates to YYYY-MM-DD strings."""
    return (
        pd.to_datetime(series, errors="coerce")
        .dt.strftime("%Y-%m-%d")
    )


def normalize_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def normalize_number(value):
    result = pd.to_numeric(value, errors="coerce")
    if pd.isna(result):
        return None
    return float(result)


def prepare_target(target):
    """Prepare one anomaly record for matching."""
    result = target.copy()

    result["FlightDate"] = (
        pd.to_datetime(result["FlightDate"], errors="coerce")
        .strftime("%Y-%m-%d")
    )

    for column in NUMERIC_MATCH_COLUMNS:
        result[column] = normalize_number(result[column])

    for column in ["Reporting_Airline", "Origin", "Dest"]:
        result[column] = normalize_text(result[column])

    return result


# ---------------------------------------------------------
# 3. Load the six suspicious records
# ---------------------------------------------------------

def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if not ANOMALY_FILE.exists():
        raise FileNotFoundError(
            f"Could not find anomaly report: {ANOMALY_FILE}"
        )

    anomalies = pd.read_csv(ANOMALY_FILE)

    # anomalies["SourceMonth"] = (
    #     anomalies["SourceFile"]
    #     .astype(str)
    #     .map(lambda value: Path(value).stem)
    # )

    anomalies["SourceMonth"] = (
    anomalies["SourceFile"]
    .astype(str)
    .map(
        lambda value: (
            f"{Path(value).stem.split('_')[0]}_"
            f"{int(Path(value).stem.split('_')[1])}"
        )
    )
)

    anomalies = anomalies[
        anomalies["CRSElapsedTime"] <= 0
    ].copy()

    if len(anomalies) != 6:
        raise ValueError(
            "Expected exactly 6 records with CRSElapsedTime <= 0, "
            f"but found {len(anomalies)}."
        )

    print("=" * 65)
    print("BTS ORIGINAL SOURCE VERIFICATION")
    print("=" * 65)
    print(f"Records to investigate: {len(anomalies)}")
    print(f"Chunk size: {CHUNK_SIZE:,}")
    print()

    targets_by_month = {}

    for _, row in anomalies.iterrows():
        month = row["SourceMonth"]
        targets_by_month.setdefault(month, []).append(row)

    all_matches = []
    all_summaries = []

    # -----------------------------------------------------
    # 4. Inspect only the five relevant original ZIP files
    # -----------------------------------------------------

    for month in sorted(TARGET_MONTHS):

        zip_path = RAW_DIR / f"{month}.zip"

        print(f"\nInspecting: {zip_path.name}")

        if not zip_path.exists():
            print("  ERROR: ZIP file not found.")
            continue

        targets = targets_by_month.get(month, [])

        if not targets:
            print("  No target records for this month.")
            continue

        with ZipFile(zip_path, "r") as archive:

            csv_members = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if len(csv_members) != 1:
                raise ValueError(
                    f"{zip_path.name}: expected exactly one CSV "
                    f"inside ZIP, found {len(csv_members)}: "
                    f"{csv_members}"
                )

            csv_member = csv_members[0]

            print(f"  CSV inside ZIP: {csv_member}")

            # Verify the source has the fields we need.
            with archive.open(csv_member) as csv_file:
                header = pd.read_csv(csv_file, nrows=0)

            missing_columns = [
                column for column in CHECK_COLUMNS
                if column not in header.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"{zip_path.name} is missing columns: "
                    f"{missing_columns}"
                )

            # Track matches separately for each target record.
            match_counts = {
                int(row["SourceRowNumber"]): 0
                for row in targets
            }

            with archive.open(csv_member) as csv_file:

                reader = pd.read_csv(
                    csv_file,
                    usecols=CHECK_COLUMNS,
                    chunksize=CHUNK_SIZE,
                    low_memory=False,
                )

                for chunk_number, chunk in enumerate(reader, start=1):

                    # Normalize the fields used for matching.
                    chunk["_MatchDate"] = normalize_date(
                        chunk["FlightDate"]
                    )

                    for column in NUMERIC_MATCH_COLUMNS:
                        chunk[f"_Match_{column}"] = pd.to_numeric(
                            chunk[column],
                            errors="coerce",
                        )

                    for column in [
                        "Reporting_Airline",
                        "Origin",
                        "Dest",
                    ]:
                        chunk[f"_Match_{column}"] = (
                            chunk[column]
                            .astype("string")
                            .str.strip()
                            .str.upper()
                        )

                    # Find each target record in this chunk.
                    for target in targets:

                        target = prepare_target(target)

                        source_row_number = int(
                            target["SourceRowNumber"]
                        )

                        mask = (
                            (chunk["_MatchDate"] == target["FlightDate"])
                            & (
                                chunk["_Match_Reporting_Airline"]
                                == target["Reporting_Airline"]
                            )
                            & (
                                chunk["_Match_Origin"]
                                == target["Origin"]
                            )
                            & (
                                chunk["_Match_Dest"]
                                == target["Dest"]
                            )
                        )

                        for column in NUMERIC_MATCH_COLUMNS:
                            target_value = target[column]

                            if target_value is None:
                                mask &= (
                                    chunk[f"_Match_{column}"].isna()
                                )
                            else:
                                mask &= (
                                    chunk[f"_Match_{column}"]
                                    == target_value
                                )

                        candidates = chunk.loc[mask, CHECK_COLUMNS]

                        if not candidates.empty:

                            for _, source_record in candidates.iterrows():

                                output_record = source_record.to_dict()

                                output_record["TargetSourceFile"] = (
                                    target["SourceFile"]
                                )

                                output_record["TargetSourceRowNumber"] = (
                                    source_row_number
                                )

                                output_record["AnomalyFlags"] = (
                                    target["AnomalyFlags"]
                                )

                                output_record["SourceZIP"] = zip_path.name
                                output_record["SourceCSVMember"] = csv_member

                                all_matches.append(output_record)

                                match_counts[source_row_number] += 1

                    if chunk_number % 10 == 0:
                        print(
                            f"  Scanned approximately "
                            f"{chunk_number * CHUNK_SIZE:,} rows..."
                        )

            # Record the result for every target in this month.
            for target in targets:

                source_row_number = int(target["SourceRowNumber"])
                count = match_counts[source_row_number]

                if count == 0:
                    status = "NOT_FOUND"
                elif count == 1:
                    status = "ONE_MATCH"
                else:
                    status = "MULTIPLE_MATCHES"

                all_summaries.append({
                    "SourceFile": target["SourceFile"],
                    "SourceRowNumber": source_row_number,
                    "FlightDate": target["FlightDate"],
                    "Reporting_Airline": target["Reporting_Airline"],
                    "Origin": target["Origin"],
                    "Dest": target["Dest"],
                    "CRSElapsedTime_Parquet": target["CRSElapsedTime"],
                    "CandidateMatchesInOriginalCSV": count,
                    "Status": status,
                })

                print(
                    f"  Parquet row {source_row_number}: "
                    f"{status} ({count} candidate(s))"
                )

    # -----------------------------------------------------
    # 5. Save verification reports
    # -----------------------------------------------------

    matches_df = pd.DataFrame(all_matches)
    summary_df = pd.DataFrame(all_summaries)

    matches_df.to_csv(OUTPUT_MATCHES, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)

    print("\n" + "=" * 65)
    print("SOURCE VERIFICATION FINISHED")
    print("=" * 65)

    print(f"Target records: {len(anomalies)}")
    print(f"Original source candidates found: {len(matches_df)}")

    if not summary_df.empty:
        print("\nMatch status:")
        print(summary_df["Status"].value_counts().to_string())

    print("\nReports created:")
    print(OUTPUT_MATCHES)
    print(OUTPUT_SUMMARY)

    print("\nIMPORTANT:")
    print("No original ZIP or processed Parquet files were modified.")


if __name__ == "__main__":
    main()

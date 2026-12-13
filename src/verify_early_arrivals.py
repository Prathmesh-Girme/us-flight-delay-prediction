
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


# ---------------------------------------------------------
# 1. Paths and settings
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
REPORTS_DIR = ROOT / "reports"

ANOMALY_FILE = REPORTS_DIR / "anomaly_records.csv"

OUTPUT_MATCHES = REPORTS_DIR / "early_arrival_source_matches.csv"
OUTPUT_SUMMARY = REPORTS_DIR / "early_arrival_source_summary.csv"

CHUNK_SIZE = 50_000

MATCH_COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "Distance",
]

NUMERIC_MATCH_COLUMNS = [
    "CRSDepTime",
    "CRSArrTime",
    "Distance",
]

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


# ---------------------------------------------------------
# 2. Normalization functions
# ---------------------------------------------------------

def normalize_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def normalize_number(value):
    value = pd.to_numeric(value, errors="coerce")

    if pd.isna(value):
        return None

    return float(value)


def normalize_date(series):
    return (
        pd.to_datetime(series, errors="coerce")
        .dt.strftime("%Y-%m-%d")
    )


def prepare_target(row):
    target = row.copy()

    target["FlightDate"] = (
        pd.to_datetime(
            target["FlightDate"],
            errors="coerce"
        ).strftime("%Y-%m-%d")
    )

    for column in NUMERIC_MATCH_COLUMNS:
        target[column] = normalize_number(target[column])

    for column in [
        "Reporting_Airline",
        "Origin",
        "Dest",
    ]:
        target[column] = normalize_text(target[column])

    return target


# ---------------------------------------------------------
# 3. Load the two suspicious records
# ---------------------------------------------------------

def main():

    if not ANOMALY_FILE.exists():
        raise FileNotFoundError(ANOMALY_FILE)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    anomalies = pd.read_csv(ANOMALY_FILE)

    # Select only unusually early arrivals.
    targets = anomalies[
        pd.to_numeric(
            anomalies["ArrDelay"],
            errors="coerce"
        ) < -120
    ].copy()

    if len(targets) != 2:
        raise ValueError(
            f"Expected 2 records with ArrDelay < -120, "
            f"but found {len(targets)}."
        )

    # Convert 2024_12.parquet -> 2024_12
    # targets["SourceMonth"] = (
    #     targets["SourceFile"]
    #     .astype(str)
    #     .map(lambda value: Path(value).stem)
    # )
    targets["SourceMonth"] = (
    targets["SourceFile"]
    .astype(str)
    .map(
        lambda value: (
            f"{Path(value).stem.split('_')[0]}_"
            f"{int(Path(value).stem.split('_')[1])}"
        )
    )
)

    print("=" * 65)
    print("EARLY ARRIVAL SOURCE VERIFICATION")
    print("=" * 65)

    print(f"Records to investigate: {len(targets)}")
    print(f"Chunk size: {CHUNK_SIZE:,}")

    all_matches = []
    all_summaries = []

    # -----------------------------------------------------
    # 4. Inspect the original monthly ZIP files
    # -----------------------------------------------------

    for month, month_targets in targets.groupby("SourceMonth"):

        zip_path = RAW_DIR / f"{month}.zip"

        print(f"\nInspecting: {zip_path.name}")

        if not zip_path.exists():
            print("ERROR: ZIP file not found.")
            continue

        match_counts = {
            int(row["SourceRowNumber"]): 0
            for _, row in month_targets.iterrows()
        }

        with ZipFile(zip_path, "r") as archive:

            csv_members = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if len(csv_members) != 1:
                raise ValueError(
                    f"Expected one CSV inside {zip_path.name}; "
                    f"found: {csv_members}"
                )

            csv_member = csv_members[0]

            print(f"Original CSV: {csv_member}")

            # Check source columns before scanning.
            with archive.open(csv_member) as csv_file:
                header = pd.read_csv(csv_file, nrows=0)

            missing = [
                col for col in CHECK_COLUMNS
                if col not in header.columns
            ]

            if missing:
                raise ValueError(
                    f"Missing columns in source: {missing}"
                )

            # Read original CSV in memory-conscious chunks.
            with archive.open(csv_member) as csv_file:

                reader = pd.read_csv(
                    csv_file,
                    usecols=CHECK_COLUMNS,
                    chunksize=CHUNK_SIZE,
                    low_memory=False,
                )

                for chunk_number, chunk in enumerate(
                    reader,
                    start=1
                ):

                    chunk["_Date"] = normalize_date(
                        chunk["FlightDate"]
                    )

                    for column in NUMERIC_MATCH_COLUMNS:
                        chunk[f"_{column}"] = pd.to_numeric(
                            chunk[column],
                            errors="coerce"
                        )

                    for column in [
                        "Reporting_Airline",
                        "Origin",
                        "Dest",
                    ]:
                        chunk[f"_{column}"] = (
                            chunk[column]
                            .astype("string")
                            .str.strip()
                            .str.upper()
                        )

                    for _, row in month_targets.iterrows():

                        target = prepare_target(row)

                        row_id = int(row["SourceRowNumber"])

                        mask = (
                            (chunk["_Date"] == target["FlightDate"])
                            & (
                                chunk["_Reporting_Airline"]
                                == target["Reporting_Airline"]
                            )
                            & (
                                chunk["_Origin"] == target["Origin"]
                            )
                            & (
                                chunk["_Dest"] == target["Dest"]
                            )
                        )

                        for column in NUMERIC_MATCH_COLUMNS:

                            target_value = target[column]

                            if target_value is None:
                                mask &= chunk[f"_{column}"].isna()
                            else:
                                mask &= (
                                    chunk[f"_{column}"]
                                    == target_value
                                )

                        candidates = chunk.loc[
                            mask,
                            CHECK_COLUMNS
                        ]

                        for _, source_record in candidates.iterrows():

                            result = source_record.to_dict()

                            result["TargetSourceFile"] = (
                                row["SourceFile"]
                            )

                            result["TargetSourceRowNumber"] = row_id

                            result["AnomalyFlags"] = (
                                row["AnomalyFlags"]
                            )

                            result["SourceZIP"] = zip_path.name

                            result["SourceCSVMember"] = csv_member

                            all_matches.append(result)

                            match_counts[row_id] += 1

                    if chunk_number % 10 == 0:
                        print(
                            f"Scanned approximately "
                            f"{chunk_number * CHUNK_SIZE:,} rows..."
                        )

        # Summarize results for this month's targets.
        for _, row in month_targets.iterrows():

            row_id = int(row["SourceRowNumber"])
            count = match_counts[row_id]

            if count == 0:
                status = "NOT_FOUND"
            elif count == 1:
                status = "ONE_MATCH"
            else:
                status = "MULTIPLE_MATCHES"

            all_summaries.append({
                "SourceFile": row["SourceFile"],
                "SourceRowNumber": row_id,
                "FlightDate": row["FlightDate"],
                "Reporting_Airline": row["Reporting_Airline"],
                "Origin": row["Origin"],
                "Dest": row["Dest"],
                "ArrDelay_Parquet": row["ArrDelay"],
                "ArrDel15_Parquet": row["ArrDel15"],
                "CandidateMatchesInOriginalCSV": count,
                "Status": status,
            })

            print(
                f"Parquet row {row_id}: "
                f"{status} ({count} candidate(s))"
            )

    # -----------------------------------------------------
    # 5. Save reports
    # -----------------------------------------------------

    matches_df = pd.DataFrame(all_matches)
    summary_df = pd.DataFrame(all_summaries)

    matches_df.to_csv(OUTPUT_MATCHES, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)

    print("\n" + "=" * 65)
    print("VERIFICATION FINISHED")
    print("=" * 65)

    print(f"Target records: {len(targets)}")
    print(f"Original source matches: {len(matches_df)}")

    if not summary_df.empty:
        print("\nMatch status:")
        print(summary_df["Status"].value_counts().to_string())

    print("\nReports created:")
    print(OUTPUT_MATCHES)
    print(OUTPUT_SUMMARY)

    print("\nNo original ZIP or Parquet files were modified.")


if __name__ == "__main__":
    main()

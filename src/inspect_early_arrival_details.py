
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

OUTPUT_FILE = REPORTS_DIR / "early_arrival_details.csv"

CHUNK_SIZE = 50_000

# Fields used to identify each flight in the original CSV.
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

# Additional fields we want to inspect.
INSPECTION_COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepTime",
    "DepDelay",
    "WheelsOff",
    "WheelsOn",
    "CRSArrTime",
    "ArrTime",
    "ArrDelay",
    "CRSElapsedTime",
    "ActualElapsedTime",
    "AirTime",
    "TaxiOut",
    "TaxiIn",
    "Distance",
    "Cancelled",
    "Diverted",
]

READ_COLUMNS = list(dict.fromkeys(
    MATCH_COLUMNS + INSPECTION_COLUMNS
))


# ---------------------------------------------------------
# 2. Helper functions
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
# 3. Load the two early-arrival records
# ---------------------------------------------------------

def main():

    if not ANOMALY_FILE.exists():
        raise FileNotFoundError(ANOMALY_FILE)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    anomalies = pd.read_csv(ANOMALY_FILE)

    anomalies["ArrDelay"] = pd.to_numeric(
        anomalies["ArrDelay"],
        errors="coerce"
    )

    targets = anomalies[
        anomalies["ArrDelay"] < -120
    ].copy()

    if len(targets) != 2:
        raise ValueError(
            f"Expected 2 early-arrival records, "
            f"but found {len(targets)}."
        )

    # Convert 2025_05.parquet to 2025_5.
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

    all_matches = []

    print("=" * 65)
    print("EARLY ARRIVAL DETAIL INSPECTION")
    print("=" * 65)
    print(f"Records to inspect: {len(targets)}")
    print(f"Chunk size: {CHUNK_SIZE:,}")

    # -----------------------------------------------------
    # 4. Scan only the two relevant original ZIP files
    # -----------------------------------------------------

    for month, month_targets in targets.groupby("SourceMonth"):

        zip_path = RAW_DIR / f"{month}.zip"

        print(f"\nInspecting {zip_path.name}")

        if not zip_path.exists():
            raise FileNotFoundError(zip_path)

        with ZipFile(zip_path, "r") as archive:

            csv_members = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if len(csv_members) != 1:
                raise ValueError(
                    f"Expected one CSV in {zip_path.name}; "
                    f"found: {csv_members}"
                )

            csv_member = csv_members[0]

            # Confirm required fields exist.
            with archive.open(csv_member) as csv_file:
                header = pd.read_csv(csv_file, nrows=0)

            missing = [
                column for column in READ_COLUMNS
                if column not in header.columns
            ]

            if missing:
                raise ValueError(
                    f"Missing columns in {zip_path.name}: {missing}"
                )

            with archive.open(csv_member) as csv_file:

                reader = pd.read_csv(
                    csv_file,
                    usecols=READ_COLUMNS,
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
                            INSPECTION_COLUMNS
                        ]

                        for _, source_record in candidates.iterrows():

                            result = source_record.to_dict()

                            result["TargetSourceFile"] = (
                                row["SourceFile"]
                            )

                            result["TargetSourceRowNumber"] = (
                                int(row["SourceRowNumber"])
                            )

                            result["AnomalyFlags"] = (
                                row["AnomalyFlags"]
                            )

                            result["SourceZIP"] = zip_path.name

                            all_matches.append(result)

                    if chunk_number % 10 == 0:
                        print(
                            f"Scanned approximately "
                            f"{chunk_number * CHUNK_SIZE:,} rows..."
                        )

    # -----------------------------------------------------
    # 5. Save results
    # -----------------------------------------------------

    result_df = pd.DataFrame(all_matches)

    result_df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 65)
    print("INSPECTION FINISHED")
    print("=" * 65)

    print(f"Target records: {len(targets)}")
    print(f"Matching source records: {len(result_df)}")

    if not result_df.empty:
        print("\nInspected values:")
        print(
            result_df[
                [
                    "FlightDate",
                    "Reporting_Airline",
                    "Origin",
                    "Dest",
                    "DepTime",
                    "WheelsOff",
                    "WheelsOn",
                    "ArrTime",
                    "CRSArrTime",
                    "ArrDelay",
                    "CRSElapsedTime",
                    "ActualElapsedTime",
                    "AirTime",
                    "TaxiOut",
                    "TaxiIn",
                ]
            ].to_string(index=False)
        )

    print(f"\nReport saved to: {OUTPUT_FILE}")
    print("Original ZIP and Parquet files were not modified.")


if __name__ == "__main__":
    main()

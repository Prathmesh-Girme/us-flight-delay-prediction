
from pathlib import Path
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "monthly"

BATCH_SIZE = 50_000

# Verified zero-based source row indexes from the previous investigation.
CASES = [
    ("2022_08.parquet", 569042, "DepDelay", "YX EWR-IND"),
    ("2023_03.parquet", 430159, "DepDelay", "G4 DSM-AZA"),
    ("2023_11.parquet", 411556, "DepDelay", "OO DRO-DEN"),
    ("2024_05.parquet", 597861, "DepDelay", "YX LGA-CMH"),
    ("2022_11.parquet", 182629, "DepDelay", "DL FAI-SEA"),
    ("2024_01.parquet", 64812, "TaxiOut", "AA PHL-PIT"),
    ("2024_02.parquet", 80614, "TaxiOut", "AA BZN-ORD"),
    ("2024_05.parquet", 16233, "TaxiOut", "AA TPA-ORD"),
    ("2024_06.parquet", 54769, "TaxiOut", "AA EWR-ORD"),
]

PREFERRED_COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "FlightNum",
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepTime",
    "WheelsOff",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
    "TaxiOut",
    "CRSArrTime",
    "ArrTime",
    "WheelsOn",
    "TaxiIn",
    "CRSElapsedTime",
    "ActualElapsedTime",
    "AirTime",
    "Distance",
]


def inspect_file(filename, requested_cases):

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    parquet_file = pq.ParquetFile(path)

    available_columns = parquet_file.schema.names

    columns = [
        col for col in PREFERRED_COLUMNS
        if col in available_columns
    ]

    print("\n" + "=" * 85)
    print(f"FILE: {filename}")
    print(f"Total rows: {parquet_file.metadata.num_rows:,}")
    print(f"Selected columns: {columns}")
    print("=" * 85)

    targets = {
        row_index: details
        for row_index, details in requested_cases
    }

    found = set()
    current_index = 0

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns
    ):

        batch_rows = batch.num_rows

        relevant = [
            idx for idx in targets
            if current_index <= idx < current_index + batch_rows
        ]

        for target_index in relevant:

            local_index = target_index - current_index

            print("\n" + "-" * 85)
            print(f"ZERO-BASED ROW INDEX: {target_index:,}")

            field, flight = targets[target_index]

            print(f"Investigation: {field} | {flight}")

            row = batch.slice(local_index, 1).to_pylist()[0]

            for key, value in row.items():
                print(f"{key:35s}: {value}")

            found.add(target_index)

        current_index += batch_rows

        if len(found) == len(targets):
            break

    missing = set(targets) - found

    if missing:
        print(f"\nWARNING: Row indexes not found: {sorted(missing)}")


def main():

    print("=" * 85)
    print("EDA 4.11 - EXACT PARQUET RECORD INSPECTION")
    print("=" * 85)

    grouped = {}

    for filename, row_index, field, flight in CASES:
        grouped.setdefault(filename, []).append(
            (row_index, (field, flight))
        )

    for filename, cases in grouped.items():
        inspect_file(filename, cases)

    print("\n" + "=" * 85)
    print("EXACT RECORD INSPECTION COMPLETED")
    print("Original Parquet files were read only.")
    print("=" * 85)


if __name__ == "__main__":
    main()


from pathlib import Path
from zipfile import ZipFile
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]

ZIP_FILE = PROJECT_DIR / "data" / "raw" / "2022_1.zip"
SAMPLE_FILE = PROJECT_DIR / "reports" / "extreme_delay_sample.csv"
OUTPUT_FILE = PROJECT_DIR / "reports" / "verified_extreme_record_2022_01_departure_only.csv"

TARGET_DATE = "2022-01-21"
TARGET_AIRLINE = "OO"
TARGET_ORIGIN = "ACV"
TARGET_DEST = "SFO"
TARGET_CRS_DEP_TIME = 1415

CHUNK_SIZE = 50_000

DETAIL_COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "Tail_Number",
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepTime",
    "DepDelay",
    "DepDelayMinutes",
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
    "Cancelled",
    "Diverted",
]


def main():
    print("=" * 65)
    print("VERIFY DEPARTURE-ONLY EXTREME DELAY")
    print("=" * 65)

    if not ZIP_FILE.exists():
        raise FileNotFoundError(ZIP_FILE)

    sample = pd.read_csv(SAMPLE_FILE)
    sample["FlightDate"] = pd.to_datetime(
        sample["FlightDate"]
    ).dt.strftime("%Y-%m-%d")

    target = sample[
        (sample["FlightDate"] == TARGET_DATE)
        & (sample["Reporting_Airline"] == TARGET_AIRLINE)
        & (sample["Origin"] == TARGET_ORIGIN)
        & (sample["Dest"] == TARGET_DEST)
        & (sample["CRSDepTime"] == TARGET_CRS_DEP_TIME)
    ]

    if target.empty:
        raise ValueError("Target record not found in sample file")

    target = target.iloc[0]

    print(f"\nTarget: {TARGET_DATE} {TARGET_AIRLINE}")
    print(f"Route: {TARGET_ORIGIN} -> {TARGET_DEST}")
    print(f"Scheduled departure: {TARGET_CRS_DEP_TIME}")
    print(f"Processed DepDelay: {target['DepDelay']}")
    print(f"Processed ArrDelay: {target['ArrDelay']}")

    matches = []
    rows_before_chunk = 0

    with ZipFile(ZIP_FILE, "r") as archive:
        csv_names = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_names) != 1:
            raise ValueError(f"Unexpected CSV files: {csv_names}")

        csv_name = csv_names[0]
        print(f"\nOriginal CSV: {csv_name}")

        with archive.open(csv_name) as file:
            for chunk_number, chunk in enumerate(
                pd.read_csv(
                    file,
                    usecols=lambda c: c in DETAIL_COLUMNS,
                    chunksize=CHUNK_SIZE,
                    low_memory=False,
                ),
                start=1,
            ):
                chunk["FlightDate"] = pd.to_datetime(
                    chunk["FlightDate"],
                    errors="coerce",
                ).dt.strftime("%Y-%m-%d")

                mask = (
                    (chunk["FlightDate"] == TARGET_DATE)
                    & (chunk["Reporting_Airline"] == TARGET_AIRLINE)
                    & (chunk["Origin"] == TARGET_ORIGIN)
                    & (chunk["Dest"] == TARGET_DEST)
                    & (chunk["CRSDepTime"] == TARGET_CRS_DEP_TIME)
                )

                found = chunk.loc[mask].copy()

                if not found.empty:
                    found["SourceRowNumber"] = (
                        rows_before_chunk + found.index + 2
                    )
                    matches.append(found)

                rows_before_chunk += len(chunk)

                if chunk_number % 5 == 0:
                    print(
                        f"Scanned approximately {rows_before_chunk:,} rows..."
                    )

    result = (
        pd.concat(matches, ignore_index=True)
        if matches else pd.DataFrame()
    )

    print("\n" + "=" * 65)
    print("VERIFICATION RESULTS")
    print("=" * 65)
    print(f"Matching source records: {len(result)}")

    if result.empty:
        print("No match found. Do not draw a conclusion yet.")
        return

    for column in ["DepDelay", "ArrDelay"]:
        result[f"{column}_Matches_Processed"] = (
            pd.to_numeric(result[column], errors="coerce")
            == pd.to_numeric(target[column], errors="coerce")
        )

    result["Both_Delays_Match"] = result[
        ["DepDelay_Matches_Processed", "ArrDelay_Matches_Processed"]
    ].all(axis=1)

    print("\nDelay comparison:")
    print(
        result[
            [
                "DepDelay",
                "ArrDelay",
                "DepDelay_Matches_Processed",
                "ArrDelay_Matches_Processed",
                "Both_Delays_Match",
            ]
        ].to_string(index=False)
    )

    print("\nOriginal BTS source details:")
    print(
        result[
            [c for c in DETAIL_COLUMNS + ["SourceRowNumber"]
             if c in result.columns]
        ].to_string(index=False)
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print(f"\nReport saved: {OUTPUT_FILE}")
    print("\nVerification complete.")


if __name__ == "__main__":
    main()

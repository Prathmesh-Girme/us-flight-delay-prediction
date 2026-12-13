
from pathlib import Path
from zipfile import ZipFile
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

CHUNK_SIZE = 50_000

CASES = [
    {
        "month": "2022_8", "date": "2022-08-22",
        "airline": "YX", "origin": "EWR", "dest": "IND",
        "crs_dep": 1435, "crs_arr": 1655, "distance": 645
    },
    {
        "month": "2023_3", "date": "2023-03-11",
        "airline": "G4", "origin": "DSM", "dest": "AZA",
        "crs_dep": 1612, "crs_arr": 1819, "distance": 1138
    },
    {
        "month": "2023_11", "date": "2023-11-24",
        "airline": "OO", "origin": "DRO", "dest": "DEN",
        "crs_dep": 1805, "crs_arr": 1928, "distance": 251
    },
    {
        "month": "2024_5", "date": "2024-05-23",
        "airline": "YX", "origin": "LGA", "dest": "CMH",
        "crs_dep": 818, "crs_arr": 1016, "distance": 479
    },
    {
        "month": "2022_11", "date": "2022-11-06",
        "airline": "DL", "origin": "FAI", "dest": "SEA",
        "crs_dep": 140, "crs_arr": 519, "distance": 1533
    },
    {
        "month": "2024_1", "date": "2024-01-15",
        "airline": "AA", "origin": "PHL", "dest": "PIT",
        "crs_dep": 1942, "crs_arr": 2056, "distance": 268
    },
    {
        "month": "2024_2", "date": "2024-02-26",
        "airline": "AA", "origin": "BZN", "dest": "ORD",
        "crs_dep": 1335, "crs_arr": 1736, "distance": 1185
    },
    {
        "month": "2024_5", "date": "2024-05-15",
        "airline": "AA", "origin": "TPA", "dest": "ORD",
        "crs_dep": 1736, "crs_arr": 1937, "distance": 1012
    },
    {
        "month": "2024_6", "date": "2024-06-22",
        "airline": "AA", "origin": "EWR", "dest": "ORD",
        "crs_dep": 711, "crs_arr": 845, "distance": 719
    },
]

OUTPUT_COLUMNS = [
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


def find_zip(month):
    candidates = [
        RAW_DIR / f"{month}.zip",
        RAW_DIR / (
            month.rsplit("_", 1)[0] + "_"
            + str(int(month.rsplit("_", 1)[1])).zfill(2)
            + ".zip"
        ),
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Original BTS ZIP not found for {month} in {RAW_DIR}"
    )


def normalize_text(series):
    return series.astype("string").str.strip().str.upper()


def inspect_month(month, cases):

    zip_path = find_zip(month)

    print("\n" + "=" * 90)
    print(f"ORIGINAL BTS SOURCE: {zip_path.name}")
    print("=" * 90)

    with ZipFile(zip_path, "r") as archive:

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError(
                f"Expected one CSV in {zip_path.name}; "
                f"found: {csv_files}"
            )

        csv_name = csv_files[0]

        print(f"CSV inside ZIP: {csv_name}")

        with archive.open(csv_name) as source:
            header = pd.read_csv(source, nrows=0)

        available = list(header.columns)

        required = [
            "FlightDate",
            "Reporting_Airline",
            "Origin",
            "Dest",
            "CRSDepTime",
            "CRSArrTime",
            "Distance",
        ]

        missing = set(required) - set(available)

        if missing:
            raise ValueError(
                f"Missing required BTS columns: {sorted(missing)}"
            )

        columns = [
            col for col in OUTPUT_COLUMNS
            if col in available
        ]

        found = {id(case): [] for case in cases}

        with archive.open(csv_name) as source:

            reader = pd.read_csv(
                source,
                usecols=columns,
                chunksize=CHUNK_SIZE,
                low_memory=False,
            )

            for chunk_number, chunk in enumerate(reader, start=1):

                chunk["FlightDate"] = pd.to_datetime(
                    chunk["FlightDate"], errors="coerce"
                ).dt.strftime("%Y-%m-%d")

                for case in cases:

                    mask = (
                        chunk["FlightDate"].eq(case["date"])
                        & normalize_text(
                            chunk["Reporting_Airline"]
                        ).eq(case["airline"])
                        & normalize_text(
                            chunk["Origin"]
                        ).eq(case["origin"])
                        & normalize_text(
                            chunk["Dest"]
                        ).eq(case["dest"])
                    )

                    for col, expected in [
                        ("CRSDepTime", case["crs_dep"]),
                        ("CRSArrTime", case["crs_arr"]),
                        ("Distance", case["distance"]),
                    ]:

                        values = pd.to_numeric(
                            chunk[col], errors="coerce"
                        )

                        mask &= values.eq(expected)

                    matches = chunk.loc[mask, columns]

                    if not matches.empty:
                        found[id(case)].extend(
                            matches.to_dict("records")
                        )

                if chunk_number % 5 == 0:
                    print(
                        f"Scanned {chunk_number * CHUNK_SIZE:,} "
                        "approximately source rows..."
                    )

        for case in cases:

            print("\n" + "-" * 90)
            print(
                f"{case['date']} | {case['airline']} | "
                f"{case['origin']} -> {case['dest']} | "
                f"CRSDepTime={case['crs_dep']}"
            )

            matches = found[id(case)]

            print(f"Original BTS matches: {len(matches)}")

            if not matches:
                print("NO MATCH FOUND")
                continue

            for index, record in enumerate(matches, start=1):

                print(f"\nMATCH {index}")

                for col in columns:
                    print(f"{col:38s}: {record.get(col)}")


def main():

    print("=" * 90)
    print("EDA 4.11 - ORIGINAL BTS SOURCE VERIFICATION")
    print("=" * 90)

    grouped = {}

    for case in CASES:
        grouped.setdefault(case["month"], []).append(case)

    print(f"Unique original ZIP files: {len(grouped)}")
    print(f"Flight cases: {len(CASES)}")
    print(f"Chunk size: {CHUNK_SIZE:,}")

    for month, cases in grouped.items():
        inspect_month(month, cases)

    print("\n" + "=" * 90)
    print("ORIGINAL BTS VERIFICATION COMPLETED")
    print("ZIP files were read directly without extraction.")
    print("No source files or Parquet files were modified.")
    print("=" * 90)


if __name__ == "__main__":
    main()

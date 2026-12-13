
from pathlib import Path
import zipfile
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
REPORT_DIR = PROJECT_DIR / "reports"

SOURCE_COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "DepDelay",
    "ArrDelay"
]

TARGETS = [
    ("2022-01-21", "YX", "BNA", "EWR"),
    ("2022-10-14", "YX", "IND", "LGA"),
    ("2022-10-23", "YX", "PIT", "BOS"),
    ("2022-12-06", "YX", "PIT", "BOS"),
    ("2023-03-23", "YX", "JFK", "PWM"),
]

targets_by_month = {}

for date, airline, origin, dest in TARGETS:
    month_key = pd.Timestamp(date).strftime("%Y_%m")
    targets_by_month.setdefault(month_key, set()).add(
        (date, airline, origin, dest)
    )

verified_records = []

print("=" * 70)
print("ORIGINAL BTS SOURCE VERIFICATION")
print("=" * 70)

for month_key, targets in sorted(targets_by_month.items()):

    year, month = month_key.split("_")
    zip_path = RAW_DIR / f"{int(year)}_{int(month)}.zip"

    print("\nInspecting:", zip_path.name)

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Original ZIP not found: {zip_path}"
        )

    with zipfile.ZipFile(zip_path, "r") as archive:

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError(
                f"Expected one CSV in {zip_path.name}; "
                f"found {len(csv_files)}"
            )

        csv_name = csv_files[0]
        found = set()

        with archive.open(csv_name) as csv_file:

            for chunk in pd.read_csv(
                csv_file,
                usecols=SOURCE_COLUMNS,
                chunksize=100_000,
                low_memory=False
            ):

                chunk["FlightDate"] = (
                    chunk["FlightDate"].astype(str).str[:10]
                )

                for date, airline, origin, dest in targets:

                    mask = (
                        (chunk["FlightDate"] == date)
                        & (chunk["Reporting_Airline"] == airline)
                        & (chunk["Origin"] == origin)
                        & (chunk["Dest"] == dest)
                    )

                    matches = chunk.loc[mask]

                    for _, row in matches.iterrows():
                        record = row.to_dict()
                        record["Source_ZIP"] = zip_path.name
                        verified_records.append(record)
                        found.add((date, airline, origin, dest))

        for target in sorted(targets):
            print(
                "FOUND" if target in found else "NOT FOUND",
                target
            )

            if target not in found:
                print("WARNING: Original record was not located.")

result = pd.DataFrame(verified_records)

output_path = (
    REPORT_DIR / "ml_negative_crs_elapsed_original_verification.csv"
)

result.to_csv(output_path, index=False)

print("\n" + "=" * 70)
print("VERIFICATION RESULTS")
print("=" * 70)
print("Expected records:", len(TARGETS))
print("Original matching records:", len(result))

if not result.empty:
    print("\nOriginal BTS values:")
    print(result.to_string(index=False))

print("\nReport saved:", output_path)
print("\nVerification completed.")

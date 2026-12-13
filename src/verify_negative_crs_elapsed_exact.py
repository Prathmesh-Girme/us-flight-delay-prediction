
from pathlib import Path
import zipfile
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
REPORT_DIR = PROJECT_DIR / "reports"

COLUMNS = [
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
    ("2022-01-21", "YX", "BNA", "EWR", 600),
    ("2022-10-14", "YX", "IND", "LGA", 605),
    ("2022-10-23", "YX", "PIT", "BOS", 825),
    ("2022-12-06", "YX", "PIT", "BOS", 605),
    ("2023-03-23", "YX", "JFK", "PWM", 2240),
]

verified = []

print("=" * 65)
print("EXACT ORIGINAL BTS RECORD VERIFICATION")
print("=" * 65)

for target in TARGETS:

    date, airline, origin, dest, dep_time = target
    month_key = pd.Timestamp(date).strftime("%Y_%m")

    year, month = month_key.split("_")
    zip_path = RAW_DIR / f"{int(year)}_{int(month)}.zip"

    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    print("\nChecking:", target)

    with zipfile.ZipFile(zip_path, "r") as archive:

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError(
                f"Expected one CSV in {zip_path.name}"
            )

        matches = []

        with archive.open(csv_files[0]) as csv_file:

            for chunk in pd.read_csv(
                csv_file,
                usecols=COLUMNS,
                chunksize=100_000,
                low_memory=False
            ):

                chunk["FlightDate"] = (
                    chunk["FlightDate"].astype(str).str[:10]
                )

                mask = (
                    (chunk["FlightDate"] == date)
                    & (chunk["Reporting_Airline"] == airline)
                    & (chunk["Origin"] == origin)
                    & (chunk["Dest"] == dest)
                    & (pd.to_numeric(
                        chunk["CRSDepTime"], errors="coerce"
                    ) == dep_time)
                )

                matches.extend(
                    chunk.loc[mask].to_dict("records")
                )

        print("Exact matches:", len(matches))

        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one match, found {len(matches)} "
                f"for {target}"
            )

        record = matches[0]
        record["Source_ZIP"] = zip_path.name
        verified.append(record)

result = pd.DataFrame(verified)

output_path = (
    REPORT_DIR / "ml_negative_crs_elapsed_exact_verification.csv"
)

result.to_csv(output_path, index=False)

print("\n" + "=" * 65)
print("FINAL VERIFICATION")
print("=" * 65)
print(result.to_string(index=False))
print("\nTotal exact records verified:", len(result))
print("Report saved:", output_path)
print("\nVerification completed.")

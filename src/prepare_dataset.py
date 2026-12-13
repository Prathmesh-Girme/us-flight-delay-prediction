
import os
import glob
import zipfile
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed/monthly"
REPORT_DIR = "reports"

CHUNK_SIZE = 50000

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# 2. REQUIRED DATASET COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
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
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "DepTime",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
    "TaxiOut",
    "WheelsOff",
    "ArrDelay",
    "ArrDel15",
    "Cancelled",
    "Diverted"
]


# ============================================================
# 3. GET YEAR AND MONTH FROM ZIP FILENAME
# ============================================================

def get_month_number(filename):

    name = os.path.basename(filename)

    parts = name.replace(".zip", "").split("_")

    year = int(parts[-2])
    month = int(parts[-1])

    return year, month


# ============================================================
# 4. PROCESS ONE MONTHLY ZIP FILE
# ============================================================

def process_zip(zip_path):

    filename = os.path.basename(zip_path)

    year, month = get_month_number(filename)

    output_path = os.path.join(
        PROCESSED_DIR,
        f"{year}_{month:02d}.parquet"
    )

    if os.path.exists(output_path):

        print(f"Already processed: {filename}")

        return None

    print("\n" + "-" * 60)
    print(f"Processing: {filename}")
    print("-" * 60)

    total_rows = 0
    retained_rows = 0

    cancelled_rows = 0
    diverted_rows = 0
    missing_target_rows = 0

    writer = None

    try:

        with zipfile.ZipFile(zip_path, "r") as archive:

            csv_files = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if len(csv_files) != 1:

                raise ValueError(
                    f"Expected one CSV in {filename}, "
                    f"found {len(csv_files)}"
                )

            csv_name = csv_files[0]

            # ------------------------------------------------
            # Check whether all required columns exist
            # ------------------------------------------------

            with archive.open(csv_name) as file:

                header = pd.read_csv(file, nrows=0)

            missing_columns = [
                col for col in REQUIRED_COLUMNS
                if col not in header.columns
            ]

            if missing_columns:

                raise ValueError(
                    f"Missing columns: {missing_columns}"
                )

            # ------------------------------------------------
            # Read CSV in chunks
            # ------------------------------------------------

            with archive.open(csv_name) as file:

                reader = pd.read_csv(
                    file,
                    usecols=REQUIRED_COLUMNS,
                    chunksize=CHUNK_SIZE,
                    low_memory=False
                )

                for chunk_number, chunk in enumerate(reader, start=1):

                    total_rows += len(chunk)

                    # ----------------------------------------
                    # Convert important columns to numeric
                    # ----------------------------------------

                    numeric_columns = [
                        "Cancelled",
                        "Diverted",
                        "ArrDelay",
                        "ArrDel15"
                    ]

                    for col in numeric_columns:

                        chunk[col] = pd.to_numeric(
                            chunk[col],
                            errors="coerce"
                        )

                    # ----------------------------------------
                    # Count cancelled and diverted flights
                    # ----------------------------------------

                    cancelled_rows += int(
                        chunk["Cancelled"].eq(1).sum()
                    )

                    diverted_rows += int(
                        chunk["Diverted"].eq(1).sum()
                    )

                    # ----------------------------------------
                    # Count missing target records
                    # ----------------------------------------

                    missing_target_rows += int(
                        (
                            chunk["ArrDelay"].isna()
                            | chunk["ArrDel15"].isna()
                        ).sum()
                    )

                    # ----------------------------------------
                    # Remove cancelled and diverted flights
                    # ----------------------------------------

                    clean = chunk[
                        (chunk["Cancelled"] == 0)
                        & (chunk["Diverted"] == 0)
                        & (chunk["ArrDelay"].notna())
                        & (chunk["ArrDel15"].notna())
                    ].copy()

                    if clean.empty:
                        continue

                    # ----------------------------------------
                    # Convert date column
                    # ----------------------------------------

                    clean["FlightDate"] = pd.to_datetime(
                        clean["FlightDate"],
                        errors="coerce"
                    )

                    clean = clean.dropna(
                        subset=["FlightDate"]
                    )

                    # ----------------------------------------
                    # Keep valid binary classification targets
                    # ----------------------------------------

                    clean = clean[
                        clean["ArrDel15"].isin([0, 1])
                    ].copy()

                    if clean.empty:
                        continue

                    clean["ArrDel15"] = (
                        clean["ArrDel15"].astype("int8")
                    )

                    # ----------------------------------------
                    # Write chunk into Parquet file
                    # ----------------------------------------

                    table = pa.Table.from_pandas(
                        clean,
                        preserve_index=False
                    )

                    if writer is None:

                        writer = pq.ParquetWriter(
                            output_path,
                            table.schema,
                            compression="snappy"
                        )

                    writer.write_table(table)

                    retained_rows += len(clean)

                    print(
                        f"Chunk {chunk_number}: "
                        f"{len(chunk):,} read | "
                        f"{len(clean):,} retained"
                    )

        # ----------------------------------------------------
        # Close Parquet writer
        # ----------------------------------------------------

        if writer is not None:

            writer.close()
            writer = None

        print("\nMonthly processing completed.")

        print(f"Total rows read: {total_rows:,}")
        print(f"Rows retained: {retained_rows:,}")
        print(f"Cancelled flights: {cancelled_rows:,}")
        print(f"Diverted flights: {diverted_rows:,}")
        print(f"Missing target records: {missing_target_rows:,}")

        if retained_rows > 0:

            print(f"Parquet saved: {output_path}")

        else:

            print("WARNING: No usable rows found.")

            if os.path.exists(output_path):
                os.remove(output_path)

        return {
            "file": filename,
            "year": year,
            "month": month,
            "rows_read": total_rows,
            "rows_retained": retained_rows,
            "cancelled": cancelled_rows,
            "diverted": diverted_rows,
            "missing_targets": missing_target_rows
        }

    except Exception:

        if writer is not None:
            writer.close()

        if os.path.exists(output_path):
            os.remove(output_path)

        raise


# ============================================================
# 5. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 65)
    print("US FLIGHT DELAY PREDICTION")
    print("MONTHLY DATA PREPARATION PIPELINE")
    print("=" * 65)

    zip_files = glob.glob(
        os.path.join(RAW_DIR, "*.zip")
    )

    # Sort chronologically by year and month
    zip_files.sort(key=get_month_number)

    if not zip_files:

        print("No ZIP files found in:", RAW_DIR)

        return

    print(f"\nTotal ZIP files found: {len(zip_files)}")

    results = []

    failed_files = []

    for index, zip_path in enumerate(zip_files, start=1):

        print(
            f"\nFILE {index}/{len(zip_files)}"
        )

        try:

            result = process_zip(zip_path)

            if result is not None:
                results.append(result)

        except Exception as error:

            print("\nERROR processing file:")
            print(os.path.basename(zip_path))
            print(error)

            failed_files.append({
                "file": os.path.basename(zip_path),
                "error": str(error)
            })

    # ========================================================
    # 6. SAVE DATA QUALITY SUMMARY
    # ========================================================

    if results:

        report = pd.DataFrame(results)

        report_path = os.path.join(
            REPORT_DIR,
            "data_preparation_summary.csv"
        )

        report.to_csv(
            report_path,
            index=False
        )

        print("\n" + "=" * 65)
        print("DATA PREPARATION SUMMARY")
        print("=" * 65)

        print(
            "Files successfully processed:",
            len(results)
        )

        print(
            "Total rows read:",
            f"{report['rows_read'].sum():,}"
        )

        print(
            "Total rows retained:",
            f"{report['rows_retained'].sum():,}"
        )

        print(
            "Total cancelled flights:",
            f"{report['cancelled'].sum():,}"
        )

        print(
            "Total diverted flights:",
            f"{report['diverted'].sum():,}"
        )

        print(
            "Total missing target records:",
            f"{report['missing_targets'].sum():,}"
        )

        print(
            "Summary report saved:",
            report_path
        )

    # ========================================================
    # 7. SAVE FAILED FILE REPORT
    # ========================================================

    if failed_files:

        failed_report = pd.DataFrame(failed_files)

        failed_path = os.path.join(
            REPORT_DIR,
            "failed_files_summary.csv"
        )

        failed_report.to_csv(
            failed_path,
            index=False
        )

        print("\nFiles with errors:", len(failed_files))

        print("Failed file report:", failed_path)

    else:

        print("\nNo processing errors encountered.")

    print("\n" + "=" * 65)
    print("PIPELINE EXECUTION FINISHED")
    print("=" * 65)


# ============================================================
# 8. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()


from pathlib import Path
from collections import defaultdict
import pandas as pd
import pyarrow.parquet as pq

# ============================================================
# EDA 4.11 - ORIGINAL MISMATCH RECORD INSPECTION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MONTHLY_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
MISMATCH_CSV = PROJECT_DIR / "reports" / "eda_4_11_mismatch_examples.csv"
OUTPUT_CSV = PROJECT_DIR / "reports" / "eda_4_11_mismatch_original_records.csv"

BATCH_SIZE = 50_000

# Only these columns will be read from the Parquet files.
REQUESTED_COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepTime",
    "WheelsOff",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
    "TaxiOut",
]

# ------------------------------------------------------------
# 1. Load mismatch references
# ------------------------------------------------------------

print("=" * 65)
print("EDA 4.11 ORIGINAL MISMATCH RECORD INSPECTION")
print("=" * 65)

if not MISMATCH_CSV.exists():
    raise FileNotFoundError(f"Mismatch CSV not found: {MISMATCH_CSV}")

mismatches = pd.read_csv(MISMATCH_CSV)

required_mismatch_columns = {
    "file",
    "row_number",
    "field",
    "derived_value",
    "bts_recorded_value",
    "difference",
}

missing = required_mismatch_columns - set(mismatches.columns)

if missing:
    raise ValueError(f"Missing columns in mismatch CSV: {sorted(missing)}")

mismatches["row_number"] = pd.to_numeric(
    mismatches["row_number"], errors="raise"
).astype("int64")

print(f"Mismatch entries: {len(mismatches):,}")
print(f"Distinct flight references: {mismatches[['file', 'row_number']].drop_duplicates().shape[0]:,}")
print(f"Monthly files to inspect: {mismatches['file'].nunique()}")

# ------------------------------------------------------------
# 2. Build candidate row positions
#
# The original CSV does not explicitly identify whether its
# row_number is zero-based or one-based.
#
# Therefore, inspect BOTH possibilities:
#   zero-based: position = row_number
#   one-based:  position = row_number - 1
#
# The comparison with the BTS-recorded field will help identify
# the correct interpretation.
# ------------------------------------------------------------

candidate_metadata = defaultdict(list)

for row in mismatches.itertuples(index=False):
    file_name = row.file
    csv_row_number = int(row.row_number)

    # Interpretation 1: row_number is zero-based
    candidate_metadata[(file_name, csv_row_number)].append({
        "csv_row_number": csv_row_number,
        "row_number_interpretation": "zero_based",
        "field": row.field,
        "derived_value": row.derived_value,
        "bts_recorded_value": row.bts_recorded_value,
        "difference": row.difference,
    })

    # Interpretation 2: row_number is one-based
    if csv_row_number > 0:
        candidate_metadata[(file_name, csv_row_number - 1)].append({
            "csv_row_number": csv_row_number,
            "row_number_interpretation": "one_based",
            "field": row.field,
            "derived_value": row.derived_value,
            "bts_recorded_value": row.bts_recorded_value,
            "difference": row.difference,
        })

# ------------------------------------------------------------
# 3. Extract only the candidate rows from each monthly file
# ------------------------------------------------------------

extracted_records = []

files_to_process = sorted(mismatches["file"].unique())

for file_number, file_name in enumerate(files_to_process, start=1):

    parquet_path = MONTHLY_DIR / file_name

    print()
    print("-" * 65)
    print(f"[{file_number}/{len(files_to_process)}] Inspecting {file_name}")

    if not parquet_path.exists():
        print(f"WARNING: File not found: {parquet_path}")
        continue

    parquet_file = pq.ParquetFile(parquet_path)

    available_columns = parquet_file.schema_arrow.names
    available_lookup = {
        column.lower(): column for column in available_columns
    }

    selected_columns = [
        available_lookup[column.lower()]
        for column in REQUESTED_COLUMNS
        if column.lower() in available_lookup
    ]

    if not selected_columns:
        print("WARNING: No requested columns found. Skipping.")
        continue

    missing_columns = [
        column for column in REQUESTED_COLUMNS
        if column.lower() not in available_lookup
    ]

    if missing_columns:
        print("Optional columns unavailable:", ", ".join(missing_columns))

    # Candidate positions belonging to this monthly file.
    file_positions = {
        position
        for (candidate_file, position) in candidate_metadata
        if candidate_file == file_name
    }

    remaining_positions = set(file_positions)
    row_offset = 0
    extracted_count = 0

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=selected_columns,
    ):

        batch_rows = batch.num_rows
        batch_end = row_offset + batch_rows

        positions_in_batch = [
            position
            for position in remaining_positions
            if row_offset <= position < batch_end
        ]

        if positions_in_batch:

            batch_df = batch.to_pandas()

            for position in positions_in_batch:

                local_position = position - row_offset
                source_record = batch_df.iloc[local_position].to_dict()

                metadata_list = candidate_metadata[
                    (file_name, position)
                ]

                for metadata in metadata_list:

                    record = dict(source_record)

                    record["source_file"] = file_name
                    record["source_row_index_zero_based"] = position
                    record["csv_row_number"] = metadata["csv_row_number"]
                    record["row_number_interpretation"] = (
                        metadata["row_number_interpretation"]
                    )

                    field = metadata["field"]
                    expected_bts_value = metadata["bts_recorded_value"]
                    actual_bts_value = source_record.get(field)

                    # Check whether the candidate row's BTS field
                    # matches the recorded value in the mismatch CSV.
                    try:
                        actual_number = float(actual_bts_value)
                        expected_number = float(expected_bts_value)

                        record["bts_value_matches_csv"] = (
                            actual_number == expected_number
                        )
                    except (TypeError, ValueError):
                        record["bts_value_matches_csv"] = (
                            str(actual_bts_value) == str(expected_bts_value)
                        )

                    record["mismatch_field"] = field
                    record["mismatch_derived_value"] = metadata["derived_value"]
                    record["mismatch_bts_recorded_value"] = expected_bts_value
                    record["mismatch_difference"] = metadata["difference"]

                    extracted_records.append(record)
                    extracted_count += 1

                remaining_positions.remove(position)

        row_offset = batch_end

        if not remaining_positions:
            break

    print(f"Parquet rows scanned: {row_offset:,}")
    print(f"Candidate records extracted: {extracted_count}")

    if remaining_positions:
        print(
            "WARNING: Candidate positions not found:",
            sorted(remaining_positions),
        )

# ------------------------------------------------------------
# 4. Save inspection results
# ------------------------------------------------------------

if not extracted_records:
    raise RuntimeError(
        "No records were extracted. Check the monthly file paths "
        "and row-number references."
    )

result = pd.DataFrame(extracted_records)

# Put useful identification and comparison columns first.
priority_columns = [
    "source_file",
    "source_row_index_zero_based",
    "csv_row_number",
    "row_number_interpretation",
    "bts_value_matches_csv",
    "mismatch_field",
    "mismatch_derived_value",
    "mismatch_bts_recorded_value",
    "mismatch_difference",
    "FlightDate",
    "Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepTime",
    "WheelsOff",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
    "TaxiOut",
]

ordered_columns = [
    column for column in priority_columns if column in result.columns
]

other_columns = [
    column for column in result.columns if column not in ordered_columns
]

result = result[ordered_columns + other_columns]

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT_CSV, index=False)

# ------------------------------------------------------------
# 5. Print summary
# ------------------------------------------------------------

print()
print("=" * 65)
print("INSPECTION EXTRACTION SUMMARY")
print("=" * 65)

print(f"Mismatch CSV entries: {len(mismatches):,}")
print(f"Extracted candidate rows: {len(result):,}")
print(
    "Candidates matching the CSV's BTS-recorded value:",
    int(result["bts_value_matches_csv"].sum()),
)
print(
    "Candidates not matching the CSV's BTS-recorded value:",
    int((~result["bts_value_matches_csv"]).sum()),
)

print()
print("Interpretation breakdown:")

print(
    result.groupby("row_number_interpretation")[
        "bts_value_matches_csv"
    ].agg(["count", "sum"]).to_string()
)

print()
print("Output saved:")
print(OUTPUT_CSV)

print()
print("INSPECTION EXTRACTION COMPLETED")

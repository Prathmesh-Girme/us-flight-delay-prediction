
from pathlib import Path
import gc
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORICAL_FEATURES = [
    "Reporting_Airline",
    "Origin",
    "Dest"
]

PRE_NUMERIC_FEATURES = [
    "CRSElapsedTime",
    "Distance",
    "DayofMonth",
    "CRSDepTime_sin",
    "CRSDepTime_cos",
    "CRSArrTime_sin",
    "CRSArrTime_cos",
    "Month_sin",
    "Month_cos",
    "DayOfWeek_sin",
    "DayOfWeek_cos"
]

POST_NUMERIC_FEATURES = PRE_NUMERIC_FEATURES + [
    "DepDelay",
    "TaxiOut",
    "DepTime_sin",
    "DepTime_cos",
    "WheelsOff_sin",
    "WheelsOff_cos"
]

BASE_COLUMNS = [
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "Month",
    "DayOfWeek",
    "DayofMonth"
]

POST_COLUMNS = [
    "DepDelay",
    "TaxiOut",
    "DepTime",
    "WheelsOff"
]

BATCH_SIZE = 100_000

files = sorted(
    p for p in DATA_DIR.glob("*.parquet")
    if p.name.startswith(("2022_", "2023_"))
)

if len(files) != 24:
    raise ValueError(
        f"Expected 36 training files, found {len(files)}"
    )

print("=" * 70)
print("BUILDING PREPROCESSING ARTIFACTS")
print("=" * 70)

print("Training files:", len(files))
print("Batch size:", BATCH_SIZE)

pre_scaler = StandardScaler()
post_scaler = StandardScaler()

category_values = {
    col: {"__MISSING__", "__UNKNOWN__"}
    for col in CATEGORICAL_FEATURES
}

total_rows = 0
batch_count = 0


def add_time_features(result, df, column):

    values = pd.to_numeric(
        df[column],
        errors="coerce"
    ).to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError(
            f"Missing or invalid values in {column}"
        )

    if not np.equal(values, np.floor(values)).all():
        raise ValueError(
            f"Non-integer HHMM value in {column}"
        )

    hhmm = values.astype(np.int64)

    hours = hhmm // 100
    minutes = hhmm % 100

    if np.any(minutes > 59) or np.any(hours > 24):
        raise ValueError(
            f"Invalid HHMM values found in {column}"
        )

    if np.any((hours == 24) & (minutes != 0)):
        raise ValueError(
            f"Invalid 24-hour notation in {column}"
        )

    minute_of_day = (hours * 60 + minutes) % 1440

    angle = 2 * np.pi * minute_of_day / 1440

    result[column + "_sin"] = np.sin(angle)
    result[column + "_cos"] = np.cos(angle)


def build_numeric_features(df, post=False):

    result = pd.DataFrame(index=df.index)

    for col in [
        "CRSElapsedTime",
        "Distance",
        "DayofMonth"
    ]:
        result[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    add_time_features(result, df, "CRSDepTime")
    add_time_features(result, df, "CRSArrTime")

    month_angle = (
        2 * np.pi *
        (pd.to_numeric(df["Month"]) - 1) / 12
    )

    weekday_angle = (
        2 * np.pi *
        (pd.to_numeric(df["DayOfWeek"]) - 1) / 7
    )

    result["Month_sin"] = np.sin(month_angle)
    result["Month_cos"] = np.cos(month_angle)

    result["DayOfWeek_sin"] = np.sin(weekday_angle)
    result["DayOfWeek_cos"] = np.cos(weekday_angle)

    if post:

        for col in ["DepDelay", "TaxiOut"]:
            result[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

        add_time_features(result, df, "DepTime")
        add_time_features(result, df, "WheelsOff")

    return result


for file_index, file_path in enumerate(files, start=1):

    print(
        f"\n[{file_index}/36] Processing {file_path.name}"
    )

    parquet_file = pq.ParquetFile(file_path)

    available_columns = set(
        parquet_file.schema_arrow.names
    )

    required_columns = (
        BASE_COLUMNS + POST_COLUMNS
    )

    missing_columns = (
        set(required_columns) - available_columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns in {file_path.name}: "
            f"{sorted(missing_columns)}"
        )

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=required_columns,
        use_threads=False
    ):

        df = batch.to_pandas()
        total_rows += len(df)
        batch_count += 1

        # Collect training categories.
        for col in CATEGORICAL_FEATURES:

            values = (
                df[col]
                .astype("string")
                .fillna("__MISSING__")
                .astype(str)
                .unique()
            )

            category_values[col].update(values)

        # Fit pre-departure numerical scaler.
        pre_features = build_numeric_features(
            df,
            post=False
        )

        pre_array = pre_features[
            PRE_NUMERIC_FEATURES
        ].to_numpy(dtype=np.float64)

        if not np.isfinite(pre_array).all():
            raise ValueError(
                "Non-finite pre-departure feature found"
            )

        pre_scaler.partial_fit(pre_array)

        # Fit post-departure numerical scaler.
        post_features = build_numeric_features(
            df,
            post=True
        )

        post_array = post_features[
            POST_NUMERIC_FEATURES
        ].to_numpy(dtype=np.float64)

        if not np.isfinite(post_array).all():
            raise ValueError(
                "Non-finite post-departure feature found"
            )

        post_scaler.partial_fit(post_array)

        del (
            df,
            pre_features,
            post_features,
            pre_array,
            post_array
        )

    gc.collect()


print("\nCreating categorical encoder...")

categories = [
    sorted(category_values[col])
    for col in CATEGORICAL_FEATURES
]

encoder = OneHotEncoder(
    categories=categories,
    handle_unknown="ignore",
    sparse_output=True,
    dtype=np.float32
)

# Fit using a tiny representative row.
dummy_row = pd.DataFrame({
    col: [categories[i][0]]
    for i, col in enumerate(CATEGORICAL_FEATURES)
})

encoder.fit(dummy_row)

artifacts = {
    "encoder": encoder,
    "pre_scaler": pre_scaler,
    "post_scaler": post_scaler,
    "categorical_features": CATEGORICAL_FEATURES,
    "pre_numeric_features": PRE_NUMERIC_FEATURES,
    "post_numeric_features": POST_NUMERIC_FEATURES,
    "training_years": [2022, 2023],
    "training_rows": total_rows,
    "batch_size": BATCH_SIZE
}

artifact_path = (
    MODEL_DIR / "validation_preprocessing_artifacts.joblib"
)

joblib.dump(artifacts, artifact_path)

# Save feature schema.
schema_rows = []

for feature in PRE_NUMERIC_FEATURES:
    schema_rows.append({
        "Model_Type": "Pre_Departure",
        "Feature": feature,
        "Feature_Type": "Scaled_Numeric"
    })

for feature in POST_NUMERIC_FEATURES:
    schema_rows.append({
        "Model_Type": "Post_Departure",
        "Feature": feature,
        "Feature_Type": "Scaled_Numeric"
    })

for feature in CATEGORICAL_FEATURES:
    schema_rows.append({
        "Model_Type": "Both",
        "Feature": feature,
        "Feature_Type": "One_Hot_Encoded"
    })

schema_path = (
    REPORT_DIR / "preprocessing_feature_schema.csv"
)

pd.DataFrame(schema_rows).to_csv(
    schema_path,
    index=False
)

print("\n" + "=" * 70)
print("PREPROCESSING ARTIFACTS CREATED")
print("=" * 70)

print("Training rows:", f"{total_rows:,}")
print("Batches processed:", f"{batch_count:,}")

print("\nCategorical feature counts:")

for col in CATEGORICAL_FEATURES:
    print(
        f"{col}: "
        f"{len(category_values[col])} categories"
    )

print("\nPre-departure numerical features:")
print(len(PRE_NUMERIC_FEATURES))

print("\nPost-departure numerical features:")
print(len(POST_NUMERIC_FEATURES))

print("\nOne-hot encoded output features:")
print(encoder.get_feature_names_out().size)

print("\nSaved artifacts:")
print(artifact_path)

print("\nSaved feature schema:")
print(schema_path)

print("\nPreprocessing preparation completed.")

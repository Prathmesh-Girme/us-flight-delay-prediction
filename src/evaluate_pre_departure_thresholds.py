
from pathlib import Path
import gc
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

BATCH_SIZE = 100_000

PROBABILITY_FILE = (
    REPORT_DIR / "pre_departure_validation_2024_probabilities.npy"
)

TARGET_FILE = (
    REPORT_DIR / "pre_departure_validation_2024_targets.npy"
)

RESULT_FILE = (
    REPORT_DIR / "pre_departure_threshold_results_2024.csv"
)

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

TARGET_COLUMN = "ArrDel15"


# =========================================================
# SAFETY CHECKS
# =========================================================

for output_path in [
    PROBABILITY_FILE,
    TARGET_FILE,
    RESULT_FILE
]:
    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}\n"
            "No existing file has been overwritten."
        )


# =========================================================
# FIND 2024 VALIDATION FILES ONLY
# =========================================================

validation_files = sorted(
    p for p in DATA_DIR.glob("*.parquet")
    if p.name.startswith("2024_")
)

if len(validation_files) != 12:
    raise ValueError(
        f"Expected 12 validation files, found "
        f"{len(validation_files)}"
    )

print("=" * 70)
print("PRE-DEPARTURE THRESHOLD EVALUATION")
print("=" * 70)

print("Validation files:", len(validation_files))
print("Batch size:", BATCH_SIZE)


# =========================================================
# LOAD EXISTING MODEL AND PREPROCESSING
# =========================================================

classifier = joblib.load(
    MODEL_DIR / "pre_departure_classifier.joblib"
)

artifacts = joblib.load(
    MODEL_DIR / "validation_preprocessing_artifacts.joblib"
)

if artifacts["training_years"] != [2022, 2023]:
    raise ValueError(
        "Preprocessing was not fitted exclusively on 2022-2023."
    )

if not np.array_equal(
    classifier.classes_,
    np.array([0, 1])
):
    raise ValueError("Unexpected classifier class order.")

encoder = artifacts["encoder"]
pre_scaler = artifacts["pre_scaler"]

print("\nExisting classifier loaded.")
print("Preprocessing training years:", artifacts["training_years"])
print("Classifier input features:", classifier.n_features_in_)


# =========================================================
# FEATURE ENGINEERING
# Same logic as train_baseline_models.py
# =========================================================

def add_time_features(result, df, column):

    values = pd.to_numeric(
        df[column],
        errors="coerce"
    ).to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError(f"Invalid values in {column}")

    if not np.equal(values, np.floor(values)).all():
        raise ValueError(f"Non-integer HHMM values in {column}")

    hhmm = values.astype(np.int64)

    hours = hhmm // 100
    minutes = hhmm % 100

    if np.any(minutes > 59) or np.any(hours > 24):
        raise ValueError(f"Invalid HHMM values in {column}")

    if np.any((hours == 24) & (minutes != 0)):
        raise ValueError(f"Invalid 2400 notation in {column}")

    minute_of_day = (hours * 60 + minutes) % 1440
    angle = 2 * np.pi * minute_of_day / 1440

    result[column + "_sin"] = np.sin(angle)
    result[column + "_cos"] = np.cos(angle)


def build_numeric_features(df):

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
        2 * np.pi * (df["Month"].astype(float) - 1) / 12
    )

    weekday_angle = (
        2 * np.pi * (df["DayOfWeek"].astype(float) - 1) / 7
    )

    result["Month_sin"] = np.sin(month_angle)
    result["Month_cos"] = np.cos(month_angle)

    result["DayOfWeek_sin"] = np.sin(weekday_angle)
    result["DayOfWeek_cos"] = np.cos(weekday_angle)

    return result


def prepare_pre_departure_matrix(df):

    from scipy.sparse import csr_matrix, hstack

    categories = (
        df[CATEGORICAL_FEATURES]
        .astype("string")
        .fillna("__MISSING__")
        .astype(str)
    )

    categorical_matrix = encoder.transform(categories)

    numeric_df = build_numeric_features(df)
    numeric_df = numeric_df[PRE_NUMERIC_FEATURES]

    numeric_matrix = pre_scaler.transform(numeric_df)

    if not np.isfinite(numeric_matrix).all():
        raise ValueError("Non-finite values in model features.")

    numeric_sparse = csr_matrix(
        numeric_matrix.astype(np.float32)
    )

    return hstack(
        [categorical_matrix, numeric_sparse],
        format="csr",
        dtype=np.float32
    )


# =========================================================
# COUNT VALIDATION ROWS
# =========================================================

total_rows = sum(
    pq.ParquetFile(path).metadata.num_rows
    for path in validation_files
)

print("\nExpected validation rows:", f"{total_rows:,}")

# Memory-mapped arrays avoid holding all predictions
# in ordinary Python lists during generation.

probabilities = np.lib.format.open_memmap(
    PROBABILITY_FILE,
    mode="w+",
    dtype=np.float32,
    shape=(total_rows,)
)

actual_targets = np.lib.format.open_memmap(
    TARGET_FILE,
    mode="w+",
    dtype=np.int8,
    shape=(total_rows,)
)


# =========================================================
# GENERATE 2024 PREDICTION PROBABILITIES
# =========================================================

rows_written = 0

for file_index, file_path in enumerate(
    validation_files,
    start=1
):

    print(
        f"\nProcessing [{file_index}/12]: "
        f"{file_path.name}"
    )

    parquet_file = pq.ParquetFile(file_path)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=BASE_COLUMNS + [TARGET_COLUMN],
        use_threads=False
    ):

        df = batch.to_pandas()

        y = df[TARGET_COLUMN].to_numpy(dtype=np.int8)

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Unexpected ArrDel15 target values.")

        X = prepare_pre_departure_matrix(df)

        if X.shape[1] != classifier.n_features_in_:
            raise ValueError(
                "Feature count does not match saved classifier."
            )

        batch_probabilities = classifier.predict_proba(X)[:, 1]

        if not np.isfinite(batch_probabilities).all():
            raise ValueError("Invalid prediction probabilities.")

        if (
            np.any(batch_probabilities < 0)
            or np.any(batch_probabilities > 1)
        ):
            raise ValueError("Probabilities outside [0, 1].")

        batch_rows = len(y)
        end_position = rows_written + batch_rows

        probabilities[rows_written:end_position] = (
            batch_probabilities.astype(np.float32)
        )

        actual_targets[rows_written:end_position] = y

        rows_written = end_position

        del df, y, X, batch_probabilities
        gc.collect()

    print("Rows processed:", f"{rows_written:,}")


# =========================================================
# FINALIZE PREDICTION ARRAYS
# =========================================================

probabilities.flush()
actual_targets.flush()

if rows_written != total_rows:
    raise ValueError(
        f"Row count mismatch: expected {total_rows:,}, "
        f"processed {rows_written:,}"
    )

print("\nProbability generation completed.")
print("Total validation rows:", f"{rows_written:,}")


# =========================================================
# PROBABILITY DISTRIBUTION
# =========================================================

quantiles = np.quantile(
    probabilities,
    [0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1]
)

print("\nProbability distribution:")

for q, value in zip(
    ["Min", "10%", "25%", "50%", "75%", "90%", "95%", "99%", "Max"],
    quantiles
):
    print(f"{q:>5}: {value:.6f}")


# =========================================================
# THRESHOLD EVALUATION
# =========================================================

thresholds = np.round(
    np.arange(0.05, 0.601, 0.01),
    2
)

results = []

actual_delayed = actual_targets == 1
actual_not_delayed = actual_targets == 0

for threshold in thresholds:

    predicted_delayed = probabilities >= threshold

    tp = int(np.count_nonzero(
        predicted_delayed & actual_delayed
    ))

    fp = int(np.count_nonzero(
        predicted_delayed & actual_not_delayed
    ))

    fn = int(np.count_nonzero(
        (~predicted_delayed) & actual_delayed
    ))

    tn = int(np.count_nonzero(
        (~predicted_delayed) & actual_not_delayed
    ))

    accuracy = (tp + tn) / rows_written

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0 else 0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0
    )

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp
    })


results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_FILE,
    index=False
)


# =========================================================
# DISPLAY RESULTS
# =========================================================

print("\n" + "=" * 70)
print("THRESHOLD RESULTS")
print("=" * 70)

print(
    results_df[
        [
            "Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "False_Positives",
            "False_Negatives"
        ]
    ]
    .round(5)
    .to_string(index=False)
)

best_f1_row = results_df.loc[
    results_df["F1"].idxmax()
]

print("\n" + "=" * 70)
print("HIGHEST F1 THRESHOLD")
print("=" * 70)

print(best_f1_row.to_string())

print("\nFiles saved:")
print(PROBABILITY_FILE)
print(TARGET_FILE)
print(RESULT_FILE)

print("\nThreshold evaluation completed.")

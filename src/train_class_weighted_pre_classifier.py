
from pathlib import Path
import gc
import json
import joblib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

BATCH_SIZE = 100_000
THRESHOLD = 0.50

MODEL_PATH = (
    MODEL_DIR / "pre_departure_classifier_class_weighted.joblib"
)

REPORT_PATH = (
    REPORT_DIR / "pre_departure_class_weighted_validation_2024.csv"
)

PROBABILITY_PATH = (
    REPORT_DIR /
    "pre_departure_class_weighted_validation_2024_probabilities.npy"
)

TARGET_PATH = (
    REPORT_DIR /
    "pre_departure_class_weighted_validation_2024_targets.npy"
)

CONFIG_PATH = (
    REPORT_DIR /
    "pre_departure_class_weighted_experiment_config.json"
)

OUTPUT_PATHS = [
    MODEL_PATH,
    REPORT_PATH,
    PROBABILITY_PATH,
    TARGET_PATH,
    CONFIG_PATH
]

for path in OUTPUT_PATHS:
    if path.exists():
        raise FileExistsError(
            f"Output already exists: {path}\n"
            "Stopping to protect existing experiment results."
        )


# =========================================================
# 2. FEATURE DEFINITIONS
# =========================================================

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

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# =========================================================
# 3. FIND TRAINING AND VALIDATION FILES
# =========================================================

def get_files(prefixes):

    return sorted(
        path for path in DATA_DIR.glob("*.parquet")
        if path.name.startswith(prefixes)
    )


train_files = get_files(("2022_", "2023_"))
validation_files = get_files(("2024_",))

if len(train_files) != 24:
    raise ValueError(
        f"Expected 24 training files, found {len(train_files)}"
    )

if len(validation_files) != 12:
    raise ValueError(
        f"Expected 12 validation files, found {len(validation_files)}"
    )


print("=" * 70)
print("CLASS-WEIGHTED PRE-DEPARTURE CLASSIFIER")
print("=" * 70)

print("Training files:", len(train_files))
print("Validation files:", len(validation_files))
print("Batch size:", BATCH_SIZE)
print("Threshold for initial evaluation:", THRESHOLD)


# =========================================================
# 4. LOAD TRAIN-ONLY PREPROCESSING
# =========================================================

artifacts = joblib.load(
    MODEL_DIR / "validation_preprocessing_artifacts.joblib"
)

if artifacts["training_years"] != [2022, 2023]:
    raise ValueError(
        "Preprocessing artifact was not fitted only on 2022-2023."
    )

encoder = artifacts["encoder"]
pre_scaler = artifacts["pre_scaler"]

print("\nPreprocessing artifact verified.")
print("Preprocessing training years:", artifacts["training_years"])


# =========================================================
# 5. FEATURE ENGINEERING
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


def prepare_matrix(df):

    categories = (
        df[CATEGORICAL_FEATURES]
        .astype("string")
        .fillna("__MISSING__")
        .astype(str)
    )

    categorical_matrix = encoder.transform(categories)

    numeric_df = build_numeric_features(df)

    numeric_df = numeric_df[PRE_NUMERIC_FEATURES]

    numeric_matrix = pre_scaler.transform(
        numeric_df.to_numpy(dtype=np.float64)
    )

    if not np.isfinite(numeric_matrix).all():
        raise ValueError("Non-finite values in numeric features.")

    numeric_sparse = csr_matrix(
        numeric_matrix.astype(np.float32)
    )

    return hstack(
        [categorical_matrix, numeric_sparse],
        format="csr",
        dtype=np.float32
    )


# =========================================================
# 6. FIRST PASS: CALCULATE TRAINING CLASS WEIGHTS
# =========================================================

print("\n" + "=" * 70)
print("PASS 1: CALCULATING CLASS WEIGHTS FROM 2022-2023")
print("=" * 70)

class_counts = np.zeros(2, dtype=np.int64)
training_rows = 0

for file_index, file_path in enumerate(train_files, start=1):

    print(
        f"\nCounting labels [{file_index}/24]: "
        f"{file_path.name}"
    )

    parquet_file = pq.ParquetFile(file_path)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=[TARGET_COLUMN],
        use_threads=False
    ):

        y = batch.column(TARGET_COLUMN).to_numpy(
            zero_copy_only=False
        ).astype(np.int8)

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Unexpected ArrDel15 target values.")

        class_counts += np.bincount(
            y,
            minlength=2
        )

        training_rows += len(y)

    gc.collect()


if np.any(class_counts == 0):
    raise ValueError(
        "At least one class is missing from training data."
    )

# Balanced class weights:
# N / (number_of_classes * count_of_class)

class_weights = (
    training_rows / (2.0 * class_counts)
)

print("\nTraining label statistics")
print("-" * 50)

print("Total training rows:", f"{training_rows:,}")
print("Non-delayed flights:", f"{class_counts[0]:,}")
print("Delayed flights:", f"{class_counts[1]:,}")

print("\nCalculated class weights")
print("Class 0 weight:", f"{class_weights[0]:.6f}")
print("Class 1 weight:", f"{class_weights[1]:.6f}")

print(
    "Positive-class weight multiplier:",
    f"{class_weights[1] / class_weights[0]:.4f}x"
)


# =========================================================
# 7. INITIALIZE CLASS-WEIGHTED SGD CLASSIFIER
# =========================================================

classifier = SGDClassifier(
    loss="log_loss",
    alpha=0.0001,
    random_state=42,
    average=True
)


# =========================================================
# 8. SECOND PASS: TRAIN THE MODEL
# =========================================================

print("\n" + "=" * 70)
print("PASS 2: TRAINING ON 2022-2023")
print("=" * 70)

rows_trained = 0
first_batch = True

for file_index, file_path in enumerate(train_files, start=1):

    print(
        f"\nTraining file [{file_index}/24]: "
        f"{file_path.name}"
    )

    parquet_file = pq.ParquetFile(file_path)

    columns = BASE_COLUMNS + [TARGET_COLUMN]

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
        use_threads=False
    ):

        df = batch.to_pandas()

        y = df[TARGET_COLUMN].to_numpy(dtype=np.int8)

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Unexpected target values.")

        X = prepare_matrix(df)

        # Apply the globally calculated training weights
        # to each record in this batch.
        sample_weights = class_weights[y]

        if first_batch:

            classifier.partial_fit(
                X,
                y,
                classes=np.array([0, 1]),
                sample_weight=sample_weights
            )

            first_batch = False

        else:

            classifier.partial_fit(
                X,
                y,
                sample_weight=sample_weights
            )

        rows_trained += len(df)

        del df, X, y, sample_weights

    gc.collect()


print("\nTraining completed.")
print("Rows trained:", f"{rows_trained:,}")

if rows_trained != training_rows:
    raise ValueError(
        "Training row count differs from class-counting pass."
    )


# =========================================================
# 9. VALIDATION ON 2024
# =========================================================

print("\n" + "=" * 70)
print("VALIDATION ON 2024")
print("=" * 70)

probability_parts = []
target_parts = []

validation_rows = 0

for file_index, file_path in enumerate(
    validation_files,
    start=1
):

    print(
        f"\nValidation file [{file_index}/12]: "
        f"{file_path.name}"
    )

    parquet_file = pq.ParquetFile(file_path)

    columns = BASE_COLUMNS + [TARGET_COLUMN]

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
        use_threads=False
    ):

        df = batch.to_pandas()

        y = df[TARGET_COLUMN].to_numpy(dtype=np.int8)

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Unexpected validation target values.")

        X = prepare_matrix(df)

        probabilities = classifier.predict_proba(X)[:, 1]

        probability_parts.append(
            probabilities.astype(np.float32)
        )

        target_parts.append(y)

        validation_rows += len(df)

        del df, X, y, probabilities

    gc.collect()


print("\nValidation rows processed:", f"{validation_rows:,}")

y_true = np.concatenate(target_parts)
y_probability = np.concatenate(probability_parts)

if len(y_true) != len(y_probability):
    raise ValueError("Validation array lengths do not match.")


# =========================================================
# 10. EVALUATION AT THRESHOLD 0.50
# =========================================================

y_predicted = (
    y_probability >= THRESHOLD
).astype(np.int8)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_predicted,
    labels=[0, 1]
).ravel()

metrics = {
    "Model": "Pre_Departure_Class_Weighted_SGD",
    "Threshold": THRESHOLD,
    "Accuracy": accuracy_score(y_true, y_predicted),
    "Precision": precision_score(
        y_true, y_predicted, zero_division=0
    ),
    "Recall": recall_score(
        y_true, y_predicted, zero_division=0
    ),
    "F1": f1_score(
        y_true, y_predicted, zero_division=0
    ),
    "ROC_AUC": roc_auc_score(
        y_true, y_probability
    ),
    "PR_AUC": average_precision_score(
        y_true, y_probability
    ),
    "Balanced_Accuracy": balanced_accuracy_score(
        y_true, y_predicted
    ),
    "True_Negatives": int(tn),
    "False_Positives": int(fp),
    "False_Negatives": int(fn),
    "True_Positives": int(tp),
    "Training_Rows": int(training_rows),
    "Validation_Rows": int(validation_rows),
    "Class_0_Weight": float(class_weights[0]),
    "Class_1_Weight": float(class_weights[1])
}

results_df = pd.DataFrame([metrics])


# =========================================================
# 11. SAVE NEW EXPERIMENT OUTPUTS
# =========================================================

joblib.dump(classifier, MODEL_PATH)

results_df.to_csv(
    REPORT_PATH,
    index=False
)

np.save(
    PROBABILITY_PATH,
    y_probability
)

np.save(
    TARGET_PATH,
    y_true
)

experiment_config = {
    "experiment": "class_weighted_pre_departure_sgd",
    "training_years": [2022, 2023],
    "validation_years": [2024],
    "final_test_year": 2025,
    "training_rows": int(training_rows),
    "validation_rows": int(validation_rows),
    "batch_size": BATCH_SIZE,
    "algorithm": "SGDClassifier",
    "loss": "log_loss",
    "alpha": 0.0001,
    "random_state": 42,
    "average": True,
    "class_weight_method": "N / (2 * class_count)",
    "class_counts": {
        "0": int(class_counts[0]),
        "1": int(class_counts[1])
    },
    "class_weights": {
        "0": float(class_weights[0]),
        "1": float(class_weights[1])
    },
    "evaluation_threshold": THRESHOLD,
    "feature_columns": (
        CATEGORICAL_FEATURES + PRE_NUMERIC_FEATURES
    )
}

with open(CONFIG_PATH, "w", encoding="utf-8") as file:
    json.dump(
        experiment_config,
        file,
        indent=4
    )


# =========================================================
# 12. DISPLAY RESULTS
# =========================================================

print("\n" + "=" * 70)
print("CLASS-WEIGHTED MODEL RESULTS - 2024")
print("=" * 70)

print(
    results_df.round(5).to_string(index=False)
)

print("\nSaved new experiment artifacts:")
print(MODEL_PATH)
print(REPORT_PATH)
print(PROBABILITY_PATH)
print(TARGET_PATH)
print(CONFIG_PATH)

print("\nClass-weighted experiment completed successfully.")

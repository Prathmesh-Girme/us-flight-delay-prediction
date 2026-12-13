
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
    roc_auc_score,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

BATCH_SIZE = 100_000
THRESHOLD = 0.50
ALPHAS = [0.00001, 0.0001, 0.001]

ARTIFACT_PATH = MODEL_DIR / "validation_preprocessing_artifacts.joblib"

TARGET_COLUMN = "ArrDel15"

CATEGORICAL_FEATURES = [
    "Reporting_Airline",
    "Origin",
    "Dest",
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
    "DayOfWeek_cos",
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
    "DayofMonth",
    TARGET_COLUMN,
]

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


def alpha_tag(alpha):
    return format(alpha, ".8f").rstrip("0").rstrip(".").replace(".", "p")


# ------------------------------------------------------------
# Define separate output files for every experiment
# ------------------------------------------------------------

EXPERIMENTS = {}

for alpha in ALPHAS:

    tag = alpha_tag(alpha)

    EXPERIMENTS[alpha] = {
        "model": MODEL_DIR / f"pre_classifier_alpha_{tag}.joblib",
        "probabilities": REPORT_DIR / f"pre_classifier_alpha_{tag}_probabilities_2024.npy",
        "targets": REPORT_DIR / f"pre_classifier_alpha_{tag}_targets_2024.npy",
        "config": REPORT_DIR / f"pre_classifier_alpha_{tag}_config.json",
    }

COMPARISON_PATH = REPORT_DIR / "pre_classifier_alpha_comparison_2024.csv"

OUTPUT_PATHS = [COMPARISON_PATH]

for paths in EXPERIMENTS.values():
    OUTPUT_PATHS.extend(paths.values())

for path in OUTPUT_PATHS:
    if path.exists():
        raise FileExistsError(
            f"Output already exists: {path}\n"
            "Stopping to protect existing experiment results."
        )


# ============================================================
# 2. FIND TRAINING AND VALIDATION FILES
# ============================================================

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
print("PRE-DEPARTURE CLASSIFIER - ALPHA TUNING")
print("=" * 70)

print("Training files:", len(train_files))
print("Validation files:", len(validation_files))
print("Batch size:", BATCH_SIZE)
print("Alpha values:", ALPHAS)
print("Evaluation threshold:", THRESHOLD)


# ============================================================
# 3. LOAD AND VERIFY TRAIN-ONLY PREPROCESSING
# ============================================================

artifacts = joblib.load(ARTIFACT_PATH)

if artifacts["training_years"] != [2022, 2023]:
    raise ValueError(
        "Preprocessing artifact was not fitted only on 2022-2023."
    )

encoder = artifacts["encoder"]
pre_scaler = artifacts["pre_scaler"]

print("\nPreprocessing artifact verified.")
print("Preprocessing training years:", artifacts["training_years"])


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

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
        "DayofMonth",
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


# ============================================================
# 5. CALCULATE TRAINING CLASS WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("PASS 1: CALCULATING TRAINING CLASS WEIGHTS")
print("=" * 70)

class_counts = np.zeros(2, dtype=np.int64)
training_rows = 0

for file_index, file_path in enumerate(train_files, start=1):

    print(
        f"Counting labels [{file_index}/24]: {file_path.name}"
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
            raise ValueError("Unexpected target values.")

        class_counts += np.bincount(y, minlength=2)
        training_rows += len(y)

    gc.collect()


if np.any(class_counts == 0):
    raise ValueError("At least one training class is missing.")

class_weights = training_rows / (2.0 * class_counts)

print("\nTraining rows:", f"{training_rows:,}")
print("Class 0 count:", f"{class_counts[0]:,}")
print("Class 1 count:", f"{class_counts[1]:,}")
print("Class 0 weight:", f"{class_weights[0]:.6f}")
print("Class 1 weight:", f"{class_weights[1]:.6f}")


# ============================================================
# 6. TRAIN AND VALIDATE EACH ALPHA
# ============================================================

all_results = []

for experiment_number, alpha in enumerate(ALPHAS, start=1):

    print("\n" + "=" * 70)
    print(f"EXPERIMENT {experiment_number}/3 - ALPHA = {alpha}")
    print("=" * 70)

    classifier = SGDClassifier(
        loss="log_loss",
        alpha=alpha,
        random_state=42,
        average=True,
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    print("\nTraining on 2022-2023...")

    rows_trained = 0
    first_batch = True

    for file_index, file_path in enumerate(train_files, start=1):

        print(
            f"Training [{file_index}/24]: {file_path.name}"
        )

        parquet_file = pq.ParquetFile(file_path)

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=BASE_COLUMNS,
            use_threads=False
        ):

            df = batch.to_pandas()

            y = df[TARGET_COLUMN].to_numpy(dtype=np.int8)

            if not np.isin(y, [0, 1]).all():
                raise ValueError("Unexpected training target values.")

            X = prepare_matrix(df)
            sample_weights = class_weights[y]

            if first_batch:

                classifier.partial_fit(
                    X,
                    y,
                    classes=np.array([0, 1]),
                    sample_weight=sample_weights,
                )

                first_batch = False

            else:

                classifier.partial_fit(
                    X,
                    y,
                    sample_weight=sample_weights,
                )

            rows_trained += len(df)

            del df, X, y, sample_weights

        gc.collect()

    if rows_trained != training_rows:
        raise ValueError(
            f"Training row mismatch for alpha {alpha}."
        )

    print("Training completed:", f"{rows_trained:,}", "rows")

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    print("\nValidating on 2024...")

    probability_parts = []
    target_parts = []
    validation_rows = 0

    for file_index, file_path in enumerate(
        validation_files,
        start=1
    ):

        print(
            f"Validation [{file_index}/12]: {file_path.name}"
        )

        parquet_file = pq.ParquetFile(file_path)

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=BASE_COLUMNS,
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

    y_true = np.concatenate(target_parts)
    y_probability = np.concatenate(probability_parts)

    if len(y_true) != len(y_probability):
        raise ValueError("Validation array lengths do not match.")

    # --------------------------------------------------------
    # EVALUATION AT 0.50
    # --------------------------------------------------------

    y_predicted = (
        y_probability >= THRESHOLD
    ).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_predicted,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "alpha": alpha,
        "threshold": THRESHOLD,
        "accuracy": accuracy_score(y_true, y_predicted),
        "precision": precision_score(
            y_true, y_predicted, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_predicted, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_predicted, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, y_probability),
        "pr_auc": average_precision_score(y_true, y_probability),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_predicted
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "training_rows": int(rows_trained),
        "validation_rows": int(validation_rows),
    }

    all_results.append(metrics)

    # --------------------------------------------------------
    # SAVE SEPARATE OUTPUTS
    # --------------------------------------------------------

    paths = EXPERIMENTS[alpha]

    joblib.dump(classifier, paths["model"])

    np.save(paths["probabilities"], y_probability)
    np.save(paths["targets"], y_true)

    config = {
        "experiment": "pre_departure_class_weighted_alpha_tuning",
        "alpha": alpha,
        "algorithm": "SGDClassifier",
        "loss": "log_loss",
        "random_state": 42,
        "average": True,
        "training_years": [2022, 2023],
        "validation_years": [2024],
        "final_test_year": 2025,
        "training_rows": int(rows_trained),
        "validation_rows": int(validation_rows),
        "batch_size": BATCH_SIZE,
        "threshold": THRESHOLD,
        "class_counts": {
            "0": int(class_counts[0]),
            "1": int(class_counts[1]),
        },
        "class_weights": {
            "0": float(class_weights[0]),
            "1": float(class_weights[1]),
        },
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": PRE_NUMERIC_FEATURES,
    }

    with open(paths["config"], "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    print("\nResults for alpha =", alpha)
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("Model saved:", paths["model"])

    del classifier
    del y_true, y_probability, probability_parts, target_parts
    del y_predicted
    gc.collect()


# ============================================================
# 7. SAVE COMPARISON REPORT
# ============================================================

results_df = pd.DataFrame(all_results)

results_df.to_csv(COMPARISON_PATH, index=False)

print("\n" + "=" * 70)
print("ALPHA EXPERIMENT COMPARISON")
print("=" * 70)

print(results_df.round(5).to_string(index=False))

best_row = results_df.loc[results_df["f1"].idxmax()]

print("\nBest F1 at threshold 0.50:")
print("Alpha:", best_row["alpha"])
print("F1:", round(best_row["f1"], 5))

print("\nComparison report saved:")
print(COMPARISON_PATH)

print("\nALL ALPHA EXPERIMENTS COMPLETED SUCCESSFULLY.")

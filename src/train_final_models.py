
from pathlib import Path
import gc
import json
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import SGDClassifier, SGDRegressor


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

ARTIFACT_PATH = MODEL_DIR / "preprocessing_artifacts.joblib"
OUTPUT_DIR = MODEL_DIR / "final_2022_2024"

BATCH_SIZE = 100_000
RANDOM_STATE = 42

PRE_THRESHOLD = 0.51
POST_THRESHOLD = 0.50

EXPECTED_ROWS = 20_240_662
EXPECTED_PRE_FEATURES = 783
EXPECTED_POST_FEATURES = 789

YEARS = [2022, 2023, 2024]

CATEGORICAL_FEATURES = [
    "Reporting_Airline",
    "Origin",
    "Dest"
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

TARGET_COLUMNS = [
    "ArrDel15",
    "ArrDelay"
]

REQUIRED_COLUMNS = (
    BASE_COLUMNS + POST_COLUMNS + TARGET_COLUMNS
)


# =========================================================
# SAFETY CHECKS
# =========================================================

if not ARTIFACT_PATH.exists():
    raise FileNotFoundError(
        f"Preprocessing artifact not found: {ARTIFACT_PATH}"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

output_files = [
    OUTPUT_DIR / "final_pre_departure_classifier.joblib",
    OUTPUT_DIR / "final_pre_departure_regressor.joblib",
    OUTPUT_DIR / "final_post_departure_classifier.joblib",
    OUTPUT_DIR / "final_post_departure_regressor.joblib",
    OUTPUT_DIR / "final_model_metadata.json"
]

existing = [p.name for p in output_files if p.exists()]

if existing:
    raise FileExistsError(
        "Final model files already exist. "
        "No files were overwritten. Existing files: "
        + ", ".join(existing)
    )


# =========================================================
# FIND TRAINING FILES
# =========================================================

training_files = []

for year in YEARS:
    year_files = sorted(DATA_DIR.glob(f"{year}_*.parquet"))

    if len(year_files) != 12:
        raise ValueError(
            f"Expected 12 files for {year}, found {len(year_files)}"
        )

    training_files.extend(year_files)

if len(training_files) != 36:
    raise ValueError(
        f"Expected 36 training files, found {len(training_files)}"
    )


# =========================================================
# LOAD AND VERIFY PREPROCESSING
# =========================================================

print("=" * 75)
print("FINAL MODEL TRAINING — 2022 TO 2024")
print("=" * 75)

artifacts = joblib.load(ARTIFACT_PATH)

if artifacts["training_years"] != YEARS:
    raise ValueError("Incorrect preprocessing training years.")

if artifacts["training_rows"] != EXPECTED_ROWS:
    raise ValueError("Unexpected preprocessing training row count.")

if artifacts["batch_size"] != BATCH_SIZE:
    raise ValueError("Preprocessing batch size does not match.")

if artifacts["categorical_features"] != CATEGORICAL_FEATURES:
    raise ValueError("Categorical feature definition mismatch.")

PRE_NUMERIC_FEATURES = artifacts["pre_numeric_features"]
POST_NUMERIC_FEATURES = artifacts["post_numeric_features"]

if len(PRE_NUMERIC_FEATURES) != 11:
    raise ValueError("Unexpected pre numeric feature count.")

if len(POST_NUMERIC_FEATURES) != 17:
    raise ValueError("Unexpected post numeric feature count.")

encoder = artifacts["encoder"]
pre_scaler = artifacts["pre_scaler"]
post_scaler = artifacts["post_scaler"]

encoder_features = len(encoder.get_feature_names_out())

pre_feature_count = (
    encoder_features + pre_scaler.n_features_in_
)

post_feature_count = (
    encoder_features + post_scaler.n_features_in_
)

if pre_feature_count != EXPECTED_PRE_FEATURES:
    raise ValueError(
        f"Expected {EXPECTED_PRE_FEATURES} pre features, "
        f"found {pre_feature_count}"
    )

if post_feature_count != EXPECTED_POST_FEATURES:
    raise ValueError(
        f"Expected {EXPECTED_POST_FEATURES} post features, "
        f"found {post_feature_count}"
    )

print("Training files:", len(training_files))
print("Training years:", YEARS)
print("Expected training rows:", f"{EXPECTED_ROWS:,}")
print("Batch size:", BATCH_SIZE)
print("Pre features:", pre_feature_count)
print("Post features:", post_feature_count)


# =========================================================
# FEATURE ENGINEERING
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

    month = pd.to_numeric(
        df["Month"], errors="coerce"
    ).to_numpy(dtype=np.float64)

    weekday = pd.to_numeric(
        df["DayOfWeek"], errors="coerce"
    ).to_numpy(dtype=np.float64)

    if not np.isfinite(month).all():
        raise ValueError("Invalid Month values.")

    if not np.isfinite(weekday).all():
        raise ValueError("Invalid DayOfWeek values.")

    if np.any((month < 1) | (month > 12)):
        raise ValueError("Month outside valid range.")

    if np.any((weekday < 1) | (weekday > 7)):
        raise ValueError("DayOfWeek outside valid range.")

    month_angle = 2 * np.pi * (month - 1) / 12
    weekday_angle = 2 * np.pi * (weekday - 1) / 7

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


def prepare_matrix(df, post=False):

    categories = (
        df[CATEGORICAL_FEATURES]
        .astype("string")
        .fillna("__MISSING__")
        .astype(str)
    )

    categorical_matrix = encoder.transform(categories)

    numeric_df = build_numeric_features(df, post=post)

    if post:
        numeric_df = numeric_df[POST_NUMERIC_FEATURES]
        numeric_matrix = post_scaler.transform(numeric_df)
    else:
        numeric_df = numeric_df[PRE_NUMERIC_FEATURES]
        numeric_matrix = pre_scaler.transform(numeric_df)

    if not np.isfinite(numeric_matrix).all():
        raise ValueError("Non-finite values in model features.")

    numeric_sparse = csr_matrix(
        numeric_matrix.astype(np.float32)
    )

    result = hstack(
        [categorical_matrix, numeric_sparse],
        format="csr",
        dtype=np.float32
    )

    expected = (
        EXPECTED_POST_FEATURES
        if post else EXPECTED_PRE_FEATURES
    )

    if result.shape[1] != expected:
        raise ValueError(
            f"Feature dimension mismatch: "
            f"expected {expected}, got {result.shape[1]}"
        )

    return result


# =========================================================
# PASS 1 — CALCULATE BALANCED CLASS WEIGHTS
# =========================================================

print("\n" + "=" * 75)
print("PASS 1 — COUNTING CLASS LABELS")
print("=" * 75)

class_counts = np.zeros(2, dtype=np.int64)
counted_rows = 0

for file_index, file_path in enumerate(
    training_files, start=1
):

    print(
        f"[{file_index}/36] Counting: {file_path.name}"
    )

    parquet_file = pq.ParquetFile(file_path)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["ArrDel15"],
        use_threads=False
    ):

        y = batch.column(0).to_numpy(
            zero_copy_only=False
        )

        if not np.isfinite(y).all():
            raise ValueError("Non-finite ArrDel15 values.")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("ArrDel15 contains values other than 0/1.")

        y = y.astype(np.int8)

        class_counts += np.bincount(
            y, minlength=2
        )

        counted_rows += len(y)

    gc.collect()


if counted_rows != EXPECTED_ROWS:
    raise ValueError(
        f"Row count mismatch: expected {EXPECTED_ROWS:,}, "
        f"counted {counted_rows:,}"
    )

if np.any(class_counts == 0):
    raise ValueError("One of the classification classes is missing.")

class_weights = (
    counted_rows / (2.0 * class_counts.astype(np.float64))
)

print("\nRows counted:", f"{counted_rows:,}")
print("Non-delayed flights:", f"{class_counts[0]:,}")
print("Delayed flights:", f"{class_counts[1]:,}")
print("Pre-classifier class 0 weight:", class_weights[0])
print("Pre-classifier class 1 weight:", class_weights[1])


# =========================================================
# INITIALIZE FOUR FINAL MODELS
# =========================================================

pre_classifier = SGDClassifier(
    loss="log_loss",
    alpha=0.001,
    random_state=RANDOM_STATE,
    average=True
)

post_classifier = SGDClassifier(
    loss="log_loss",
    alpha=0.0001,
    random_state=RANDOM_STATE,
    average=True
)

pre_regressor = SGDRegressor(
    loss="huber",
    epsilon=1.35,
    alpha=0.0001,
    random_state=RANDOM_STATE,
    average=True
)

post_regressor = SGDRegressor(
    loss="huber",
    epsilon=1.35,
    alpha=0.0001,
    random_state=RANDOM_STATE,
    average=True
)


# =========================================================
# PASS 2 — TRAIN ALL FOUR MODELS
# =========================================================

print("\n" + "=" * 75)
print("PASS 2 — FINAL MODEL TRAINING")
print("=" * 75)

training_rows = 0
first_batch = True

for file_index, file_path in enumerate(
    training_files, start=1
):

    print(
        f"\n[{file_index}/36] Training: {file_path.name}"
    )

    parquet_file = pq.ParquetFile(file_path)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=REQUIRED_COLUMNS,
        use_threads=False
    ):

        df = batch.to_pandas()

        y_class = df["ArrDel15"].to_numpy(
            dtype=np.int8
        )

        y_reg = df["ArrDelay"].to_numpy(
            dtype=np.float64
        )

        if not np.isin(y_class, [0, 1]).all():
            raise ValueError("Unexpected ArrDel15 target values.")

        if not np.isfinite(y_reg).all():
            raise ValueError("Invalid ArrDelay target values.")

        sample_weights = class_weights[y_class]

        X_pre = prepare_matrix(df, post=False)
        X_post = prepare_matrix(df, post=True)

        if first_batch:

            classes = np.array([0, 1])

            pre_classifier.partial_fit(
                X_pre,
                y_class,
                classes=classes,
                sample_weight=sample_weights
            )

            post_classifier.partial_fit(
                X_post,
                y_class,
                classes=classes
            )

            first_batch = False

        else:

            pre_classifier.partial_fit(
                X_pre,
                y_class,
                sample_weight=sample_weights
            )

            post_classifier.partial_fit(
                X_post,
                y_class
            )

        pre_regressor.partial_fit(
            X_pre,
            y_reg
        )

        post_regressor.partial_fit(
            X_post,
            y_reg
        )

        training_rows += len(df)

        del (
            df,
            X_pre,
            X_post,
            y_class,
            y_reg,
            sample_weights
        )

    gc.collect()

    print(
        "Rows processed so far:",
        f"{training_rows:,}"
    )


# =========================================================
# VERIFY TRAINING COMPLETION
# =========================================================

if training_rows != EXPECTED_ROWS:
    raise ValueError(
        f"Training row mismatch: expected {EXPECTED_ROWS:,}, "
        f"processed {training_rows:,}"
    )

if pre_classifier.n_features_in_ != EXPECTED_PRE_FEATURES:
    raise ValueError("Pre-classifier feature count mismatch.")

if post_classifier.n_features_in_ != EXPECTED_POST_FEATURES:
    raise ValueError("Post-classifier feature count mismatch.")

if pre_regressor.n_features_in_ != EXPECTED_PRE_FEATURES:
    raise ValueError("Pre-regressor feature count mismatch.")

if post_regressor.n_features_in_ != EXPECTED_POST_FEATURES:
    raise ValueError("Post-regressor feature count mismatch.")


# =========================================================
# SAVE FINAL MODELS
# =========================================================

models = {
    "final_pre_departure_classifier.joblib": pre_classifier,
    "final_pre_departure_regressor.joblib": pre_regressor,
    "final_post_departure_classifier.joblib": post_classifier,
    "final_post_departure_regressor.joblib": post_regressor
}

print("\n" + "=" * 75)
print("SAVING FINAL MODELS")
print("=" * 75)

for filename, model in models.items():

    output_path = OUTPUT_DIR / filename

    joblib.dump(
        model,
        output_path,
        compress=3
    )

    print("Saved:", output_path)


# =========================================================
# SAVE MODEL METADATA
# =========================================================

metadata = {
    "project": "US Flight Delay Prediction System",
    "training_years": YEARS,
    "training_rows": int(training_rows),
    "batch_size": BATCH_SIZE,
    "preprocessing_artifact": str(ARTIFACT_PATH),
    "categorical_features": CATEGORICAL_FEATURES,
    "pre_numeric_features": PRE_NUMERIC_FEATURES,
    "post_numeric_features": POST_NUMERIC_FEATURES,
    "encoder_features": int(encoder_features),
    "pre_feature_count": int(EXPECTED_PRE_FEATURES),
    "post_feature_count": int(EXPECTED_POST_FEATURES),
    "class_counts": {
        "not_delayed": int(class_counts[0]),
        "delayed": int(class_counts[1])
    },
    "pre_classifier_class_weights": {
        "0": float(class_weights[0]),
        "1": float(class_weights[1])
    },
    "models": {
        "pre_classifier": {
            "algorithm": "SGDClassifier",
            "loss": "log_loss",
            "alpha": 0.001,
            "average": True,
            "random_state": RANDOM_STATE,
            "sample_weighting": "balanced",
            "provisional_threshold": PRE_THRESHOLD
        },
        "post_classifier": {
            "algorithm": "SGDClassifier",
            "loss": "log_loss",
            "alpha": 0.0001,
            "average": True,
            "random_state": RANDOM_STATE,
            "sample_weighting": "none",
            "provisional_threshold": POST_THRESHOLD
        },
        "pre_regressor": {
            "algorithm": "SGDRegressor",
            "loss": "huber",
            "epsilon": 1.35,
            "alpha": 0.0001,
            "average": True,
            "random_state": RANDOM_STATE
        },
        "post_regressor": {
            "algorithm": "SGDRegressor",
            "loss": "huber",
            "epsilon": 1.35,
            "alpha": 0.0001,
            "average": True,
            "random_state": RANDOM_STATE
        }
    },
    "test_year": 2025,
    "test_year_used_for_training": False
}

metadata_path = OUTPUT_DIR / "final_model_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)

print("Saved:", metadata_path)


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("FINAL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 75)

print("Training years:", YEARS)
print("Total training rows:", f"{training_rows:,}")
print("Pre features:", EXPECTED_PRE_FEATURES)
print("Post features:", EXPECTED_POST_FEATURES)
print("Output directory:", OUTPUT_DIR)

for filename in models:
    print("MODEL:", filename)

print("\n2025 data was NOT used.")
print("Final models are ready for independent 2025 evaluation.")

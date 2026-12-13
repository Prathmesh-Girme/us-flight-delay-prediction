
from pathlib import Path
import gc
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    r2_score
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

BATCH_SIZE = 100_000

CATEGORICAL_FEATURES = [
    "Reporting_Airline",
    "Origin",
    "Dest"
]

PRE_NUMERIC_FEATURES = [
    "CRSElapsedTime", "Distance", "DayofMonth",
    "CRSDepTime_sin", "CRSDepTime_cos",
    "CRSArrTime_sin", "CRSArrTime_cos",
    "Month_sin", "Month_cos",
    "DayOfWeek_sin", "DayOfWeek_cos"
]

POST_NUMERIC_FEATURES = PRE_NUMERIC_FEATURES + [
    "DepDelay", "TaxiOut",
    "DepTime_sin", "DepTime_cos",
    "WheelsOff_sin", "WheelsOff_cos"
]

BASE_COLUMNS = [
    "Reporting_Airline", "Origin", "Dest",
    "CRSDepTime", "CRSArrTime",
    "CRSElapsedTime", "Distance",
    "Month", "DayOfWeek", "DayofMonth"
]

POST_COLUMNS = [
    "DepDelay", "TaxiOut", "DepTime", "WheelsOff"
]

TARGET_COLUMNS = ["ArrDel15", "ArrDelay"]

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

def get_files(prefixes):

    files = sorted(
        p for p in DATA_DIR.glob("*.parquet")
        if p.name.startswith(prefixes)
    )

    return files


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
print("BASELINE MODEL TRAINING")
print("=" * 70)

print("Training files:", len(train_files))
print("Validation files:", len(validation_files))
print("Batch size:", BATCH_SIZE)

# Load preprocessing fitted ONLY on 2022-2023.
artifacts = joblib.load(
    MODEL_DIR / "validation_preprocessing_artifacts.joblib"
)

if artifacts["training_years"] != [2022, 2023]:
    raise ValueError("Incorrect validation preprocessing years.")

encoder = artifacts["encoder"]
pre_scaler = artifacts["pre_scaler"]
post_scaler = artifacts["post_scaler"]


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

    return hstack(
        [categorical_matrix, numeric_sparse],
        format="csr",
        dtype=np.float32
    )


# Four baseline models.
pre_classifier = SGDClassifier(
    loss="log_loss",
    alpha=0.0001,
    random_state=42,
    average=True
)

post_classifier = SGDClassifier(
    loss="log_loss",
    alpha=0.0001,
    random_state=42,
    average=True
)

pre_regressor = SGDRegressor(
    loss="huber",
    epsilon=1.35,
    alpha=0.0001,
    random_state=42,
    average=True
)

post_regressor = SGDRegressor(
    loss="huber",
    epsilon=1.35,
    alpha=0.0001,
    random_state=42,
    average=True
)

# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TRAINING ON 2022-2023")
print("=" * 70)

training_rows = 0
first_batch = True

for file_index, file_path in enumerate(train_files, start=1):

    print(
        f"\nTraining file [{file_index}/24]: {file_path.name}"
    )

    parquet_file = pq.ParquetFile(file_path)

    columns = (
        BASE_COLUMNS +
        POST_COLUMNS +
        TARGET_COLUMNS
    )

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
        use_threads=False
    ):

        df = batch.to_pandas()

        y_class = df["ArrDel15"].to_numpy(dtype=np.int8)
        y_reg = df["ArrDelay"].to_numpy(dtype=np.float64)

        if not np.isin(y_class, [0, 1]).all():
            raise ValueError("Unexpected ArrDel15 target values.")

        if not np.isfinite(y_reg).all():
            raise ValueError("Invalid ArrDelay target values.")

        X_pre = prepare_matrix(df, post=False)
        X_post = prepare_matrix(df, post=True)

        if first_batch:

            classes = np.array([0, 1])

            pre_classifier.partial_fit(
                X_pre, y_class, classes=classes
            )

            post_classifier.partial_fit(
                X_post, y_class, classes=classes
            )

            first_batch = False

        else:

            pre_classifier.partial_fit(X_pre, y_class)
            post_classifier.partial_fit(X_post, y_class)

        pre_regressor.partial_fit(X_pre, y_reg)
        post_regressor.partial_fit(X_post, y_reg)

        training_rows += len(df)

        del df, X_pre, X_post, y_class, y_reg

    gc.collect()

print("\nTraining rows processed:", f"{training_rows:,}")

# Save trained models.
models = {
    "pre_departure_classifier": pre_classifier,
    "pre_departure_regressor": pre_regressor,
    "post_departure_classifier": post_classifier,
    "post_departure_regressor": post_regressor
}

for name, model in models.items():

    path = MODEL_DIR / f"{name}.joblib"
    joblib.dump(model, path)

    print("Saved:", path.name)

# ---------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("VALIDATION ON 2024")
print("=" * 70)

validation_rows = 0

y_class_parts = []
y_reg_parts = []

pre_probability_parts = []
post_probability_parts = []

pre_prediction_parts = []
post_prediction_parts = []

for file_index, file_path in enumerate(
    validation_files,
    start=1
):

    print(
        f"\nValidation file [{file_index}/12]: "
        f"{file_path.name}"
    )

    parquet_file = pq.ParquetFile(file_path)

    columns = (
        BASE_COLUMNS +
        POST_COLUMNS +
        TARGET_COLUMNS
    )

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=columns,
        use_threads=False
    ):

        df = batch.to_pandas()

        y_class = df["ArrDel15"].to_numpy(dtype=np.int8)
        y_reg = df["ArrDelay"].to_numpy(dtype=np.float64)

        X_pre = prepare_matrix(df, post=False)
        X_post = prepare_matrix(df, post=True)

        pre_probability = pre_classifier.predict_proba(
            X_pre
        )[:, 1]

        post_probability = post_classifier.predict_proba(
            X_post
        )[:, 1]

        pre_prediction = pre_regressor.predict(X_pre)
        post_prediction = post_regressor.predict(X_post)

        y_class_parts.append(y_class)
        y_reg_parts.append(y_reg)

        pre_probability_parts.append(
            pre_probability.astype(np.float32)
        )

        post_probability_parts.append(
            post_probability.astype(np.float32)
        )

        pre_prediction_parts.append(
            pre_prediction.astype(np.float32)
        )

        post_prediction_parts.append(
            post_prediction.astype(np.float32)
        )

        validation_rows += len(df)

        del (
            df, X_pre, X_post,
            y_class, y_reg,
            pre_probability, post_probability,
            pre_prediction, post_prediction
        )

    gc.collect()

print("\nValidation rows processed:", f"{validation_rows:,}")

# Combine validation outputs.
y_class = np.concatenate(y_class_parts)
y_reg = np.concatenate(y_reg_parts)

pre_probability = np.concatenate(pre_probability_parts)
post_probability = np.concatenate(post_probability_parts)

pre_prediction = np.concatenate(pre_prediction_parts)
post_prediction = np.concatenate(post_prediction_parts)

# Classification predictions use probability threshold 0.5.
pre_class_prediction = (
    pre_probability >= 0.5
).astype(np.int8)

post_class_prediction = (
    post_probability >= 0.5
).astype(np.int8)


def classification_metrics(name, actual, predicted, probability):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {
        "Model": name,
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1": f1_score(
            actual, predicted, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(actual, probability),
        "PR_AUC": average_precision_score(actual, probability),
        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp)
    }


def regression_metrics(name, actual, predicted):

    mse = mean_squared_error(actual, predicted)

    return {
        "Model": name,
        "MAE_Minutes": mean_absolute_error(actual, predicted),
        "RMSE_Minutes": np.sqrt(mse),
        "R2": r2_score(actual, predicted)
    }


classification_results = [
    classification_metrics(
        "Pre_Departure_Classifier",
        y_class,
        pre_class_prediction,
        pre_probability
    ),
    classification_metrics(
        "Post_Departure_Classifier",
        y_class,
        post_class_prediction,
        post_probability
    )
]

regression_results = [
    regression_metrics(
        "Pre_Departure_Regressor",
        y_reg,
        pre_prediction
    ),
    regression_metrics(
        "Post_Departure_Regressor",
        y_reg,
        post_prediction
    )
]

classification_path = (
    REPORT_DIR / "baseline_classification_results.csv"
)

regression_path = (
    REPORT_DIR / "baseline_regression_results.csv"
)

pd.DataFrame(classification_results).to_csv(
    classification_path,
    index=False
)

pd.DataFrame(regression_results).to_csv(
    regression_path,
    index=False
)

print("\n" + "=" * 70)
print("CLASSIFICATION RESULTS - 2024")
print("=" * 70)

print(
    pd.DataFrame(classification_results)
    .round(5)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("REGRESSION RESULTS - 2024")
print("=" * 70)

print(
    pd.DataFrame(regression_results)
    .round(5)
    .to_string(index=False)
)

print("\nReports saved:")
print(classification_path)
print(regression_path)

print("\nBaseline training and validation completed.")

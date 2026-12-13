
from pathlib import Path
import gc
import json
import math
import tempfile

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score
)


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
MODEL_DIR = PROJECT_DIR / "models"
FINAL_MODEL_DIR = MODEL_DIR / "final_2022_2024"
REPORT_DIR = PROJECT_DIR / "reports"

ARTIFACT_PATH = MODEL_DIR / "preprocessing_artifacts.joblib"
METADATA_PATH = FINAL_MODEL_DIR / "final_model_metadata.json"

BATCH_SIZE = 100_000
TEST_YEAR = 2025

PRE_THRESHOLD = 0.51
POST_THRESHOLD = 0.50

CLASSIFICATION_REPORT = REPORT_DIR / "final_2025_classification_results.csv"
REGRESSION_REPORT = REPORT_DIR / "final_2025_regression_results.csv"
MARKDOWN_REPORT = REPORT_DIR / "final_2025_evaluation_report.md"


# =========================================================
# SAFETY CHECKS
# =========================================================

print("=" * 75)
print("FINAL MODEL EVALUATION — 2025 UNSEEN TEST DATA")
print("=" * 75)

for path in [ARTIFACT_PATH, METADATA_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")

model_paths = {
    "pre_classifier": FINAL_MODEL_DIR / "final_pre_departure_classifier.joblib",
    "pre_regressor": FINAL_MODEL_DIR / "final_pre_departure_regressor.joblib",
    "post_classifier": FINAL_MODEL_DIR / "final_post_departure_classifier.joblib",
    "post_regressor": FINAL_MODEL_DIR / "final_post_departure_regressor.joblib",
}

for name, path in model_paths.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing model: {path}")

# Do not overwrite existing reports.
for path in [CLASSIFICATION_REPORT, REGRESSION_REPORT, MARKDOWN_REPORT]:
    if path.exists():
        raise FileExistsError(
            f"Report already exists; refusing to overwrite: {path}"
        )

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# VERIFY TRAINING METADATA
# =========================================================

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

if metadata["training_years"] != [2022, 2023, 2024]:
    raise ValueError("Final models do not have expected training years.")

if metadata["training_rows"] != 20_240_662:
    raise ValueError("Unexpected final training row count.")

if metadata["test_year_used_for_training"] is not False:
    raise ValueError("Metadata does not confirm 2025 was excluded.")

print("Training metadata verified.")
print("Training years:", metadata["training_years"])
print("Training rows:", f'{metadata["training_rows"]:,}')
print("2025 used for training:", metadata["test_year_used_for_training"])


# =========================================================
# LOAD FINAL MODELS AND PREPROCESSING
# =========================================================

artifacts = joblib.load(ARTIFACT_PATH)

if artifacts["training_years"] != [2022, 2023, 2024]:
    raise ValueError("Preprocessing artifact training years mismatch.")

if artifacts["training_rows"] != 20_240_662:
    raise ValueError("Preprocessing artifact row count mismatch.")

if artifacts["batch_size"] != BATCH_SIZE:
    raise ValueError("Preprocessing batch size mismatch.")

CATEGORICAL_FEATURES = artifacts["categorical_features"]
PRE_NUMERIC_FEATURES = artifacts["pre_numeric_features"]
POST_NUMERIC_FEATURES = artifacts["post_numeric_features"]

encoder = artifacts["encoder"]
pre_scaler = artifacts["pre_scaler"]
post_scaler = artifacts["post_scaler"]

pre_classifier = joblib.load(model_paths["pre_classifier"])
pre_regressor = joblib.load(model_paths["pre_regressor"])
post_classifier = joblib.load(model_paths["post_classifier"])
post_regressor = joblib.load(model_paths["post_regressor"])

EXPECTED_PRE_FEATURES = (
    len(encoder.get_feature_names_out())
    + pre_scaler.n_features_in_
)

EXPECTED_POST_FEATURES = (
    len(encoder.get_feature_names_out())
    + post_scaler.n_features_in_
)

if EXPECTED_PRE_FEATURES != 783:
    raise ValueError("Unexpected pre-departure feature count.")

if EXPECTED_POST_FEATURES != 789:
    raise ValueError("Unexpected post-departure feature count.")

for model in [pre_classifier, pre_regressor]:
    if model.n_features_in_ != EXPECTED_PRE_FEATURES:
        raise ValueError("Pre model feature dimension mismatch.")

for model in [post_classifier, post_regressor]:
    if model.n_features_in_ != EXPECTED_POST_FEATURES:
        raise ValueError("Post model feature dimension mismatch.")

if not np.array_equal(pre_classifier.classes_, [0, 1]):
    raise ValueError("Unexpected pre-classifier classes.")

if not np.array_equal(post_classifier.classes_, [0, 1]):
    raise ValueError("Unexpected post-classifier classes.")

print("\nFinal models and preprocessing loaded successfully.")
print("Pre features:", EXPECTED_PRE_FEATURES)
print("Post features:", EXPECTED_POST_FEATURES)


# =========================================================
# FEATURE ENGINEERING
# Same logic as final training script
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
        EXPECTED_POST_FEATURES if post
        else EXPECTED_PRE_FEATURES
    )

    if result.shape[1] != expected:
        raise ValueError(
            f"Feature dimension mismatch: expected {expected}, "
            f"got {result.shape[1]}"
        )

    return result


# =========================================================
# FIND AND VERIFY 2025 FILES
# =========================================================

test_files = sorted(DATA_DIR.glob("2025_*.parquet"))

if len(test_files) != 12:
    raise ValueError(
        f"Expected 12 monthly 2025 files, found {len(test_files)}"
    )

expected_names = [
    f"2025_{month:02d}.parquet"
    for month in range(1, 13)
]

actual_names = [p.name for p in test_files]

if actual_names != expected_names:
    raise ValueError(
        "2025 monthly file names are incomplete or unexpected."
    )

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

TARGET_COLUMNS = ["ArrDel15", "ArrDelay"]

REQUIRED_COLUMNS = BASE_COLUMNS + POST_COLUMNS + TARGET_COLUMNS

total_rows = 0

for file_path in test_files:

    parquet_file = pq.ParquetFile(file_path)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in parquet_file.schema.names
    ]

    if missing:
        raise ValueError(
            f"{file_path.name} is missing columns: {missing}"
        )

    total_rows += parquet_file.metadata.num_rows

if total_rows == 0:
    raise ValueError("No 2025 test rows found.")

print("\n2025 test files:", len(test_files))
print("2025 test rows:", f"{total_rows:,}")
print("Batch size:", f"{BATCH_SIZE:,}")


# =========================================================
# EVALUATION
# =========================================================

def run_evaluation():

    classification_counts = np.zeros(
        (2, 4),
        dtype=np.int64
    )

    regression_totals = {
        "pre": {
            "n": 0,
            "sum_y": 0.0,
            "sum_y2": 0.0,
            "abs_error": 0.0,
            "squared_error": 0.0
        },
        "post": {
            "n": 0,
            "sum_y": 0.0,
            "sum_y2": 0.0,
            "abs_error": 0.0,
            "squared_error": 0.0
        }
    }

    processed_rows = 0
    file_count = 0

    with tempfile.TemporaryDirectory(
        prefix="final_2025_eval_",
        dir=REPORT_DIR
    ) as temp_dir:

        temp_dir = Path(temp_dir)

        y_mem = np.memmap(
            temp_dir / "y_class.dat",
            dtype=np.int8,
            mode="w+",
            shape=(total_rows,)
        )

        pre_prob_mem = np.memmap(
            temp_dir / "pre_prob.dat",
            dtype=np.float32,
            mode="w+",
            shape=(total_rows,)
        )

        post_prob_mem = np.memmap(
            temp_dir / "post_prob.dat",
            dtype=np.float32,
            mode="w+",
            shape=(total_rows,)
        )

        for file_path in test_files:

            file_count += 1

            print(
                f"\n[{file_count}/12] Evaluating: {file_path.name}"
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
                    raise ValueError(
                        "ArrDel15 contains values other than 0/1."
                    )

                if not np.isfinite(y_reg).all():
                    raise ValueError(
                        "ArrDelay contains non-finite values."
                    )

                X_pre = prepare_matrix(df, post=False)
                X_post = prepare_matrix(df, post=True)

                pre_prob = pre_classifier.predict_proba(X_pre)[:, 1]
                post_prob = post_classifier.predict_proba(X_post)[:, 1]

                pre_prediction = pre_regressor.predict(X_pre)
                post_prediction = post_regressor.predict(X_post)

                if not (
                    np.isfinite(pre_prob).all()
                    and np.isfinite(post_prob).all()
                    and np.isfinite(pre_prediction).all()
                    and np.isfinite(post_prediction).all()
                ):
                    raise ValueError(
                        "Non-finite model predictions detected."
                    )

                pre_class_prediction = (
                    pre_prob >= PRE_THRESHOLD
                ).astype(np.int8)

                post_class_prediction = (
                    post_prob >= POST_THRESHOLD
                ).astype(np.int8)

                # Confusion matrix counts: TN, FP, FN, TP
                for index, prediction in enumerate([
                    pre_class_prediction,
                    post_class_prediction
                ]):

                    counts = np.bincount(
                        y_class.astype(np.int64) * 2
                        + prediction.astype(np.int64),
                        minlength=4
                    )

                    classification_counts[index] += counts

                start = processed_rows
                end = start + len(df)

                y_mem[start:end] = y_class
                pre_prob_mem[start:end] = pre_prob
                post_prob_mem[start:end] = post_prob

                # Accumulate regression metrics without retaining
                # all predictions in RAM.
                for key, prediction in [
                    ("pre", pre_prediction),
                    ("post", post_prediction)
                ]:

                    errors = (
                        prediction.astype(np.float64) - y_reg
                    )

                    totals = regression_totals[key]

                    totals["n"] += len(y_reg)
                    totals["sum_y"] += np.sum(
                        y_reg,
                        dtype=np.float64
                    )
                    totals["sum_y2"] += np.sum(
                        y_reg * y_reg,
                        dtype=np.float64
                    )
                    totals["abs_error"] += np.sum(
                        np.abs(errors),
                        dtype=np.float64
                    )
                    totals["squared_error"] += np.sum(
                        errors * errors,
                        dtype=np.float64
                    )

                processed_rows = end

                del (
                    df, y_class, y_reg,
                    X_pre, X_post,
                    pre_prob, post_prob,
                    pre_prediction, post_prediction,
                    pre_class_prediction, post_class_prediction
                )

            gc.collect()

            print(
                "Total rows processed:",
                f"{processed_rows:,}",
                "/",
                f"{total_rows:,}"
            )

        if processed_rows != total_rows:
            raise ValueError(
                f"Processed {processed_rows:,} rows, "
                f"expected {total_rows:,}"
            )

        y_mem.flush()
        pre_prob_mem.flush()
        post_prob_mem.flush()

        print("\nCalculating final classification metrics...")

        classification_rows = []

        for index, name, threshold, probability_mem in [
            (0, "Pre-departure", PRE_THRESHOLD, pre_prob_mem),
            (1, "Post-departure", POST_THRESHOLD, post_prob_mem)
        ]:

            tn, fp, fn, tp = (
                int(value)
                for value in classification_counts[index]
            )

            predictions = (
                np.asarray(probability_mem) >= threshold
            ).astype(np.int8)

            accuracy = accuracy_score(y_mem, predictions)

            precision = precision_score(
                y_mem,
                predictions,
                zero_division=0
            )

            recall = recall_score(
                y_mem,
                predictions,
                zero_division=0
            )

            f1 = f1_score(
                y_mem,
                predictions,
                zero_division=0
            )

            balanced_accuracy = balanced_accuracy_score(
                y_mem,
                predictions
            )

            specificity = (
                tn / (tn + fp)
                if (tn + fp) else 0.0
            )

            roc_auc = roc_auc_score(
                y_mem,
                probability_mem
            )

            pr_auc = average_precision_score(
                y_mem,
                probability_mem
            )

            classification_rows.append({
                "model": name,
                "threshold": threshold,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "specificity": specificity,
                "f1": f1,
                "balanced_accuracy": balanced_accuracy,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "true_negative": tn,
                "false_positive": fp,
                "false_negative": fn,
                "true_positive": tp
            })

            print(f"\n{name} classification")
            print("Threshold:", threshold)
            print("Accuracy:", round(accuracy, 6))
            print("Precision:", round(precision, 6))
            print("Recall:", round(recall, 6))
            print("Specificity:", round(specificity, 6))
            print("F1:", round(f1, 6))
            print("Balanced accuracy:", round(balanced_accuracy, 6))
            print("ROC-AUC:", round(roc_auc, 6))
            print("PR-AUC:", round(pr_auc, 6))
            print("Confusion matrix:")
            print(f"TN={tn:,} | FP={fp:,}")
            print(f"FN={fn:,} | TP={tp:,}")

            del predictions

        classification_df = pd.DataFrame(classification_rows)

        print("\nCalculating regression metrics...")

        regression_rows = []

        for name, totals in regression_totals.items():

            n = totals["n"]

            if n != total_rows:
                raise ValueError(
                    f"{name} regression count mismatch."
                )

            mae = totals["abs_error"] / n
            rmse = math.sqrt(
                totals["squared_error"] / n
            )

            sst = (
                totals["sum_y2"]
                - (totals["sum_y"] ** 2 / n)
            )

            r2 = (
                1.0 - totals["squared_error"] / sst
                if sst > 0 else float("nan")
            )

            display_name = (
                "Pre-departure" if name == "pre"
                else "Post-departure"
            )

            regression_rows.append({
                "model": display_name,
                "rows": n,
                "mae_minutes": mae,
                "rmse_minutes": rmse,
                "r2": r2
            })

            print(f"\n{display_name} regression")
            print("MAE:", round(mae, 6), "minutes")
            print("RMSE:", round(rmse, 6), "minutes")
            print("R2:", round(r2, 6))

        regression_df = pd.DataFrame(regression_rows)

        # -------------------------------------------------
        # IMPORTANT: CLOSE ALL MEMORY MAPS BEFORE CLEANUP
        # -------------------------------------------------

        del probability_mem

        for mem in (y_mem, pre_prob_mem, post_prob_mem):
            mem.flush()
            mem._mmap.close()

        del y_mem, pre_prob_mem, post_prob_mem
        gc.collect()

    return classification_df, regression_df


# =========================================================
# RUN AND SAVE RESULTS
# =========================================================

classification_df, regression_df = run_evaluation()

classification_df.to_csv(
    CLASSIFICATION_REPORT,
    index=False
)

regression_df.to_csv(
    REGRESSION_REPORT,
    index=False
)

report = []

report.append("# Final Flight Delay Model Evaluation — 2025")
report.append("")
report.append("## Test dataset")
report.append("")
report.append(f"- Test year: {TEST_YEAR}")
report.append(f"- Monthly files: {len(test_files)}")
report.append(f"- Total test rows: {total_rows:,}")
report.append("- Training years: 2022–2024")
report.append("- 2025 used for training: No")
report.append(f"- Batch size: {BATCH_SIZE:,}")
report.append("")
report.append("## Classification results")
report.append("")
report.append(classification_df.to_markdown(index=False))
report.append("")
report.append("## Regression results")
report.append("")
report.append(regression_df.to_markdown(index=False))
report.append("")
report.append("## Evaluation notes")
report.append("")
report.append(
    "- The pre-departure classification threshold is fixed at 0.51. "
    "It was selected during earlier 2024 validation experiments "
    "and transferred to the final refitted model."
)
report.append(
    "- The post-departure classification threshold is fixed at 0.50."
)
report.append(
    "- Neither threshold was adjusted using 2025 test results."
)
report.append(
    "- Regression MAE and RMSE are measured in arrival-delay minutes."
)
report.append(
    "- Negative regression predictions are retained; they can represent "
    "predicted early arrivals."
)
report.append(
    "- The 2025 results are an independent yearly test of the final models."
)

MARKDOWN_REPORT.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n" + "=" * 75)
print("FINAL 2025 EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 75)
print("Test rows:", f"{total_rows:,}")
print("Classification report:", CLASSIFICATION_REPORT)
print("Regression report:", REGRESSION_REPORT)
print("Full report:", MARKDOWN_REPORT)
print("2025 was NOT used for training or threshold tuning.")

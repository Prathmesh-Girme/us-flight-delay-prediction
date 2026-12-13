
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_DIR / "reports"

PROBABILITY_FILE = (
    REPORTS_DIR /
    "pre_departure_class_weighted_validation_2024_probabilities.npy"
)

TARGET_FILE = (
    REPORTS_DIR /
    "pre_departure_class_weighted_validation_2024_targets.npy"
)

OUTPUT_FILE = (
    REPORTS_DIR /
    "pre_departure_class_weighted_threshold_results_2024.csv"
)

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_FILE}\n"
        "Rename or preserve the existing report before rerunning."
    )


# =========================================================
# LOAD VALIDATION PREDICTIONS
# =========================================================

print("=" * 70)
print("CLASS-WEIGHTED MODEL - THRESHOLD OPTIMIZATION")
print("=" * 70)

probabilities = np.load(PROBABILITY_FILE)
y_true = np.load(TARGET_FILE)

probabilities = np.asarray(probabilities).reshape(-1)
y_true = np.asarray(y_true).reshape(-1).astype(np.int8)

if len(probabilities) != len(y_true):
    raise ValueError("Prediction and target lengths do not match.")

if not np.isfinite(probabilities).all():
    raise ValueError("Probabilities contain non-finite values.")

if not np.isin(y_true, [0, 1]).all():
    raise ValueError("Unexpected target values.")

total = len(y_true)
positive_count = int(np.count_nonzero(y_true == 1))
negative_count = total - positive_count

print("Validation records:", f"{total:,}")
print("Delayed flights:", f"{positive_count:,}")
print("Non-delayed flights:", f"{negative_count:,}")
print("Delayed-flight rate:", f"{positive_count / total:.4%}")


# =========================================================
# PROBABILITY DISTRIBUTION
# =========================================================

print("\nPROBABILITY DISTRIBUTION")
print("-" * 50)

percentiles = [0, 10, 25, 50, 75, 90, 95, 99, 100]

for p, value in zip(
    percentiles,
    np.percentile(probabilities, percentiles)
):
    print(f"{p:>3}%: {value:.6f}")


# =========================================================
# THRESHOLD EVALUATION
# =========================================================

thresholds = np.round(
    np.arange(0.05, 0.951, 0.01),
    2
)

results = []

for threshold in thresholds:

    y_pred = probabilities >= threshold

    tp = int(np.count_nonzero((y_pred == 1) & (y_true == 1)))
    fp = int(np.count_nonzero((y_pred == 1) & (y_true == 0)))
    fn = int(np.count_nonzero((y_pred == 0) & (y_true == 1)))
    tn = int(np.count_nonzero((y_pred == 0) & (y_true == 0)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    accuracy = (tp + tn) / total

    balanced_accuracy = (recall + specificity) / 2

    results.append({
        "threshold": float(threshold),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp
    })


# =========================================================
# SAVE RESULTS
# =========================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# =========================================================
# DISPLAY TOP RESULTS
# =========================================================

display_columns = [
    "threshold",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "specificity",
    "balanced_accuracy"
]

top_results = results_df.sort_values(
    "f1_score",
    ascending=False
).head(10)

print("\nTOP 10 THRESHOLDS BY F1-SCORE")
print("-" * 100)

print(
    top_results[display_columns].to_string(
        index=False,
        formatters={
            col: "{:.4f}".format
            for col in display_columns
        }
    )
)


# =========================================================
# BEST F1 THRESHOLD
# =========================================================

best = results_df.loc[
    results_df["f1_score"].idxmax()
]

print("\nBEST F1 THRESHOLD")
print("-" * 60)

print(f"Threshold:          {best['threshold']:.2f}")
print(f"Accuracy:           {best['accuracy']:.4f}")
print(f"Precision:          {best['precision']:.4f}")
print(f"Recall:             {best['recall']:.4f}")
print(f"F1-score:           {best['f1_score']:.4f}")
print(f"Specificity:        {best['specificity']:.4f}")
print(f"Balanced accuracy:  {best['balanced_accuracy']:.4f}")

print("\nConfusion matrix counts:")
print("True negatives:", f"{int(best['true_negative']):,}")
print("False positives:", f"{int(best['false_positive']):,}")
print("False negatives:", f"{int(best['false_negative']):,}")
print("True positives:", f"{int(best['true_positive']):,}")

print("\nSaved report:")
print(OUTPUT_FILE)

print("\nThreshold optimization completed successfully.")

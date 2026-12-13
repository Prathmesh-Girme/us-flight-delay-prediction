
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ============================================================
# CLASS-WEIGHTED PRE-DEPARTURE CLASSIFIER
# THRESHOLD EVALUATION ON 2024 VALIDATION DATA
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_DIR / "reports"

PROBABILITIES_FILE = (
    REPORTS_DIR /
    "pre_departure_class_weighted_validation_2024_probabilities.npy"
)

TARGETS_FILE = (
    REPORTS_DIR /
    "pre_departure_class_weighted_validation_2024_targets.npy"
)

OUTPUT_FILE = (
    REPORTS_DIR /
    "pre_departure_class_weighted_threshold_results_2024.csv"
)

# ------------------------------------------------------------
# SAFETY CHECKS
# ------------------------------------------------------------

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_FILE}\n"
        "Do not overwrite it. Preserve the existing results first."
    )

if not PROBABILITIES_FILE.exists():
    raise FileNotFoundError(PROBABILITIES_FILE)

if not TARGETS_FILE.exists():
    raise FileNotFoundError(TARGETS_FILE)

# ------------------------------------------------------------
# LOAD SAVED VALIDATION PREDICTIONS
# ------------------------------------------------------------

print("=" * 65)
print("CLASS-WEIGHTED THRESHOLD EVALUATION")
print("=" * 65)

probabilities = np.load(PROBABILITIES_FILE)
y_true = np.load(TARGETS_FILE).astype(int)

if len(probabilities) != len(y_true):
    raise ValueError("Probability and target array lengths do not match.")

if not np.isfinite(probabilities).all():
    raise ValueError("Probability array contains invalid values.")

if not np.isin(y_true, [0, 1]).all():
    raise ValueError("Targets must contain only 0 and 1.")

print(f"Validation records: {len(y_true):,}")
print(f"Actual delayed flights: {np.sum(y_true == 1):,}")
print(f"Actual non-delayed flights: {np.sum(y_true == 0):,}")

# ------------------------------------------------------------
# EVALUATE THRESHOLDS
# ------------------------------------------------------------

thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

results = []

for threshold in thresholds:

    y_pred = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    specificity = tn / (tn + fp) if (tn + fp) else 0

    balanced_accuracy = (recall + specificity) / 2

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    })

# ------------------------------------------------------------
# SAVE RESULTS
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(OUTPUT_FILE, index=False)

# ------------------------------------------------------------
# DISPLAY BEST THRESHOLDS
# ------------------------------------------------------------

best_f1 = results_df.loc[results_df["f1"].idxmax()]

best_balanced = results_df.loc[
    results_df["balanced_accuracy"].idxmax()
]

print("\n" + "=" * 65)
print("BEST THRESHOLD BY F1 SCORE")
print("=" * 65)

print(best_f1.to_string())

print("\n" + "=" * 65)
print("BEST THRESHOLD BY BALANCED ACCURACY")
print("=" * 65)

print(best_balanced.to_string())

# ------------------------------------------------------------
# DISPLAY IMPORTANT THRESHOLDS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("SELECTED THRESHOLD COMPARISON")
print("=" * 65)

selected_thresholds = [0.35, 0.40, 0.41, 0.42, 0.45, 0.50, 0.55, 0.60]

comparison = results_df[
    results_df["threshold"].isin(selected_thresholds)
]

print(comparison.to_string(index=False))

print("\n" + "=" * 65)
print("EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 65)

print(f"Results saved to:\n{OUTPUT_FILE}")

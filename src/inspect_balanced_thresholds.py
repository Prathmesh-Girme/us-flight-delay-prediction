
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"

PROBABILITY_FILE = (
    REPORTS_DIR / "pre_departure_validation_2024_probabilities.npy"
)
TARGET_FILE = (
    REPORTS_DIR / "pre_departure_validation_2024_targets.npy"
)

OUTPUT_FILE = (
    REPORTS_DIR / "pre_departure_balanced_threshold_comparison.csv"
)

# Inspect the region around the current best threshold.
THRESHOLDS = [
    round(x, 2) for x in np.arange(0.36, 0.47, 0.01)
]
THRESHOLDS.append(0.50)


# ---------------------------------------------------------
# LOAD EXISTING VALIDATION PREDICTIONS
# ---------------------------------------------------------

print("=" * 65)
print("BALANCED THRESHOLD COMPARISON")
print("=" * 65)

if not PROBABILITY_FILE.exists():
    raise FileNotFoundError(PROBABILITY_FILE)

if not TARGET_FILE.exists():
    raise FileNotFoundError(TARGET_FILE)

probabilities = np.load(PROBABILITY_FILE)
y_true = np.load(TARGET_FILE)

probabilities = np.asarray(probabilities).reshape(-1)
y_true = np.asarray(y_true).reshape(-1).astype(int)

if len(probabilities) != len(y_true):
    raise ValueError("Prediction and target lengths do not match.")

if not np.isfinite(probabilities).all():
    raise ValueError("Probabilities contain non-finite values.")

if not np.isin(y_true, [0, 1]).all():
    raise ValueError("Targets contain values other than 0 and 1.")

print(f"Validation records: {len(y_true):,}")
print(f"Delayed-flight rate: {y_true.mean():.4%}")
print(f"Thresholds to inspect: {len(THRESHOLDS)}")


# ---------------------------------------------------------
# EVALUATE THRESHOLDS
# ---------------------------------------------------------

results = []

for threshold in THRESHOLDS:

    y_pred = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    accuracy = accuracy_score(y_true, y_pred)

    specificity = tn / (tn + fp) if (tn + fp) else 0

    balanced_accuracy = balanced_accuracy_score(
        y_true, y_pred
    )

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    })


# ---------------------------------------------------------
# DISPLAY AND SAVE
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "threshold"
).reset_index(drop=True)

results_df.to_csv(OUTPUT_FILE, index=False)

display_columns = [
    "threshold",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "specificity",
    "balanced_accuracy",
]

print("\nTHRESHOLD COMPARISON")
print("-" * 100)

print(
    results_df[display_columns].to_string(
        index=False,
        formatters={
            col: "{:.4f}".format
            for col in display_columns
        }
    )
)

best_row = results_df.loc[
    results_df["f1_score"].idxmax()
]

print("\nBEST F1 RESULT IN THIS COMPARISON")
print("-" * 100)
print(f"Threshold:          {best_row['threshold']:.2f}")
print(f"Precision:          {best_row['precision']:.4f}")
print(f"Recall:             {best_row['recall']:.4f}")
print(f"F1-score:           {best_row['f1_score']:.4f}")
print(f"Specificity:        {best_row['specificity']:.4f}")
print(f"Balanced accuracy:  {best_row['balanced_accuracy']:.4f}")
print(f"True positives:     {int(best_row['true_positive']):,}")
print(f"False positives:    {int(best_row['false_positive']):,}")
print(f"False negatives:    {int(best_row['false_negative']):,}")
print(f"True negatives:     {int(best_row['true_negative']):,}")

print("\nSaved report:")
print(OUTPUT_FILE)

print("\nExperiment completed successfully.")

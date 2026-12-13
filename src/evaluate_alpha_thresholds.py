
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

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_DIR / "reports"

ALPHA_TAGS = [
    "0p00001",
    "0p0001",
    "0p001",
]

OUTPUT_PATH = REPORT_DIR / "pre_classifier_alpha_threshold_comparison_2024.csv"

if OUTPUT_PATH.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_PATH}\n"
        "Protecting previous results."
    )

thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

all_results = []

print("=" * 70)
print("ALPHA MODELS - THRESHOLD OPTIMIZATION")
print("=" * 70)

for tag in ALPHA_TAGS:

    probability_path = (
        REPORT_DIR /
        f"pre_classifier_alpha_{tag}_probabilities_2024.npy"
    )

    target_path = (
        REPORT_DIR /
        f"pre_classifier_alpha_{tag}_targets_2024.npy"
    )

    if not probability_path.exists():
        raise FileNotFoundError(probability_path)

    if not target_path.exists():
        raise FileNotFoundError(target_path)

    probabilities = np.load(probability_path)
    y_true = np.load(target_path).astype(np.int8)

    if len(probabilities) != len(y_true):
        raise ValueError(f"Array length mismatch for alpha {tag}")

    print(f"\nEvaluating alpha: {tag}")
    print(f"Validation records: {len(y_true):,}")

    for threshold in thresholds:

        y_pred = (probabilities >= threshold).astype(np.int8)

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

        specificity = (
            tn / (tn + fp) if (tn + fp) else 0
        )

        balanced_accuracy = (
            recall + specificity
        ) / 2

        all_results.append({
            "alpha_tag": tag,
            "threshold": threshold,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision,
            "recall": recall,
            "f1": f1_score(
                y_true, y_pred, zero_division=0
            ),
            "specificity": specificity,
            "balanced_accuracy": balanced_accuracy,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        })

    del probabilities, y_true

results_df = pd.DataFrame(all_results)

results_df.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 70)
print("BEST F1 THRESHOLD FOR EACH ALPHA")
print("=" * 70)

for tag in ALPHA_TAGS:

    subset = results_df[
        results_df["alpha_tag"] == tag
    ]

    best = subset.loc[subset["f1"].idxmax()]

    print(f"\nAlpha: {tag}")
    print(best.to_string())

print("\n" + "=" * 70)
print("BEST BALANCED ACCURACY FOR EACH ALPHA")
print("=" * 70)

for tag in ALPHA_TAGS:

    subset = results_df[
        results_df["alpha_tag"] == tag
    ]

    best = subset.loc[
        subset["balanced_accuracy"].idxmax()
    ]

    print(f"\nAlpha: {tag}")
    print(best.to_string())

print("\n" + "=" * 70)
print("OVERALL BEST F1 CONFIGURATION")
print("=" * 70)

best_overall = results_df.loc[
    results_df["f1"].idxmax()
]

print(best_overall.to_string())

print("\nResults saved:")
print(OUTPUT_PATH)

print("\nTHRESHOLD EVALUATION COMPLETED SUCCESSFULLY.")

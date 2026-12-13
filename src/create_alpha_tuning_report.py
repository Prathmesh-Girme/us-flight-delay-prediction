
from pathlib import Path
import pandas as pd
from datetime import datetime

# ============================================================
# EXPERIMENT 5: ALPHA REGULARIZATION TUNING REPORT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"

THRESHOLD_RESULTS = (
    REPORT_DIR / "pre_classifier_alpha_threshold_comparison_2024.csv"
)

FIXED_THRESHOLD_RESULTS = (
    REPORT_DIR / "pre_classifier_alpha_comparison_2024.csv"
)

OUTPUT_REPORT = REPORT_DIR / "pre_classifier_alpha_tuning_report.md"

# ============================================================
# VALIDATE INPUT FILES
# ============================================================

if not THRESHOLD_RESULTS.exists():
    raise FileNotFoundError(
        f"Missing threshold results: {THRESHOLD_RESULTS}"
    )

threshold_df = pd.read_csv(THRESHOLD_RESULTS)

if threshold_df.empty:
    raise ValueError("Threshold comparison CSV is empty.")

fixed_df = None
if FIXED_THRESHOLD_RESULTS.exists():
    fixed_df = pd.read_csv(FIXED_THRESHOLD_RESULTS)

# ============================================================
# DISPLAY TABLE FORMATTING
# ============================================================

def find_column(df, possible_names):
    for name in possible_names:
        if name in df.columns:
            return name
    return None


alpha_col = find_column(
    threshold_df,
    ["alpha_tag", "alpha", "Alpha"]
)

threshold_col = find_column(
    threshold_df,
    ["threshold", "Threshold"]
)

f1_col = find_column(
    threshold_df,
    ["f1", "F1"]
)

balanced_col = find_column(
    threshold_df,
    ["balanced_accuracy", "Balanced Accuracy"]
)

if not all([alpha_col, threshold_col, f1_col, balanced_col]):
    raise ValueError(
        "Expected alpha, threshold, F1 and balanced_accuracy "
        "columns were not found. Inspect the CSV structure."
    )

# Normalize alpha labels.
def format_alpha(value):
    text = str(value).replace("0p", "0.")
    return text


threshold_df["alpha_display"] = threshold_df[alpha_col].apply(
    format_alpha
)

# Find best F1 and best balanced accuracy for each alpha.
best_f1_rows = (
    threshold_df.loc[
        threshold_df.groupby(alpha_col)[f1_col].idxmax()
    ]
    .sort_values(alpha_col)
)

best_balanced_rows = (
    threshold_df.loc[
        threshold_df.groupby(alpha_col)[balanced_col].idxmax()
    ]
    .sort_values(alpha_col)
)

overall_best = threshold_df.loc[threshold_df[f1_col].idxmax()]

# ============================================================
# MARKDOWN TABLE GENERATION
# ============================================================

def percentage(value):
    return f"{float(value) * 100:.2f}%"


def metric_value(row, column):
    return float(row[column])


def create_result_table(df):
    lines = [
        "| Alpha | Threshold | Accuracy | Precision | Recall | F1 | "
        "Specificity | Balanced Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    ]

    for _, row in df.iterrows():
        alpha = row["alpha_display"]

        lines.append(
            f"| {alpha} "
            f"| {metric_value(row, threshold_col):.2f} "
            f"| {percentage(row['accuracy'])} "
            f"| {percentage(row['precision'])} "
            f"| {percentage(row['recall'])} "
            f"| {metric_value(row, f1_col):.5f} "
            f"| {percentage(row['specificity'])} "
            f"| {percentage(row[balanced_col])} |"

        )

    return "\n".join(lines)


def confusion_matrix_text(row):
    return (
        f"- True Negatives (TN): {int(row['TN']):,}\n"
        f"- False Positives (FP): {int(row['FP']):,}\n"
        f"- False Negatives (FN): {int(row['FN']):,}\n"
        f"- True Positives (TP): {int(row['TP']):,}"
    )


# ============================================================
# SELECTED CONFIGURATION
# ============================================================

selected = overall_best

selected_alpha = selected["alpha_display"]
selected_threshold = float(selected[threshold_col])

# Identify alpha 0.0001 reference for comparison.
reference = best_f1_rows[
    best_f1_rows["alpha_display"] == "0.0001"
]

if not reference.empty:
    reference = reference.iloc[0]
    f1_difference = float(selected[f1_col]) - float(reference[f1_col])
    balanced_difference = (
        float(selected[balanced_col])
        - float(reference[balanced_col])
    )
else:
    reference = None
    f1_difference = None
    balanced_difference = None

# ============================================================
# CREATE REPORT
# ============================================================

report = f"""# Experiment 5: Pre-Departure Classifier Alpha Regularization Tuning

## 1. Experiment Overview

**Objective:** Evaluate the effect of the SGDClassifier regularization parameter
(alpha) on the pre-departure flight delay classification model.

The experiment compares three alpha values:

- 0.00001
- 0.0001
- 0.001

Each candidate uses class-weighted training and is evaluated using the same
2024 validation dataset.

The purpose is to identify a suitable regularization strength while
monitoring precision, recall, F1-score and balanced accuracy.

## 2. Dataset Strategy

| Dataset | Usage |
|---|---|
| 2022–2023 | Model training |
| 2024 | Validation and model/threshold selection |
| 2025 | Reserved for final testing |

The training and validation preprocessing artifacts were created using
2022–2023 training data.

**2025 data was not used in this experiment.**

Validation records: {int(best_f1_rows.iloc[0]['TN'] + best_f1_rows.iloc[0]['FP'] + best_f1_rows.iloc[0]['FN'] + best_f1_rows.iloc[0]['TP']):,}

## 3. Model and Training Configuration

| Parameter | Configuration |
|---|---|
| Algorithm | SGDClassifier |
| Loss | log_loss |
| Regularization | L2, controlled by alpha |
| Alpha candidates | 0.00001, 0.0001, 0.001 |
| Class weighting | Balanced sample weights |
| Random state | 42 |
| Average coefficients | True |
| Training method | Incremental partial_fit |
| Batch size | 100,000 |
| Training period | 2022–2023 |
| Validation period | 2024 |

### Class weighting

The class weights were calculated from the training labels:

- Class 0 weight: 0.631446
- Class 1 weight: 2.401923

The positive class therefore received approximately 3.80 times the
weight of the negative class.

### Why alpha was tuned

Alpha controls regularization strength:

- Smaller alpha means weaker regularization.
- Larger alpha means stronger regularization.

The purpose is to examine whether changing regularization improves
validation performance and model generalization.

## 4. Threshold Optimization Methodology

Each alpha candidate generated prediction probabilities on the 2024
validation dataset.

Thresholds were evaluated from 0.05 to 0.95 in increments of 0.01.

For each threshold, the experiment calculated:

- Accuracy
- Precision
- Recall
- F1-score
- Specificity
- Balanced accuracy
- Confusion matrix values

Each alpha was evaluated at its own best F1 threshold and best
balanced-accuracy threshold.

## 5. Best F1 Threshold for Each Alpha

{create_result_table(best_f1_rows)}

## 6. Best Balanced Accuracy Threshold for Each Alpha

{create_result_table(best_balanced_rows)}

## 7. Selected Configuration

The best F1 configuration among the tested alpha/threshold combinations:

| Parameter | Selected value |
|---|---|
| Alpha | {selected_alpha} |
| Threshold | {selected_threshold:.2f} |
| Accuracy | {percentage(selected['accuracy'])} |
| Precision | {percentage(selected['precision'])} |
| Recall | {percentage(selected['recall'])} |
| F1-score | {float(selected[f1_col]):.5f} |
| Specificity | {percentage(selected['specificity'])} |
| Balanced accuracy | {percentage(selected[balanced_col])} |

### Confusion Matrix Counts

{confusion_matrix_text(selected)}

### Comparison with alpha 0.0001

"""

if reference is not None:
    report += f"""The best-F1 alpha 0.0001 configuration had:

- Threshold: {float(reference[threshold_col]):.2f}
- F1-score: {float(reference[f1_col]):.5f}
- Balanced accuracy: {percentage(reference[balanced_col])}

The selected configuration's differences compared with alpha 0.0001:

- F1 difference: {f1_difference:+.5f}
- Balanced accuracy difference: {balanced_difference * 100:+.2f} percentage points

"""

report += f"""## 8. Interpretation

The alpha 0.001 candidate achieved the highest F1-score among the
tested configurations.

Its best F1 threshold was {selected_threshold:.2f}.

The result is a modest improvement over alpha 0.0001. It should not be
described as a dramatic model improvement.

The model still generates a substantial number of false positives.
Therefore, its predictions should be interpreted with care.

The best-F1 threshold and best-balanced-accuracy threshold are not
necessarily identical. The choice of threshold depends on the operational
trade-off between detecting delayed flights and avoiding false alarms.

## 9. Important Limitations

1. The search covered alpha values 0.00001, 0.0001 and 0.001 only.
2. Thresholds were searched from 0.05 to 0.95 in increments of 0.01.
3. The selected result is the best among tested configurations, not a
   mathematically proven global optimum.
4. The same 2024 validation period was used repeatedly for model and
   threshold selection. Its metrics are development estimates and may
   be optimistic.
5. The 2025 dataset remains reserved for final testing.
6. A high F1-score does not mean that false alarms are eliminated.
7. The selected model is a linear SGD classifier, not a complex
   nonlinear model.

## 10. Conclusion

The current provisional pre-departure classifier configuration is:

- Algorithm: SGDClassifier
- Loss: log_loss
- Alpha: {selected_alpha}
- Class weighting: Balanced sample weights
- Decision threshold: {selected_threshold:.2f}

This configuration is selected based on the highest F1-score among the
tested candidates.

It remains provisional until the remaining development experiments are
completed and the final evaluation is performed on the untouched 2025 data.

## 11. Reproducibility and Output Files

Threshold comparison:

`reports/pre_classifier_alpha_threshold_comparison_2024.csv`

Fixed-threshold comparison:

`reports/pre_classifier_alpha_comparison_2024.csv`

Model candidates:

- `models/pre_classifier_alpha_0p00001.joblib`
- `models/pre_classifier_alpha_0p0001.joblib`
- `models/pre_classifier_alpha_0p001.joblib`

Validation probability and target arrays are stored under `reports/`.

---

**Experiment:** 5 — Alpha Regularization Tuning  
**Report generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Project:** Flight Delay Prediction
"""

# ============================================================
# SAVE REPORT
# ============================================================

OUTPUT_REPORT.write_text(report, encoding="utf-8")

print("=" * 70)
print("EXPERIMENT 5 REPORT CREATED SUCCESSFULLY")
print("=" * 70)
print(f"\nReport: {OUTPUT_REPORT}")
print(f"Size: {OUTPUT_REPORT.stat().st_size:,} bytes")

print("\nSelected configuration:")
print(f"Alpha: {selected_alpha}")
print(f"Threshold: {selected_threshold:.2f}")
print(f"F1: {float(selected[f1_col]):.5f}")
print(f"Balanced accuracy: {percentage(selected[balanced_col])}")

print("\n2025 data was not accessed.")
print("\nREPORT GENERATION COMPLETED.")

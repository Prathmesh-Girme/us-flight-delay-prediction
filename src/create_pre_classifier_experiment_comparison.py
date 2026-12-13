
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_DIR / "reports"

OUTPUT_FILE = REPORTS_DIR / "pre_departure_classifier_experiment_comparison.md"

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"Report already exists: {OUTPUT_FILE}\n"
        "Preserve the existing report before creating another."
    )

# ------------------------------------------------------------
# EXPERIMENT RESULTS
# ------------------------------------------------------------

baseline = {
    "threshold": 0.41,
    "accuracy": 0.5036348,
    "precision": 0.2539771,
    "recall": 0.7145823,
    "f1": 0.3747577,
    "balanced_accuracy": 0.5814,
    "TN": 2471821,
    "FP": 3043460,
    "FN": 413846,
    "TP": 1036120,
}

weighted = {
    "threshold": 0.53,
    "accuracy": 0.5750300,
    "precision": 0.2777692,
    "recall": 0.6508560,
    "f1": 0.3893665,
    "balanced_accuracy": 0.6029757,
    "TN": 3061507,
    "FP": 2453774,
    "FN": 506247,
    "TP": 943719,
}

baseline_050 = {
    "accuracy": 0.6305949,
    "precision": 0.2760979,
    "recall": 0.4775395,
    "f1": 0.3498968,
    "roc_auc": 0.6085928,
    "pr_auc": 0.2732081,
}

weighted_050 = {
    "accuracy": 0.52856,
    "precision": 0.26589,
    "recall": 0.71817,
    "f1": 0.388096,
    "roc_auc": 0.63602,
    "pr_auc": 0.29826,
    "balanced_accuracy": 0.598443,
}

# ------------------------------------------------------------
# BUILD REPORT
# ------------------------------------------------------------

report = f"""# Pre-Departure Classifier — Experiment Comparison

## 1. Project objective

Predict whether a flight will arrive at least 15 minutes late (`ArrDel15`)
using information available before departure.

Positive class: `ArrDel15 = 1`
Negative class: `ArrDel15 = 0`

## 2. Data split and evaluation policy

- Training: 2022–2023
- Validation: 2024
- Final test: 2025
- 2025 has not been used for training, preprocessing, threshold selection,
  or model selection.
- Validation contains 6,965,247 records.
- Actual delayed flights: 1,449,966.
- Actual non-delayed flights: 5,515,281.

The 2024 validation set has been used for experiment and threshold selection.
It is therefore not an independent final test set.

## 3. Experiment 1 — Original baseline

Algorithm: SGDClassifier
Loss: log_loss
Alpha: 0.0001
Random state: 42
Average: True

At the original threshold of 0.50:

| Metric | Result |
|---|---:|
| Accuracy | {baseline_050['accuracy']:.4f} |
| Precision | {baseline_050['precision']:.4f} |
| Recall | {baseline_050['recall']:.4f} |
| F1 | {baseline_050['f1']:.4f} |
| ROC-AUC | {baseline_050['roc_auc']:.4f} |
| PR-AUC | {baseline_050['pr_auc']:.4f} |

## 4. Experiment 2 — Baseline threshold optimization

Thresholds evaluated: 0.05 to 0.60, in increments of 0.01.

Best F1 within the tested grid: 0.41.

| Metric | Result |
|---|---:|
| Accuracy | {baseline['accuracy']:.4f} |
| Precision | {baseline['precision']:.4f} |
| Recall | {baseline['recall']:.4f} |
| F1 | {baseline['f1']:.4f} |
| Balanced accuracy | {baseline['balanced_accuracy']:.4f} |
| TN | {baseline['TN']:,} |
| FP | {baseline['FP']:,} |
| FN | {baseline['FN']:,} |
| TP | {baseline['TP']:,} |

The threshold changes the classifier's operating point. It does not
retrain or improve the underlying model.

## 5. Experiment 3 — Class-weighted classifier

Algorithm: SGDClassifier
Loss: log_loss
Alpha: 0.0001
Random state: 42
Average: True
Training method: partial_fit with sample weights.

Training records: 13,275,415

Training class counts:
- Class 0: 10,511,918
- Class 1: 2,763,497

Calculated class weights:
- Class 0: 0.631446
- Class 1: 2.401923

Positive-class weight multiplier relative to class 0:
approximately 3.8038 times.

At threshold 0.50:

| Metric | Result |
|---|---:|
| Accuracy | {weighted_050['accuracy']:.4f} |
| Precision | {weighted_050['precision']:.4f} |
| Recall | {weighted_050['recall']:.4f} |
| F1 | {weighted_050['f1']:.4f} |
| ROC-AUC | {weighted_050['roc_auc']:.4f} |
| PR-AUC | {weighted_050['pr_auc']:.4f} |
| Balanced accuracy | {weighted_050['balanced_accuracy']:.4f} |

## 6. Experiment 4 — Class-weighted threshold optimization

Thresholds evaluated: 0.05 to 0.95, in increments of 0.01.

Best F1 threshold within the tested grid: 0.53.

| Metric | Result |
|---|---:|
| Accuracy | {weighted['accuracy']:.4f} |
| Precision | {weighted['precision']:.4f} |
| Recall | {weighted['recall']:.4f} |
| F1 | {weighted['f1']:.4f} |
| Balanced accuracy | {weighted['balanced_accuracy']:.4f} |
| TN | {weighted['TN']:,} |
| FP | {weighted['FP']:,} |
| FN | {weighted['FN']:,} |
| TP | {weighted['TP']:,} |

The highest balanced accuracy in the tested grid occurred at threshold
0.54:
- Balanced accuracy: 0.6033817
- F1: 0.3887149

Threshold 0.53 is provisionally selected because F1 is the primary
selection metric.

## 7. Side-by-side comparison at selected F1 thresholds

| Metric | Baseline (0.41) | Class-weighted (0.53) |
|---|---:|---:|
| Accuracy | {baseline['accuracy']:.4f} | {weighted['accuracy']:.4f} |
| Precision | {baseline['precision']:.4f} | {weighted['precision']:.4f} |
| Recall | {baseline['recall']:.4f} | {weighted['recall']:.4f} |
| F1 | {baseline['f1']:.4f} | {weighted['f1']:.4f} |
| Balanced accuracy | {baseline['balanced_accuracy']:.4f} | {weighted['balanced_accuracy']:.4f} |
| TN | {baseline['TN']:,} | {weighted['TN']:,} |
| FP | {baseline['FP']:,} | {weighted['FP']:,} |
| FN | {baseline['FN']:,} | {weighted['FN']:,} |
| TP | {baseline['TP']:,} | {weighted['TP']:,} |

## 8. Interpretation

Compared with the baseline at its selected F1 threshold, the
class-weighted classifier:

- Improves F1 from 0.3748 to 0.3894.
- Improves precision from 25.40% to 27.77%.
- Improves balanced accuracy from approximately 58.14% to 60.30%.
- Reduces false positives by 589,686.
- Reduces recall from 71.46% to 65.09%.
- Increases false negatives by 92,401.

This is a modest improvement in the precision-recall balance, not a
dramatic improvement. The model still produces a substantial number
of false positive predictions.

## 9. Current provisional selection

Selected pre-departure classifier:
- Model: class-weighted SGDClassifier
- Loss: log_loss
- Threshold: 0.53
- Primary selection metric: F1
- Validation period: 2024

This selection is provisional and based on the tested threshold grid.
It has not yet been independently evaluated on 2025.

## 10. Important limitations

1. Threshold selection and model comparison use the same 2024
   validation period. Results are useful for development but are not
   an unbiased final performance estimate.
2. The best threshold is the best among the tested values, not
   necessarily the globally optimal threshold.
3. Class weighting changes the model's training objective and can
   affect probability calibration.
4. A high false-positive count remains an operational limitation.
5. Historical BTS data does not provide actual real-time feed receipt
   timestamps. Real-time availability cannot be established solely
   from these historical records.

## 11. Next steps

- Preserve the existing experiments and reports.
- Continue model development using training and validation data only.
- Keep 2025 untouched.
- Perform final evaluation on 2025 after model and threshold selection
  are complete.

---
Report generated from recorded experiment results.
"""

OUTPUT_FILE.write_text(report, encoding="utf-8")

print("=" * 65)
print("PRE-DEPARTURE EXPERIMENT COMPARISON REPORT")
print("=" * 65)
print("Report created successfully.")
print(f"Location: {OUTPUT_FILE}")
print(f"Size: {OUTPUT_FILE.stat().st_size:,} bytes")
print("=" * 65)

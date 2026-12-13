
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "pre_classifier_alpha_0p001.joblib"
ARTIFACT_PATH = ROOT / "models" / "validation_preprocessing_artifacts.joblib"
OUTPUT_PATH = ROOT / "reports" / "pre_classifier_coefficient_analysis.csv"

# --------------------------------------------------
# LOAD SAVED MODEL AND PREPROCESSING ARTIFACTS
# --------------------------------------------------

print("=" * 65)
print("PRE-DEPARTURE MODEL COEFFICIENT ANALYSIS")
print("=" * 65)

model = joblib.load(MODEL_PATH)
artifacts = joblib.load(ARTIFACT_PATH)

# --------------------------------------------------
# RECOVER FEATURE NAMES
# --------------------------------------------------

encoder = artifacts["encoder"]

categorical_names = encoder.get_feature_names_out().tolist()
numeric_names = artifacts["pre_numeric_features"]

feature_names = categorical_names + numeric_names
coefficients = model.coef_[0]

if len(feature_names) != len(coefficients):
    raise ValueError(
        f"Feature mismatch: {len(feature_names)} names "
        f"but {len(coefficients)} coefficients"
    )

# --------------------------------------------------
# BUILD COEFFICIENT TABLE
# --------------------------------------------------

results = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

results["absolute_coefficient"] = results["coefficient"].abs()

results["direction"] = np.where(
    results["coefficient"] > 0,
    "Pushes toward delayed",
    "Pushes toward not delayed"
)

results["feature_group"] = np.where(
    results["feature"].str.startswith(
        ("Reporting_Airline_", "Origin_", "Dest_")
    ),
    "Categorical",
    "Numeric"
)

results = results.sort_values(
    "absolute_coefficient",
    ascending=False
).reset_index(drop=True)

# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

results.to_csv(OUTPUT_PATH, index=False)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\nTotal coefficients:", len(results))
print("\nTop 20 strongest coefficients:")

print(
    results[
        ["feature", "coefficient", "direction", "feature_group"]
    ].head(20).to_string(index=False)
)

print("\nTop 20 negative coefficients:")

print(
    results.nsmallest(20, "coefficient")[
        ["feature", "coefficient", "feature_group"]
    ].to_string(index=False)
)

print("\nTop 20 positive coefficients:")

print(
    results.nlargest(20, "coefficient")[
        ["feature", "coefficient", "feature_group"]
    ].to_string(index=False)
)

print("\nReport saved to:", OUTPUT_PATH)
print("=" * 65)

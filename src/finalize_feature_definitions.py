
from pathlib import Path
import pandas as pd

# ============================================================
# FLIGHT DELAY PREDICTION
# EDA 4.10 - FINAL FEATURE DEFINITIONS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 1. PRE-DEPARTURE FEATURES
# Prediction happens before the aircraft departs from the gate.
# ------------------------------------------------------------

pre_features = [
    {
        "Feature": "CRSDepTime",
        "Decision": "INCLUDE",
        "Feature_Type": "Scheduled time",
        "Reason": "Scheduled departure time is known before departure."
    },
    {
        "Feature": "CRSArrTime",
        "Decision": "INCLUDE",
        "Feature_Type": "Scheduled time",
        "Reason": "Scheduled arrival time is known before departure."
    },
    {
        "Feature": "CRSElapsedTime",
        "Decision": "INCLUDE",
        "Feature_Type": "Scheduled duration",
        "Reason": "Scheduled flight duration is known before departure."
    },
    {
        "Feature": "Distance",
        "Decision": "INCLUDE",
        "Feature_Type": "Flight information",
        "Reason": "Flight distance is known before departure."
    },
    {
        "Feature": "Reporting_Airline",
        "Decision": "INCLUDE",
        "Feature_Type": "Categorical",
        "Reason": "Operating airline is known before departure."
    },
    {
        "Feature": "Origin",
        "Decision": "INCLUDE",
        "Feature_Type": "Categorical",
        "Reason": "Origin airport is known before departure."
    },
    {
        "Feature": "Dest",
        "Decision": "INCLUDE",
        "Feature_Type": "Categorical",
        "Reason": "Destination airport is known before departure."
    },
    {
        "Feature": "Month",
        "Decision": "INCLUDE",
        "Feature_Type": "Calendar",
        "Reason": "Month is known before departure."
    },
    {
        "Feature": "DayOfWeek",
        "Decision": "INCLUDE",
        "Feature_Type": "Calendar",
        "Reason": "Day of week is known before departure."
    },
    {
        "Feature": "DayofMonth",
        "Decision": "INCLUDE",
        "Feature_Type": "Calendar",
        "Reason": "Day of month is known before departure."
    },
    {
        "Feature": "FlightDate",
        "Decision": "TRANSFORM",
        "Feature_Type": "Date",
        "Reason": (
            "Extract useful calendar information if needed. "
            "Do not use the raw timestamp directly."
        )
    },
]

# ------------------------------------------------------------
# 2. POST-DEPARTURE FEATURES
# Prediction happens immediately after wheels-off.
# ------------------------------------------------------------

post_features = pre_features.copy() + [
    {
        "Feature": "DepDelay",
        "Decision": "INCLUDE",
        "Feature_Type": "Actual departure information",
        "Reason": (
            "Actual departure delay is known by the wheels-off "
            "prediction moment, subject to operational feed availability."
        )
    },
    {
        "Feature": "DepDelayMinutes",
        "Decision": "AVAILABLE_BUT_EXCLUDE_INITIALLY",
        "Feature_Type": "Actual departure information",
        "Reason": (
            "Available after departure, but highly redundant "
            "with DepDelay. Evaluate during feature selection."
        )
    },
    {
        "Feature": "DepDel15",
        "Decision": "AVAILABLE_BUT_EXCLUDE_INITIALLY",
        "Feature_Type": "Actual departure information",
        "Reason": (
            "Departure delay threshold indicator. It is legitimate "
            "post-departure information but overlaps with DepDelay."
        )
    },
    {
        "Feature": "DepTime",
        "Decision": "INCLUDE",
        "Feature_Type": "Actual departure time",
        "Reason": (
            "Actual gate departure time is known before wheels-off."
        )
    },
    {
        "Feature": "TaxiOut",
        "Decision": "INCLUDE",
        "Feature_Type": "Actual departure information",
        "Reason": (
            "Taxi-out duration is known at wheels-off, provided "
            "the recorded value is available to the prediction system."
        )
    },
    {
        "Feature": "WheelsOff",
        "Decision": "INCLUDE",
        "Feature_Type": "Actual takeoff time",
        "Reason": (
            "Actual takeoff time defines the post-departure "
            "prediction moment."
        )
    },
]

# ------------------------------------------------------------
# 3. EXCLUDED FEATURES
# ------------------------------------------------------------

excluded_features = [
    {
        "Feature": "ArrDelay",
        "Decision": "TARGET_ONLY",
        "Reason": "Regression target. Never use as a predictor."
    },
    {
        "Feature": "ArrDel15",
        "Decision": "TARGET_ONLY",
        "Reason": "Classification target. Never use as a predictor."
    },
    {
        "Feature": "Cancelled",
        "Decision": "FORBIDDEN",
        "Reason": "Cancellation outcome information."
    },
    {
        "Feature": "Diverted",
        "Decision": "FORBIDDEN",
        "Reason": "Diversion outcome information."
    },
    {
        "Feature": "ArrTime",
        "Decision": "FORBIDDEN",
        "Reason": "Actual arrival time is unavailable at prediction time."
    },
    {
        "Feature": "ArrDelayMinutes",
        "Decision": "FORBIDDEN",
        "Reason": "Contains arrival delay outcome information."
    },
    {
        "Feature": "ArrivalDelayGroups",
        "Decision": "FORBIDDEN",
        "Reason": "Derived from arrival delay."
    },
    {
        "Feature": "WheelsOn",
        "Decision": "FORBIDDEN",
        "Reason": "Actual landing time is future information."
    },
    {
        "Feature": "TaxiIn",
        "Decision": "FORBIDDEN",
        "Reason": "Taxi-in occurs after landing."
    },
    {
        "Feature": "CarrierDelay",
        "Decision": "FORBIDDEN",
        "Reason": "Arrival delay cause information."
    },
    {
        "Feature": "WeatherDelay",
        "Decision": "FORBIDDEN",
        "Reason": "Arrival delay cause information."
    },
    {
        "Feature": "NASDelay",
        "Decision": "FORBIDDEN",
        "Reason": "Arrival delay cause information."
    },
    {
        "Feature": "SecurityDelay",
        "Decision": "FORBIDDEN",
        "Reason": "Arrival delay cause information."
    },
    {
        "Feature": "LateAircraftDelay",
        "Decision": "FORBIDDEN",
        "Reason": "Arrival delay cause information."
    },
    {
        "Feature": "Quarter",
        "Decision": "EXCLUDE_INITIALLY",
        "Reason": "Overlaps with Month."
    },
    {
        "Feature": "Year",
        "Decision": "EXCLUDE_INITIALLY",
        "Reason": (
            "Chronological evaluation uses 2022-2024 for training "
            "and 2025 for testing. Avoid using Year as a predictor initially."
        )
    },
]

# ------------------------------------------------------------
# 4. SAVE CSV REPORTS
# ------------------------------------------------------------

pre_df = pd.DataFrame(pre_features)
post_df = pd.DataFrame(post_features)
excluded_df = pd.DataFrame(excluded_features)

pre_path = REPORTS_DIR / "final_pre_departure_features.csv"
post_path = REPORTS_DIR / "final_post_departure_features.csv"
excluded_path = REPORTS_DIR / "final_excluded_features.csv"

pre_df.to_csv(pre_path, index=False)
post_df.to_csv(post_path, index=False)
excluded_df.to_csv(excluded_path, index=False)

# ------------------------------------------------------------
# 5. CREATE MARKDOWN DOCUMENTATION
# ------------------------------------------------------------

markdown = """# Final Feature Definitions and Data Leakage Rules

## Project: Flight Delay Prediction

## 1. Prediction targets

- Classification target: `ArrDel15`
- Regression target: `ArrDelay`

These targets must never be included as model predictors.

## 2. Prediction moments

### Pre-departure models

Prediction is made before the aircraft departs from the gate.

Only scheduled, calendar, airline, airport, and flight information
available at that time may be used.

### Post-departure models

Prediction is made immediately after the aircraft takes off
(wheels-off).

Actual departure information may be used if it is available to
the prediction system at that moment.

## 3. Pre-departure feature decisions

| Feature | Decision |
|---|---|
"""

for item in pre_features:
    markdown += (
        f"| `{item['Feature']}` | {item['Decision']} |\n"
    )

markdown += """
## 4. Post-departure feature decisions

| Feature | Decision |
|---|---|
"""

for item in post_features:
    markdown += (
        f"| `{item['Feature']}` | {item['Decision']} |\n"
    )

markdown += """
## 5. Excluded and forbidden columns

| Feature | Decision | Reason |
|---|---|---|
"""

for item in excluded_features:
    markdown += (
        f"| `{item['Feature']}` | {item['Decision']} "
        f"| {item['Reason']} |\n"
    )

markdown += """
## 6. Model definitions

| Model | Stage | Task | Target |
|---|---|---|---|
| Model 1 | Pre-departure | Classification | ArrDel15 |
| Model 2 | Pre-departure | Regression | ArrDelay |
| Model 3 | Post-departure | Classification | ArrDel15 |
| Model 4 | Post-departure | Regression | ArrDelay |

## 7. Chronological evaluation

- Training period: 2022-2024
- Testing period: 2025

No information from 2025 may influence training feature engineering,
feature selection, or other learned preprocessing decisions.

## 8. Important leakage rules

1. Never use `ArrDelay` or `ArrDel15` as predictors.
2. Never use arrival times or arrival delay causes as predictors.
3. Never use cancellation or diversion outcomes as predictors.
4. Pre-departure models must not use actual departure information.
5. Post-departure models may use actual departure information only
   when it is available by the wheels-off prediction moment.
6. Any preprocessing that learns from data must be fitted using
   training data only.
7. Historical BTS availability does not prove that a real-time
   operational data feed provides a value at the required moment.
8. Feature redundancy should be evaluated separately from leakage.

## 9. Operational availability limitation

The wheels-off prediction moment is the defined post-departure
boundary. However, the actual availability and timestamp of
`DepDelay`, `DepTime`, `TaxiOut`, `DepDelayMinutes`, and `DepDel15`
must be confirmed against the intended operational data feed.

This document defines the proposed feature policy for modeling.
It does not claim that every field has been independently validated
for real-time feed availability.
"""

markdown_path = (
    REPORTS_DIR / "final_feature_availability_and_leakage_rules.md"
)

markdown_path.write_text(markdown, encoding="utf-8")

# ------------------------------------------------------------
# 6. SUMMARY
# ------------------------------------------------------------

print("=" * 65)
print("FINAL FEATURE DEFINITIONS")
print("=" * 65)

print("\nPRE-DEPARTURE FEATURES")
print("-" * 65)
print(pre_df[["Feature", "Decision"]].to_string(index=False))

print("\nPOST-DEPARTURE FEATURES")
print("-" * 65)
print(post_df[["Feature", "Decision"]].to_string(index=False))

print("\nEXCLUDED FEATURES")
print("-" * 65)
print(excluded_df[["Feature", "Decision"]].to_string(index=False))

print("\nREPORTS CREATED")
print("-" * 65)
print(pre_path)
print(post_path)
print(excluded_path)
print(markdown_path)

print("\nSUMMARY")
print("-" * 65)
print(f"Pre-departure feature definitions: {len(pre_df)}")
print(f"Post-departure feature definitions: {len(post_df)}")
print(f"Excluded feature definitions: {len(excluded_df)}")

print("\nFeature definition process completed.")
print("=" * 65)

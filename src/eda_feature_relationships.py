
"""
EDA 4.8 - Feature Relationship and Correlation Analysis
US Flight Delay Prediction Project

Training period: 2022-2024
2025 is reserved for final testing.

Improvements:
- Processes one monthly Parquet file at a time.
- Uses batches of 50,000 rows.
- Converts HHMM time values into minutes since midnight.
- Creates cyclical sine/cosine time representations.
- Uses pairwise Pearson correlation with missing-value handling.
- Separates pre-departure and post-departure features.
- Excludes arrival targets from predictor correlation matrices.

Reports:
1. correlation_matrix_pre_departure.csv
2. correlation_matrix_post_departure.csv
3. feature_target_correlations.csv
4. high_feature_correlations.csv
5. feature_missingness.csv
"""

from pathlib import Path
import sys
import gc

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed" / "monthly"
REPORT_DIR = PROJECT_DIR / "reports"

BATCH_SIZE = 50_000
HIGH_CORRELATION_THRESHOLD = 0.90

YEARS = range(2022, 2025)
MONTHS = range(1, 13)


# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

PRE_DEPARTURE_FEATURES = [
    "Year",
    "Quarter",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
]

POST_DEPARTURE_ADDITIONAL_FEATURES = [
    "DepTime",
    "DepDelay",
    "DepDelayMinutes",
    "TaxiOut",
    "WheelsOff",
]

TARGETS = [
    "ArrDelay",
    "ArrDel15",
]

# BTS time columns stored in HHMM format.
TIME_FEATURES = [
    "CRSDepTime",
    "CRSArrTime",
    "DepTime",
    "WheelsOff",
]


# ============================================================
# 3. COLUMN NAME NORMALIZATION
# ============================================================

def normalize_column(name):

    return "".join(
        character.lower()
        for character in name
        if character.isalnum()
    )


def get_actual_columns(schema_names):

    lookup = {
        normalize_column(name): name
        for name in schema_names
    }

    requested = (
        PRE_DEPARTURE_FEATURES
        + POST_DEPARTURE_ADDITIONAL_FEATURES
        + TARGETS
    )

    return {
        feature: lookup[normalize_column(feature)]
        for feature in requested
        if normalize_column(feature) in lookup
    }


# ============================================================
# 4. HHMM TIME CONVERSION
# ============================================================

def convert_hhmm_to_minutes(values):
    """
    Convert BTS HHMM values into minutes since midnight.

    Examples:
        930  -> 570
        1000 -> 600
        1530 -> 930
        0    -> 0
        2400 -> 0

    Invalid values become NaN.

    Valid range:
        0000 to 2359
        Special case: 2400 is treated as midnight.
    """

    numeric = pd.to_numeric(
        values,
        errors="coerce"
    ).to_numpy(
        dtype=np.float64,
        na_value=np.nan
    )

    rounded = np.rint(numeric)

    integer_values = np.isfinite(numeric) & (
        np.abs(numeric - rounded) < 1e-8
    )

    hhmm = np.where(
        integer_values,
        rounded,
        -1
    )

    hour = np.floor_divide(
        hhmm.astype(np.int64),
        100
    )

    minute = np.mod(
        hhmm.astype(np.int64),
        100
    )

    valid = (
        integer_values
        & (
            (
                (hhmm >= 0)
                & (hhmm <= 2359)
                & (hour <= 23)
                & (minute < 60)
            )
            | (hhmm == 2400)
        )
    )

    result = np.full(
        len(numeric),
        np.nan,
        dtype=np.float64
    )

    result[valid] = (
        hour[valid] * 60
        + minute[valid]
    )

    # 2400 represents midnight.
    result[valid & (hhmm == 2400)] = 0

    return result


def create_time_features(minutes, prefix):
    """
    Create cyclical representations of a clock time.

    Sine and cosine together represent the 24-hour cycle.

    Formula:
        angle = 2 * pi * minutes / 1440

        sin = sin(angle)
        cos = cos(angle)
    """

    angle = (
        2.0 * np.pi * minutes / 1440.0
    )

    sine = np.sin(angle)
    cosine = np.cos(angle)

    invalid = ~np.isfinite(minutes)

    sine[invalid] = np.nan
    cosine[invalid] = np.nan

    return {
        f"{prefix}_sin": sine,
        f"{prefix}_cos": cosine
    }


# ============================================================
# 5. INCREMENTAL CORRELATION CALCULATOR
# ============================================================

class CorrelationAccumulator:

    def __init__(self, columns):

        self.columns = columns
        self.size = len(columns)

        shape = (
            self.size,
            self.size
        )

        self.count = np.zeros(shape, dtype=np.float64)
        self.sum_x = np.zeros(shape, dtype=np.float64)
        self.sum_y = np.zeros(shape, dtype=np.float64)
        self.sum_x2 = np.zeros(shape, dtype=np.float64)
        self.sum_y2 = np.zeros(shape, dtype=np.float64)
        self.sum_xy = np.zeros(shape, dtype=np.float64)

        self.total_rows = 0

        self.non_missing = np.zeros(
            self.size,
            dtype=np.int64
        )

    def update(self, values):

        valid = np.isfinite(values)

        x = np.where(
            valid,
            values,
            0.0
        )

        mask = valid.astype(np.float64)

        x_squared = x * x

        self.count += mask.T @ mask

        self.sum_x += x.T @ mask
        self.sum_y += mask.T @ x

        self.sum_x2 += x_squared.T @ mask
        self.sum_y2 += mask.T @ x_squared

        self.sum_xy += x.T @ x

        self.total_rows += len(values)

        self.non_missing += valid.sum(
            axis=0
        )

    def correlation_matrix(self):

        n = self.count

        with np.errstate(
            divide="ignore",
            invalid="ignore"
        ):

            numerator = (
                self.sum_xy
                - self.sum_x * self.sum_y / n
            )

            variance_x = (
                self.sum_x2
                - self.sum_x ** 2 / n
            )

            variance_y = (
                self.sum_y2
                - self.sum_y ** 2 / n
            )

            denominator = np.sqrt(
                np.maximum(variance_x, 0)
                * np.maximum(variance_y, 0)
            )

            correlation = (
                numerator / denominator
            )

        correlation[n < 2] = np.nan

        correlation[
            denominator <= 0
        ] = np.nan

        correlation = np.clip(
            correlation,
            -1.0,
            1.0
        )

        return pd.DataFrame(
            correlation,
            index=self.columns,
            columns=self.columns
        )


# ============================================================
# 6. REPORT HELPER FUNCTIONS
# ============================================================

def save_correlation_matrix(matrix, path):

    matrix.to_csv(
        path,
        float_format="%.6f"
    )

    print(f"Saved: {path.name}")


def extract_high_correlations(matrix, stage):

    results = []

    columns = matrix.columns.tolist()

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            value = matrix.iloc[i, j]

            if (
                pd.notna(value)
                and abs(value) >= HIGH_CORRELATION_THRESHOLD
            ):

                results.append({

                    "Model_Stage": stage,

                    "Feature_1": columns[i],

                    "Feature_2": columns[j],

                    "Correlation": value,

                    "Absolute_Correlation": abs(value)
                })

    return results


# ============================================================
# 7. MAIN PROCESSING
# ============================================================

def main():

    print("=" * 65)
    print("EDA 4.8 - CORRECTED FEATURE RELATIONSHIP ANALYSIS")
    print("=" * 65)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Locate all training-period files.
    # --------------------------------------------------------

    monthly_files = []

    for year in YEARS:

        for month in MONTHS:

            filename = (
                f"{year}_{month:02d}.parquet"
            )

            filepath = DATA_DIR / filename

            if not filepath.exists():

                print(
                    f"\nERROR: Missing file: {filepath}"
                )

                sys.exit(1)

            monthly_files.append(filepath)

    total_files = len(monthly_files)

    print(f"\nMonthly files found: {total_files}")
    print("Training period: 2022-2024")
    print("2025 test data: EXCLUDED")
    print(f"Batch size: {BATCH_SIZE:,}")

    # --------------------------------------------------------
    # Inspect the first file's schema.
    # --------------------------------------------------------

    first_file = pq.ParquetFile(
        monthly_files[0]
    )

    actual_columns = get_actual_columns(
        first_file.schema.names
    )

    missing_targets = [
        target
        for target in TARGETS
        if target not in actual_columns
    ]

    if missing_targets:

        print("\nERROR: Required targets missing:")
        print(missing_targets)

        sys.exit(1)

    available_pre = [
        feature
        for feature in PRE_DEPARTURE_FEATURES
        if feature in actual_columns
    ]

    available_post_additional = [
        feature
        for feature in POST_DEPARTURE_ADDITIONAL_FEATURES
        if feature in actual_columns
    ]

    available_targets = [
        target
        for target in TARGETS
        if target in actual_columns
    ]

    available_time_features = [
        feature
        for feature in TIME_FEATURES
        if feature in actual_columns
    ]

    if not available_pre:

        print("\nERROR: No pre-departure features found.")

        sys.exit(1)

    if not available_time_features:

        print("\nERROR: No time features found.")

        sys.exit(1)

    # --------------------------------------------------------
    # Create expanded feature names.
    # --------------------------------------------------------

    pre_features = list(available_pre)

    post_features = (
        available_pre
        + available_post_additional
    )

    cyclical_features = []

    for feature in available_time_features:

        cyclical_features.extend([
            f"{feature}_sin",
            f"{feature}_cos"
        ])

    # Add cyclical representations to the appropriate
    # prediction stage.

    pre_cyclical = []

    for feature in available_time_features:

        if feature in available_pre:

            pre_cyclical.extend([
                f"{feature}_sin",
                f"{feature}_cos"
            ])

    post_cyclical = list(cyclical_features)

    pre_features = list(dict.fromkeys(
        pre_features + pre_cyclical
    ))

    post_features = list(dict.fromkeys(
        post_features + post_cyclical
    ))

    # Include targets only for target correlation analysis.
    all_features = list(dict.fromkeys(
        post_features + available_targets
    ))

    print("\nPre-departure features:")
    print(pre_features)

    print("\nAdditional post-departure features:")
    print(available_post_additional)

    print("\nCyclical time features:")
    print(cyclical_features)

    print("\nTargets:")
    print(available_targets)

    # --------------------------------------------------------
    # Identify missing optional columns.
    # --------------------------------------------------------

    unavailable = [
        feature
        for feature in (
            PRE_DEPARTURE_FEATURES
            + POST_DEPARTURE_ADDITIONAL_FEATURES
        )
        if feature not in actual_columns
    ]

    if unavailable:

        print("\nOptional features not found:")
        print(unavailable)

    # --------------------------------------------------------
    # Initialize accumulator.
    # --------------------------------------------------------

    accumulator = CorrelationAccumulator(
        all_features
    )

    selected_columns = list(dict.fromkeys(
        actual_columns[feature]
        for feature in (
            available_pre
            + available_post_additional
            + available_targets
        )
    ))

    processed_rows = 0

    invalid_time_counts = {
        feature: 0
        for feature in available_time_features
    }

    # ========================================================
    # 8. PROCESS MONTHLY PARQUET FILES
    # ========================================================

    print("\n" + "=" * 65)
    print("PROCESSING MONTHLY TRAINING DATA")
    print("=" * 65)

    for file_number, filepath in enumerate(
        monthly_files,
        start=1
    ):

        print(
            f"\n[{file_number}/{total_files}] "
            f"Processing {filepath.name}"
        )

        parquet_file = pq.ParquetFile(
            filepath
        )

        month_lookup = get_actual_columns(
            parquet_file.schema.names
        )

        missing_month_columns = [
            feature
            for feature in (
                available_pre
                + available_post_additional
                + available_targets
            )
            if feature not in month_lookup
        ]

        if missing_month_columns:

            print(
                "\nERROR: Inconsistent schema in "
                f"{filepath.name}"
            )

            print(missing_month_columns)

            sys.exit(1)

        month_rows = 0

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=selected_columns
        ):

            df = batch.to_pandas()

            batch_data = {}

            # ------------------------------------------------
            # Convert original numerical features.
            # ------------------------------------------------

            for feature in (
                available_pre
                + available_post_additional
                + available_targets
            ):

                actual_name = month_lookup[feature]

                if feature in TIME_FEATURES:

                    original = pd.to_numeric(
                        df[actual_name],
                        errors="coerce"
                    ).to_numpy(
                        dtype=np.float64,
                        na_value=np.nan
                    )

                    converted = convert_hhmm_to_minutes(
                        df[actual_name]
                    )

                    invalid_time_counts[feature] += int(
                        np.isfinite(original).sum()
                        - np.isfinite(converted).sum()
                    )

                    batch_data[feature] = converted

                    # Create cyclical time representations.
                    time_encoded = create_time_features(
                        converted,
                        feature
                    )

                    batch_data.update(
                        time_encoded
                    )

                else:

                    batch_data[feature] = pd.to_numeric(
                        df[actual_name],
                        errors="coerce"
                    ).to_numpy(
                        dtype=np.float64,
                        na_value=np.nan
                    )

            # ------------------------------------------------
            # Construct the batch matrix in consistent order.
            # ------------------------------------------------

            batch_values = np.column_stack([
                batch_data[feature]
                for feature in all_features
            ])

            accumulator.update(
                batch_values
            )

            month_rows += len(df)

            del batch_values
            del batch_data
            del df

        processed_rows += month_rows

        print(f"Monthly rows: {month_rows:,}")
        print(f"Total processed: {processed_rows:,}")

        del parquet_file

        gc.collect()

    # ========================================================
    # 9. GENERATE CORRELATION MATRICES
    # ========================================================

    print("\n" + "=" * 65)
    print("GENERATING CORRELATION REPORTS")
    print("=" * 65)

    complete_matrix = (
        accumulator.correlation_matrix()
    )

    pre_matrix = complete_matrix.loc[
        pre_features,
        pre_features
    ]

    post_matrix = complete_matrix.loc[
        post_features,
        post_features
    ]

    save_correlation_matrix(
        pre_matrix,
        REPORT_DIR / "correlation_matrix_pre_departure.csv"
    )

    save_correlation_matrix(
        post_matrix,
        REPORT_DIR / "correlation_matrix_post_departure.csv"
    )

    # ========================================================
    # 10. FEATURE-TO-TARGET CORRELATIONS
    # ========================================================

    target_results = []

    for feature in post_features:

        for target in available_targets:

            value = complete_matrix.loc[
                feature,
                target
            ]

            feature_index = all_features.index(
                feature
            )

            target_index = all_features.index(
                target
            )

            target_results.append({

                "Feature": feature,

                "Target": target,

                "Correlation": value,

                "Absolute_Correlation": (
                    abs(value)
                    if pd.notna(value)
                    else np.nan
                ),

                "Available_Observations": int(
                    accumulator.count[
                        feature_index,
                        target_index
                    ]
                )
            })

    target_df = pd.DataFrame(
        target_results
    )

    target_df = target_df.sort_values(
        by="Absolute_Correlation",
        ascending=False,
        na_position="last"
    )

    target_path = (
        REPORT_DIR / "feature_target_correlations.csv"
    )

    target_df.to_csv(
        target_path,
        index=False,
        float_format="%.6f"
    )

    print(f"Saved: {target_path.name}")

    # ========================================================
    # 11. HIGHLY CORRELATED FEATURE PAIRS
    # ========================================================

    high_results = []

    high_results.extend(
        extract_high_correlations(
            pre_matrix,
            "Pre-departure"
        )
    )

    high_results.extend(
        extract_high_correlations(
            post_matrix,
            "Post-departure"
        )
    )

    high_df = pd.DataFrame(
        high_results,
        columns=[
            "Model_Stage",
            "Feature_1",
            "Feature_2",
            "Correlation",
            "Absolute_Correlation"
        ]
    )

    high_path = (
        REPORT_DIR / "high_feature_correlations.csv"
    )

    high_df.to_csv(
        high_path,
        index=False,
        float_format="%.6f"
    )

    print(f"Saved: {high_path.name}")

    # ========================================================
    # 12. FEATURE MISSINGNESS
    # ========================================================

    missingness_df = pd.DataFrame({

        "Feature": all_features,

        "Total_Observations": (
            accumulator.total_rows
        ),

        "Non_Missing": (
            accumulator.non_missing
        ),

        "Missing": (
            accumulator.total_rows
            - accumulator.non_missing
        )
    })

    missingness_df["Missing_Percentage"] = (
        missingness_df["Missing"]
        / missingness_df["Total_Observations"]
        * 100
    )

    missingness_path = (
        REPORT_DIR / "feature_missingness.csv"
    )

    missingness_df.to_csv(
        missingness_path,
        index=False,
        float_format="%.4f"
    )

    print(f"Saved: {missingness_path.name}")

    # ========================================================
    # 13. TIME VALIDATION SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("HHMM TIME CONVERSION VALIDATION")
    print("=" * 65)

    for feature, invalid_count in (
        invalid_time_counts.items()
    ):

        print(
            f"{feature}: invalid non-missing values = "
            f"{invalid_count:,}"
        )

    # ========================================================
    # 14. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("EDA 4.8 CORRECTED ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"\nMonthly files processed: {total_files}")

    print(f"Total rows processed: {processed_rows:,}")

    print(
        f"\nPre-departure features: {len(pre_features)}"
    )

    print(
        f"Post-departure features: {len(post_features)}"
    )

    print(
        "\nHighly correlated feature pairs:",
        len(high_df)
    )

    print("\nTop 15 feature-target correlations:")

    print(
        target_df.head(15).to_string(index=False)
    )

    print("\nHighly correlated feature pairs:")

    if not high_df.empty:

        print(
            high_df.sort_values(
                "Absolute_Correlation",
                ascending=False
            ).head(15).to_string(index=False)
        )

    else:

        print("No pairs exceeded the threshold.")

    print("\nFeature missingness:")

    print(
        missingness_df.to_string(index=False)
    )

    print("\nReports saved in:")
    print(REPORT_DIR)

    print("\nEDA 4.8 COMPLETE")


if __name__ == "__main__":
    main()

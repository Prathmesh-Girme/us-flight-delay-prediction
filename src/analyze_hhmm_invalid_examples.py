
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_DIR / "reports"

input_path = REPORT_DIR / "ml_hhmm_invalid_examples.csv"

df = pd.read_csv(input_path)

print("=" * 65)
print("INVALID HHMM VALUE ANALYSIS")
print("=" * 65)

if df.empty:
    print("No invalid examples found.")
else:
    print("\nInvalid value counts by feature:")

    summary = (
        df.groupby(["Feature", "Invalid_Value"])
        .size()
        .reset_index(name="Example_Count")
        .sort_values(
            ["Feature", "Example_Count"],
            ascending=[True, False]
        )
    )

    print(summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("SAMPLE INVALID RECORDS")
    print("=" * 65)

    for feature in df["Feature"].unique():

        print(f"\nFeature: {feature}")

        sample = df[df["Feature"] == feature].head(10)

        print(sample.to_string(index=False))

print("\nAnalysis completed.")

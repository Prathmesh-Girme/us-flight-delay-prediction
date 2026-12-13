
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(
    r"C:\Users\Admin\Documents\Flight-Delay-Prediction"
)

REPORT_DIR = PROJECT_DIR / "reports"

monthly_path = REPORT_DIR / "eda_4_11_monthly_summary.csv"
comparison_path = REPORT_DIR / "eda_4_11_comparison_summary.csv"
mismatch_path = REPORT_DIR / "eda_4_11_mismatch_examples.csv"

output_path = (
    REPORT_DIR / "eda_4_11_timestamp_validation_report.md"
)

# Verify all three CSV files exist.
for path in [monthly_path, comparison_path, mismatch_path]:
    if not path.exists():
        raise FileNotFoundError(f"Missing report: {path}")

monthly = pd.read_csv(monthly_path)
comparison = pd.read_csv(comparison_path)
mismatches = pd.read_csv(mismatch_path)


def markdown_table(df):
    """Create a Markdown table without requiring tabulate."""

    headers = [str(c) for c in df.columns]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]

    for row in df.itertuples(index=False, name=None):
        values = [
            "" if pd.isna(v) else str(v)
            for v in row
        ]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


# --------------------------------------------------
# Validate processing totals.
# --------------------------------------------------

total_rows = int(monthly["rows"].sum())

print("=" * 65)
print("EDA 4.11 REPORT FINALIZATION")
print("=" * 65)

print("Monthly files:", len(monthly))
print("Total rows:", f"{total_rows:,}")

if len(monthly) != 36:
    raise ValueError("Expected exactly 36 monthly files.")

if total_rows != 20_240_662:
    raise ValueError(
        "Row count does not match expected 2022-2024 population."
    )

# --------------------------------------------------
# Display overall comparisons.
# --------------------------------------------------

print("\nOVERALL COMPARISON RESULTS\n")

print(comparison.to_string(index=False))

# --------------------------------------------------
# Aggregate quality flags.
# --------------------------------------------------

quality_columns = [
    "depdelay_clock_ambiguous",
    "recorded_depdelay_over_12h",
    "taxiout_recorded_over_12h",
    "unusual_derived_taxiout",
    "negative_derived_taxiout",
]

print("\nQUALITY FLAGS\n")

for column in quality_columns:
    if column in monthly.columns:
        print(f"{column}: {int(monthly[column].sum()):,}")

# --------------------------------------------------
# Build Markdown report.
# --------------------------------------------------

report = []

report.append(
    "# EDA 4.11 - Post-Departure Feature Availability "
    "and Timestamp Validation"
)

report.append("")
report.append("## Processing details")
report.append("")
report.append("- Period: 2022-2024")
report.append("- Monthly files: 36")
report.append(f"- Total rows: {total_rows:,}")
report.append("- Batch size: 50,000")
report.append("- Original Parquet files modified: No")
report.append("- Processing method: One monthly file at a time")
report.append("")

report.append("## Overall comparison results")
report.append("")
report.append(markdown_table(comparison))
report.append("")

report.append("## Timestamp quality findings")
report.append("")

for column in quality_columns:
    if column in monthly.columns:
        report.append(
            f"- {column}: {int(monthly[column].sum()):,}"
        )

report.append("")
report.append("## Monthly processing summary")
report.append("")
report.append(
    markdown_table(
        monthly[
            [
                "file",
                "rows",
                "valid_departure_pairs",
                "valid_taxiout_pairs",
            ]
        ]
    )
)

report.append("")
report.append("## Calculation conventions")
report.append("")
report.append("- HHMM converted into minutes after midnight.")
report.append("- 2400 interpreted as midnight.")
report.append("- Departure delay uses nearest-day clock normalization.")
report.append("- Taxi-out uses midnight-crossing adjustment.")
report.append("- DepDelayMinutes derived as max(DepDelay, 0).")
report.append("- DepDel15 derived as DepDelay >= 15.")
report.append("")

report.append("## Important limitations")
report.append("")
report.append(
    "HHMM clock values alone cannot reconstruct multi-day "
    "departure delays. Nearest-day normalization is suitable "
    "for ordinary clock-time comparisons but does not establish "
    "the actual elapsed duration of extreme delays."
)
report.append("")
report.append(
    "Historical timestamp consistency does not establish "
    "real-time airline feed publication latency or prove "
    "when a value became available to a live prediction system."
)
report.append("")
report.append(
    "Unusual values must be investigated rather than "
    "automatically removed or corrected."
)
report.append("")

report.append("## Output files")
report.append("")
report.append("- eda_4_11_monthly_summary.csv")
report.append("- eda_4_11_comparison_summary.csv")
report.append("- eda_4_11_mismatch_examples.csv")
report.append("- eda_4_11_timestamp_validation_report.md")

output_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\nMarkdown report successfully created:")
print(output_path)

print("\nMismatch examples saved:", len(mismatches))

print("\n" + "=" * 65)
print("REPORT FINALIZATION COMPLETED")
print("=" * 65)

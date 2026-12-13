
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"
OUTPUT_FILE = REPORT_DIR / "eda_4_11_final_timestamp_validation_and_source_verification.md"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

report = r"""# EDA 4.11 — Final Post-Departure Timestamp Validation and Source Verification

## 1. Objective

Validate the availability and consistency of post-departure features, particularly:

- `DepTime`
- `WheelsOff`
- `DepDelay`
- `DepDelayMinutes`
- `DepDel15`
- `TaxiOut`

The purpose was to check timestamp-derived calculations against the official BTS-reported values, investigate discrepancies, and confirm whether the processed Parquet data preserved the original BTS source records.

## 2. Validation scope

- Period: January 2022 to December 2024
- Monthly files processed: 36
- Records processed: 20,240,662
- Processing approach: monthly Parquet files, processed individually
- Original-source verification: 8 monthly BTS ZIP files
- Exact flight cases checked against original CSVs: 9
- ZIP files were read directly without extraction.
- No source ZIP or Parquet files were modified.

## 3. Full-dataset field validation

| Field | Eligible records | Matches | Mismatches | Agreement |
|---|---:|---:|---:|---:|
| DepDelay | 20,218,484 | 20,218,440 | 44 | 99.999782% |
| TaxiOut | 20,240,662 | 20,240,658 | 4 | 99.999980% |
| DepDelayMinutes | 20,218,484 | 20,218,441 | 43 | 99.999787% |
| DepDel15 | 20,218,484 | 20,218,479 | 5 | 99.999975% |

These are the results of the original full-dataset validation. The later original-source verification examined nine selected cases; it was not a second full-dataset comparison.

## 4. Timestamp quality flags

| Quality flag | Count |
|---|---:|
| depdelay_clock_ambiguous | 61 |
| recorded_depdelay_over_12h | 22,178 |
| taxiout_recorded_over_12h | 0 |
| unusual_derived_taxiout | 0 |
| negative_derived_taxiout | 0 |

A large recorded departure delay is not automatically an invalid record. Such cases were flagged for investigation rather than automatically removed or clipped.

## 5. DST diagnostic

A separate DST-aware diagnostic was performed on the 48 sampled mismatch entries.

- 47 cases could be calculated.
- 1 case was classified as ambiguous or nonexistent.
- 43 of the 47 calculable cases matched the BTS DepDelay exactly.
- Sample agreement: 91.49%.
- Observed adjustments:
  - -60 minutes: 32 cases
  - 0 minutes: 8 cases
  - +60 minutes: 7 cases
- Four residual differences remained: -18, -5, -3 and +2 minutes.

**Important limitation:** The 91.49% result applies only to this selected mismatch sample. It is not the agreement rate for the complete dataset.

The diagnostic demonstrates that local-clock and DST interpretation can explain many sampled differences. It does not establish that every mismatch is caused by DST.

## 6. Exact verification against original BTS ZIP files

Nine selected records were located in their original monthly BTS CSV files and compared with their corresponding processed Parquet records.

All nine records matched the original BTS source values for the inspected fields.

### 6.1 DepDelay discrepancy cases

| Date | Flight | HHMM-derived DepDelay | BTS DepDelay | Difference |
|---|---|---:|---:|---:|
| 2022-08-22 | YX 3547 EWR-IND | -7 | -4 | -3 |
| 2023-03-11 | G4 2104 DSM-AZA | 78 | 96 | -18 |
| 2023-11-24 | OO 5400 DRO-DEN | 13 | 18 | -5 |
| 2024-05-23 | YX 5620 LGA-CMH | 284 | 282 | +2 |
| 2022-11-06 | DL 2305 FAI-SEA | 1 | 61 | -60 |

For all five records, BTS `DepDelay` agreed with `DepDelayMinutes`. The `DepDel15` value was also consistent with the official delay classification.

### 6.2 TaxiOut discrepancy cases

| Date | Flight | HHMM-derived TaxiOut | BTS TaxiOut | Difference |
|---|---|---:|---:|---:|
| 2024-01-15 | AA 667 PHL-PIT | 178 | 184 | -6 |
| 2024-02-26 | AA 1501 BZN-ORD | 163 | 181 | -18 |
| 2024-05-15 | AA 512 TPA-ORD | 165 | 188 | -23 |
| 2024-06-22 | AA 1627 EWR-ORD | 174 | 198 | -24 |

These differences were present in the original BTS CSV records. They were not introduced by Parquet conversion.

### 6.3 Original-source verification conclusion

For all nine selected cases:

- A unique original BTS record was found.
- The inspected original CSV values matched the corresponding processed Parquet values.
- The records were read directly from ZIP archives without extracting or modifying the source files.

This verifies source preservation for the nine inspected cases. It does not prove that every row in all 36 months was independently compared against its original CSV.

## 7. Official BTS field definitions

The BTS documentation distinguishes gate-departure time from wheels-off time.

- `DepTime`: actual gate-departure time, recorded in local time.
- `CRSDepTime`: scheduled departure time in local time.
- `DepDelay`: difference between actual gate-departure time and scheduled departure time.
- `WheelsOff`: actual wheels-off time in local time.
- `TaxiOut`: elapsed time between departure from the origin airport gate and wheels-off.

Therefore:

- Departure delay is not calculated from `WheelsOff`.
- Taxi-out duration represents a separate operational interval.
- HHMM clock subtraction must account for midnight and local-time/DST interpretation.
- A reconstructed duration should not silently replace the official BTS-reported duration.

Official references:

1. BTS Technical Directive No. 40 — 2026 On-Time Performance:
   https://www.bts.gov/explore-topics-and-geography/modes/aviation/number-40-technical-directive-reporting-time

2. BTS TranStats Glossary:
   https://www.transtats.bts.gov/printglossary.asp

3. BTS TranStats Field Definitions:
   https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ

The 2026 directive states that other reporting directions remain unchanged from Technical Directive No. 31. The field definitions above are used here to explain the BTS reporting concepts relevant to this investigation.

## 8. Final data-handling decisions

1. Preserve official BTS values for `DepDelay`, `DepDelayMinutes`, `DepDel15`, and `TaxiOut`.
2. Do not replace official values with independently reconstructed HHMM durations.
3. Do not automatically remove or clip unusual delay values based only on their magnitude.
4. Handle midnight crossings explicitly in any independent timestamp calculations.
5. Treat local-time and DST ambiguity as a validation concern.
6. Do not assume that every remaining discrepancy is caused by DST, rounding, or a particular operational event.
7. Retain mismatch examples and diagnostic reports for traceability.
8. Keep source-data discrepancies separate from processing errors.

## 9. Post-departure feature eligibility implications

The post-departure prediction moment remains immediately after the wheels-off event has been received by the prediction system.

The intended post-departure feature set can include the approved actual departure information:

- `DepTime`
- `WheelsOff`
- `DepDelay`
- `TaxiOut`
- `DepDelayMinutes`
- `DepDel15`

However, historical BTS data does not provide the actual application receipt timestamp for each event.

Consequently, this historical validation establishes field consistency and source preservation. It does not prove that each field was available to a real-time prediction system at the exact prediction cutoff.

A real operational implementation must distinguish:
- Event timestamp
- Data received timestamp
- Prediction cutoff timestamp

A feature is eligible only when it has been received by the prediction cutoff.

## 10. Limitations

- Nine selected records were verified against original BTS ZIP files, not every mismatch in the complete dataset.
- The DST-aware diagnostic was performed on a selected mismatch sample.
- BTS historical records do not provide the real-time receipt timestamps required to prove operational feature availability.
- The remaining differences between HHMM-derived calculations and BTS-reported durations have not all been explained.
- No unsupported correction has been applied to the source data.

## 11. Final conclusion

EDA 4.11 confirms extremely high agreement between independently calculated values and official BTS values across the 2022–2024 validation dataset.

The remaining selected discrepancies were checked against the original BTS ZIP files. All nine inspected records matched their processed Parquet source values.

Therefore, the evidence does not indicate a Parquet-processing error in these cases. The remaining differences concern the relationship between reconstructed local-clock durations and official BTS-reported values.

The project will preserve the official BTS values, document unresolved discrepancies, and avoid unsupported timestamp corrections.

**EDA 4.11 status: COMPLETE.**

---

## Related project reports

- `reports/eda_4_11_timestamp_validation_report.md`
- `reports/eda_4_11_mismatch_examples.csv`
- `reports/eda_4_11_mismatch_original_records.csv`
- `reports/eda_4_11_dst_mismatch_diagnostic.csv`
- `reports/phase3_data_quality_summary.md`
- `reports/final_feature_availability_and_leakage_rules.md`
"""

OUTPUT_FILE.write_text(report, encoding="utf-8")

print("=" * 80)
print("EDA 4.11 FINAL REPORT CREATED")
print("=" * 80)
print(f"File: {OUTPUT_FILE}")
print(f"Size: {OUTPUT_FILE.stat().st_size:,} bytes")
print("Original ZIP and Parquet data were not modified.")
print("=" * 80)

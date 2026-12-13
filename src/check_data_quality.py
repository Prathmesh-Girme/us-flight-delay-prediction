
import zipfile
import pandas as pd
from io import TextIOWrapper

file_path = "dataset/raw/2022_1.zip"

with zipfile.ZipFile(file_path, "r") as zip_ref:

    csv_file = [
        file for file in zip_ref.namelist()
        if file.endswith(".csv")
    ][0]

    with zip_ref.open(csv_file) as file:

        df = pd.read_csv(
            TextIOWrapper(file, encoding="utf-8"),
            low_memory=False
        )

print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- Important Column Statistics ---")

columns = [
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "ArrDelay",
    "ArrDel15",
    "Cancelled",
    "Diverted"
]

print(df[columns].describe(include="all"))

print("\n--- Target Distribution ---")

print("\nArrival Delay Classification:")
print(df["ArrDel15"].value_counts(dropna=False))

print("\nCancelled Flights:")
print(df["Cancelled"].value_counts(dropna=False))

print("\nDiverted Flights:")
print(df["Diverted"].value_counts(dropna=False))

print("\n--- Missing Values in Important Columns ---")
print(df[columns].isnull().sum())

print("\n--- Date Range ---")
print(df["FlightDate"].min(), "to", df["FlightDate"].max())

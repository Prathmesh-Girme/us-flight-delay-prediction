
import zipfile
import glob
import pandas as pd
from io import TextIOWrapper

# Select January 2022 for initial inspection
file_path = "dataset/raw/2022_1.zip"

with zipfile.ZipFile(file_path, "r") as zip_ref:

    csv_file = [
        f for f in zip_ref.namelist()
        if f.endswith(".csv")
    ][0]

    print("CSV File:", csv_file)

    with zip_ref.open(csv_file) as file:

        # Read only first 1000 rows
        df = pd.read_csv(
            TextIOWrapper(file, encoding="utf-8"),
            nrows=1000,
            low_memory=False
        )

print("\nDataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum().sort_values(ascending=False).head(20))

print("\nDataset Information:")
df.info()

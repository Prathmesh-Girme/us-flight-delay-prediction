
import os
import glob
import zipfile

DATA_PATH = "dataset/raw/*.zip"

files = sorted(glob.glob(DATA_PATH))

print("=" * 60)
print("FLIGHT DATASET VALIDATION")
print("=" * 60)

print("Total ZIP files:", len(files))

valid_files = 0
failed_files = []

for file in files:

    filename = os.path.basename(file)

    try:
        with zipfile.ZipFile(file, "r") as zip_ref:

            # Verify ZIP integrity
            bad_file = zip_ref.testzip()

            if bad_file is not None:
                raise Exception("Corrupted ZIP contents")

            # Find CSV files
            csv_files = [
                name for name in zip_ref.namelist()
                if name.lower().endswith(".csv")
            ]

            if not csv_files:
                raise Exception("No CSV found inside ZIP")

            valid_files += 1

            print(f"VALID: {filename}")
            print("CSV:", csv_files[0])

    except Exception as error:

        failed_files.append(filename)
        print(f"FAILED: {filename} - {error}")

print("\n" + "=" * 60)
print("VALIDATION SUMMARY")
print("=" * 60)

print("Total files:", len(files))
print("Valid files:", valid_files)
print("Failed files:", len(failed_files))

if failed_files:
    print("Failed ZIP files:", failed_files)

if len(files) != 48:
    print("WARNING: Expected 48 monthly files.")

print("\nValidation completed!")

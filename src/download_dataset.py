
import requests
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present"
)

OUTPUT_DIR = "dataset/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

YEARS = range(2022, 2026)

def download_month(year, month):

    filename = f"{year}_{month}.zip"

    url = f"{BASE_URL}_{year}_{month}.zip"
    filepath = os.path.join(OUTPUT_DIR, filename)

    if os.path.exists(filepath):
        return f"Already downloaded: {filename}"

    try:
        response = requests.get(url, timeout=180)
        response.raise_for_status()

        with open(filepath, "wb") as file:
            file.write(response.content)

        return f"Downloaded: {filename}"

    except Exception as error:
        return f"Failed: {filename} - {error}"


tasks = [
    (year, month)
    for year in YEARS
    for month in range(1, 13)
]

print(f"Total files to download: {len(tasks)}")

# Limited parallel downloads
with ThreadPoolExecutor(max_workers=2) as executor:

    futures = [
        executor.submit(download_month, year, month)
        for year, month in tasks
    ]

    for future in as_completed(futures):
        print(future.result())

print("Download process completed!")

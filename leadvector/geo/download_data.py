# ===== download_data.py (Updated for Robustness) =====
import os
import requests
import zipfile
import time
from tqdm import tqdm

# A dictionary to manage the files we need to download and extract.
FILES_TO_DOWNLOAD = {
    "counties": {
        "url": "https://www2.census.gov/geo/tiger/TIGER2022/COUNTY/tl_2022_us_county.zip",
        "zip_name": "counties.zip",
        "extract_folder": "tl_2022_us_county",
    },
    "urban_areas": {
        "url": "https://www2.census.gov/geo/tiger/TIGER2020/UAC/tl_2020_us_uac20.zip",
        "zip_name": "urban_areas.zip",
        "extract_folder": "tl_2020_us_uac20",
    },
    "freight_corridors": {
        # --- THIS SECTION IS UPDATED ---
        "url": "https://ops.fhwa.dot.gov/freight/infrastructure/nfn/nhfn_gis/nhfn2023.zip",
        "zip_name": "freight_corridors.zip",
        "extract_folder": "NHFN_2023", # Updated folder name
    }
}

def download_and_unzip(data_dir: str = "data", retries: int = 3):
    """
    Downloads and unzips the required shapefiles into a target directory.
    Includes retry logic and a browser-like User-Agent for robustness.
    """
    print(f"--- Starting Data Download and Extraction into '{data_dir}/' ---")
    os.makedirs(data_dir, exist_ok=True)

    # --- Added for robustness: Define a browser-like User-Agent ---
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }

    for name, info in FILES_TO_DOWNLOAD.items():
        extract_path = os.path.join(data_dir, info["extract_folder"])
        zip_path = os.path.join(data_dir, info["zip_name"])

        if os.path.exists(extract_path):
            print(f"✅ Data for '{name}' already exists in '{extract_path}'. Skipping.")
            continue

        print(f"\n--- Processing data for '{name}' ---")

        # --- Added for robustness: Retry loop ---
        for attempt in range(retries):
            try:
                print(f"Downloading {info['url']} (Attempt {attempt + 1}/{retries})...")
                response = requests.get(info["url"], stream=True, headers=headers, timeout=30)
                response.raise_for_status()

                total_size = int(response.headers.get('content-length', 0))
                progress_bar = tqdm(total=total_size, unit='iB', unit_scale=True, desc=f"Downloading {name}")
                with open(zip_path, 'wb') as file:
                    for data in response.iter_content(chunk_size=8192):
                        progress_bar.update(len(data))
                        file.write(data)
                progress_bar.close()
                break  # Exit loop if download is successful

            except requests.exceptions.RequestException as e:
                print(f"Error on attempt {attempt + 1}: {e}")
                if attempt < retries - 1:
                    time.sleep(5)  # Wait 5 seconds before retrying
                else:
                    print(f"Failed to download '{name}' after {retries} attempts.")
                    continue # Move to next file

        if not os.path.exists(zip_path):
            continue # If download failed, skip to the next file in the list

        try:
            print(f"Unzipping '{zip_path}' to '{extract_path}'...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_path)
            print(f"✅ Successfully downloaded and unzipped '{name}'.")
        
        except zipfile.BadZipFile:
            print(f"Error: The downloaded file '{zip_path}' is not a valid zip file.")
        
        finally:
            if os.path.exists(zip_path):
                os.remove(zip_path)
                print(f"Removed temporary file '{zip_path}'.")

if __name__ == "__main__":
    download_and_unzip()
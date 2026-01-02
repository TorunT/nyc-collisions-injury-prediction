import sys
from pathlib import Path
import pandas as pd

from src.config import RAW_DIR


DATA_URL = "https://data.cityofnewyork.us/api/views/h9gi-nx95/rows.csv?accessType=DOWNLOAD"
OUTPUT_PATH = RAW_DIR / "nyc_motor_vehicle_collisions.csv"

def main(force: bool = False) -> int:
    if OUTPUT_PATH.exists() and not force:
        print(f"File already exists: {OUTPUT_PATH}")
        print("Use: python -m src.download_data --force")
        return 0

    print("Downloading CSV. This can take a while because the dataset is large.")
    df = pd.read_csv(DATA_URL, low_memory=False)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved: {OUTPUT_PATH}  Rows: {len(df):,}  Cols: {df.shape[1]}")
    return 0

if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    raise SystemExit(main(force=force_flag))

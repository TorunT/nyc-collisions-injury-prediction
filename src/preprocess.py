import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RAW_DIR, PROCESSED_DIR


RAW_PATH = RAW_DIR / "nyc_motor_vehicle_collisions.csv"
OUT_TRAIN = PROCESSED_DIR / "train.parquet"
OUT_TEST = PROCESSED_DIR / "test.parquet"

def load_raw() -> pd.DataFrame:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Missing raw file: {RAW_PATH}. Run download_data first.")
    return pd.read_csv(RAW_PATH, low_memory=False)

def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    rename = {
        "CRASH DATE": "crash_date",
        "CRASH TIME": "crash_time",
        "BOROUGH": "borough",
        "ZIP CODE": "zip_code",
        "LATITUDE": "latitude",
        "LONGITUDE": "longitude",
        "NUMBER OF PERSONS INJURED": "persons_injured",
        "NUMBER OF PERSONS KILLED": "persons_killed",
        "CONTRIBUTING FACTOR VEHICLE 1": "factor_v1",
        "VEHICLE TYPE CODE 1": "vehicle_v1",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    df["crash_datetime"] = pd.to_datetime(
        df["crash_date"].astype(str) + " " + df["crash_time"].astype(str),
        errors="coerce"
    )

    for col in ["persons_injured", "persons_killed", "latitude", "longitude"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["crash_datetime"])

    if "persons_injured" in df.columns:
        df["injury_flag"] = (df["persons_injured"].fillna(0) > 0).astype(int)
    else:
        raise ValueError("Expected persons_injured column not found after rename.")

    df["hour"] = df["crash_datetime"].dt.hour
    df["dayofweek"] = df["crash_datetime"].dt.dayofweek
    df["month"] = df["crash_datetime"].dt.month

    keep_cols = [
        "injury_flag", "hour", "dayofweek", "month",
        "borough", "zip_code", "latitude", "longitude",
        "factor_v1", "vehicle_v1"
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols]

    for c in ["borough", "zip_code", "factor_v1", "vehicle_v1"]:
        if c in df.columns:
            df[c] = df[c].fillna("UNKNOWN").astype(str)

    return df

def split_and_save(df: pd.DataFrame) -> None:
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["injury_flag"]
    )
    train_df.to_parquet(OUT_TRAIN, index=False)
    test_df.to_parquet(OUT_TEST, index=False)
    print(f"Saved train: {OUT_TRAIN}  rows: {len(train_df):,}")
    print(f"Saved test : {OUT_TEST}  rows: {len(test_df):,}")

def main() -> None:
    df = load_raw()
    df = clean(df)
    split_and_save(df)

if __name__ == "__main__":
    main()

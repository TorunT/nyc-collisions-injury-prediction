# Vision Zero collision severity prediction (NYC)

## Goal
Predict whether a crash results in at least one injury using NYC Open Data collision records.

## Quick start
1) Create venv and install
- python -m venv .venv
- activate it
- pip install -r requirements.txt

2) Download data
- python -m src.download_data

3) Preprocess
- python -m src.preprocess

4) Train
- python -m src.train

5) Evaluate
- python -m src.evaluate

## Next upgrades for your application
- Add better models (RandomForest, XGBoost if you choose)
- Handle location features: intersection hashing, geohash, or clustering
- Build a small Streamlit dashboard with a map and risk ranking
- Add a short report in /reports explaining your design decisions

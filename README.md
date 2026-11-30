# NYC Collision Injury Prediction

A supervised machine learning portfolio project using NYC Open Data collision records to classify whether a recorded crash involves at least one injury.

## Technical overview

- Python, pandas, scikit-learn, NumPy, PyArrow and joblib.
- Binary target: `injury_flag`, derived from the reported number of injured persons.
- Feature engineering: hour, day of week, month, borough, ZIP code, coordinates, contributing factor and vehicle type.
- Preprocessing: missing value imputation and one-hot encoding within a scikit-learn pipeline.
- Baseline model: logistic regression with balanced class weights.
- Evaluation: stratified train/test split, additional validation split, classification reports and ROC AUC.
- Model artifact: serialized preprocessing and classifier pipeline (`logreg.joblib`).

## Workflow

NYC Open Data CSV → cleaning and feature engineering → Parquet train/test datasets → model training → held-out test evaluation.

## Quick start

From the repository root, create a virtual environment and activate it:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.download_data
python -m src.preprocess
python -m src.train
python -m src.evaluate
```

The dataset is large; downloading and processing may take time and substantial memory.

## Data source

[NYC Open Data: Motor Vehicle Collisions – Crashes](https://data.cityofnewyork.us/d/h9gi-nx95).

## Evaluation and limitations

The scripts report precision, recall, F1 and ROC AUC. No numerical performance claim is made here without a recorded evaluation run. Random stratified splits do not establish future-period generalization. Some predictors are recorded after a crash, so this is retrospective injury classification, not a validated pre-crash forecasting or operational safety system. Missing injury counts are currently treated as zero during preprocessing; this assumption warrants sensitivity analysis.

## Potential extensions

- Temporal holdout evaluation and comparison against additional baselines.
- Explicit missing-label handling and feature availability checks.
- Reproducible dependency versions and automated tests.

## Reproducibility details

Both stratified splits use random seed 42 and a 20% holdout. Numeric imputation uses the median; categorical imputation uses the most frequent value.

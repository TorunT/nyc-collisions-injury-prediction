# NYC Collision Injury Prediction

A supervised machine learning portfolio project using NYC Open Data to classify whether a recorded motor vehicle collision resulted in at least one injury.

## Data and methodology

- Source: [NYC Motor Vehicle Collisions – Crashes](https://data.cityofnewyork.us/d/h9gi-nx95).
- Target: binary injury indicator derived from the reported number of persons injured.
- Features: crash hour, weekday, month, borough, ZIP code, coordinates, contributing factor and vehicle type where available.
- Model: class-weighted logistic regression using scikit-learn.
- Preprocessing: median numeric imputation, most-frequent categorical imputation and one-hot encoding within a fitted pipeline.
- Evaluation: stratified 80/20 train/test split, followed by a stratified 80/20 training/validation split within the training partition (random seed 42).
- Outputs: classification reports and ROC AUC; the fitted preprocessing and model pipeline is serialized with joblib.

## Reproduce locally

From the repository root, create and activate a Python virtual environment, then run:

```bash
python -m pip install -r requirements.txt
python -m src.download_data
python -m src.preprocess
python -m src.train
python -m src.evaluate
```

The download can be large. Processed datasets use Parquet. The saved model is named `logreg.joblib`.

## Limitations and next steps

This is a retrospective classification baseline, not a deployed safety system or a validated prospective crash-risk predictor. Contributing factors may only be available after a crash. Missing injury counts are currently treated as zero; their impact should be assessed. Random splits do not establish generalization to future periods. Future work should compare temporal holdouts, inspect class imbalance and calibration, and report reproducible metrics with a dated data snapshot. No numerical performance claims are made here without verified run outputs.

## Technical skills

Python, pandas, NumPy, scikit-learn, feature engineering, classification, model evaluation, Parquet and joblib.

# NYC Motor Vehicle Collision Injury Prediction
Author: Tulay Torun 
Date: 2026-01-02  
GitHub: https://github.com/TorunT/nyc-collisions-injury-prediction

## Executive summary
This project builds a reproducible machine learning pipeline to predict whether a motor vehicle collision in New York City resulted in at least one injury. It demonstrates a complete data science workflow including data preparation, feature engineering, model training, evaluation, and reporting.

A baseline Logistic Regression model achieved ROC AUC around 0.68 on validation and test sets, indicating moderate predictive signal from time and context features. Results were consistent across splits, suggesting limited overfitting.

## Problem statement
Goal: Predict a binary injury outcome for each crash record.
- Target label: `injury_flag = 1` if the number of persons injured is greater than 0, else 0.
- Use case: Support exploratory analysis and prioritization of safety investigations.
This model is a predictive baseline and should not be used to make causal claims or assign fault.

## Dataset
Source: NYC Open Data, Motor Vehicle Collisions (Crashes).  
Direct CSV download:
https://data.cityofnewyork.us/api/views/h9gi-nx95/rows.csv?accessType=DOWNLOAD

The dataset contains one row per crash and includes date, time, borough, zip code, contributing factor, vehicle type, and injury counts. Missing values are common and some records may be updated over time.

## Data preparation
Main preparation steps:
- Parsed crash date and crash time into a datetime field.
- Converted injury counts to numeric.
- Created `injury_flag` as the classification target.
- Engineered time features: hour, day of week, month.
- Selected a compact feature set that is available for many records:
  - hour, dayofweek, month
  - borough, zip_code
  - contributing factor vehicle 1
  - vehicle type code 1
- Handled missing values using imputers:
  - Categorical: most frequent value
  - Numeric: median
- One hot encoded categorical columns in the modeling pipeline.

## Modeling approach
Baseline model: Logistic Regression with class weighting enabled to address class imbalance.

Reasons for the baseline choice:
- Strong, interpretable baseline for structured data
- Fast to train and easy to reproduce
- Useful reference point before trying more complex models

## Evaluation
The project uses:
- A train and test split created in preprocessing
- A validation split taken from the training data during model training

Primary metric: ROC AUC (threshold independent and suitable for imbalanced classification).  
Additional outputs: classification report (precision, recall, f1) to show trade offs.

## Results
Observed baseline performance:
- Train ROC AUC: about 0.677
- Validation ROC AUC: about 0.678
- Test ROC AUC: about 0.677

Interpretation:
- Similar AUC across train, validation, and test suggests stable generalization for this feature set.
- Injury class precision is lower than injury class recall, meaning the model catches many injury cases but also produces false positives. This is a common trade off in imbalanced problems and should be managed by threshold selection depending on the use case.

## Conclusions
This project demonstrates an end to end and reproducible approach to a real public dataset. A simple baseline model achieves consistent performance with ROC AUC near 0.68. The pipeline can be extended with better location features, richer context features, and more advanced models.

## Limitations and responsible use
- Public crash datasets contain missing values and reporting inconsistencies.
- Records can change due to revisions and updates.
- Results represent predictive association, not causation.
- The model should not be used for legal, medical, or blame related decisions.

## Next steps
1. Feature engineering
   - Rush hour, weekend, and season features
   - Location binning from latitude and longitude
   - Interaction features such as hour by borough

2. Modeling
   - Gradient boosted trees
   - Calibrated probabilities and threshold tuning

3. Evaluation
   - Precision recall curves and PR AUC
   - Time aware split to simulate forecasting into the future

## Reproducibility
From the repository root:
- `python -m src.preprocess`
- `python -m src.train`
- `python -m src.evaluate`

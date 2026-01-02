import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

from src.config import PROCESSED_DIR, MODELS_DIR


TRAIN_PATH = PROCESSED_DIR / "train.parquet"
MODEL_PATH = MODELS_DIR / "logreg.joblib"


def main() -> None:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Missing processed file: {TRAIN_PATH}. Run: python -m src.preprocess"
        )

    df = pd.read_parquet(TRAIN_PATH)

    if "injury_flag" not in df.columns:
        raise ValueError("Expected target column 'injury_flag' not found in train data.")

    y = df["injury_flag"].astype(int)
    X = df.drop(columns=["injury_flag"])

    # Split train/validation for a more realistic metric than training-only
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Identify column types
    cat_cols = [c for c in X_train.columns if X_train[c].dtype == "object"]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    # Pipelines that REMOVE NaNs (this is the fix for your error)
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    pre = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, cat_cols),
            ("num", num_pipe, num_cols),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        n_jobs=None,  # keep compatible across sklearn versions
    )

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])

    # Train
    pipe.fit(X_train, y_train)

    # Evaluate on train
    train_pred = pipe.predict(X_train)
    train_proba = pipe.predict_proba(X_train)[:, 1]
    print("\n=== Train metrics ===")
    print(classification_report(y_train, train_pred))
    print(f"Train ROC AUC: {roc_auc_score(y_train, train_proba):.4f}")

    # Evaluate on validation
    val_pred = pipe.predict(X_val)
    val_proba = pipe.predict_proba(X_val)[:, 1]
    print("\n=== Validation metrics ===")
    print(classification_report(y_val, val_pred))
    print(f"Validation ROC AUC: {roc_auc_score(y_val, val_proba):.4f}")

    # Save the full pipeline (preprocessing + model)
    joblib.dump(pipe, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()

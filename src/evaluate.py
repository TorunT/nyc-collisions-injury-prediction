import joblib
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score

from src.config import PROCESSED_DIR, MODELS_DIR


TEST_PATH = PROCESSED_DIR / "test.parquet"
MODEL_PATH = MODELS_DIR / "logreg.joblib"

def main() -> None:
    test_df = pd.read_parquet(TEST_PATH)
    y = test_df["injury_flag"].astype(int)
    X = test_df.drop(columns=["injury_flag"])

    model = joblib.load(MODEL_PATH)
    preds = model.predict(X)
    proba = model.predict_proba(X)[:, 1]

    print(classification_report(y, preds))
    print(f"Test ROC AUC: {roc_auc_score(y, proba):.4f}")

if __name__ == "__main__":
    main()

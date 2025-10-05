from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

HERE = Path(__file__).resolve().parents[1]
RAW_PATH = HERE / "data" / "raw" / "transactions.csv"
MODEL_DIR = HERE.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(RAW_PATH)
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # RandomForest with class_weight balanced
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    y_proba = rf.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.2).astype(int)  # 0.2 threshold instead of 0.5

    print(classification_report(y_test, y_pred, digits=3))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    y_proba = rf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print(f"ROC-AUC: {auc:.3f}")

    model_path = MODEL_DIR / "rf_fraud.joblib"
    joblib.dump(rf, model_path)
    print(f"Saved model to {model_path}")

if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

# Paths
HERE = Path(__file__).resolve().parents[1]
RAW_PATH = HERE / "data" / "raw" / "transactions.csv"
MODEL_DIR = HERE.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

def main():
    # 1. Load data
    df = pd.read_csv(RAW_PATH)

    # 2. Split features and label
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 4. Create pipeline: scaler + logistic regression
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    # 5. Fit model
    pipe.fit(X_train, y_train)

    # 6. Evaluate
    y_pred = pipe.predict(X_test)
    print(classification_report(y_test, y_pred, digits=3))

    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
    import matplotlib.pyplot as plt

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:\n", cm)

    # ROC-AUC
    y_proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print(f"ROC-AUC: {auc:.3f}")

    # Plot ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.show()

    # 7. Save model
    model_path = MODEL_DIR / "logreg_fraud.joblib"
    joblib.dump(pipe, model_path)
    print(f"Saved model to {model_path}")

if __name__ == "__main__":
    main()

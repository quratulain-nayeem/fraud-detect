from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

# Paths
HERE = Path(__file__).resolve().parents[2]  # project root (fraud-detect/)
RAW_DIR = HERE / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RAW_DIR / "transactions.csv"

def main(n_samples=20000, n_features=20, fraud_ratio=0.02, random_state=42):
    """
    Generate a synthetic, imbalanced transactions dataset.
    - fraud_ratio ~2% positives to simulate real fraud rarity.
    """
    # class weights: [non-fraud, fraud]
    weights = [1.0 - fraud_ratio, fraud_ratio]

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=8,
        n_redundant=4,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=2,
        weights=weights,
        flip_y=0.01,             # a bit of label noise like real life
        class_sep=1.0,           # how separable classes are
        random_state=random_state
    )

    # Turn into a DataFrame with human-ish column names
    cols = [f"feat_{i:02d}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["amount"] = np.abs(np.random.lognormal(mean=3.0, sigma=1.0, size=n_samples)).round(2)
    df["is_fraud"] = y.astype(int)

    # (Optional) simple leakage-like feature to discuss later
    # df["suspicious_flag"] = ((df["amount"] > df["amount"].quantile(0.98)) & (df["feat_00"] > 1.5)).astype(int)

    df.to_csv(OUT_PATH, index=False)
    print(f"Saved dataset: {OUT_PATH} (rows={len(df)}, frauds={df['is_fraud'].sum()} [{df['is_fraud'].mean()*100:.2f}%])")

if __name__ == "__main__":
    main()

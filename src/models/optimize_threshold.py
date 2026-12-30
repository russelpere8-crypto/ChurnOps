
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score
)

DATA_PATH = Path("data/processed/telco_churn_clean.csv")
ARTIFACTS_DIR = Path("artifacts")

THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def main():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    results = []

    for model_name in ["logistic_regression", "random_forest"]:

        model_path = ARTIFACTS_DIR / f"{model_name}.joblib"

        if not model_path.exists():
            print(f"Modèle introuvable : {model_path}")
            continue

        pipeline = joblib.load(model_path)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        for threshold in THRESHOLDS:

            predictions = (probabilities >= threshold).astype(int)

            results.append({
                "model": model_name,
                "threshold": threshold,
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "f1_score": f1_score(
                    y_test, predictions, zero_division=0
                ),
                "roc_auc": roc_auc_score(y_test, probabilities)
            })

    results_df = pd.DataFrame(results)

    if results_df.empty:
        print("Aucun modèle disponible.")
        return

    results_df = results_df.sort_values(
        by="f1_score",
        ascending=False
    )

    print("\n========== TOP 10 CONFIGURATIONS ==========")
    print(results_df.head(10).to_string(index=False))

    print("\n========== MEILLEUR SEUIL PAR MODELE ==========")

    best_models = results_df.loc[
        results_df.groupby("model")["f1_score"].idxmax()
    ]

    print(best_models.to_string(index=False))

    results_df.to_csv(
        ARTIFACTS_DIR / "threshold_comparison.csv",
        index=False
    )

    best_models.to_json(
        ARTIFACTS_DIR / "best_thresholds.json",
        orient="records",
        indent=4
    )

    print("\nRésultats sauvegardés dans artifacts/.")


if __name__ == "__main__":
    main()

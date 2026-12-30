import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

DATA_PATH = Path("data/processed/telco_churn_clean.csv")
ARTIFACTS_DIR = Path("artifacts")

RANDOM_STATE = 42


def train_models():

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    # Identify column types
    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    # Preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=2
        )
    }

    results = {}

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        print(f"\n========== TRAINING: {name} ==========")

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions)),
            "recall": float(recall_score(y_test, predictions)),
            "f1_score": float(f1_score(y_test, predictions)),
            "roc_auc": float(roc_auc_score(y_test, probabilities))
        }

        results[name] = metrics

        print("\nMETRICS")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        print("\nCONFUSION MATRIX")
        print(confusion_matrix(y_test, predictions))

        print("\nCLASSIFICATION REPORT")
        print(classification_report(
            y_test,
            predictions,
            target_names=["No Churn", "Churn"]
        ))

        # Save complete preprocessing + model pipeline
        joblib.dump(
            pipeline,
            ARTIFACTS_DIR / f"{name}.joblib"
        )

    # Save comparison
    with open(
        ARTIFACTS_DIR / "model_comparison.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    print("\n========== MODEL COMPARISON ==========")

    for name, metrics in results.items():
        print(
            f"{name}: "
            f"F1={metrics['f1_score']:.4f} | "
            f"Recall={metrics['recall']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )

    print("\nModels saved in:", ARTIFACTS_DIR)


if __name__ == "__main__":
    train_models()

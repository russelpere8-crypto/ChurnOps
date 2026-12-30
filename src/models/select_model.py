
import json
import joblib
import mlflow
import mlflow.sklearn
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
    confusion_matrix
)

DATA_PATH = Path("data/processed/telco_churn_clean.csv")
ARTIFACTS_DIR = Path("artifacts")

THRESHOLDS = [
    0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70
]

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("ChurnOps-Experiments")


def build_preprocessor(X):

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    return ColumnTransformer([
        ("numerical", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numerical_features),

        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ])


def build_models():

    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=2
        )
    }


def main():

    ARTIFACTS_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.40,
        random_state=42,
        stratify=y
    )

    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    print("DATA SPLIT")
    print("Train:", len(X_train))
    print("Validation:", len(X_validation))
    print("Test:", len(X_test))

    results = []

    for name, model in build_models().items():

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        validation_probabilities = pipeline.predict_proba(
            X_validation
        )[:, 1]

        threshold_results = []

        for threshold in THRESHOLDS:

            validation_predictions = (
                validation_probabilities >= threshold
            ).astype(int)

            threshold_results.append({
                "threshold": threshold,
                "f1_score": f1_score(
                    y_validation,
                    validation_predictions,
                    zero_division=0
                )
            })

        best_threshold = max(
            threshold_results,
            key=lambda item: item["f1_score"]
        )["threshold"]

        # Évaluation finale sur le jeu de test
        test_probabilities = pipeline.predict_proba(X_test)[:, 1]

        test_predictions = (
            test_probabilities >= best_threshold
        ).astype(int)

        metrics = {
            "accuracy": accuracy_score(y_test, test_predictions),
            "precision": precision_score(
                y_test, test_predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, test_predictions, zero_division=0
            ),
            "f1_score": f1_score(
                y_test, test_predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(y_test, test_probabilities)
        }

        with mlflow.start_run(run_name=f"final_{name}"):

            mlflow.log_param("model_type", name)
            mlflow.log_param("threshold", best_threshold)
            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("validation_size", len(X_validation))
            mlflow.log_param("test_size", len(X_test))
            mlflow.log_param("dataset_rows", len(df))
            mlflow.log_param("random_state", 42)

            mlflow.log_params(model.get_params())
            mlflow.log_metrics(metrics)

            mlflow.log_dict(
                {
                    "labels": ["No Churn", "Churn"],
                    "matrix": confusion_matrix(
                        y_test, test_predictions
                    ).tolist()
                },
                "confusion_matrix.json"
            )

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                serialization_format="cloudpickle"
            )

            joblib.dump(
                pipeline,
                ARTIFACTS_DIR / f"{name}_final.joblib"
            )

            results.append({
                "model": name,
                "threshold": best_threshold,
                **metrics
            })

        print(f"\n========== FINAL MODEL: {name} ==========")
        print("Selected threshold:", best_threshold)

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        ARTIFACTS_DIR / "final_model_comparison.csv",
        index=False
    )

    best_model = results_df.sort_values(
        "f1_score", ascending=False
    ).iloc[0]

    selection = {
        "model": best_model["model"],
        "threshold": float(best_model["threshold"]),
        "metrics": {
            metric: float(best_model[metric])
            for metric in [
                "accuracy", "precision", "recall",
                "f1_score", "roc_auc"
            ]
        }
    }

    with open(
        ARTIFACTS_DIR / "model_selection.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(selection, file, indent=4)

    print("\n========== SELECTED MODEL ==========")
    print(json.dumps(selection, indent=4))
    print("\nSelection saved successfully.")


if __name__ == "__main__":
    main()

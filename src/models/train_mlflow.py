import mlflow
import mlflow.sklearn
import pandas as pd
import joblib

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

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("ChurnOps-Experiments")


def main():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    preprocessor = ColumnTransformer([
        ("numerical", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numerical_features),

        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {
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

    ARTIFACTS_DIR.mkdir(exist_ok=True)

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        with mlflow.start_run(run_name=name):

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)
            probabilities = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions),
                "recall": recall_score(y_test, predictions),
                "f1_score": f1_score(y_test, predictions),
                "roc_auc": roc_auc_score(y_test, probabilities)
            }

            mlflow.log_params(model.get_params())
            mlflow.log_param("model_type", name)
            mlflow.log_param("random_state", 42)
            mlflow.log_param("test_size", 0.20)
            mlflow.log_param("dataset_rows", len(df))

            mlflow.log_metrics(metrics)

            mlflow.log_dict(
                {
                    "labels": ["No Churn", "Churn"],
                    "matrix": confusion_matrix(
                        y_test, predictions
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
                ARTIFACTS_DIR / f"{name}.joblib"
            )

            print(f"\n========== MLFLOW RUN: {name} ==========")

            for metric, value in metrics.items():
                print(f"{metric}: {value:.4f}")

            print("Run ID:", mlflow.active_run().info.run_id)

    print("\nMLflow experiments recorded successfully.")


if __name__ == "__main__":
    main()

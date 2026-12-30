import pandas as pd
import json
import joblib

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "artifacts" / "logistic_regression_final.joblib"
CONFIG_PATH = ROOT_DIR / "artifacts" / "model_selection.json"

model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

THRESHOLD = config["threshold"]

app = FastAPI(
    title="ChurnOps API",
    description="API de prédiction du risque de résiliation client",
    version="1.0.0"
)


class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=1000)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@app.get("/")
def home():
    return {
        "message": "ChurnOps API is running",
        "model": config["model"],
        "threshold": THRESHOLD
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict")
def predict(customer: CustomerData):

    try:
        customer_df = pd.DataFrame([customer.model_dump()])
        probability = float(model.predict_proba(customer_df)[0, 1])
        print("MODEL CLASSES:", model.classes_)
        print("RAW PROBABILITIES:", model.predict_proba(customer_df))
        print("CHURN PROBABILITY:", repr(probability))
        print("THRESHOLD:", THRESHOLD)

        prediction = int(probability >= THRESHOLD)

        return {
            "prediction": "Churn" if prediction == 1 else "No Churn",
            "churn_probability": round(probability, 4),
            "threshold": THRESHOLD,
            "model": config["model"]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

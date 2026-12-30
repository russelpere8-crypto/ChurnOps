import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/Telco-Customer-Churn.csv")
OUTPUT_PATH = Path("data/processed/telco_churn_clean.csv")


def clean_data():
    df = pd.read_csv(RAW_PATH)

    initial_rows = len(df)

    # Remove irrelevant identifier
    df = df.drop(columns=["customerID"])

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )

    # New customers with zero tenure have zero total charges
    mask = df["tenure"] == 0
    df.loc[mask, "TotalCharges"] = 0

    # Validate remaining missing values
    if df.isnull().sum().sum() > 0:
        raise ValueError("Unexpected missing values detected.")

    # Validate target
    if not set(df["Churn"].unique()).issubset({"Yes", "No"}):
        raise ValueError("Unexpected target values.")

    # Save cleaned dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("========== CLEANING REPORT ==========")
    print("Initial rows:", initial_rows)
    print("Final rows:", len(df))
    print("Removed columns: customerID")
    print("Remaining missing values:", df.isnull().sum().sum())
    print("TotalCharges dtype:", df["TotalCharges"].dtype)
    print("Zero tenure:", (df["tenure"] == 0).sum())
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    clean_data()

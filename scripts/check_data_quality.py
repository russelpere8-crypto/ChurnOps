import pandas as pd

path = "data/raw/Telco-Customer-Churn.csv"
df = pd.read_csv(path)

print("========== TOTAL CHARGES ANALYSIS ==========")

total = df["TotalCharges"].astype(str).str.strip()

print("Empty strings:", (total == "").sum())

numeric_total = pd.to_numeric(total, errors="coerce")

print("Invalid numeric values:", numeric_total.isna().sum())

print("\n========== TENURE ANALYSIS ==========")
print("Customers with tenure = 0:", (df["tenure"] == 0).sum())

print("\n========== TARGET ANALYSIS ==========")
print(df["Churn"].value_counts())

print("\n========== UNIQUE CUSTOMER IDS ==========")
print("Unique IDs:", df["customerID"].nunique())
print("Total rows:", len(df))

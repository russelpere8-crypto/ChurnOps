import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATES ==========")
print(df.duplicated().sum())

print("\n========== TARGET DISTRIBUTION ==========")
print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True) * 100)

print("\n========== DATASET SUMMARY ==========")
print(df.describe(include="all").T)

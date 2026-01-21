import pandas as pd
import numpy as np

# -------------------------------
# LOAD CSV DATASET
# -------------------------------
df = pd.read_csv("employee_dataset.csv")   # make sure CSV is in same folder

# -------------------------------
# DISPLAY DATA
# -------------------------------
print("First 5 Rows:\n", df.head())
print("\nLast 5 Rows:\n", df.tail())

# -------------------------------
# DATASET SHAPE
# -------------------------------
print("\nDataset Shape")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# -------------------------------
# DATA TYPES & NULL VALUES
# -------------------------------
print("\nDataset Info")
df.info()

# -------------------------------
# STATISTICAL SUMMARY
# -------------------------------
print("\nStatistical Summary")
print(df.describe())

# -------------------------------
# FEATURE TYPE IDENTIFICATION
# -------------------------------
numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = df.select_dtypes(include=['object']).columns.tolist()
binary_features = [col for col in df.columns if df[col].nunique() == 2]

print("\nNumerical Features:", numerical_features)
print("Categorical Features:", categorical_features)
print("Binary Features:", binary_features)
print("Ordinal Features: Education_Level, Performance_Rating")

# -------------------------------
# UNIQUE VALUES (CATEGORICAL)
# -------------------------------
print("\nUnique Values in Categorical Columns")
for col in categorical_features:
    print(f"\n{col}:")
    print(df[col].value_counts())

# -------------------------------
# MISSING VALUES ANALYSIS
# -------------------------------
print("\nMissing Values Count")
print(df.isnull().sum())

print("\nMissing Values Percentage")
print((df.isnull().sum() / len(df)) * 100)

# -------------------------------
# TARGET & INPUT FEATURES
# -------------------------------
target = "Target_Promotion"

X = df.drop(columns=[target])
y = df[target]

print("\nInput Features Shape:", X.shape)
print("Target Shape:", y.shape)

# -------------------------------
# ML SUITABILITY CHECK
# -------------------------------
print("\nML Suitability Check")
if df.shape[0] >= 10:
    print("✔ Dataset is suitable for Machine Learning")
else:
    print("⚠ Dataset is too small for ML")

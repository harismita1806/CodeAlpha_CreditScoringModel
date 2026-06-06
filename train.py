import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Load dataset
df = pd.read_csv("dataset.csv")

# Select useful columns
df = df[[
    "Age",
    "Annual_Income",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Interest_Rate",
    "Num_of_Loan",
    "Credit_Score"
]]

# Replace missing symbols
df.replace(["_", "NA", ""], pd.NA, inplace=True)

# Convert columns to numeric
for col in [
    "Age",
    "Annual_Income",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Interest_Rate",
    "Num_of_Loan"
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove missing rows
df.dropna(inplace=True)

# Encode target labels
encoder = LabelEncoder()
df["Credit_Score"] = encoder.fit_transform(df["Credit_Score"])

# Features and target
X = df.drop("Credit_Score", axis=1)
y = df["Credit_Score"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model.pkl")

print("Credit Scoring Model Trained Successfully!")
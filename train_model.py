import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import joblib

# Load dataset
data = pd.read_csv("crop_yield.csv")

# Separate features & target
X = data.drop(columns=["Yield"])
y = data["Yield"]

# Encode categorical columns
encoders = {}
for col in X.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le   # save encoder for later

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model + encoders as one bundle
bundle = {"model": model, "encoders": encoders, "columns": X.columns.tolist()}
joblib.dump(bundle, "crop_yield_model.pkl")

print("✅ Model + encoders saved as crop_yield_model.pkl")
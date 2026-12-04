
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# Load dataset
df = pd.read_csv("cyber_crime_data.csv")

features = ["Year", "State", "Crime_Type"]
target = "Reported_Cases"

# Historical training and testing split
train = df[df["Year"] <= 2023]
test = df[df["Year"] > 2023]

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

# Convert categorical columns
preprocessor = ColumnTransformer([
    (
        "category",
        OneHotEncoder(handle_unknown="ignore"),
        ["State", "Crime_Type"]
    )
], remainder="passthrough")

# Build regression model
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", Ridge(alpha=1.0))
])

model = TransformedTargetRegressor(
    regressor=pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

print("=" * 45)
print("CYBER CRIME PREDICTION MODEL")
print("=" * 45)
print("Training records:", len(train))
print("Testing records:", len(test))
print(f"R2 Score: {r2:.4f}")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

# Save model evaluation
metrics = {
    "r2": float(r2),
    "mae": float(mae),
    "rmse": float(rmse)
}

joblib.dump(metrics, "metrics.pkl")

# Retrain using all available records
model.fit(df[features], df[target])

# Save trained model
joblib.dump(model, "model.pkl")

print("Model trained successfully!")
print("Model saved as model.pkl")
print("Metrics saved as metrics.pkl")
print("=" * 45)

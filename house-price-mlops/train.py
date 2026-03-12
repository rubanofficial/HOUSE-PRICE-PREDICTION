"""
House Price Prediction — Model Training Script
================================================
Uses the California Housing dataset from scikit-learn to train a
Linear Regression model and tracks the experiment with MLflow.
"""

# ── 1. Imports ──────────────────────────────────────────────────────────────
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import mlflow
import mlflow.sklearn
import joblib

# ── 2. Load the dataset ────────────────────────────────────────────────────
# fetch_california_housing() returns a Bunch object with .data and .target
housing = fetch_california_housing()

# Convert to a pandas DataFrame for easier inspection
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df["target"] = housing.target  # median house value (in $100k)

print("Dataset shape:", df.shape)
print(df.head())

# ── 3. Separate features (X) and target (y) ────────────────────────────────
X = df.drop("target", axis=1)
y = df["target"]

# ── 4. Split into training and testing sets (80 / 20) ──────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing  samples: {len(X_test)}")

# ── 5. Train a Linear Regression model ─────────────────────────────────────
model = LinearRegression()
model.fit(X_train, y_train)

# ── 6. Evaluate the model ──────────────────────────────────────────────────
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"\nMean Squared Error: {mse:.4f}")

# ── 7. Track the experiment with MLflow ─────────────────────────────────────
# Set the experiment name (creates it if it doesn't exist)
mlflow.set_experiment("house-price-prediction")

with mlflow.start_run():
    # Log model parameters
    mlflow.log_param("model_type", "LinearRegression")
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)

    # Log evaluation metrics
    mlflow.log_metric("mse", mse)

    # Log the trained model as an MLflow artifact
    mlflow.sklearn.log_model(model, "model")

    print("MLflow run logged successfully.")

# ── 8. Save the model locally as model.pkl ──────────────────────────────────
joblib.dump(model, "model.pkl")
print("Model saved to model.pkl")

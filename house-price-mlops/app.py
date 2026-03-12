"""
House Price Prediction — FastAPI Application
==============================================
Loads the trained model (model.pkl) and exposes a POST /predict
endpoint that returns a predicted house price.
"""

import os
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

# ── 1. Load the trained model ───────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(MODEL_PATH)

# ── 2. Create the FastAPI app ───────────────────────────────────────────────
app = FastAPI(
    title="House Price Prediction API",
    description="Predict California house prices using a Linear Regression model.",
    version="1.0.0",
)


# ── 3. Define the request body schema ───────────────────────────────────────
class HouseFeatures(BaseModel):
    MedInc: float       # Median income (tens of thousands USD)
    HouseAge: float     # Median house age (years)
    AveRooms: float     # Average rooms per household
    AveBedrms: float    # Average bedrooms per household
    Population: float   # Block group population
    AveOccup: float     # Average household members
    Latitude: float     # Block group latitude
    Longitude: float    # Block group longitude

    class Config:
        json_schema_extra = {
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.984,
                "AveBedrms": 1.024,
                "Population": 322.0,
                "AveOccup": 2.556,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }


# ── 4. Health-check endpoint ────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "model": "LinearRegression", "version": "1.0.0"}


# ── 5. Prediction endpoint ──────────────────────────────────────────────────
@app.post("/predict")
def predict(features: HouseFeatures):
    """Accept house features and return the predicted price."""
    # Convert input to the array format the model expects
    input_array = np.array([[
        features.MedInc,
        features.HouseAge,
        features.AveRooms,
        features.AveBedrms,
        features.Population,
        features.AveOccup,
        features.Latitude,
        features.Longitude,
    ]])

    # Model predicts in units of $100k
    prediction = model.predict(input_array)[0]
    price = round(prediction * 100_000, 2)

    return {
        "predicted_price": price,
        "unit": "USD",
    }

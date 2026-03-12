"""
House Price Prediction — Web UI
================================
A simple Flask app that loads the trained model and lets users
enter housing features to get a predicted price.
"""

import os
import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# ── Load the trained model ──────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(MODEL_PATH)

# Feature definitions: key, human-readable label, hint text, example value
FEATURE_INFO = [
    {"key": "MedInc",     "label": "Median Income",            "hint": "In tens of thousands of USD",       "example": "8.32"},
    {"key": "HouseAge",   "label": "House Age",                "hint": "Median age of houses (years)",      "example": "41"},
    {"key": "AveRooms",   "label": "Avg Rooms",                "hint": "Average rooms per household",       "example": "6.98"},
    {"key": "AveBedrms",  "label": "Avg Bedrooms",             "hint": "Average bedrooms per household",    "example": "1.02"},
    {"key": "Population", "label": "Population",               "hint": "Block group population",            "example": "322"},
    {"key": "AveOccup",   "label": "Avg Occupancy",            "hint": "Average household members",         "example": "2.56"},
    {"key": "Latitude",   "label": "Latitude",                 "hint": "Block group latitude",              "example": "37.88"},
    {"key": "Longitude",  "label": "Longitude",                "hint": "Block group longitude",             "example": "-122.23"},
]

FEATURE_KEYS = [f["key"] for f in FEATURE_INFO]


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    values = {f["key"]: "" for f in FEATURE_INFO}

    if request.method == "POST":
        try:
            input_values = [float(request.form[f["key"]]) for f in FEATURE_INFO]
            values = {f["key"]: request.form[f["key"]] for f in FEATURE_INFO}

            pred = model.predict(np.array([input_values]))[0]
            prediction = round(pred * 100_000, 2)
        except (ValueError, KeyError):
            prediction = "error"

    return render_template("index.html", feature_info=FEATURE_INFO,
                           values=values, prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True, port=5000)

import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "ann_weights.npz"
SCALER_PATH = PROJECT_ROOT / "models" / "ann_scaler.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"ANN model not found: {MODEL_PATH}")
if not SCALER_PATH.exists():
    raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}")

weights = np.load(MODEL_PATH)
LAYERS = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(len(weights.files) // 2)]
scaler = joblib.load(SCALER_PATH)

# Gemini is optional: without a key the API uses the fixed sentence.
# The timeout is in milliseconds and must stay below the dashboard's 30 s.
API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
gemini = (
    genai.Client(api_key=API_KEY, http_options=types.HttpOptions(timeout=15000))
    if API_KEY
    else None
)


def ann_probability(scaled):
    """Same calculation as the Keras model (dropout is off when predicting)."""
    out = scaled.astype("float32")
    for w, b in LAYERS[:-1]:
        out = np.maximum(out @ w + b, 0)
    w, b = LAYERS[-1]
    return float(1 / (1 + np.exp(-(out @ w + b)))[0][0])


app = FastAPI(
    title="Credit Card Default Risk Prediction API",
    description="ANN-based credit card default risk prediction system",
    version="1.0.0",
)


class CustomerInput(BaseModel):
    credit_limit: float = Field(gt=0)
    age: int = Field(ge=18, le=100)
    utilization_ratio: float = Field(ge=0, le=1)


def explain(customer, probability, risk_category):
    """Return (explanation, source). Never lets Gemini break a prediction."""
    fallback = (
        f"The model estimates a {probability * 100:.2f}% probability of "
        f"default. The predicted risk category is {risk_category}."
    )
    if gemini is None:
        return fallback, "template"

    prompt = f"""
Explain this credit default prediction in simple language, in under 150 words.
This is an educational project that uses synthetic data.

Credit limit (no currency given): {customer.credit_limit}
Age: {customer.age}
Credit utilization ratio: {customer.utilization_ratio}
Estimated default probability: {probability:.2%}
Risk category: {risk_category}

Rules:
- The probability is a model estimate, not a guarantee, and can be wrong.
- Do not claim that any input causes default.
- Do not invent payment history or other information.
- Do not approve or reject anyone. Recommend human review.
"""
    try:
        response = gemini.models.generate_content(
            model=GEMINI_MODEL, contents=prompt
        )
        if response.text:
            return response.text, "gemini"
    except Exception as error:
        logging.warning("Gemini explanation failed: %s", error)
    return fallback, "template"


@app.get("/")
def home():
    return {
        "message": "Credit Card Default Risk API is running!",
        "model": "Artificial Neural Network",
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict")
def predict(customer: CustomerInput):
    try:
        input_data = pd.DataFrame(
            [[customer.credit_limit, customer.age, customer.utilization_ratio]],
            columns=["LIMIT_BAL", "AGE", "UTIL_RATIO"],
        )
        probability = ann_probability(scaler.transform(input_data))
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Prediction failed: {error}"
        )

    if probability < 0.3:
        risk_category = "Low"
    elif probability < 0.5:
        risk_category = "Moderate"
    else:
        risk_category = "High"

    explanation, source = explain(customer, probability, risk_category)

    return {
        "default_probability": round(probability, 4),
        "default_probability_percentage": round(probability * 100, 2),
        "predicted_class": int(probability >= 0.5),
        "risk_category": risk_category,
        "explanation": explanation,
        "explanation_source": source,
        "disclaimer": (
            "Educational prediction using synthetic data. "
            "This is not a real lending decision."
        ),
    }
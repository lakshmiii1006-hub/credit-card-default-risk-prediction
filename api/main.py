
from pathlib import Path

import joblib
import pandas as pd
import tensorflow as tf

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "ann_credit_default_model.keras"
SCALER_PATH = PROJECT_ROOT / "models" / "ann_scaler.pkl"


# ==========================================
# 2. LOAD TRAINED MODEL AND SCALER
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"ANN model not found: {MODEL_PATH}")

if not SCALER_PATH.exists():
    raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

scaler = joblib.load(SCALER_PATH)


# ==========================================
# 3. CREATE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Credit Card Default Risk Prediction API",
    description="ANN-based credit card default risk prediction system",
    version="1.0.0"
)


# ==========================================
# 4. CUSTOMER INPUT VALIDATION
# ==========================================

class CustomerInput(BaseModel):

    credit_limit: float = Field(gt=0)
    age: int = Field(ge=18, le=100)
    utilization_ratio: float = Field(ge=0, le=1)


# ==========================================
# 5. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Credit Card Default Risk API is running!",
        "model": "Artificial Neural Network"
    }


# ==========================================
# 6. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True
    }


# ==========================================
# 7. PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict(customer: CustomerInput):

    try:

        # Prepare customer input
        input_data = pd.DataFrame(
            [[
                customer.credit_limit,
                customer.age,
                customer.utilization_ratio
            ]],
            columns=[
                "LIMIT_BAL",
                "AGE",
                "UTIL_RATIO"
            ]
        )

        # Apply saved scaler
        scaled_data = scaler.transform(input_data)

        # Generate ANN prediction
        probability = float(
            model.predict(
                scaled_data,
                verbose=0
            )[0][0]
        )

        # Determine predicted class
        predicted_class = int(probability >= 0.5)

        # Determine risk category
        if probability < 0.3:
            risk_category = "Low"

        elif probability < 0.5:
            risk_category = "Moderate"

        else:
            risk_category = "High"

        # Generate explanation
        explanation = (
            f"The model estimates a {probability * 100:.2f}% "
            f"probability of default. The predicted risk category "
            f"is {risk_category}."
        )

        return {
            "default_probability": round(probability, 4),
            "default_probability_percentage": round(
                probability * 100, 2
            ),
            "predicted_class": predicted_class,
            "risk_category": risk_category,
            "explanation": explanation,
            "disclaimer": (
                "Educational prediction using synthetic data. "
                "This is not a real lending decision."
            )
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

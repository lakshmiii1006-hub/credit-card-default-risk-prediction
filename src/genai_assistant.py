
import os
from pathlib import Path

import joblib
import pandas as pd
import tensorflow as tf

from dotenv import load_dotenv
from google import genai
import time


# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "Gemini API key not found. Check your .env file."
    )


# --------------------------------------------------
# 2. LOAD SAVED ANN MODEL AND SCALER
# --------------------------------------------------

MODEL_PATH = PROJECT_ROOT / "models" / "ann_credit_default_model.keras"
SCALER_PATH = PROJECT_ROOT / "models" / "ann_scaler.pkl"

ann_model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

scaler = joblib.load(SCALER_PATH)

print("ANN model loaded successfully.")
print("Scaler loaded successfully.")


# --------------------------------------------------
# 3. CONNECT TO GEMINI
# --------------------------------------------------

client = genai.Client(api_key=API_KEY)

GEMINI_MODEL = "gemini-3.5-flash-lite"


# --------------------------------------------------
# 4. PREDICT CUSTOMER DEFAULT RISK
# --------------------------------------------------

def predict_customer(limit_bal, age, util_ratio):

    customer_data = pd.DataFrame([{
        "LIMIT_BAL": limit_bal,
        "AGE": age,
        "UTIL_RATIO": util_ratio
    }])

    scaled_data = scaler.transform(customer_data)

    probability = float(
        ann_model.predict(scaled_data, verbose=0)[0][0]
    )

    prediction = 1 if probability >= 0.50 else 0

    if probability < 0.30:
        risk_level = "Low"
    elif probability < 0.50:
        risk_level = "Moderate"
    else:
        risk_level = "High"

    return probability, prediction, risk_level


# --------------------------------------------------
# 5. GENERATE AI EXPLANATION
# --------------------------------------------------

def generate_ai_explanation(
    limit_bal,
    age,
    util_ratio,
    probability,
    prediction,
    risk_level
):

    prompt = f"""
You are an AI assistant explaining a credit default
risk prediction for an educational project.

The ANN model produced the following results:

Credit Limit: {limit_bal}
Customer Age: {age}
Credit Utilization Ratio: {util_ratio}

Predicted Default Probability: {probability:.2%}
Predicted Class: {prediction}
Risk Category: {risk_level}

Explain the prediction in simple language.

Include these sections:

1. Prediction Summary
2. Understanding the Risk Score
3. Customer Information to Review
4. Important Limitations
5. Responsible Decision Making

Important instructions:

- Explain that the probability is a model estimate,
  not a guarantee.
- Do not claim that any input feature causes default.
- Do not invent payment history or financial information.
- Do not make an actual lending or rejection decision.
- Mention that this project uses synthetic educational data.
- Recommend human review before any real financial decision.
- Be clear that the model may make incorrect predictions.
- Do not assume or display any currency symbol.
  The credit limit unit is unspecified.
"""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )

            return response.text

        except Exception as error:
            if attempt == 2:
                raise error

            print(
                f"Gemini is temporarily busy. "
                f"Retrying in {5 * (attempt + 1)} seconds..."
            )

            time.sleep(5 * (attempt + 1))


# --------------------------------------------------
# 6. CUSTOMER INPUT
# --------------------------------------------------

def main():

    print("\n====================================")
    print("GENAI CREDIT RISK EXPLANATION SYSTEM")
    print("====================================")

    try:

        limit_bal = float(
            input("\nEnter Credit Limit: ")
        )

        age = int(
            input("Enter Customer Age: ")
        )

        util_ratio = float(
            input("Enter Utilization Ratio (0 to 1): ")
        )

        if limit_bal <= 0:
            raise ValueError("Credit limit must be positive.")

        if age < 18 or age > 100:
            raise ValueError("Enter a valid age between 18 and 100.")

        if util_ratio < 0 or util_ratio > 1:
            raise ValueError(
                "Utilization ratio must be between 0 and 1."
            )

        # Get ANN prediction

        probability, prediction, risk_level = (
            predict_customer(
                limit_bal,
                age,
                util_ratio
            )
        )

        print("\n====================================")
        print("ANN PREDICTION RESULTS")
        print("====================================")

        print(
            f"Default Probability: {probability:.2%}"
        )

        print(
            f"Predicted Class: {prediction}"
        )

        print(
            f"Risk Category: {risk_level}"
        )

        # Get Gemini explanation

        print("\nGenerating AI explanation...")

        explanation = generate_ai_explanation(
            limit_bal,
            age,
            util_ratio,
            probability,
            prediction,
            risk_level
        )

        print("\n====================================")
        print("GEMINI AI EXPLANATION")
        print("====================================")

        print(explanation)

        print("\n====================================")
        print("END OF REPORT")
        print("====================================")

    except ValueError as error:
        print("\nInput Error:", error)

    except Exception as error:
        print("\nAn error occurred:", error)
        print(
            "Check your API key, internet connection, "
            "Gemini model availability and API quota."
        )


# --------------------------------------------------
# 7. RUN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    main()


import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="Credit Default Risk Predictor",
    page_icon="",
    layout="centered"
)

API_URL = "http://127.0.0.1:8000/predict"

# Application title
st.title("Credit Card Default Risk Predictor")
st.write(
    "An AI-powered system that estimates the probability "
    "of credit card default."
)

st.info(
    "Educational project using synthetically generated data. "
    "Not intended for real lending decisions."
)

# Customer input form
st.subheader("Customer Information")

credit_limit = st.number_input(
    "Credit Limit",
    min_value=1.0,
    value=670000.0,
    step=1000.0
)

age = st.number_input(
    "Customer Age",
    min_value=18,
    max_value=100,
    value=65
)

utilization_ratio = st.slider(
    "Credit Utilization Ratio",
    min_value=0.0,
    max_value=1.0,
    value=0.6,
    step=0.01
)

# Prediction button
if st.button("Predict Default Risk", type="primary"):

    customer_data = {
        "credit_limit": credit_limit,
        "age": age,
        "utilization_ratio": utilization_ratio
    }

    try:
        with st.spinner("Generating prediction..."):

            response = requests.post(
                API_URL,
                json=customer_data,
                timeout=60
            )

        response.raise_for_status()
        result = response.json()

        st.subheader("Prediction Results")

        st.metric(
            "Default Probability",
            f"{result['default_probability_percentage']:.2f}%"
        )

        st.write(
            f"**Predicted Class:** {result['predicted_class']}"
        )

        st.write(
            f"**Risk Category:** {result['risk_category']}"
        )

        st.write("**Explanation**")
        st.write(result["explanation"])

        st.warning(result["disclaimer"])

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to the prediction API. "
            "Please start the FastAPI server first."
        )

    except requests.exceptions.RequestException as error:
        st.error(f"API request failed: {error}")

    except Exception as error:
        st.error(f"Unexpected error: {error}")

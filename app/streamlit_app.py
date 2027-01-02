import os
import base64
import html
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from datetime import datetime

import altair as alt
import pandas as pd
import requests
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Credit Risk Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000/predict"
)

HEALTH_URL = API_URL.rsplit("/", 1)[0] + "/health"

RISK_ORDER = ["Low", "Moderate", "High"]

RISK_COLORS = {
    "Low": "#1f9d63",
    "Moderate": "#d98e1f",
    "High": "#d6404d"
}

PROB = "Default Probability (%)"


# =========================================================
# HTML HELPER
# =========================================================

def render_html(markup):
    """Markdown shows indented HTML after a blank line as code, so flatten it."""
    flat = " ".join(
        line.strip() for line in markup.splitlines() if line.strip()
    )
    st.markdown(flat, unsafe_allow_html=True)


# =========================================================
# HERO BACKGROUND
# =========================================================

def hero_background():

    image_path = Path(__file__).parent / "assets" / "hero.png"

    if image_path.exists():

        with open(image_path, "rb") as image_file:
            encoded = base64.b64encode(
                image_file.read()
            ).decode()

        return (
            "linear-gradient(90deg, rgba(16,43,80,0.95), rgba(23,101,165,0.55)), "
            f"url(data:image/png;base64,{encoded})"
        )

    return "linear-gradient(120deg, #102b50, #1765a5)"


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    f"""
    <style>

    .stApp {{
        background: #f5f7fb;
    }}

    #MainMenu {{
        visibility: hidden;
    }}

    footer {{
        visibility: hidden;
    }}

    header[data-testid="stHeader"] {{
        background: transparent;
    }}

    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }}

    .hero {{
        background-image: {hero_background()};
        background-size: cover;
        background-position: center;
        padding: 35px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }}

    .hero h1 {{
        color: white;
        font-size: 32px;
        font-weight: 750;
        margin-bottom: 5px;
    }}

    .hero p {{
        color: #dce9f8;
        font-size: 14px;
    }}

    .status-online {{
        display: inline-block;
        background: rgba(31, 157, 99, 0.2);
        color: #8df0bd;
        border: 1px solid rgba(141, 240, 189, 0.4);
        padding: 7px 13px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
    }}

    .status-offline {{
        display: inline-block;
        background: rgba(214, 64, 77, 0.2);
        color: #ffb2b8;
        border: 1px solid rgba(255, 178, 184, 0.4);
        padding: 7px 13px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
    }}

    .section-title {{
        font-size: 21px;
        font-weight: 750;
        color: #172b4d;
        margin-top: 12px;
        margin-bottom: 15px;
    }}

    .kpi {{
        background: white;
        border: 1px solid #e7ebf2;
        border-radius: 13px;
        padding: 18px;
        min-height: 110px;
        margin-bottom: 14px;
    }}

    .kpi-label {{
        color: #718096;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 8px;
    }}

    .kpi-value {{
        color: #172b4d;
        font-size: 25px;
        font-weight: 750;
    }}

    .result-card {{
        background: white;
        border: 1px solid #e4eaf2;
        border-radius: 15px;
        padding: 22px;
        margin-top: 15px;
    }}

    .risk-badge {{
        display: inline-block;
        padding: 7px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 13px;
    }}

    .info-banner {{
        background: #eaf3ff;
        border-left: 4px solid #2878c7;
        border-radius: 8px;
        padding: 15px;
        color: #24466b;
        font-size: 13px;
        margin-top: 15px;
    }}

    .footer {{
        text-align: center;
        color: #8290a3;
        font-size: 12px;
        padding: 25px 0 5px 0;
    }}

    div[data-testid="stMetric"] {{
        background: white;
        border: 1px solid #e7ebf2;
        border-radius: 12px;
        padding: 15px;
    }}

    .stButton button {{
        border-radius: 8px;
        font-weight: 650;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# API HEALTH CHECK
# =========================================================

@st.cache_data(ttl=10)
def check_api():

    try:

        response = requests.get(
            HEALTH_URL,
            timeout=5
        )

        response.raise_for_status()

        data = response.json()

        return (
            data.get("status") == "healthy"
            and data.get("model_loaded") is True
        )

    except requests.RequestException:
        return False

    except (ValueError, AttributeError):
        return False


api_online = check_api()


# =========================================================
# HEADER
# =========================================================

status_html = (
    '<span class="status-online">● API SYSTEM ONLINE</span>'
    if api_online
    else '<span class="status-offline">● API SYSTEM OFFLINE</span>'
)

render_html(
    f"""
    <div class="hero">

        <div style="display:flex; justify-content:space-between;
                    align-items:center; flex-wrap:wrap; gap:15px;">

            <div>
                <div style="font-size:13px; letter-spacing:2px;
                            font-weight:700; color:#bcd8f5;">
                    CREDIT RISK INTELLIGENCE
                </div>

                <h1>Credit Default Risk Predictor</h1>

                <p>
                    AI-powered financial analytics, predictive
                    insights and model performance monitoring.
                </p>
            </div>

            <div>{status_html}</div>

        </div>

    </div>
    """
)


# =========================================================
# SESSION STATE
# =========================================================

# Online, history goes to a Postgres database (set DATABASE_URL), because
# the free server wipes its files. Locally it goes to a small SQLite file.
DATABASE_URL = os.getenv("DATABASE_URL")

HISTORY_DB = Path(
    os.getenv(
        "HISTORY_DB",
        Path(__file__).resolve().parent.parent / "history" / "predictions.db"
    )
)


def run_sql(sql, values=()):
    """Run one statement and return any rows."""
    if DATABASE_URL:
        import psycopg2
        connection = psycopg2.connect(DATABASE_URL, connect_timeout=10)
        sql = sql.replace("?", "%s")
        id_type = "SERIAL PRIMARY KEY"
    else:
        HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(HISTORY_DB, timeout=10)
        id_type = "INTEGER PRIMARY KEY"

    with closing(connection) as db:
        cursor = db.cursor()
        cursor.execute(
            "CREATE TABLE IF NOT EXISTS prediction_log "
            f"(id {id_type}, record TEXT NOT NULL)"
        )
        cursor.execute(sql, values)
        rows = cursor.fetchall() if cursor.description else []
        db.commit()
        return rows


def load_history():
    rows = run_sql("SELECT record FROM prediction_log ORDER BY id")
    return [json.loads(row[0]) for row in rows]


def save_prediction(record):
    run_sql(
        "INSERT INTO prediction_log (record) VALUES (?)",
        (json.dumps(record, default=float),)
    )


def clear_history():
    run_sql("DELETE FROM prediction_log")


st.session_state.history = load_history()

if "last_record" not in st.session_state:
    st.session_state.last_record = None

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def display_metric(label, value, note=""):

    render_html(
        f"""
        <div class="kpi">
            <div class="kpi-label">{html.escape(str(label))}</div>
            <div class="kpi-value">{html.escape(str(value))}</div>
            <div style="color:#8793a3;font-size:11px;margin-top:5px;">
                {html.escape(str(note))}
            </div>
        </div>
        """
    )

def section(title):

    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


def predict(credit_limit, age, utilization_ratio):

    payload = {
        "credit_limit": float(credit_limit),
        "age": int(age),
        "utilization_ratio": float(utilization_ratio)
    }

    response = requests.post(
        API_URL,
        json=payload,
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    probability = float(
        result["default_probability_percentage"]
    )

    predicted_class = int(
        result["predicted_class"]
    )

    risk_category = result["risk_category"]

    if not 0 <= probability <= 100:
        raise ValueError("Invalid probability returned by API.")

    if predicted_class not in [0, 1]:
        raise ValueError("Invalid prediction class returned by API.")

    if risk_category not in RISK_ORDER:
        raise ValueError("Invalid risk category returned by API.")

    return result


def show_result(result, credit_limit, age, utilization):

    probability = float(
        result["default_probability_percentage"]
    )

    predicted_class = int(
        result["predicted_class"]
    )

    risk_category = result["risk_category"]

    explanation = result.get(
        "explanation",
        "No additional explanation available."
    )

    disclaimer = result.get(
        "disclaimer",
        "Educational prediction using synthetic data. "
        "This is not a real lending decision."
    )

    risk_color = RISK_COLORS[risk_category]

    prediction_text = (
        "Potential Default"
        if predicted_class == 1
        else "No Default Predicted"
    )

    render_html(
        f"""
        <div class="result-card">

            <div style="display:flex;justify-content:space-between;
                        align-items:center;flex-wrap:wrap;gap:10px;">

                <div>
                    <div style="font-size:13px;color:#718096;">
                        RISK ASSESSMENT RESULT
                    </div>

                    <div style="font-size:25px;font-weight:750;
                                color:#172b4d;margin-top:5px;">
                        {prediction_text}
                    </div>
                </div>

                <span class="risk-badge"
                      style="background:{risk_color}18;
                             color:{risk_color};">
                    {risk_category} Risk
                </span>

            </div>

            <hr style="border:0;border-top:1px solid #edf0f5;
                       margin:20px 0;">

            <div style="font-size:13px;color:#718096;">
                Default Probability
            </div>

            <div style="font-size:35px;font-weight:800;
                        color:#172b4d;">
                {probability:.2f}%
            </div>

            <div style="background:#e9eef5;height:10px;
                        border-radius:10px;margin-top:10px;">

                <div style="background:{risk_color};
                            width:{probability}%;
                            height:10px;border-radius:10px;">
                </div>

            </div>

            <div style="display:flex;justify-content:space-between;
                        color:#8793a3;font-size:11px;margin-top:5px;">

                <span>0%</span>
                <span>100%</span>

            </div>

        </div>
        """
    )

    st.markdown("#### Customer Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Credit Limit", f"₹{credit_limit:,.0f}")
    col2.metric("Age", f"{age} years")
    col3.metric("Utilization", f"{utilization * 100:.1f}%")

    st.markdown(
        "#### AI-Generated Explanation"
        if result.get("explanation_source") == "gemini"
        else "#### Model Explanation"
    )

    st.write(explanation)

    st.info(disclaimer)


# =========================================================
# NAVIGATION TABS
# =========================================================

overview_tab, analytics_tab, history_tab, insights_tab = st.tabs(
    [
        "Overview",
        "Analytics",
        "Prediction History",
        "Model Insights"
    ]
)


# =========================================================
# OVERVIEW TAB
# =========================================================

with overview_tab:

    section("Customer Risk Assessment")

    st.write(
        "Enter customer financial details to estimate "
        "their credit default risk."
    )

    if not api_online:

        st.error(
            "The prediction API is currently unavailable. "
            "Check that the API container is running."
        )

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            credit_limit = st.number_input(
                "Credit Limit (₹)",
                min_value=1000,
                max_value=10000000,
                value=50000,
                step=1000
            )

        with col2:

            age = st.number_input(
                "Customer Age",
                min_value=18,
                max_value=100,
                value=25,
                step=1
            )

        with col3:

            utilization = st.slider(
                "Credit Utilization Ratio",
                min_value=0.0,
                max_value=1.0,
                value=0.50,
                step=0.01,
                format="%.2f"
            )

        submitted = st.form_submit_button(
            "Analyze Credit Risk",
            type="primary",
            use_container_width=True,
            disabled=not api_online
        )

    if submitted:

        st.session_state.last_prediction = None

        try:

            with st.spinner("Analyzing customer risk..."):

                result = predict(
                    credit_limit,
                    age,
                    utilization
                )

            st.session_state.last_prediction = result

            record = {
                "Date & Time": datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                ),
                "Credit Limit (₹)": credit_limit,
                "Age": age,
                "Utilization (%)": round(utilization * 100, 1),
                PROB: round(float(result["default_probability_percentage"]), 2),
                "Predicted Class": int(result["predicted_class"]),
                "Risk Category": result["risk_category"]
            }

            save_prediction(record)
            st.session_state.history.append(record)
            st.session_state.last_record = record

            st.success("Risk assessment completed successfully.")

        except requests.RequestException as error:

            st.error(f"API request failed: {error}")

        except (KeyError, ValueError, TypeError) as error:

            st.error(f"Prediction response error: {error}")

    if st.session_state.last_prediction is not None:

        section("Latest Prediction")

        latest = st.session_state.last_record

        show_result(
            st.session_state.last_prediction,
            latest["Credit Limit (₹)"],
            latest["Age"],
            latest["Utilization (%)"] / 100
        )

    st.markdown("---")

    section("Platform Overview")

    total = len(st.session_state.history)

    if total:

        df = pd.DataFrame(st.session_state.history)

        average = df[PROB].mean()

        high = (df["Risk Category"] == "High").sum()
        moderate = (df["Risk Category"] == "Moderate").sum()
        low = (df["Risk Category"] == "Low").sum()

    else:

        average = 0
        high = 0
        moderate = 0
        low = 0

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        display_metric("Total Predictions", total)

    with col2:
        display_metric("Average Probability", f"{average:.2f}%")

    with col3:
        display_metric("High Risk", high)

    with col4:
        display_metric("Moderate Risk", moderate)

    with col5:
        display_metric("Low Risk", low)


# =========================================================
# ANALYTICS TAB
# =========================================================

with analytics_tab:

    section("Prediction Analytics")

    if not st.session_state.history:

        st.info(
            "No prediction data available yet. "
            "Complete a customer risk assessment first."
        )

    else:

        df = pd.DataFrame(st.session_state.history)

        total = len(df)

        average = df[PROB].mean()

        high = (df["Risk Category"] == "High").sum()

        high_percentage = high / total * 100

        col1, col2, col3 = st.columns(3)

        with col1:
            display_metric("Total Assessments", total)

        with col2:
            display_metric("Average Default Probability", f"{average:.2f}%")

        with col3:
            display_metric("High Risk Percentage", f"{high_percentage:.1f}%")

        st.markdown("---")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:

            section("Risk Category Distribution")

            risk_counts = (
                df["Risk Category"]
                .value_counts()
                .reindex(RISK_ORDER, fill_value=0)
                .reset_index()
            )

            risk_counts.columns = ["Risk Category", "Count"]

            # whole-number ticks only, about five at most
            top = int(risk_counts["Count"].max())
            ticks = list(range(0, top + 1, max(1, -(-top // 5))))

            bars = alt.Chart(risk_counts).mark_bar(
                cornerRadiusTopLeft=5,
                cornerRadiusTopRight=5
            ).encode(
                x=alt.X(
                    "Risk Category:N",
                    sort=RISK_ORDER,
                    title=None,
                    axis=alt.Axis(labelAngle=0)
                ),
                y=alt.Y(
                    "Count:Q",
                    title="Number of Predictions",
                    axis=alt.Axis(values=ticks, format="d")
                ),
                color=alt.Color(
                    "Risk Category:N",
                    scale=alt.Scale(
                        domain=RISK_ORDER,
                        range=[
                            RISK_COLORS["Low"],
                            RISK_COLORS["Moderate"],
                            RISK_COLORS["High"]
                        ]
                    ),
                    legend=None
                ),
                tooltip=["Risk Category", "Count"]
            ).properties(height=300)

            st.altair_chart(
                bars,
                use_container_width=True
            )

        with chart_col2:

            section("Default Probability Trend")

            trend = df.copy()

            trend["Prediction Number"] = range(
                1,
                len(trend) + 1
            )

            line = alt.Chart(trend).mark_line(
                point=True,
                strokeWidth=3
            ).encode(
                x=alt.X(
                    "Prediction Number:O",
                    title="Prediction Number",
                    axis=alt.Axis(labelAngle=0)
                ),
                y=alt.Y(
                    f"{PROB}:Q",
                    title="Default Probability (%)",
                    scale=alt.Scale(domain=[0, 100])
                ),
                tooltip=[
                    "Prediction Number",
                    PROB,
                    "Risk Category"
                ]
            ).properties(height=300)

            st.altair_chart(
                line,
                use_container_width=True
            )

        section("Utilization vs Default Probability")

        scatter = alt.Chart(df).mark_circle(
            size=100,
            opacity=0.75
        ).encode(
            x=alt.X(
                "Utilization (%):Q",
                title="Credit Utilization (%)",
                scale=alt.Scale(domain=[0, 100])
            ),
            y=alt.Y(
                f"{PROB}:Q",
                title="Default Probability (%)",
                scale=alt.Scale(domain=[0, 100])
            ),
            color=alt.Color(
                "Risk Category:N",
                scale=alt.Scale(
                    domain=RISK_ORDER,
                    range=[
                        RISK_COLORS["Low"],
                        RISK_COLORS["Moderate"],
                        RISK_COLORS["High"]
                    ]
                )
            ),
            tooltip=[
                "Age",
                "Utilization (%)",
                PROB,
                "Risk Category"
            ]
        ).properties(height=350)

        st.altair_chart(
            scatter,
            use_container_width=True
        )


# =========================================================
# PREDICTION HISTORY TAB
# =========================================================

with history_tab:

    section("Prediction History")

    if not st.session_state.history:

        st.info("No prediction history available.")

    else:

        df = pd.DataFrame(st.session_state.history)

        col1, col2 = st.columns([2, 1])

        with col1:

            selected_risk = st.multiselect(
                "Filter by Risk Category",
                options=RISK_ORDER,
                default=RISK_ORDER
            )

        with col2:

            st.write("")
            st.write("")

            st.metric(
                "Total Records",
                len(df)
            )

        filtered_df = df[
            df["Risk Category"].isin(selected_risk)
        ]

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Prediction History CSV",
            data=csv_data,
            file_name="credit_risk_prediction_history.csv",
            mime="text/csv"
        )

        st.markdown("---")

        confirm = st.checkbox("I want to permanently delete all history")

        if st.button(
            "Clear Prediction History",
            type="secondary",
            disabled=not confirm
        ):

            clear_history()
            st.session_state.history = []
            st.session_state.last_prediction = None
            st.session_state.last_record = None

            st.rerun()


# =========================================================
# MODEL INSIGHTS TAB
# =========================================================

with insights_tab:

    section("Artificial Neural Network Performance")

    st.write(
        "The ANN model was trained to predict credit card "
        "default risk using customer financial features."
    )

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    with metric_col1:
        display_metric("Accuracy", "74.47%", "ANN test performance")

    with metric_col2:
        display_metric("Precision", "54.74%", "Positive prediction precision")

    with metric_col3:
        display_metric("Recall", "90.08%", "Default detection recall")

    metric_col4, metric_col5, metric_col6 = st.columns(3)

    with metric_col4:
        display_metric("F1 Score", "68.10%", "ANN test performance")

    with metric_col5:
        display_metric("ROC-AUC", "79.31%", "Classification performance")

    with metric_col6:
        display_metric("PR-AUC", "53.51%", "Precision-recall performance")

    st.markdown("---")

    # -----------------------------------------------------
    # ANN ARCHITECTURE
    # -----------------------------------------------------

    section("ANN Architecture")

    st.dataframe(
        pd.DataFrame(
            [
                ("Input", "3 features: credit limit, age, utilization", "-"),
                ("Dense 1", "64 neurons", "ReLU"),
                ("Dropout", "30%", "-"),
                ("Dense 2", "32 neurons", "ReLU"),
                ("Dropout", "20%", "-"),
                ("Dense 3", "16 neurons", "ReLU"),
                ("Output", "1 neuron", "Sigmoid"),
            ],
            columns=["Layer", "Size", "Activation"]
        ),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Training: Adam optimizer, binary cross-entropy loss, "
        "up to 50 epochs with early stopping."
    )

    st.markdown("---")

    # -----------------------------------------------------
    # ML VS ANN COMPARISON
    # -----------------------------------------------------

    section("Machine Learning vs Deep Learning")

    comparison = pd.DataFrame({
        "Model": [
            "Gradient Boosting",
            "Artificial Neural Network"
        ],
        "F1 Score": [
            67.61,
            68.10
        ],
        "Recall": [
            88.43,
            90.08
        ]
    })

    comparison_col1, comparison_col2 = st.columns(2)

    with comparison_col1:

        st.markdown("**F1 Score Comparison**")

        f1_chart = alt.Chart(comparison).mark_bar(
            cornerRadiusTopRight=5,
            cornerRadiusBottomRight=5
        ).encode(
            x=alt.X(
                "F1 Score:Q",
                title="F1 Score (%)",
                scale=alt.Scale(domain=[0, 100])
            ),
            y=alt.Y(
                "Model:N",
                sort=None,
                title=None
            ),
            color=alt.Color(
                "Model:N",
                legend=None
            ),
            tooltip=["Model", "F1 Score"]
        ).properties(height=180)

        st.altair_chart(
            f1_chart,
            use_container_width=True
        )

    with comparison_col2:

        st.markdown("**Recall Comparison**")

        recall_chart = alt.Chart(comparison).mark_bar(
            cornerRadiusTopRight=5,
            cornerRadiusBottomRight=5
        ).encode(
            x=alt.X(
                "Recall:Q",
                title="Recall (%)",
                scale=alt.Scale(domain=[0, 100])
            ),
            y=alt.Y(
                "Model:N",
                sort=None,
                title=None
            ),
            color=alt.Color(
                "Model:N",
                legend=None
            ),
            tooltip=["Model", "Recall"]
        ).properties(height=180)

        st.altair_chart(
            recall_chart,
            use_container_width=True
        )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # -----------------------------------------------------
    # AGE GROUP FAIRNESS
    # -----------------------------------------------------

    section("Age Group Fairness Analysis")

    fairness = pd.DataFrame({
        "Age Group": [
            "18–29",
            "30–44",
            "45–59",
            "60+"
        ],
        "Accuracy (%)": [
            75.2,
            75.3,
            72.8,
            75.2
        ],
        "Default Recall (%)": [
            89.1,
            91.1,
            89.7,
            90.0
        ]
    })

    st.write(
        "The following results compare model performance "
        "across different customer age groups."
    )

    st.dataframe(
        fairness,
        use_container_width=True,
        hide_index=True
    )

    fairness_long = fairness.melt(
        id_vars=["Age Group"],
        value_vars=[
            "Accuracy (%)",
            "Default Recall (%)"
        ],
        var_name="Metric",
        value_name="Performance"
    )

    fairness_chart = alt.Chart(
        fairness_long
    ).mark_bar(
        cornerRadiusTopLeft=4,
        cornerRadiusTopRight=4
    ).encode(
        x=alt.X(
            "Age Group:N",
            title="Age Group"
        ),
        y=alt.Y(
            "Performance:Q",
            title="Performance (%)",
            scale=alt.Scale(domain=[0, 100])
        ),
        color=alt.Color(
            "Metric:N",
            title="Metric"
        ),
        xOffset="Metric:N",
        tooltip=[
            "Age Group",
            "Metric",
            "Performance"
        ]
    ).properties(height=300)

    st.altair_chart(
        fairness_chart,
        use_container_width=True
    )

    st.markdown("---")

    # -----------------------------------------------------
    # RESPONSIBLE AI EVALUATION
    # -----------------------------------------------------

    section("Responsible AI Evaluation")

    responsible_col1, responsible_col2 = st.columns(2)

    with responsible_col1:

        with st.container(border=True):

            st.markdown("**Evaluation Areas**")

            st.markdown("""
            - Data validation and missing-value checks
            - Model performance evaluation
            - Confusion matrix and prediction distribution
            - Age-group performance comparison
            - Human review of predictions
            """)

    with responsible_col2:

        with st.container(border=True):

            st.markdown("**Model Limitations**")

            st.markdown("""
            - Dataset is synthetically generated.
            - Predictions may contain false positives and false negatives.
            - Similar recall does not prove fairness.
            - Real-world validation is still required.
            - The model must not independently decide lending eligibility.
            """)

    st.info(
        "Responsible AI Notice: This project uses synthetic "
        "credit card customer data for academic and educational "
        "purposes. Predictions are estimates, not guaranteed "
        "outcomes. Human review is necessary before any "
        "real-world decision."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        Credit Risk Intelligence & Prediction System
        | Academic Project
        | AI-Powered Credit Risk Analysis
    </div>
    """,
    unsafe_allow_html=True
)
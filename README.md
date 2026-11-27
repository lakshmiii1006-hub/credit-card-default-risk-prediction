# Credit Card Default Risk Intelligence & Prediction System

An end-to-end AI and Data Science project that predicts the probability of credit card default using Machine Learning and Artificial Neural Networks, with Generative AI explanations and a web-based prediction interface.

## 1. Project Overview

The Credit Card Default Risk Intelligence & Prediction System estimates the probability that a customer may default on a future credit card payment.

The system combines traditional Machine Learning, Deep Learning, Generative AI, Responsible AI evaluation, and API-based deployment.

**Project Type:** End-to-End AI / Data Science Project

## 2. Objectives

- Generate and preprocess customer credit data.
- Explore customer data through statistical analysis and visualizations.
- Train and compare multiple Machine Learning algorithms.
- Develop an Artificial Neural Network (ANN) for default prediction.
- Generate understandable prediction explanations using Gemini AI.
- Evaluate model performance and age-group fairness.
- Build a REST API using FastAPI.
- Develop an interactive interface using Streamlit.

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Generative AI | Google Gemini API |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Visualization | Matplotlib |
| Notebook | Jupyter Notebook |
| Version Control | Git, GitHub |

## 4. System Architecture

Customer Input → Streamlit Interface → FastAPI Backend → Data Preprocessing → ANN Model → Default Probability → Risk Classification → Prediction Results

Gemini AI is also integrated to generate natural-language explanations of predictions.

## 5. Machine Learning Models

The following algorithms were trained and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Tuned Random Forest

Gradient Boosting achieved the highest cross-validation F1 score among the evaluated traditional models.

## 6. Deep Learning Model

An Artificial Neural Network was developed using TensorFlow and Keras.

**ANN Architecture:**
- Input layer: 3 features
- Dense layer: 64 neurons, ReLU
- Dropout: 30%
- Dense layer: 32 neurons, ReLU
- Dropout: 20%
- Dense layer: 16 neurons, ReLU
- Output layer: 1 neuron, Sigmoid

### ANN Performance

| Metric | Result |
|---|---:|
| Accuracy | 74.47% |
| Precision | 54.74% |
| Recall | 90.08% |
| F1 Score | 68.10% |
| ROC-AUC | 79.31% |
| PR-AUC | 53.51% |

## 7. Generative AI Integration

Google Gemini API is integrated to generate explanations for ANN predictions.

The explanation covers:
- Prediction summary
- Understanding the risk score
- Customer information to review
- Important limitations
- Responsible decision-making

## 8. Responsible AI Evaluation

The project includes:
- Prediction validation
- Classification performance analysis
- Confusion matrix evaluation
- Prediction distribution analysis
- Age-group performance analysis
- Responsible AI limitations

Age-group performance is evaluated using accuracy and default recall. Similar results across groups do not, by themselves, establish fairness.

## 9. Application Features

### FastAPI Backend
- Customer input validation
- ANN model loading
- Saved scaler loading
- Default probability prediction
- Risk classification
- Prediction explanation
- Health-check endpoint

### Streamlit Frontend
- Customer information input
- Credit utilization slider
- Interactive prediction button
- Default probability display
- Risk category display
- Prediction explanation and disclaimer

## 10. Project Structure

```text
skilllabproject/
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── processed/
│
├── models/
│   ├── ann_credit_default_model.keras
│   ├── ann_scaler.pkl
│   ├── best_credit_default_model.pkl
│   ├── feature_names.pkl
│   └── model_metadata.pkl
│
├── notebooks/
│   └── 07_deep_learning.ipynb
│
├── outputs/
│   ├── graphs/
│   ├── predictions/
│   └── reports/
│
├── src/
│   ├── data_generation.py
│   ├── preprocessing.py
│   ├── machine_learning.py
│   ├── deep_learning.py
│   ├── genai_assistant.py
│   └── responsible_ai.py
│
├── .gitignore
└── README.md
```

## 11. Running the Project

### Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib tensorflow fastapi uvicorn streamlit requests joblib python-dotenv google-genai
```

### Start the FastAPI backend

```bash
python -m uvicorn api.main:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

### Start the Streamlit frontend

Open another terminal and run:

```bash
python -m streamlit run app/streamlit_app.py
```

Streamlit application:

`http://localhost:8501`

### Gemini API Configuration

Create a `.env` file in the project root and add your own Gemini API key:

```text
GEMINI_API_KEY=your_api_key_here
```

Never upload API keys or secret credentials to GitHub.

## 12. Limitations and Responsible Use

- The dataset is synthetically generated for educational purposes.
- The model may not represent real customer financial behaviour.
- Prediction probabilities are estimates, not guaranteed outcomes.
- The system is not intended for actual lending decisions.
- Human review is required before any real-world financial decision.
- Further testing with real-world data and additional fairness metrics is necessary.

## 13. Conclusion

This project demonstrates an end-to-end AI-based credit default risk prediction workflow, combining Machine Learning, Deep Learning, Generative AI, Responsible AI evaluation, FastAPI, and Streamlit.

It demonstrates how predictive models can be developed, evaluated, explained, and integrated into an interactive application.

---

**Project:** Credit Card Default Risk Intelligence & Prediction System  
**Purpose:** Educational and academic demonstration

import joblib

model = joblib.load("models/best_credit_default_model.pkl")

print("Model loaded successfully!")
print("Model type:", type(model).__name__)

features = joblib.load("models/feature_names.pkl")
print("Features:", features)

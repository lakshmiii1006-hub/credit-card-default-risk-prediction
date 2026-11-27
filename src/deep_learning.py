
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from preprocessing import (
    load_dataset,
    split_features_target,
    create_scaler,
    transform_data
)


# --------------------------------------------------
# 1. CREATE OUTPUT FOLDERS
# --------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("outputs/graphs", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\nLOADING DATASET")

df = load_dataset(
    "data/processed/cleaned_original_risk_data.csv"
)

X, y = split_features_target(df)

print("Total records:", len(df))
print("Features:", list(X.columns))


# --------------------------------------------------
# 3. SPLIT DATASET
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDATA SPLITTING")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

scaler, X_train_scaled = create_scaler(X_train)

X_test_scaled = transform_data(scaler, X_test)

joblib.dump(scaler, "models/ann_scaler.pkl")

print("\nPREPROCESSING COMPLETED")


# --------------------------------------------------
# 5. BUILD ARTIFICIAL NEURAL NETWORK
# --------------------------------------------------

print("\nBUILDING ANN MODEL")

ann_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_scaled.shape[1],)),

    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.30),

    tf.keras.layers.Dense(
        32,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.20),

    tf.keras.layers.Dense(
        16,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )
])

ann_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

ann_model.summary()


# --------------------------------------------------
# 6. EARLY STOPPING
# --------------------------------------------------

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)


# --------------------------------------------------
# 7. TRAIN ANN MODEL
# --------------------------------------------------

print("\nTRAINING ANN MODEL")

history = ann_model.fit(
    X_train_scaled,
    y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.20,
    callbacks=[early_stopping],
    verbose=1
)


# --------------------------------------------------
# 8. SAVE TRAINED MODEL
# --------------------------------------------------

ann_model.save("models/ann_credit_default_model.keras")

print("\nANN MODEL SAVED SUCCESSFULLY")


# --------------------------------------------------
# 9. PREDICT ON UNSEEN TEST DATA
# --------------------------------------------------

print("\nEVALUATING ANN MODEL")

y_probability = ann_model.predict(
    X_test_scaled,
    verbose=0
).ravel()

y_prediction = (y_probability >= 0.50).astype(int)


# --------------------------------------------------
# 10. CALCULATE PERFORMANCE METRICS
# --------------------------------------------------

ann_metrics = {
    "Model": "Artificial Neural Network",
    "Accuracy": accuracy_score(y_test, y_prediction),
    "Precision": precision_score(
        y_test, y_prediction, zero_division=0
    ),
    "Recall": recall_score(
        y_test, y_prediction, zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, y_prediction, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(y_test, y_probability),
    "PR-AUC": average_precision_score(y_test, y_probability)
}

print("\nANN PERFORMANCE")

for metric, value in ann_metrics.items():
    if isinstance(value, (float, np.floating)):
        print(f"{metric}: {value:.4f}")
    else:
        print(f"{metric}: {value}")


# --------------------------------------------------
# 11. CONFUSION MATRIX AND CLASSIFICATION REPORT
# --------------------------------------------------

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_prediction))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_prediction,
    zero_division=0
))


# --------------------------------------------------
# 12. PLOT TRAINING AND VALIDATION LOSS
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("ANN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/graphs/ann_loss_curve.png"
)

plt.close()


# --------------------------------------------------
# 13. COMPARE ANN WITH LEVEL 2 BEST MODEL
# --------------------------------------------------

print("\nCOMPARING ANN WITH LEVEL 2 MODEL")

comparison = [ann_metrics]

try:
    ml_model = joblib.load(
        "models/best_credit_default_model.pkl"
    )

    ml_probability = ml_model.predict_proba(X_test)[:, 1]
    ml_prediction = (ml_probability >= 0.50).astype(int)

    ml_metrics = {
        "Model": "Gradient Boosting Classifier",
        "Accuracy": accuracy_score(y_test, ml_prediction),
        "Precision": precision_score(
            y_test, ml_prediction, zero_division=0
        ),
        "Recall": recall_score(
            y_test, ml_prediction, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, ml_prediction, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, ml_probability),
        "PR-AUC": average_precision_score(y_test, ml_probability)
    }

    comparison.insert(0, ml_metrics)

except Exception as error:
    print("Could not load Level 2 model:", error)
    print("ANN results will still be saved.")


comparison_df = pd.DataFrame(comparison)

print("\nMODEL COMPARISON")
print(comparison_df.to_string(index=False))

comparison_df.to_csv(
    "outputs/reports/ml_vs_ann_comparison.csv",
    index=False
)


# --------------------------------------------------
# 14. SAVE ANN PERFORMANCE REPORT
# --------------------------------------------------

with open(
    "outputs/reports/ann_performance.json",
    "w"
) as file:
    json.dump(
        {
            key: float(value) if isinstance(
                value, (np.floating, np.integer)
            ) else value
            for key, value in ann_metrics.items()
        },
        file,
        indent=4
    )


# --------------------------------------------------
# 15. SAVE PREDICTIONS
# --------------------------------------------------

prediction_results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_prediction,
    "Default_Probability": y_probability
})

prediction_results.to_csv(
    "outputs/predictions/ann_predictions.csv",
    index=False
)


print("\n===================================")
print("LEVEL 3 ANN TRAINING COMPLETED")
print("===================================")
print("Saved model: models/ann_credit_default_model.keras")
print("Saved scaler: models/ann_scaler.pkl")
print("Saved graph: outputs/graphs/ann_loss_curve.png")
print("Saved comparison: outputs/reports/ml_vs_ann_comparison.csv")
print("Saved predictions: outputs/predictions/ann_predictions.csv")

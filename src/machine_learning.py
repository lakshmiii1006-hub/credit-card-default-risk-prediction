
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed"
    / "cleaned_original_risk_data.csv"
)

MODEL_DIR = BASE_DIR / "models"
GRAPH_DIR = BASE_DIR / "outputs" / "graphs"
REPORT_DIR = BASE_DIR / "outputs" / "reports"
PREDICTION_DIR = BASE_DIR / "outputs" / "predictions"

for folder in [
    MODEL_DIR,
    GRAPH_DIR,
    REPORT_DIR,
    PREDICTION_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# IMPLEMENTATION 2: CORE MACHINE LEARNING
# ============================================================

print("\n========================================")
print("IMPLEMENTATION 2: CORE MACHINE LEARNING")
print("========================================")


# ------------------------------------------------------------
# STEP 1: LOAD DATA AND DEFINE FEATURES
# ------------------------------------------------------------

print("\nSTEP 1: DEFINING FEATURES AND TARGET")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found. Run src/data_generation.py first."
    )

df = pd.read_csv(DATA_PATH)

if len(df) != 30000:
    raise ValueError(
        f"Expected 30000 records, but found {len(df)}."
    )

if df.isnull().any().any():
    raise ValueError("Dataset contains missing values.")

print("Dataset loaded successfully")
print("Dataset shape:", df.shape)

X = df.drop(
    "default.payment.next.month",
    axis=1
)

y = df["default.payment.next.month"]

print("Features:")
print(X.columns.tolist())

print("Target: default.payment.next.month")


# ------------------------------------------------------------
# STEP 2: CHECK CLASS IMBALANCE
# ------------------------------------------------------------

print("\nSTEP 2: CHECKING CLASS IMBALANCE")

print("Class counts:")
print(y.value_counts())

print("\nClass percentages:")
print((y.value_counts(normalize=True) * 100).round(2))


# ------------------------------------------------------------
# STEP 3: TRAIN-TEST SPLIT
# ------------------------------------------------------------

print("\nSTEP 3: SPLITTING TRAINING AND TESTING DATA")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])


# ------------------------------------------------------------
# STEP 4: CREATE CLASSIFICATION MODELS
# ------------------------------------------------------------

print("\nSTEP 4: CREATING MACHINE LEARNING MODELS")

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )

}

print("4 Machine Learning models created successfully")


# ------------------------------------------------------------
# STEP 5: CROSS VALIDATION
# ------------------------------------------------------------

print("\nSTEP 5: PERFORMING CROSS VALIDATION")

cv_results = []

for name, model in models.items():

    print("\nCross validating:", name)

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=3,
        scoring="f1",
        n_jobs=-1
    )

    cv_results.append({
        "Model": name,
        "Mean CV F1": scores.mean(),
        "Standard Deviation": scores.std()
    })

    print(
        name,
        "Average F1:",
        round(scores.mean(), 4)
    )

cv_df = pd.DataFrame(cv_results)

cv_df.to_csv(
    REPORT_DIR / "cross_validation_results.csv",
    index=False
)


# ------------------------------------------------------------
# STEP 6: TRAIN AND EVALUATE MODELS
# ------------------------------------------------------------

print("\nSTEP 6: TRAINING AND EVALUATING MODELS")

results = []
trained_models = {}
training_times = {}

for name, model in models.items():

    print("\nTraining:", name)

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    training_times[name] = training_time

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_prob)

    pr_auc = average_precision_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "Training Time": training_time
    })

    trained_models[name] = model

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))
    print("Training time:", round(training_time, 3), "seconds")


# ------------------------------------------------------------
# STEP 7: RANDOM FOREST HYPERPARAMETER TUNING
# ------------------------------------------------------------

print("\nSTEP 7: RANDOM FOREST HYPERPARAMETER TUNING")

rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10]
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_

print("\nBest Parameters:")
print(grid_search.best_params_)

print(
    "Best Cross Validation F1:",
    round(grid_search.best_score_, 4)
)


# ------------------------------------------------------------
# STEP 8: EVALUATE TUNED RANDOM FOREST
# ------------------------------------------------------------

print("\nSTEP 8: EVALUATING TUNED RANDOM FOREST")

start_time = time.time()

best_rf.fit(X_train, y_train)

tuned_training_time = time.time() - start_time

tuned_pred = best_rf.predict(X_test)

tuned_prob = best_rf.predict_proba(X_test)[:, 1]

tuned_f1 = f1_score(
    y_test,
    tuned_pred,
    zero_division=0
)

results.append({
    "Model": "Tuned Random Forest",
    "Accuracy": accuracy_score(y_test, tuned_pred),
    "Precision": precision_score(
        y_test, tuned_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_test, tuned_pred, zero_division=0
    ),
    "F1 Score": tuned_f1,
    "ROC-AUC": roc_auc_score(y_test, tuned_prob),
    "PR-AUC": average_precision_score(y_test, tuned_prob),
    "Training Time": tuned_training_time
})


# ------------------------------------------------------------
# STEP 9: MODEL COMPARISON
# ------------------------------------------------------------

print("\nSTEP 9: FINAL MODEL COMPARISON")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print(results_df.to_string(index=False))

results_df.to_csv(
    REPORT_DIR / "model_comparison_results.csv",
    index=False
)


# ------------------------------------------------------------
# STEP 10: SELECT BEST MODEL USING CV
# ------------------------------------------------------------

print("\nSTEP 10: SELECTING BEST MODEL")

best_cv_name = cv_df.loc[
    cv_df["Mean CV F1"].idxmax(),
    "Model"
]

best_cv_score = cv_df["Mean CV F1"].max()

if grid_search.best_score_ > best_cv_score:

    best_model = best_rf
    best_model_name = "Tuned Random Forest"

else:

    best_model = trained_models[best_cv_name]
    best_model_name = best_cv_name

print("Best Model:", best_model_name)

print("Best Cross Validation F1:", round(
    max(best_cv_score, grid_search.best_score_), 4
))


# ------------------------------------------------------------
# STEP 11: CONFUSION MATRIX
# ------------------------------------------------------------

print("\nSTEP 11: CONFUSION MATRIX")

y_pred_best = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred_best)

print(cm)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Best Model - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "best_model_confusion_matrix.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# STEP 12: CLASSIFICATION REPORT
# ------------------------------------------------------------

print("\nSTEP 12: CLASSIFICATION REPORT")

report = classification_report(
    y_test,
    y_pred_best,
    zero_division=0
)

print(report)

with open(
    REPORT_DIR / "classification_report.txt",
    "w"
) as file:

    file.write(report)


# ------------------------------------------------------------
# STEP 13: MODEL COMPARISON GRAPH
# ------------------------------------------------------------

print("\nSTEP 13: MODEL COMPARISON GRAPH")

plt.figure(figsize=(10, 6))

results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(kind="bar")

plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=25)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "model_comparison.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# STEP 14: ROC CURVE
# ------------------------------------------------------------

print("\nSTEP 14: ROC CURVE")

y_prob_best = best_model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob_best
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=best_model_name
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "roc_curve.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# STEP 15: PRECISION-RECALL CURVE
# ------------------------------------------------------------

print("\nSTEP 15: PRECISION-RECALL CURVE")

precision_values, recall_values, pr_thresholds = (
    precision_recall_curve(y_test, y_prob_best)
)

plt.figure(figsize=(7, 5))

plt.plot(
    recall_values,
    precision_values
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "precision_recall_curve.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# STEP 16: THRESHOLD ANALYSIS
# ------------------------------------------------------------

print("\nSTEP 16: THRESHOLD ANALYSIS")

for threshold in [0.3, 0.5, 0.7]:

    threshold_pred = (
        y_prob_best >= threshold
    ).astype(int)

    print("\nThreshold:", threshold)

    print(
        "Precision:",
        round(
            precision_score(
                y_test,
                threshold_pred,
                zero_division=0
            ),
            4
        )
    )

    print(
        "Recall:",
        round(
            recall_score(
                y_test,
                threshold_pred,
                zero_division=0
            ),
            4
        )
    )

    print(
        "F1 Score:",
        round(
            f1_score(
                y_test,
                threshold_pred,
                zero_division=0
            ),
            4
        )
    )


# ------------------------------------------------------------
# STEP 17: SAVE BEST MODEL
# ------------------------------------------------------------

print("\nSTEP 17: SAVING BEST MODEL")

joblib.dump(
    best_model,
    MODEL_DIR / "best_credit_default_model.pkl"
)

joblib.dump(
    list(X.columns),
    MODEL_DIR / "feature_names.pkl"
)

print("Best model saved successfully!")
print("Best model:", best_model_name)


# ------------------------------------------------------------
# STEP 18: SAVE PREDICTIONS
# ------------------------------------------------------------

print("\nSTEP 18: SAVING PREDICTIONS")

test_data = X_test.copy()

test_data["Actual_Default"] = y_test

test_data["Predicted_Default"] = y_pred_best

test_data["Default_Probability"] = y_prob_best

test_data.to_csv(
    PREDICTION_DIR / "model_test_predictions.csv",
    index=False
)


# Save comparison results and model information
joblib.dump(
    {
        "best_model_name": best_model_name,
        "best_cv_f1": max(best_cv_score, grid_search.best_score_),
        "feature_names": list(X.columns)
    },
    MODEL_DIR / "model_metadata.pkl"
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n========================================")
print("IMPLEMENTATION 2 COMPLETED SUCCESSFULLY")
print("========================================")

print("\nDataset used:", DATA_PATH)
print("Dataset size:", df.shape)

print("\nBEST MODEL:", best_model_name)

print("\nALL LEVEL 2 TASKS COMPLETED SUCCESSFULLY!")

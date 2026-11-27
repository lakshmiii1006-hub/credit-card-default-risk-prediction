import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. GENERATE DATA
# Generate 30,000 unique customer records
n_samples = 30000
rng = np.random.default_rng(42)

# Generate varied customer details
limit_bal = rng.integers(20000, 1000001, size=n_samples)
age = rng.integers(21, 68, size=n_samples)

# Generate varied credit utilization values
util_ratio = np.round(
    rng.uniform(0.01, 1.50, size=n_samples), 5
)

# Calculate bill amount
bill_amt1 = np.round(limit_bal * util_ratio, 2)

# Create dataset
df = pd.DataFrame({
    'LIMIT_BAL': limit_bal,
    'AGE': age,
    'UTIL_RATIO': util_ratio
})

# Remove duplicate customer records
df = df.drop_duplicates()

# Generate additional records if any duplicates were found
while len(df) < n_samples:
    missing = n_samples - len(df)

    extra_limit = rng.integers(20000, 1000001, size=missing + 100)
    extra_age = rng.integers(21, 68, size=missing + 100)
    extra_util = np.round(
        rng.uniform(0.01, 1.50, size=missing + 100), 5
    )

    extra = pd.DataFrame({
        'LIMIT_BAL': extra_limit,
        'AGE': extra_age,
        'UTIL_RATIO': extra_util
    })

    df = pd.concat([df, extra], ignore_index=True)
    df = df.drop_duplicates()

# Keep exactly 30,000 records
df = df.iloc[:n_samples].copy()

# Generate default-risk target
default_probability = np.where(
    df['UTIL_RATIO'] > 0.75,
    0.55,
    0.05
)

df['default.payment.next.month'] = rng.binomial(
    1, default_probability
)

# Verify dataset
print("\nDATASET VALIDATION")
print("Total records:", len(df))
print("Duplicate rows:", df.duplicated().sum())
print("Unique customer records:", df.drop_duplicates().shape[0])
print("\nDataset preview:")
print(df.head())
print("\nDataset information:")
print(df.describe())

# 2. LOAD DATA & PRINT TERMINAL STATS
df = pd.read_csv("cleaned_original_risk_data.csv")
print("Dataset loaded successfully")
print("Rows and columns:", df.shape)
print("-" * 40)

print("--- Default Rate Breakdown ---")
print(df['default.payment.next.month'].value_counts(normalize=True) * 100)
print("-" * 40)

print("=== MIN & MAX VALUES ===")
print("Youngest borrower age:", df['AGE'].min())
print("Oldest borrower age:", df['AGE'].max())
print("Lowest credit limit: ", df['LIMIT_BAL'].min())
print("Highest credit limit:", df['LIMIT_BAL'].max())
print("-" * 40)

print("=== TOTALS & AVERAGES ===")
total_defaults = df['default.payment.next.month'].sum()
average_utilization = df['UTIL_RATIO'].mean()
print("Total number of people who defaulted:", total_defaults)
print("Average credit card utilization ratio:", round(average_utilization, 2))
print("-" * 40)

print("=== SORTING DATA (Top 5 Maxed Out Cards) ===")
sorted_df = df.sort_values(by='UTIL_RATIO', ascending=False)
print(sorted_df.head(5))
print("-" * 40)


# ==================== VISUALIZATION SECTION ====================

# --- Graph 1: Pearson Correlation Heatmap ---
print("Generating & Saving Graph 1: Correlation Heatmap...")
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Credit Default Risk - Pearson Correlation Matrix')
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=300)
plt.close()  # Clears the plot from memory so it writes cleanly to disk

# --- Graph 2: Utilization Box Plot ---
print("Generating & Saving Graph 2: Utilization Box Plot...")
plt.figure(figsize=(8, 5))
sns.boxplot(x='default.payment.next.month', y='UTIL_RATIO', data=df, hue='default.payment.next.month', palette='pastel', legend=False)
plt.title('Credit Utilization vs Default Status')
plt.xlabel('Default Status (0 = No, 1 = Yes)')
plt.ylabel('Utilization Ratio')
plt.tight_layout()
plt.savefig("utilization_boxplot.png", dpi=300)
plt.close()  # Clears the plot

# --- Graph 3: Age Histogram ---
print("Generating & Saving Graph 3: Age Histogram...")
plt.figure(figsize=(8, 5))
sns.histplot(df['AGE'], bins=15, kde=True, color='skyblue')
plt.title('Age Distribution of Borrowers')
plt.xlabel('Age')
plt.ylabel('Number of People')
plt.tight_layout()
plt.savefig("age_histogram.png", dpi=300)
plt.close()  # Clears the plot

print("\n🚀 SUCCESS! Look inside your 'd:\\skill_lab_project\\' folder.")
print("You will find these 3 files:")
print("1. correlation_heatmap.png")
print("2. utilization_boxplot.png")
print("3. age_histogram.png")



# ============================================================
# IMPLEMENTATION 2: CORE MACHINE LEARNING
# CREDIT CARD DEFAULT RISK PREDICTION
# ============================================================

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

import joblib


print("\n========================================")
print("IMPLEMENTATION 2: CORE MACHINE LEARNING")
print("========================================")


# ------------------------------------------------------------
# STEP 1: DEFINE FEATURES AND TARGET
# ------------------------------------------------------------

print("\nSTEP 1: DEFINING FEATURES AND TARGET")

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

print(
    (y.value_counts(normalize=True) * 100).round(2)
)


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
    "cross_validation_results.csv",
    index=False
)


# ------------------------------------------------------------
# STEP 6: TRAIN AND EVALUATE MODELS
# ------------------------------------------------------------

print("\nSTEP 6: TRAINING AND EVALUATING MODELS")

results = []

trained_models = {}

for name, model in models.items():

    print("\nTraining:", name)

    # Train the model
    model.fit(X_train, y_train)

    # Predict class
    y_pred = model.predict(X_test)

    # Predict probability
    y_prob = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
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
        "PR-AUC": pr_auc
    })

    trained_models[name] = model

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))


# ------------------------------------------------------------
# STEP 7: HYPERPARAMETER TUNING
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

tuned_pred = best_rf.predict(X_test)

tuned_prob = best_rf.predict_proba(X_test)[:, 1]

results.append({
    "Model": "Tuned Random Forest",
    "Accuracy": accuracy_score(y_test, tuned_pred),

    "Precision": precision_score(
        y_test, tuned_pred, zero_division=0
    ),

    "Recall": recall_score(
        y_test, tuned_pred, zero_division=0
    ),

    "F1 Score": f1_score(
        y_test, tuned_pred, zero_division=0
    ),

    "ROC-AUC": roc_auc_score(y_test, tuned_prob),

    "PR-AUC": average_precision_score(y_test, tuned_prob)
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
    "model_comparison_results.csv",
    index=False
)


# ------------------------------------------------------------
# STEP 10: SELECT BEST MODEL
# ------------------------------------------------------------

print("\nSTEP 10: SELECTING BEST MODEL")

best_model_name = results_df.iloc[0]["Model"]

if best_model_name == "Tuned Random Forest":

    best_model = best_rf

else:

    best_model = trained_models[best_model_name]

print("Best Model:", best_model_name)

print(
    "Best F1 Score:",
    round(results_df.iloc[0]["F1 Score"], 4)
)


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
    "best_model_confusion_matrix.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# STEP 12: CLASSIFICATION REPORT
# ------------------------------------------------------------

print("\nSTEP 12: CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred_best,
        zero_division=0
    )
)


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
    "model_comparison.png",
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
    label="Best Model"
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

plt.savefig("roc_curve.png", dpi=300)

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
    "precision_recall_curve.png",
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
    "best_credit_default_model.pkl"
)

print("Best model saved successfully!")


# ------------------------------------------------------------
# STEP 18: SAVE PREDICTIONS
# ------------------------------------------------------------

print("\nSTEP 18: SAVING PREDICTIONS")

test_data = X_test.copy()

test_data["Actual_Default"] = y_test

test_data["Predicted_Default"] = y_pred_best

test_data["Default_Probability"] = y_prob_best

test_data.to_csv(
    "model_test_predictions.csv",
    index=False
)


# ------------------------------------------------------------
# FINAL OUTPUT
# ------------------------------------------------------------

print("\n========================================")
print("IMPLEMENTATION 2 COMPLETED SUCCESSFULLY")
print("========================================")

print("\nFILES GENERATED:")

print("1. cross_validation_results.csv")
print("2. model_comparison_results.csv")
print("3. best_model_confusion_matrix.png")
print("4. model_comparison.png")
print("5. roc_curve.png")
print("6. precision_recall_curve.png")
print("7. best_credit_default_model.pkl")
print("8. model_test_predictions.csv")

print("\nBEST MODEL:", best_model_name)

print("\nALL TASKS COMPLETED SUCCESSFULLY!")
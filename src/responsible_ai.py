
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from preprocessing import load_dataset, split_features_target

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREDICTION_PATH = (
    PROJECT_ROOT / "outputs" / "predictions" / "ann_predictions.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "reports" / "responsible_ai_report.txt"
)


def main():
    print("\n====================================")
    print("RESPONSIBLE AI EVALUATION")
    print("====================================")

    df = pd.read_csv(PREDICTION_PATH)

    actual = df["Actual"]
    predicted = df["Predicted"]

    print("\n1. DATA VALIDATION")
    print("Total predictions:", len(df))
    print("Missing values:", df.isnull().sum().sum())

    print("\n2. MODEL PERFORMANCE")
    print(classification_report(
        actual,
        predicted,
        zero_division=0
    ))

    print("\n3. CONFUSION MATRIX")
    print(confusion_matrix(actual, predicted))

    print("\n4. PREDICTION DISTRIBUTION")
    print("Actual defaults:", int((actual == 1).sum()))
    print("Predicted defaults:", int((predicted == 1).sum()))

    print("\n5. RISK PROBABILITY ANALYSIS")
    print("Average predicted probability:",
          round(df["Default_Probability"].mean(), 4))

    # AGE-GROUP FAIRNESS ANALYSIS
    print("\n6. AGE-GROUP FAIRNESS ANALYSIS")

    dataset_path = (
        PROJECT_ROOT / "data" / "processed"
        / "cleaned_original_risk_data.csv"
    )

    original_df = load_dataset(dataset_path)
    X, y = split_features_target(original_df)

    _, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    age_test = X_test["AGE"].reset_index(drop=True)

    if len(age_test) != len(df):
        raise ValueError(
            "Age records and prediction records do not match."
        )

    fairness_df = df.copy()
    fairness_df["AGE"] = age_test

    fairness_df["Age_Group"] = pd.cut(
        fairness_df["AGE"],
        bins=[17, 29, 44, 59, 100],
        labels=["18-29", "30-44", "45-59", "60+"]
    )

    fairness_results = fairness_df.groupby(
        "Age_Group", observed=False
    ).apply(
        lambda group: pd.Series({
            "Total_Customers": len(group),
            "Accuracy": (
                (group["Actual"] == group["Predicted"]).mean()
            ),
            "Default_Recall": (
                ((group["Actual"] == 1) &
                 (group["Predicted"] == 1)).sum()
                / max((group["Actual"] == 1).sum(), 1)
            )
        }),
        include_groups=False
    )

    print(fairness_results.round(3))

    fairness_results.to_csv(
        PROJECT_ROOT / "outputs" / "reports"
        / "age_group_fairness.csv"
    )

    # RESPONSIBLE AI LIMITATIONS
    print("\n7. RESPONSIBLE AI LIMITATIONS")

    limitations = [
        "The dataset is synthetically generated.",
        "The model may not represent real customer behaviour.",
        "Predictions are estimates and are not guaranteed outcomes.",
        "The model must not be used alone for lending decisions.",
        "Human review is required before any real-world decision.",
        "Age-based performance and fairness require further investigation.",
        "The model may produce false positive and false negative predictions.",
        "Performance may differ across age groups; fairness requires further testing."
    ]

    for item in limitations:
        print("-", item)

    report = [
        "RESPONSIBLE AI EVALUATION REPORT",
        "================================",
        f"Total predictions: {len(df)}",
        f"Missing values: {df.isnull().sum().sum()}",
        "",
        "Classification Report:",
        classification_report(actual, predicted, zero_division=0),
        "",
        "Confusion Matrix:",
        str(confusion_matrix(actual, predicted)),
        "",
        "Age-Group Fairness Analysis:",
        fairness_results.round(3).to_string(),
        "",
        "Responsible AI Limitations:"
    ] + ["- " + item for item in limitations]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(report), encoding="utf-8")

    print("\nReport saved to:", OUTPUT_PATH)
    print("\nResponsible AI evaluation completed.")


if __name__ == "__main__":
    main()

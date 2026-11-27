
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
GRAPH_DIR = BASE_DIR / "outputs" / "graphs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATA_DIR / "cleaned_original_risk_data.csv"


# ============================================================
# LEVEL 1: DATA GENERATION
# ============================================================

def generate_data():

    print("=" * 50)
    print("LEVEL 1: DATA GENERATION")
    print("=" * 50)

    n_samples = 30000
    rng = np.random.default_rng(42)

    # Generate customer details
    limit_bal = rng.integers(20000, 1000001, size=n_samples)
    age = rng.integers(21, 68, size=n_samples)

    util_ratio = np.round(
        rng.uniform(0.01, 1.50, size=n_samples),
        5
    )

    # Create dataset
    df = pd.DataFrame({
        "LIMIT_BAL": limit_bal,
        "AGE": age,
        "UTIL_RATIO": util_ratio
    })

    # Remove duplicate customer feature records
    df = df.drop_duplicates().reset_index(drop=True)

    # Generate additional records if required
    while len(df) < n_samples:

        missing = n_samples - len(df)

        extra = pd.DataFrame({
            "LIMIT_BAL": rng.integers(
                20000, 1000001, size=missing + 100
            ),
            "AGE": rng.integers(
                21, 68, size=missing + 100
            ),
            "UTIL_RATIO": np.round(
                rng.uniform(0.01, 1.50, size=missing + 100),
                5
            )
        })

        df = pd.concat(
            [df, extra],
            ignore_index=True
        )

        df = df.drop_duplicates().reset_index(drop=True)

    df = df.iloc[:n_samples].copy()

    # Generate default-risk target
    default_probability = np.where(
        df["UTIL_RATIO"] > 0.75,
        0.55,
        0.05
    )

    df["default.payment.next.month"] = rng.binomial(
        1,
        default_probability
    )

    # Save the newly generated dataset
    df.to_csv(DATA_PATH, index=False)

    # ========================================================
    # DATASET VALIDATION
    # ========================================================

    print("\nDATASET VALIDATION")

    print("Total records:", len(df))

    print(
        "Duplicate customer feature records:",
        df[["LIMIT_BAL", "AGE", "UTIL_RATIO"]].duplicated().sum()
    )

    print(
        "Unique customer records:",
        df[["LIMIT_BAL", "AGE", "UTIL_RATIO"]]
        .drop_duplicates().shape[0]
    )

    print("\nDataset preview:")
    print(df.head())

    print("\nDataset information:")
    print(df.describe())

    print("\nDataset saved at:", DATA_PATH)

    return df


# ============================================================
# LOAD DATA AND PRINT STATISTICS
# ============================================================

def analyze_data():

    df = pd.read_csv(DATA_PATH)

    print("\nDataset loaded successfully")
    print("Rows and columns:", df.shape)

    print("-" * 40)

    print("--- Default Rate Breakdown ---")

    print(
        df["default.payment.next.month"]
        .value_counts(normalize=True) * 100
    )

    print("-" * 40)

    print("=== MIN & MAX VALUES ===")

    print("Youngest borrower age:", df["AGE"].min())
    print("Oldest borrower age:", df["AGE"].max())

    print("Lowest credit limit:", df["LIMIT_BAL"].min())
    print("Highest credit limit:", df["LIMIT_BAL"].max())

    print("-" * 40)

    print("=== TOTALS & AVERAGES ===")

    total_defaults = df["default.payment.next.month"].sum()
    average_utilization = df["UTIL_RATIO"].mean()

    print("Total number of people who defaulted:", total_defaults)

    print(
        "Average credit card utilization ratio:",
        round(average_utilization, 2)
    )

    print("-" * 40)

    print("=== TOP 5 MAXED OUT CARDS ===")

    sorted_df = df.sort_values(
        by="UTIL_RATIO",
        ascending=False
    )

    print(sorted_df.head(5))

    return df


# ============================================================
# VISUALIZATION SECTION
# ============================================================

def generate_graphs(df):

    print("\nGenerating EDA graphs...")

    # Graph 1: Correlation heatmap
    print("Generating Graph 1: Correlation Heatmap...")

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Credit Default Risk - Pearson Correlation Matrix")
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.close()

    # Graph 2: Utilization box plot
    print("Generating Graph 2: Utilization Box Plot...")

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        x="default.payment.next.month",
        y="UTIL_RATIO",
        data=df,
        hue="default.payment.next.month",
        palette="pastel",
        legend=False
    )

    plt.title("Credit Utilization vs Default Status")
    plt.xlabel("Default Status (0 = No, 1 = Yes)")
    plt.ylabel("Utilization Ratio")

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "utilization_boxplot.png",
        dpi=300
    )

    plt.close()

    # Graph 3: Age histogram
    print("Generating Graph 3: Age Histogram...")

    plt.figure(figsize=(8, 5))

    sns.histplot(
        df["AGE"],
        bins=15,
        kde=True,
        color="skyblue"
    )

    plt.title("Age Distribution of Borrowers")
    plt.xlabel("Age")
    plt.ylabel("Number of People")

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "age_histogram.png",
        dpi=300
    )

    plt.close()

    print("All EDA graphs saved successfully.")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    generate_data()

    dataset = analyze_data()

    generate_graphs(dataset)

    print("\nLEVEL 1 COMPLETED SUCCESSFULLY")

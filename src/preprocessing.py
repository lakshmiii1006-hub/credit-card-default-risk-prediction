
import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "LIMIT_BAL",
    "AGE",
    "UTIL_RATIO"
]


def load_dataset(path):
    df = pd.read_csv(path)

    required_columns = FEATURE_COLUMNS + [
        "default.payment.next.month"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    return df


def split_features_target(df):
    X = df[FEATURE_COLUMNS]
    y = df["default.payment.next.month"]

    return X, y


def create_scaler(X_train):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    return scaler, X_train_scaled


def transform_data(scaler, data):
    data = data[FEATURE_COLUMNS]

    return scaler.transform(data)

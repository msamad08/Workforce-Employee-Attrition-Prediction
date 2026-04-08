from __future__ import annotations

import os
import pandas as pd


DATA_PATH = os.path.join("data", "WA_Fn-UseC_-HR-Employee-Attrition.csv")
DROP_COLUMNS = ["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"]


def load_raw_data(filepath: str = DATA_PATH) -> pd.DataFrame:
    """Load the raw attrition dataset."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. Place the CSV file in the data/ folder."
        )
    return pd.read_csv(filepath)


def preprocess_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Clean the dataframe and return encoded features, target, and cleaned original df."""
    clean_df = df.copy()
    clean_df["Attrition"] = clean_df["Attrition"].map({"Yes": 1, "No": 0})
    clean_df = clean_df.drop(columns=DROP_COLUMNS, errors="ignore")

    X = clean_df.drop(columns=["Attrition"])
    y = clean_df["Attrition"]
    X_encoded = pd.get_dummies(X, drop_first=True)

    return X_encoded, y, clean_df

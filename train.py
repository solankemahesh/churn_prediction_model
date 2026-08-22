#!/usr/bin/env python
"""
Customer Churn Prediction Pipeline

Trains a logistic regression model to predict customer churn, selects the
regularization strength via k-fold cross-validation, evaluates on a held-out
test set, and persists the fitted DictVectorizer + model to disk.
"""

import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DATA_PATH = "churn_data.csv"
RANDOM_STATE = 1
N_SPLITS = 10
C_CANDIDATES = [0.0001, 0.001, 0.1, 1, 0.5, 10]
BEST_C = 1
OUTPUT_FILE = f"model_C={BEST_C}.bin"

NUMERICAL = ["tenure", "monthlycharges", "totalcharges"]
CATEGORICAL = [
    "gender", "seniorcitizen", "partner", "dependents",
    "phoneservice", "multiplelines", "internetservice",
    "onlinesecurity", "onlinebackup", "deviceprotection", "techsupport",
    "streamingtv", "streamingmovies", "contract", "paperlessbilling",
    "paymentmethod",
]

# ----------------------------------------------------------------------------
# Data Loading
# ----------------------------------------------------------------------------
def load_data(path):
    return pd.read_csv(path)


# ----------------------------------------------------------------------------
# Data Preprocessing
# ----------------------------------------------------------------------------
def preprocess(df):
    df = df.copy()

    # Normalize column names.
    df.columns = df.columns.str.lower().str.replace(" ", "_")

    # Normalize string column values.
    string_columns = list(df.select_dtypes(include=["object", "string"]).columns)
    for col in string_columns:
        df[col] = df[col].str.lower().str.replace(" ", "_")

    # totalcharges is numeric but stored as string with blank values for
    # customers with zero tenure; coerce to numeric and fill missing with 0.
    df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")
    df["totalcharges"] = df["totalcharges"].fillna(0)

    # Encode target as binary.
    df["churn"] = (df["churn"] == "yes").astype(int)

    return df


def split_data(df, random_state=RANDOM_STATE):
    df_full_train, df_test = train_test_split(
        df, test_size=0.2, random_state=random_state
    )
    df_train, df_val = train_test_split(
        df_full_train, test_size=0.25, random_state=random_state
    )

    df_full_train = df_full_train.reset_index(drop=True)
    df_train = df_train.reset_index(drop=True)
    df_val = df_val.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    return df_full_train, df_train, df_val, df_test


# ----------------------------------------------------------------------------
# Feature Engineering / Model Training
# ----------------------------------------------------------------------------
def train(df_train, y_train, C):
    dicts = df_train[CATEGORICAL + NUMERICAL].to_dict(orient="records")

    dv = DictVectorizer()
    dv.fit(dicts)
    X_train = dv.transform(dicts)

    model = LogisticRegression(max_iter=10000, C=C)
    model.fit(X_train, y_train)

    return dv, model


def predict(df, dv, model):
    dicts = df[CATEGORICAL + NUMERICAL].to_dict(orient="records")
    X = dv.transform(dicts)
    return model.predict_proba(X)[:, 1]


# ----------------------------------------------------------------------------
# Model Selection (K-Fold Cross-Validation)
# ----------------------------------------------------------------------------
def select_best_C(df_full_train, candidates=C_CANDIDATES, n_splits=N_SPLITS):
    kfold = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
    )

    results = {}
    for C in candidates:
        scores = []
        for train_idx, val_idx in kfold.split(df_full_train, df_full_train.churn):
            df_train = df_full_train.iloc[train_idx]
            df_val = df_full_train.iloc[val_idx]

            y_train = df_train.churn.values
            y_val = df_val.churn.values

            dv, model = train(df_train, y_train, C)
            y_pred = predict(df_val, dv, model)
            scores.append(roc_auc_score(y_val, y_pred))

        results[C] = np.mean(scores)
        print(f"C={C}: mean AUC = {results[C]:.4f}")

    return results


# ----------------------------------------------------------------------------
# Final Training & Evaluation
# ----------------------------------------------------------------------------
def train_final_model(df_full_train, df_test, C=BEST_C):
    dv, model = train(df_full_train, df_full_train.churn.values, C=C)

    y_test = df_test.churn.values
    y_pred = predict(df_test, dv, model)
    auc = roc_auc_score(y_test, y_pred)
    print(f"Final model test AUC: {auc:.4f}")

    return dv, model, auc


# ----------------------------------------------------------------------------
# Saving Model
# ----------------------------------------------------------------------------
def save_model(dv, model, output_file=OUTPUT_FILE):
    with open(output_file, "wb") as f_out:
        pickle.dump((dv, model), f_out)
    print(f"Model saved to {output_file}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    df = load_data(DATA_PATH)
    df = preprocess(df)

    df_full_train, df_train, df_val, df_test = split_data(df)

    select_best_C(df_full_train)

    dv, model, auc = train_final_model(df_full_train, df_test, C=BEST_C)

    save_model(dv, model)


if __name__ == "__main__":
    main()
"""
Train and save the E-Commerce Purchase Prediction model.
Run locally: python train_model.py
"""

import json
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

DATA_FILE = "online_shoppers_intention.csv"
MODEL_FILE = "ecommerce_model.joblib"
METRICS_FILE = "model_metrics.json"


def load_and_clean_data(path=DATA_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")
    if path.lower().endswith(".xlsx"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    df = df.dropna(axis=1, how="all").copy()
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def train_and_save(data_path=DATA_FILE, model_path=MODEL_FILE, metrics_path=METRICS_FILE):
    df = load_and_clean_data(data_path)
    X = df.drop(columns=["Revenue"])
    y = df["Revenue"].astype(int)

    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "bool", "category"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical_cols,
            ),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42
        ),
    }

    metrics_list = []
    trained = {}

    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        trained[name] = pipe

        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        metrics_list.append({
            "Model": name,
            "Accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "Precision": round(float(precision_score(y_test, preds)), 4),
            "Recall": round(float(recall_score(y_test, preds)), 4),
            "F1 Score": round(float(f1_score(y_test, preds)), 4),
            "ROC-AUC": round(float(roc_auc_score(y_test, probs)), 4),
            "Confusion Matrix": confusion_matrix(y_test, preds).tolist(),
        })

    metrics_list.sort(key=lambda x: x["ROC-AUC"], reverse=True)
    best_model_name = metrics_list[0]["Model"]
    best_pipe = trained[best_model_name]

    joblib.dump(best_pipe, model_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_model_name,
                "dataset_rows": int(len(df)),
                "purchase_rate_pct": round(float(y.mean() * 100), 2),
                "models": metrics_list,
            },
            f,
            indent=2,
        )

    print(f"Saved best model ({best_model_name}) to {model_path}")
    return best_pipe


if __name__ == "__main__":
    train_and_save()

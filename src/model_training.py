"""Stacking Classifier training module for Loan Default prediction."""

import os
import joblib
import pandas as pd
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing import preprocess_data


def build_stacking_model() -> StackingClassifier:
    """Build and return the configured StackingClassifier."""
    base_estimators = [
        ("rf",  RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)),
        ("gb",  GradientBoostingClassifier(n_estimators=200, learning_rate=0.08, max_depth=4, random_state=42)),
        ("svc", Pipeline([("sc", StandardScaler()), ("svc", SVC(C=5, kernel="rbf", probability=True, random_state=42))])),
        ("knn", KNeighborsClassifier(n_neighbors=9, weights="distance")),
    ]

    meta_learner = LogisticRegression(C=1.0, max_iter=1000, random_state=42)

    model = StackingClassifier(
        estimators=base_estimators,
        final_estimator=meta_learner,
        cv=5,
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=-1,
    )
    return model


def train_and_save(data_path: str, model_path: str) -> None:
    """Load data, train stacking classifier, and persist to disk."""
    df = pd.read_csv(data_path)
    X_train, X_test, y_train, y_test, _ = preprocess_data(df)

    print("Building stacking classifier …")
    model = build_stacking_model()

    print("Training (this may take a minute) …")
    model.fit(X_train, y_train)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"✅  Model saved → {model_path}")


if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_and_save(
        data_path=os.path.join(BASE, "data", "loans.csv"),
        model_path=os.path.join(BASE, "models", "stacking_model.pkl"),
    )

"""Classification evaluation metrics for the Loan Default Stacking Classifier."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)


def evaluate_model(model, X_test, y_test):
    """
    Compute classification metrics on the test set.

    Returns
    -------
    metrics : dict
    y_test  : array-like
    y_pred  : np.ndarray  (binary)
    y_prob  : np.ndarray  (probability of class 1)
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_test, y_prob),
    }
    cm     = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["No Default", "Default"])

    return metrics, np.array(y_test), y_pred, y_prob, cm, report

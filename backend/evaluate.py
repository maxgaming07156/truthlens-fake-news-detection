"""
TruthLens — Model Evaluation & Explainability Module

Computes real classification metrics, confusion matrices, model comparisons,
global influential features, and per-article prediction explanations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Canonical class mapping used throughout TruthLens:
#   0 -> REAL
#   1 -> FAKE
LABEL_NAMES = {0: "REAL", 1: "FAKE"}


def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_fake: np.ndarray | None = None,
    train_accuracy: float | None = None,
    training_time_sec: float | None = None,
) -> dict[str, Any]:
    """Compute comprehensive evaluation metrics on the held-out test set."""
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    prec_fake = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec_fake = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_fake = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    prec_real = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
    rec_real = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    f1_real = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))

    # Confusion matrix with explicit ordering [0=REAL, 1=FAKE]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    roc_auc = None
    if y_prob_fake is not None:
        roc_auc = round(float(roc_auc_score(y_true, y_prob_fake)), 4)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        digits=4,
        zero_division=0,
    )

    return {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "precision": round(prec_macro, 4),
        "recall": round(rec_macro, 4),
        "f1_score": round(f1_macro, 4),
        "roc_auc": roc_auc,
        "train_accuracy": round(float(train_accuracy), 4) if train_accuracy is not None else None,
        "training_time_sec": round(float(training_time_sec), 2) if training_time_sec is not None else None,
        "per_class": {
            "REAL": {
                "precision": round(prec_real, 4),
                "recall": round(rec_real, 4),
                "f1_score": round(f1_real, 4),
                "support": int(tn + fp),
            },
            "FAKE": {
                "precision": round(prec_fake, 4),
                "recall": round(rec_fake, 4),
                "f1_score": round(f1_fake, 4),
                "support": int(fn + tp),
            },
        },
        "confusion_matrix": {
            "labels": ["REAL", "FAKE"],
            "matrix": [[tn, fp], [fn, tp]],
            "true_real": tn,
            "false_fake": fp,
            "false_real": fn,
            "true_fake": tp,
        },
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def extract_global_top_features(
    model: Any,
    vectorizer: Any,
    top_n: int = 15,
) -> dict[str, list[dict[str, Any]]]:
    """
    Extract the most influential n-gram features learned by the model.

    For linear models (LogisticRegression): uses learned coefficients (coef_).
    For MultinomialNB: uses log-likelihood ratio (log P(w|FAKE) - log P(w|REAL)).
    For tree ensembles (RandomForest): uses feature_importances_.
    """
    feature_names = vectorizer.get_feature_names_out()

    if hasattr(model, "coef_"):
        weights = model.coef_[0]
        top_fake_idx = np.argsort(weights)[-top_n:][::-1]
        top_real_idx = np.argsort(weights)[:top_n]
        return {
            "method": "logistic_regression_coefficients",
            "fake_indicators": [
                {"term": str(feature_names[i]), "weight": round(float(weights[i]), 4)}
                for i in top_fake_idx
            ],
            "real_indicators": [
                {"term": str(feature_names[i]), "weight": round(float(abs(weights[i])), 4)}
                for i in top_real_idx
            ],
        }

    if hasattr(model, "feature_log_prob_"):
        log_ratio = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        top_fake_idx = np.argsort(log_ratio)[-top_n:][::-1]
        top_real_idx = np.argsort(log_ratio)[:top_n]
        return {
            "method": "naive_bayes_log_likelihood_ratio",
            "fake_indicators": [
                {"term": str(feature_names[i]), "weight": round(float(log_ratio[i]), 4)}
                for i in top_fake_idx
            ],
            "real_indicators": [
                {"term": str(feature_names[i]), "weight": round(float(abs(log_ratio[i])), 4)}
                for i in top_real_idx
            ],
        }

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        top_idx = np.argsort(importances)[-top_n:][::-1]
        return {
            "method": "random_forest_gini_importance",
            "fake_indicators": [
                {"term": str(feature_names[i]), "weight": round(float(importances[i]), 5)}
                for i in top_idx
            ],
            "real_indicators": [],
        }

    return {"method": "unsupported", "fake_indicators": [], "real_indicators": []}


def explain_single_prediction(
    tfidf_vector: Any,
    vectorizer: Any,
    model: Any,
    predicted_label_int: int,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """
    Identify the top TF-IDF terms in the submitted text that drove the model's decision.

    Returns a list of dicts: [{"term": str, "direction": "FAKE"|"REAL", "contribution": float}]
    """
    feature_names = vectorizer.get_feature_names_out()
    nonzero_indices = tfidf_vector.nonzero()[1]
    if len(nonzero_indices) == 0:
        return []

    tfidf_values = tfidf_vector.data

    if hasattr(model, "coef_"):
        weights = model.coef_[0]
        contributions = tfidf_values * weights[nonzero_indices]
    elif hasattr(model, "feature_log_prob_"):
        log_ratio = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        contributions = tfidf_values * log_ratio[nonzero_indices]
    elif hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        contributions = tfidf_values * importances[nonzero_indices]
        if predicted_label_int == 0:
            contributions = -contributions
    else:
        return []

    # Sort by contribution in the direction of the predicted class first, then magnitude
    if predicted_label_int == 1:
        order = np.argsort(contributions)[::-1]
    else:
        order = np.argsort(contributions)

    results: list[dict[str, Any]] = []
    for pos in order[:top_k]:
        contrib = float(contributions[pos])
        idx = int(nonzero_indices[pos])
        direction = "FAKE" if contrib > 0 else "REAL"
        results.append(
            {
                "term": str(feature_names[idx]),
                "direction": direction,
                "contribution": round(abs(contrib), 4),
            }
        )
    return results


def print_saved_evaluation() -> None:
    """CLI helper to display saved evaluation metrics from backend/models/evaluation.json."""
    eval_path = Path(__file__).resolve().parent / "models" / "evaluation.json"
    if not eval_path.exists():
        print(f"No evaluation report found at {eval_path}. Run `python backend/train.py` first.")
        return

    with open(eval_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Best Model: {data['best_model']}")
    print(f"Test Set Size: {data['dataset']['test_records']:,}")
    print("\nModel Comparison:")
    for m in data["model_comparison"]:
        print(
            f"  - {m['model_name']:22s} | Acc: {m['accuracy']:.4f} | "
            f"Prec: {m['precision']:.4f} | Rec: {m['recall']:.4f} | F1: {m['f1_score']:.4f}"
        )


if __name__ == "__main__":
    print_saved_evaluation()

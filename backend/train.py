"""
TruthLens — Model Training & Comparison Pipeline

Loads the WELFake dataset, performs leakage-free preprocessing and deduplication,
trains and compares Logistic Regression, Multinomial Naive Bayes, and Random Forest
on the same stratified train/test split, selects the best model by held-out test
F1-score, and persists the model, vectorizer, evaluation report, and held-out test
samples for the API and frontend.

Usage:
    python backend/train.py
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from download_dataset import (
    DATA_DIR,
    DATASET_SOURCE_INFO,
    RAW_PARQUET_PATH,
    download_welfake,
)
from evaluate import evaluate_model, extract_global_top_features
from preprocessing import build_tfidf_vectorizer, clean_text, combine_title_and_text

RANDOM_SEED = 42
TEST_SIZE = 0.20
MIN_CLEAN_WORDS = 5

MODELS_DIR = Path(__file__).resolve().parent / "models"
CLEANED_PARQUET_PATH = DATA_DIR / "welfake_cleaned.parquet"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
EVALUATION_PATH = MODELS_DIR / "evaluation.json"
TEST_SAMPLES_PATH = MODELS_DIR / "test_samples.json"


def load_and_clean_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw WELFake data, remove invalid/duplicate rows, and save cleaned dataset."""
    if not RAW_PARQUET_PATH.exists():
        download_welfake()

    df = pd.read_parquet(RAW_PARQUET_PATH)
    raw_count = int(len(df))
    missing_title = int(df["title"].isna().sum())
    missing_text = int(df["text"].isna().sum())

    # Keep only relevant columns and ensure integer labels in {0, 1}
    df = df[["title", "text", "label"]].copy()
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)

    # Combine title + body and apply deterministic NLP cleaning
    df["raw_combined"] = [
        combine_title_and_text(t, b)
        for t, b in zip(df["title"].tolist(), df["text"].tolist())
    ]
    df["cleaned_text"] = [clean_text(s) for s in df["raw_combined"].tolist()]

    # Filter out empty or ultra-short texts (< 5 tokens)
    word_counts = df["cleaned_text"].str.split().str.len()
    before_short = len(df)
    df = df[word_counts >= MIN_CLEAN_WORDS].copy()
    short_removed = int(before_short - len(df))

    # Deduplicate on cleaned_text BEFORE train/test split to prevent data leakage
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["cleaned_text"], keep="first").reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(df))

    # Persist cleaned dataset
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df[["title", "raw_combined", "cleaned_text", "label"]].to_parquet(
        CLEANED_PARQUET_PATH, index=False
    )

    real_count = int((df["label"] == 0).sum())
    fake_count = int((df["label"] == 1).sum())
    total_cleaned = int(len(df))

    stats = {
        "source": DATASET_SOURCE_INFO,
        "label_mapping": {
            "0": "REAL (credible news reporting)",
            "1": "FAKE (misleading, fabricated, or unreliable news)",
        },
        "raw_records": raw_count,
        "missing_title_count": missing_title,
        "missing_text_count": missing_text,
        "short_or_empty_removed": short_removed,
        "duplicates_removed": duplicates_removed,
        "cleaned_records": total_cleaned,
        "real_count": real_count,
        "fake_count": fake_count,
        "real_percentage": round(real_count / total_cleaned * 100, 2),
        "fake_percentage": round(fake_count / total_cleaned * 100, 2),
        "cleaned_file": str(CLEANED_PARQUET_PATH.relative_to(Path(__file__).resolve().parent.parent)),
    }
    return df, stats


def select_representative_test_samples(
    test_df: pd.DataFrame,
    y_prob_fake: np.ndarray,
) -> list[dict[str, Any]]:
    """
    Pick 4 clean, readable articles from the held-out test set (2 REAL, 2 FAKE)
    for the frontend sample buttons so users test on genuine unseen data.
    """
    samples: list[dict[str, Any]] = []
    candidates = test_df.copy()
    candidates["prob_fake"] = y_prob_fake
    candidates["char_len"] = candidates["raw_combined"].str.len()

    # Prefer well-formed articles between 280 and 1600 chars with a clear title
    readable = candidates[
        (candidates["char_len"] >= 280)
        & (candidates["char_len"] <= 1600)
        & (candidates["title"].notna())
        & (candidates["title"].str.len() >= 25)
    ].copy()

    def _pick(label_val: int, count: int, prefix: str) -> None:
        subset = readable[readable["label"] == label_val].copy()
        if label_val == 0:
            # Well-separated REAL articles (low prob_fake, not wire-prefix dominated)
            subset = subset[~subset["raw_combined"].str.contains("reuters", case=False, na=False)]
            subset = subset.sort_values("prob_fake", ascending=True)
        else:
            subset = subset.sort_values("prob_fake", ascending=False)

        picked = subset.head(count)
        for idx, (_, row) in enumerate(picked.iterrows(), 1):
            title = str(row["title"]).strip()
            text = str(row["raw_combined"]).strip()
            # Keep text under 1200 chars on a sentence boundary for clean UI paste
            if len(text) > 1200:
                cut = text[:1200].rfind(".")
                text = text[: cut + 1] if cut > 300 else text[:1200] + "..."
            samples.append(
                {
                    "id": f"{prefix}_{idx}",
                    "button_label": f"Test {'Real' if label_val == 0 else 'Fake'} #{idx}",
                    "true_label": "REAL" if label_val == 0 else "FAKE",
                    "title": title[:110],
                    "text": text,
                    "origin": "WELFake held-out test split (20% unseen test set)",
                }
            )

    _pick(0, 2, "real")
    _pick(1, 2, "fake")
    return samples


def train_and_evaluate() -> dict[str, Any]:
    """Execute the full training, comparison, evaluation, and artifact saving pipeline."""
    print("Step 1/5: Loading and cleaning WELFake dataset...")
    df, dataset_stats = load_and_clean_dataset()
    print(
        f"  Raw: {dataset_stats['raw_records']:,} -> Cleaned: {dataset_stats['cleaned_records']:,} "
        f"(REAL: {dataset_stats['real_count']:,} [{dataset_stats['real_percentage']}%], "
        f"FAKE: {dataset_stats['fake_count']:,} [{dataset_stats['fake_percentage']}%], "
        f"Duplicates removed: {dataset_stats['duplicates_removed']:,})"
    )

    print("Step 2/5: Creating stratified 80/20 train/test split (seed=42)...")
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df["label"],
    )
    X_train_text = train_df["cleaned_text"].values
    y_train = train_df["label"].values
    X_test_text = test_df["cleaned_text"].values
    y_test = test_df["label"].values

    dataset_stats["train_records"] = int(len(train_df))
    dataset_stats["test_records"] = int(len(test_df))
    dataset_stats["test_split_ratio"] = TEST_SIZE
    dataset_stats["random_seed"] = RANDOM_SEED

    print("Step 3/5: Fitting TF-IDF vectorizer on TRAINING data only...")
    vectorizer = build_tfidf_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train_text)
    X_test_vec = vectorizer.transform(X_test_text)
    print(f"  TF-IDF vocabulary size: {len(vectorizer.vocabulary_):,} features (1-2 n-grams)")

    models = {
        "Logistic Regression": LogisticRegression(
            C=2.0,
            max_iter=1000,
            random_state=RANDOM_SEED,
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=45,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
    }

    print("Step 4/5: Training and evaluating candidate models on held-out test set...")
    comparison_results: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}
    test_probs: dict[str, np.ndarray] = {}

    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_train_vec, y_train)
        elapsed = time.perf_counter() - t0

        train_acc = float(clf.score(X_train_vec, y_train))
        y_pred = clf.predict(X_test_vec)
        y_prob_fake = clf.predict_proba(X_test_vec)[:, 1] if hasattr(clf, "predict_proba") else None

        metrics = evaluate_model(
            model_name=name,
            y_true=y_test,
            y_pred=y_pred,
            y_prob_fake=y_prob_fake,
            train_accuracy=train_acc,
            training_time_sec=elapsed,
        )
        comparison_results.append(metrics)
        trained_models[name] = clf
        if y_prob_fake is not None:
            test_probs[name] = y_prob_fake

        print(
            f"  [{name:23s}] Test Acc: {metrics['accuracy']:.4f} | "
            f"F1: {metrics['f1_score']:.4f} | Prec: {metrics['precision']:.4f} | "
            f"Rec: {metrics['recall']:.4f} | ROC-AUC: {metrics['roc_auc']} | "
            f"Train Acc: {train_acc:.4f} ({elapsed:.1f}s)"
        )

    # Select best model strictly by held-out test F1-score (macro)
    best_metrics = max(comparison_results, key=lambda m: (m["f1_score"], m["accuracy"]))
    best_name = best_metrics["model_name"]
    best_model = trained_models[best_name]
    print(f"\nStep 5/5: Selected best model by test F1-score: {best_name} (F1={best_metrics['f1_score']:.4f})")

    top_features = extract_global_top_features(best_model, vectorizer, top_n=15)
    test_samples = select_representative_test_samples(test_df, test_probs[best_name])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    evaluation_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_model": best_name,
        "selection_criterion": "Highest held-out test macro F1-score",
        "tfidf_config": {
            "max_features": vectorizer.max_features,
            "vocabulary_size": len(vectorizer.vocabulary_),
            "ngram_range": list(vectorizer.ngram_range),
            "min_df": vectorizer.min_df,
            "max_df": vectorizer.max_df,
            "sublinear_tf": vectorizer.sublinear_tf,
            "stop_words": "english",
        },
        "dataset": dataset_stats,
        "best_model_metrics": best_metrics,
        "model_comparison": comparison_results,
        "top_features": top_features,
    }

    with open(EVALUATION_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    with open(TEST_SAMPLES_PATH, "w", encoding="utf-8") as f:
        json.dump(test_samples, f, indent=2)

    print(f"Saved model       -> {MODEL_PATH}")
    print(f"Saved vectorizer  -> {VECTORIZER_PATH}")
    print(f"Saved evaluation  -> {EVALUATION_PATH}")
    print(f"Saved test samples-> {TEST_SAMPLES_PATH}")
    return evaluation_payload


if __name__ == "__main__":
    train_and_evaluate()

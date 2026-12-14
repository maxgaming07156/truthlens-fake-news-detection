"""
TruthLens — NLP Text Preprocessing Module

Provides deterministic, leakage-free text normalization and TF-IDF feature
extraction for fake news classification.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

# Precompiled regular expressions for fast, consistent cleaning
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# Strip wire-service dateline prefixes like "WASHINGTON (Reuters) - " so models
# learn linguistic & semantic cues rather than memorizing a single agency tag.
_WIRE_PREFIX_RE = re.compile(
    r"^\s*[A-Z][A-Z\s,./-]{1,40}\(\s*reuters\s*\)\s*[-–—:]\s*",
    re.IGNORECASE,
)
_NON_ALPHA_RE = re.compile(r"[^a-z\s']")
_APOSTROPHE_EDGE_RE = re.compile(r"(?:^|\s)'+|'+(?:\s|$)")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: Any) -> str:
    """
    Normalize and clean a news headline or article body for NLP vectorization.

    Steps:
      1. Handle missing or non-string values safely.
      2. Unicode NFKC normalization and curly-quote normalization.
      3. Strip HTML tags, URLs, email addresses, and wire-service datelines.
      4. Lowercase text.
      5. Remove punctuation/digits while preserving internal apostrophes
         (e.g., "don't", "nation's").
      6. Collapse repeated whitespace.
    """
    if text is None or not isinstance(text, str):
        return ""

    # Normalize Unicode characters and curly quotes
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')

    # Strip HTML, URLs, emails, and Reuters dateline leakage
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _WIRE_PREFIX_RE.sub(" ", cleaned)

    # Lowercase and remove non-alphabetic noise
    cleaned = cleaned.lower()
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _APOSTROPHE_EDGE_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    return cleaned


def combine_title_and_text(title: Any, text: Any) -> str:
    """Safely combine article title and body text into a single document."""
    t = title.strip() if isinstance(title, str) else ""
    b = text.strip() if isinstance(text, str) else ""
    if t and b:
        return f"{t}. {b}"
    return t or b


def build_tfidf_vectorizer(
    max_features: int = 25000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 3,
    max_df: float = 0.95,
) -> TfidfVectorizer:
    """
    Create a configured TF-IDF vectorizer.

    Note: The vectorizer is always fit ONLY on training data inside train.py
    to prevent train/test data leakage.
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-z][a-z']+\b",
    )

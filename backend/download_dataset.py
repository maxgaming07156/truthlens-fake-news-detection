"""
TruthLens — Dataset Download & Inspection Utility

Downloads the publicly available WELFake dataset (Verma et al., 2021, IEEE
Transactions on Computational Social Systems), also hosted on Kaggle
(saurabhshahane/fake-news-classification) and mirrored as a Parquet dataset on
Hugging Face (davanstrien/WELFake) under CC BY 4.0.

Usage:
    python backend/download_dataset.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_PARQUET_PATH = DATA_DIR / "welfake_raw.parquet"
METADATA_PATH = DATA_DIR / "dataset_source.json"

REPO_ID = "davanstrien/WELFake"

DATASET_SOURCE_INFO = {
    "name": "WELFake Dataset (Word Embedding over Linguistic Features for Fake News Detection)",
    "authors": "Pawan Kumar Verma, Prateek Agrawal, Ivone Amorim, Radu Prodan (2021)",
    "publication": "IEEE Transactions on Computational Social Systems, Vol. 8, Issue 4",
    "original_sources": [
        "Kaggle Fake News Dataset",
        "McIntire Fake News Dataset",
        "Reuters News Corpus",
        "BuzzFeed Political News Dataset",
    ],
    "kaggle_url": "https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification",
    "zenodo_url": "https://zenodo.org/records/4561971",
    "download_mirror_url": "https://huggingface.co/datasets/davanstrien/WELFake",
    "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "note": (
        "Downloaded via the public Hugging Face Parquet mirror of the Zenodo/Kaggle "
        "WELFake dataset so the project reproduces without requiring private Kaggle API keys."
    ),
}


def download_welfake(force: bool = False) -> Path:
    """Download the WELFake dataset parquet file(s) and save locally."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_PARQUET_PATH.exists() and not force:
        print(f"Dataset already present at {RAW_PARQUET_PATH}")
        return RAW_PARQUET_PATH

    print(f"Listing files in Hugging Face dataset repo '{REPO_ID}'...")
    files = list_repo_files(repo_id=REPO_ID, repo_type="dataset")
    parquet_files = sorted(f for f in files if f.endswith(".parquet"))
    if not parquet_files:
        raise RuntimeError(f"No parquet files found in {REPO_ID}: {files}")

    frames: list[pd.DataFrame] = []
    for pf in parquet_files:
        print(f"Downloading {pf}...")
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=pf,
            repo_type="dataset",
        )
        frames.append(pd.read_parquet(local_path))

    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(RAW_PARQUET_PATH, index=False)

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(DATASET_SOURCE_INFO, f, indent=2)

    print(f"Saved {len(df):,} raw rows to {RAW_PARQUET_PATH}")
    return RAW_PARQUET_PATH


def inspect_dataset(path: Path) -> None:
    """Print columns, label distribution, null counts, and sample titles per label."""
    df = pd.read_parquet(path)
    print("\n=== DATASET INSPECTION ===")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nNull counts:")
    print(df.isna().sum())
    print("\nLabel value counts:")
    print(df["label"].value_counts(dropna=False))

    for label_val in sorted(df["label"].dropna().unique()):
        print(f"\n--- Sample titles for label == {label_val} ---")
        samples = df[df["label"] == label_val]["title"].dropna().head(5).tolist()
        for i, title in enumerate(samples, 1):
            print(f"  {i}. {title[:120]}")


if __name__ == "__main__":
    raw_path = download_welfake()
    inspect_dataset(raw_path)

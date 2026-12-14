# TruthLens — Fake News Detection & Data Science Platform

TruthLens is an end-to-end **Data Science, Natural Language Processing (NLP), and Machine Learning** web application that classifies English news headlines and articles as **REAL** or **FAKE** using a trained Python scikit-learn pipeline served through a FastAPI backend.

---

## 1. Problem Statement & Project Objectives

Online misinformation spreads rapidly across social media and news aggregators, making manual verification slow and difficult at scale. TruthLens demonstrates how supervised text classification can analyze linguistic and statistical patterns in news writing to flag potentially misleading articles.

### Objectives
- Replace rule-based heuristics with a **real, reproducible Machine Learning pipeline** trained on a large public fake news corpus.
- Prevent data leakage through **pre-split deduplication** and **training-only TF-IDF fitting**.
- Benchmark and compare multiple classic NLP classifiers (**Logistic Regression**, **Multinomial Naive Bayes**, and **Random Forest**) on the exact same held-out test split.
- Expose the winning model through a validated, secure **FastAPI REST API**.
- Provide an explainable **News Detector UI** and a live **Model Insights Dashboard** backed exclusively by measured evaluation results.

---

## 2. Dataset Source & Description

| Property | Details |
| --- | --- |
| **Dataset Name** | **WELFake** (*Word Embedding over Linguistic Features for Fake News Detection*) |
| **Authors & Publication** | Verma, Agrawal, Amorim, & Prodan (2021), *IEEE Transactions on Computational Social Systems*, Vol. 8, Issue 4 |
| **Aggregated Sources** | Kaggle Fake News Dataset, McIntire, Reuters News Corpus, BuzzFeed Political News |
| **Kaggle Page** | <https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification> |
| **Zenodo Archive** | <https://zenodo.org/records/4561971> |
| **Download Mirror Used** | Hugging Face Parquet Mirror: <https://huggingface.co/datasets/davanstrien/WELFake> (no private Kaggle API key required) |
| **License** | Creative Commons Attribution 4.0 International (**CC BY 4.0**) |

### Label Mapping
Inspected directly from the dataset records:
- `0` → **REAL** (credible news reporting)
- `1` → **FAKE** (misleading, fabricated, or unreliable news)

### Data Cleaning & Leakage Prevention Audit
| Stage | Count |
| --- | ---: |
| Raw records in WELFake | **72,134** |
| Missing `title` values (handled safely by combining with `text`) | 558 |
| Missing `text` values (handled safely by combining with `title`) | 39 |
| Empty or ultra-short rows removed (< 5 cleaned words) | 181 |
| Exact duplicate articles removed **before** train/test split | 8,500 |
| **Final Cleaned Unique Dataset** | **63,453** |
| — REAL articles (`label = 0`) | **34,767 (54.79%)** |
| — FAKE articles (`label = 1`) | **28,686 (45.21%)** |
| Stratified Train Split (80%, `random_state = 42`) | **50,762** |
| Stratified Held-Out Test Split (20%, `random_state = 42`) | **12,691** |

> **Why deduplicate before splitting?** Because WELFake merges four public news corpora, 8,500 duplicate articles exist across sources. Deduplicating prior to `train_test_split` ensures no article appears in both training and test sets.

---

## 3. NLP Methodology & Preprocessing

Implemented in [`backend/preprocessing.py`](backend/preprocessing.py):
1. **Safe Title + Body Combination**: Concatenates `title` and `text` while safely handling null values.
2. **Unicode & Quote Normalization**: Applies `NFKC` normalization and standardizes curly quotes/apostrophes.
3. **Noise Removal**: Strips HTML tags, URLs, email addresses, and leading wire-service datelines (`CITY (Reuters) -`).
4. **Case Folding & Token Cleaning**: Lowercases text and removes digits/punctuation while preserving internal apostrophes (`don't`, `nation's`).
5. **TF-IDF Feature Extraction** (fit **only** on `X_train`):
   - `max_features = 25,000`
   - `ngram_range = (1, 2)` (unigrams + bigrams)
   - `min_df = 3`, `max_df = 0.95`
   - `sublinear_tf = True`
   - `stop_words = "english"`

---

## 4. Machine Learning Models & Actual Evaluation Results

Three distinct classifiers were trained and evaluated on the exact same stratified 80/20 split (`random_state = 42`, **12,691** held-out test articles):

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | ROC-AUC | Train Accuracy | Fit Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** *(Selected)* | **96.73%** | **96.72%** | **96.67%** | **96.70%** | **0.9954** | 98.21% | 0.37 s |
| Random Forest (`120 trees, max_depth=45`) | 94.39% | 94.44% | 94.23% | 94.32% | 0.9884 | 99.15% | 5.10 s |
| Multinomial Naive Bayes (`alpha=0.5`) | 88.84% | 88.70% | 88.87% | 88.77% | 0.9563 | 89.93% | 0.04 s |

### Model Selection Rationale
Although **Random Forest** achieved higher *training* accuracy (99.15% vs. 98.21%), it overfit more than **Logistic Regression**. **Logistic Regression** achieved the highest held-out test **Macro F1-score (96.70%)**, highest **ROC-AUC (0.9954)**, well-calibrated class probabilities, and directly interpretable per-feature weights (`coef_`), making it the strongest model for production inference and explainability.

### Confusion Matrix — Logistic Regression (Held-Out Test Set, n = 12,691)

|  | Predicted REAL | Predicted FAKE |
| --- | ---: | ---: |
| **Actual REAL** (`n = 6,954`) | **6,764** (True REAL) | 190 (False FAKE) |
| **Actual FAKE** (`n = 5,737`) | 225 (False REAL) | **5,512** (True FAKE) |

Per-class test metrics:
- **REAL**: Precision `0.9678` | Recall `0.9727` | F1 `0.9702`
- **FAKE**: Precision `0.9667` | Recall `0.9608` | F1 `0.9637`

---

## 5. Project Architecture

```text
.
├── index.html                  # Upgraded TruthLens UI + Model Insights Dashboard
├── css/
│   └── styles.css              # Responsive academic-tech stylesheet
├── js/
│   ├── config.js               # Configurable backend API URL (?api=... or default :8000)
│   ├── app.js                  # Live fetch() detector, health check, test samples, contact validation
│   └── dashboard.js            # Chart.js Model Insights dashboard (real backend metrics)
├── backend/
│   ├── __init__.py
│   ├── app.py                  # FastAPI server (REST API + static frontend hosting)
│   ├── download_dataset.py     # Reproducible WELFake dataset downloader & inspector
│   ├── preprocessing.py        # NLP text cleaning & TF-IDF pipeline
│   ├── train.py                # Dataset cleaning, 3-model training, selection, artifact persistence
│   ├── evaluate.py             # Evaluation metrics, confusion matrix, global & local explainability
│   ├── requirements.txt        # Python dependencies
│   ├── data/
│   │   ├── dataset_source.json
│   │   ├── welfake_raw.parquet
│   │   └── welfake_cleaned.parquet
│   └── models/
│       ├── best_model.joblib
│       ├── tfidf_vectorizer.joblib
│       ├── evaluation.json
│       └── test_samples.json
└── README.md
```

---

## 6. Installation & Running Locally

### Prerequisites
- **Python 3.10+** (tested on Python 3.14)

### Step 1 — Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
```

### Step 2 — Download Dataset & Train Models
*(Skip if `backend/models/best_model.joblib` and `evaluation.json` are already present.)*
```bash
python backend/download_dataset.py
python backend/train.py
```
To inspect saved evaluation results from the command line:
```bash
python backend/evaluate.py
```

### Step 3 — Start the FastAPI Backend
```bash
uvicorn backend.app:app --reload --port 8000
```

### Step 4 — Open TruthLens in Your Browser
Because FastAPI also serves the static frontend files, simply open:
- **Web App**: <http://127.0.0.1:8000>
- **Interactive API Docs (Swagger UI)**: <http://127.0.0.1:8000/docs>

Alternatively, you can serve the frontend separately (e.g., `python3 -m http.server 3000`) and open <http://127.0.0.1:3000> — CORS is pre-configured for local development ports (`3000`, `5173`, `5500`, `8000`), and you can override the API URL via `?api=http://your-backend-url`.

---

## 7. API Endpoint Documentation

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Returns backend status, whether the model is loaded, and the active model name. |
| `POST` | `/api/predict` | Accepts `{"text": "..."}` (10+ English letters, up to 15,000 chars) and returns predicted label (`REAL`/`FAKE`), calibrated probabilities, uncertainty level, explanation, influential TF-IDF terms, and disclaimer. |
| `GET` | `/api/metrics` | Returns actual test-set metrics, confusion matrix, classification report, and top global influential words for the active model. |
| `GET` | `/api/model-comparison` | Returns side-by-side held-out test metrics for Logistic Regression, Multinomial Naive Bayes, and Random Forest. |
| `GET` | `/api/dataset-info` | Returns dataset provenance, cleaning audit counts, class distribution, and train/test split statistics. |
| `GET` | `/api/samples` | Returns held-out test-set sample articles (`REAL` and `FAKE`) for the detector UI. |

*(All routes are also accessible without the `/api` prefix when running the FastAPI backend directly.)*

---

## 8. Deploying to Vercel

TruthLens is configured for **single-project Vercel deployment** (static frontend on Vercel CDN + FastAPI Python Serverless Function on Fluid Compute).

### Why Single-Project Vercel Works Here
- Trained model artifacts (`backend/models/best_model.joblib`, `tfidf_vectorizer.joblib`, `evaluation.json`, `test_samples.json`) total **~1.18 MB**.
- Inference-only Python dependencies in root [`requirements.txt`](requirements.txt) exclude training-only libraries (`pandas`, `pyarrow`, `huggingface_hub`), keeping the function well under Vercel's **500 MB** Python bundle limit.
- [`.vercelignore`](.vercelignore) excludes the 384 MB training Parquet files (`backend/data/*.parquet`) and `.venv/` from production uploads.

### Exact Vercel Project Settings
| Setting | Value |
| --- | --- |
| **Framework Preset** | Other |
| **Root Directory** | `.` (project root) |
| **Build Command** | `node scripts/build.mjs` *(auto-read from `vercel.json`)* |
| **Output Directory** | `public` *(auto-read from `vercel.json`)* |
| **Python Entrypoint** | `api/index.py` *(bundled with `backend/models/**`)* |

### Environment Variables
No secrets are required for single-project Vercel deployment. Optional variables (see [`.env.example`](.env.example)):
- `TRUTHLENS_API_URL` — Leave empty for same-origin Vercel `/api/*`. Set to your external API URL (e.g., `https://truthlens-api.onrender.com`) only if deploying the Python backend separately.
- `TRUTHLENS_CORS_ORIGINS` — Comma-separated allowed frontend origins (Vercel preview/production domains are auto-permitted).
- `TRUTHLENS_MAX_TEXT_CHARS` — Optional max input length (default `15000`).

### Deploy via Vercel CLI or Git
```bash
# Option A: Deploy directly with Vercel CLI
npm i -g vercel
vercel login
vercel --prod

# Option B: Import the Git repository in the Vercel Dashboard and click Deploy
```

### Optional: Deploying the Backend Separately (Render / Railway)
If you ever switch to a much larger model (e.g., BERT/RoBERTa > 500 MB):
1. Deploy `backend/app.py` to Render or Railway using start command `uvicorn backend.app:app --host 0.0.0.0 --port $PORT` and `requirements.txt` (+ `uvicorn`).
2. Set `TRUTHLENS_CORS_ORIGINS=https://your-project.vercel.app` on the backend host.
3. Set `TRUTHLENS_API_URL=https://your-backend-url` in Vercel Project Settings → Environment Variables and redeploy.

---

## 9. Limitations & Future Improvements

1. **Statistical Classification ≠ Fact-Checking**: TruthLens evaluates linguistic and lexical patterns learned from historical training data. It cannot verify whether a novel factual claim is true in the real world.
2. **Corpus & Publisher Bias**: WELFake aggregates historical political and general news corpora (circa 2016–2020). Some learned real-news features (e.g., wire-agency phrasing or publisher tokens) reflect dataset provenance rather than universal truthfulness.
3. **Short Headlines Have Lower Signal**: Very short headlines contain fewer TF-IDF vocabulary matches than full articles; TruthLens explicitly warns users when confidence is low or text is short.
4. **English Only**: The preprocessing pipeline and vocabulary are trained exclusively on English news text.
5. **Future Work**:
   - Fine-tune transformer-based encoders (e.g., DistilBERT / RoBERTa) for deeper semantic context.
   - Add cross-domain out-of-distribution evaluation on newer 2024–2026 news corpora.
   - Integrate optional retrieval-augmented fact-checking against verified claim databases.

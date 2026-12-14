"""
TruthLens — FastAPI Backend Server

Serves the trained Fake News Detection ML model, real evaluation metrics,
dataset statistics, held-out test sample articles, and (when run locally)
the static TruthLens frontend.

Deployment:
  - Production (Vercel): Imported via `api/index.py` with endpoints under `/api/*`.
  - Local development:   `uvicorn backend.app:app --reload --port 8000`
"""

from __future__ import annotations

import json
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from evaluate import LABEL_NAMES, explain_single_prediction  # noqa: E402
from preprocessing import clean_text  # noqa: E402

MODELS_DIR = BACKEND_DIR / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
EVALUATION_PATH = MODELS_DIR / "evaluation.json"
TEST_SAMPLES_PATH = MODELS_DIR / "test_samples.json"

MAX_REQUEST_BYTES = 100_000  # 100 KB request body cap
MAX_TEXT_CHARS = int(os.getenv("TRUTHLENS_MAX_TEXT_CHARS", "15000"))
MIN_ALPHA_CHARS = 10

_ALPHA_RE = re.compile(r"[a-zA-Z]")


class AppState:
    """In-memory container for loaded ML artifacts (loaded once per instance)."""

    model: Any = None
    vectorizer: Any = None
    evaluation: dict[str, Any] | None = None
    samples: list[dict[str, Any]] = []
    load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return (
            self.model is not None
            and self.vectorizer is not None
            and self.evaluation is not None
        )


state = AppState()


def load_artifacts() -> None:
    """Load persisted model, vectorizer, evaluation metrics, and test samples."""
    if state.is_ready:
        return

    missing = [
        p.name
        for p in (MODEL_PATH, VECTORIZER_PATH, EVALUATION_PATH)
        if not p.exists()
    ]
    if missing:
        state.load_error = (
            f"Missing trained model artifacts: {', '.join(missing)}. "
            "Run `python backend/train.py` to train and save the model."
        )
        return

    try:
        state.model = joblib.load(MODEL_PATH)
        state.vectorizer = joblib.load(VECTORIZER_PATH)
        with open(EVALUATION_PATH, "r", encoding="utf-8") as f:
            state.evaluation = json.load(f)
        if TEST_SAMPLES_PATH.exists():
            with open(TEST_SAMPLES_PATH, "r", encoding="utf-8") as f:
                state.samples = json.load(f)
        state.load_error = None
    except Exception as exc:  # pragma: no cover
        state.load_error = f"Failed to load model artifacts: {exc}"


# Preload artifacts eagerly for serverless cold starts and local startup
load_artifacts()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield


def build_allowed_origins() -> list[str]:
    """
    Build the CORS allowlist from environment variables and Vercel runtime vars.
    Localhost origins are included only outside Vercel production unless explicitly set.
    """
    origins: list[str] = []

    env_origins = os.getenv("TRUTHLENS_CORS_ORIGINS", "").strip()
    if env_origins:
        origins.extend(o.strip().rstrip("/") for o in env_origins.split(",") if o.strip())

    # Automatically allow Vercel preview and production deployment domains
    for var in ("VERCEL_URL", "VERCEL_BRANCH_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
        val = os.getenv(var, "").strip()
        if val:
            url = val if val.startswith(("http://", "https://")) else f"https://{val}"
            origins.append(url.rstrip("/"))

    # Allow local dev ports when not running in Vercel production
    if os.getenv("VERCEL_ENV") != "production":
        origins.extend(
            [
                "http://127.0.0.1:8000",
                "http://localhost:8000",
                "http://127.0.0.1:3000",
                "http://localhost:3000",
                "http://127.0.0.1:5500",
                "http://localhost:5500",
                "http://127.0.0.1:5173",
                "http://localhost:5173",
            ]
        )

    # Deduplicate while preserving order
    return list(dict.fromkeys(origins))


app = FastAPI(
    title="TruthLens Fake News Detection API",
    description=(
        "Academic Data Science & Machine Learning API for English news text "
        "classification using TF-IDF and scikit-learn models trained on the WELFake dataset."
    ),
    version="2.1.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=build_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    """Reject excessively large request payloads to protect server resources."""
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_REQUEST_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Request payload is too large (max 100 KB)."},
                )
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": "Invalid Content-Length header."},
            )
    return await call_next(request)


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_CHARS,
        description="English news headline or article text to classify.",
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Please enter news text to analyze.")
        if len(_ALPHA_RE.findall(stripped)) < MIN_ALPHA_CHARS:
            raise ValueError(
                "Please enter at least a few English words (minimum 10 letters) for meaningful NLP classification."
            )
        return stripped


def require_model_ready() -> None:
    if not state.is_ready:
        raise HTTPException(
            status_code=503,
            detail=state.load_error
            or "Model is not loaded. Run `python backend/train.py` first.",
        )


api_router = APIRouter()


@api_router.get("/health")
def health() -> dict[str, Any]:
    """Return backend availability and loaded model metadata."""
    return {
        "status": "ok" if state.is_ready else "degraded",
        "model_loaded": state.is_ready,
        "best_model": state.evaluation["best_model"] if state.evaluation else None,
        "error": state.load_error,
        "api_version": app.version,
        "environment": os.getenv("VERCEL_ENV", "local"),
    }


@api_router.post("/predict")
def predict(payload: PredictRequest) -> dict[str, Any]:
    """Classify submitted news text using the trained TF-IDF + ML model."""
    require_model_ready()

    cleaned = clean_text(payload.text)
    words = cleaned.split()
    if len(words) < 3:
        raise HTTPException(
            status_code=422,
            detail=(
                "After removing URLs and punctuation, too few English words remained. "
                "Please paste a complete news headline or article excerpt."
            ),
        )

    vec = state.vectorizer.transform([cleaned])
    matched_terms = int(vec.nnz)

    if matched_terms == 0:
        raise HTTPException(
            status_code=422,
            detail=(
                "None of the words in this input matched the model's trained English news vocabulary. "
                "Please enter a longer English news headline or article."
            ),
        )

    probs = state.model.predict_proba(vec)[0]
    prob_real = float(probs[0])
    prob_fake = float(probs[1])
    pred_int = 1 if prob_fake >= prob_real else 0
    label = LABEL_NAMES[pred_int]
    confidence_pct = round(max(prob_real, prob_fake) * 100, 1)

    influential_terms = explain_single_prediction(
        tfidf_vector=vec,
        vectorizer=state.vectorizer,
        model=state.model,
        predicted_label_int=pred_int,
        top_k=6,
    )

    is_short = len(words) < 12 or matched_terms < 5
    if confidence_pct < 65.0:
        uncertainty_level = "low_confidence"
        uncertainty_note = (
            "Low confidence: the model's probability estimate is close to a 50/50 split. "
            "Treat this prediction as inconclusive and verify with independent sources."
        )
    elif is_short or confidence_pct < 80.0:
        uncertainty_level = "moderate_confidence"
        uncertainty_note = (
            "Moderate confidence"
            + (
                " (short input — full articles provide stronger signal than brief headlines)."
                if is_short
                else ": the text contains mixed signals."
            )
        )
    else:
        uncertainty_level = "high_confidence"
        uncertainty_note = (
            "Strong statistical alignment with patterns learned from the training corpus."
        )

    model_name = state.evaluation["best_model"]
    if label == "FAKE":
        explanation = (
            f"The trained {model_name} classifier assigns a {confidence_pct}% probability "
            f"that this text resembles articles labeled FAKE in the WELFake dataset "
            f"(based on {matched_terms} matched TF-IDF vocabulary features)."
        )
    else:
        explanation = (
            f"The trained {model_name} classifier assigns a {confidence_pct}% probability "
            f"that this text resembles articles labeled REAL in the WELFake dataset "
            f"(based on {matched_terms} matched TF-IDF vocabulary features)."
        )

    signals = [
        f'Term "{item["term"]}" leaned toward {item["direction"]} (feature weight contribution: {item["contribution"]:.3f})'
        for item in influential_terms
    ]

    return {
        "label": label,
        "confidence": confidence_pct,
        "probabilities": {
            "REAL": round(prob_real * 100, 1),
            "FAKE": round(prob_fake * 100, 1),
        },
        "uncertainty_level": uncertainty_level,
        "uncertainty_note": uncertainty_note,
        "model_name": model_name,
        "explanation": explanation,
        "influential_terms": influential_terms,
        "signals": signals,
        "text_stats": {
            "character_count": len(payload.text),
            "cleaned_word_count": len(words),
            "matched_vocab_terms": matched_terms,
        },
        "disclaimer": (
            "Machine learning predictions reflect statistical text patterns learned from "
            "historical training data — not live fact-checking or proof of truth. "
            "Always verify important claims with trusted, primary sources."
        ),
    }


@api_router.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Return actual held-out evaluation metrics and global top features for the best model."""
    require_model_ready()
    return {
        "generated_at_utc": state.evaluation["generated_at_utc"],
        "best_model": state.evaluation["best_model"],
        "selection_criterion": state.evaluation["selection_criterion"],
        "tfidf_config": state.evaluation["tfidf_config"],
        "metrics": state.evaluation["best_model_metrics"],
        "top_features": state.evaluation["top_features"],
    }


@api_router.get("/model-comparison")
def get_model_comparison() -> dict[str, Any]:
    """Return real side-by-side comparison of all trained ML models on the same test split."""
    require_model_ready()
    return {
        "best_model": state.evaluation["best_model"],
        "selection_criterion": state.evaluation["selection_criterion"],
        "test_records": state.evaluation["dataset"]["test_records"],
        "random_seed": state.evaluation["dataset"]["random_seed"],
        "models": state.evaluation["model_comparison"],
    }


@api_router.get("/dataset-info")
def get_dataset_info() -> dict[str, Any]:
    """Return dataset source metadata, cleaning pipeline counts, and class distribution."""
    require_model_ready()
    return state.evaluation["dataset"]


@api_router.get("/samples")
def get_samples() -> dict[str, Any]:
    """Return held-out test-set sample articles for the detector UI."""
    require_model_ready()
    return {"samples": state.samples}


# Mount API routes under `/api/*` (Vercel production & local standard)
# and also at root `/*` for direct API calls (e.g., external Render/Railway backend).
app.include_router(api_router, prefix="/api")
app.include_router(api_router, include_in_schema=False)


# Serve static frontend assets (works both locally and in Vercel FastAPI framework mode)
static_root = PROJECT_ROOT / "public" if (PROJECT_ROOT / "public" / "index.html").exists() else PROJECT_ROOT
css_dir = static_root / "css"
js_dir = static_root / "js"
if css_dir.exists():
    app.mount("/css", StaticFiles(directory=str(css_dir)), name="css")
if js_dir.exists():
    app.mount("/js", StaticFiles(directory=str(js_dir)), name="js")


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = static_root / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "TruthLens API is running. Visit /api/docs for OpenAPI documentation."}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)

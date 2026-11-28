from contextlib import asynccontextmanager
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from app.model import FraudScorer
from app.schemas import (
    ScoreResponse,
    TrainingRequest,
    TrainingResponse,
    Transaction,
)

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_transactions.csv"


@asynccontextmanager
async def lifespan(app: FastAPI):
    data_path = Path(os.environ.get("FRAUD_DATA_PATH", DEFAULT_DATA_PATH))
    if not data_path.is_file():
        raise FileNotFoundError(f"Training data file does not exist: {data_path}")
    try:
        training_data = pd.read_csv(data_path)
        app.state.scorer = FraudScorer(training_data)
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError(f"Could not load fraud training data from {data_path}: {exc}") from exc
    yield


app = FastAPI(
    title="Real-Time Fraud Detection API",
    description="Scores transactions with supervised fraud classifiers and DBSCAN anomaly detection.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    scorer: FraudScorer | None = getattr(request.app.state, "scorer", None)
    if scorer is None:
        raise HTTPException(status_code=503, detail="Fraud models are not trained.")
    return {"status": "ok", "text_model": "enabled" if scorer.text_model_enabled else "disabled"}


@app.post("/score", response_model=ScoreResponse)
def score_transaction(transaction: Transaction, request: Request) -> ScoreResponse:
    scorer: FraudScorer | None = getattr(request.app.state, "scorer", None)
    if scorer is None:
        raise HTTPException(status_code=503, detail="Fraud models are not trained.")
    result = scorer.score(transaction.model_dump())
    return ScoreResponse(**result)


@app.post("/train", response_model=TrainingResponse)
def train_models(training: TrainingRequest, request: Request) -> TrainingResponse:
    try:
        new_scorer = FraudScorer(pd.DataFrame(item.model_dump() for item in training.transactions))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    request.app.state.scorer = new_scorer
    return TrainingResponse(
        transactions_used=len(training.transactions),
        text_model_enabled=new_scorer.text_model_enabled,
    )

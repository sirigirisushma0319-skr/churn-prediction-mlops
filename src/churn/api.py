"""FastAPI service.  Run:  uvicorn churn.api:app --reload"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .predict import DEFAULT_MODEL_PATH, load_model, score

logger = logging.getLogger("churn.api")
logging.basicConfig(level=logging.INFO)

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))
    state["artifact"] = load_model(path)
    logger.info("Loaded model %s", state["artifact"]["metadata"]["model_name"])
    yield
    state.clear()


app = FastAPI(title="Churn Prediction API", version="1.0.0", lifespan=lifespan)


class Customer(BaseModel):
    tenure_months: float = Field(ge=0, le=120, examples=[5])
    monthly_charges: float = Field(ge=0, le=500, examples=[89.5])
    total_charges: float | None = Field(default=None, ge=0, examples=[447.5])
    num_support_tickets: int = Field(ge=0, le=100, examples=[3])
    contract: Literal["month-to-month", "one-year", "two-year"]
    internet_service: Literal["dsl", "fiber", "none"]
    payment_method: str | None = Field(default=None, examples=["electronic check"])
    tech_support: Literal["yes", "no"]
    paperless_billing: Literal["yes", "no"]
    senior_citizen: Literal["yes", "no"]


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool


@app.middleware("http")
async def log_latency(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    logger.info("%s %s -> %s in %.1f ms", request.method, request.url.path,
                response.status_code, (time.perf_counter() - start) * 1000)
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "artifact" in state}


@app.get("/model-info")
def model_info() -> dict:
    return state["artifact"]["metadata"]


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> dict:
    return score(state["artifact"], [customer.model_dump()])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(customers: list[Customer]) -> list[dict]:
    if not customers:
        raise HTTPException(status_code=422, detail="Provide at least one customer.")
    if len(customers) > 1000:
        raise HTTPException(status_code=413, detail="Batch limited to 1000 records.")
    return score(state["artifact"], [c.model_dump() for c in customers])

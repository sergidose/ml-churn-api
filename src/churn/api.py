"""HTTP API."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from prometheus_client import Histogram
from pydantic import BaseModel, Field

from . import ops
from .data import Customer, DataError, Economics
from .predict import Decision, Predictor


class Request(BaseModel):
    customers: list[Customer] = Field(
        min_length=1, max_length=1000, description="GET /model lists the fields and their values"
    )
    economics: Economics | None = Field(
        default=None, description="Costs for this request. By default, the ones used in training"
    )


def create_app(model_dir: Path | None = None) -> FastAPI:
    folder = model_dir or Path(os.environ.get("MODEL_DIR", "models"))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Without a model there is nothing to serve, so fail at start and not on each request.
        app.state.predictor = Predictor(folder)
        yield

    app = FastAPI(title="Churn", version="2.0.0", lifespan=lifespan)
    registry = ops.install(app)
    # If this moves away from the training average, the customers have changed: train again.
    probabilities = Histogram(
        "churn_probability",
        "Predicted probabilities",
        registry=registry,
        buckets=[i / 10 for i in range(1, 11)],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model", dependencies=[Depends(ops.require_api_key)])
    def model() -> dict[str, Any]:
        info: dict[str, Any] = app.state.predictor.info
        return info

    @app.post("/predict", dependencies=[Depends(ops.require_api_key)])
    def predict(request: Request) -> list[Decision]:
        predictor: Predictor = app.state.predictor
        try:
            decisions = predictor.decide(
                request.customers, request.economics or predictor.economics
            )
        except DataError as exc:
            raise HTTPException(422, str(exc)) from exc
        for decision in decisions:
            probabilities.observe(decision.churn_probability)
        return decisions

    return app

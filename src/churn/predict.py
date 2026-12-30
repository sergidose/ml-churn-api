"""From customers to decisions. Used by the API and by the command line."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from .data import Customer, Economics, Schema
from .train import load


class Reason(BaseModel):
    field: str
    value: str | float | None
    effect: float = Field(description="Change in log-odds against the average customer")


class Decision(BaseModel):
    churn_probability: float
    make_offer: bool
    expected_profit: float
    reasons: list[Reason]


class Predictor:
    def __init__(self, folder: Path) -> None:
        self.model, self.explainer, self.info = load(folder)
        self.schema = Schema.model_validate(self.info["schema"])
        self.economics = Economics.model_validate(self.info["economics"])

    def decide(self, customers: list[Customer], economics: Economics) -> list[Decision]:
        frame = self.schema.to_frame(customers)
        probabilities = self.model.predict_proba(frame)[:, 1]
        effects = self.explainer.contributions(frame)
        return [
            Decision(
                churn_probability=float(probability),
                make_offer=economics.expected_profit(float(probability)) >= 0,
                expected_profit=round(economics.expected_profit(float(probability)), 2),
                reasons=self._reasons(effects.iloc[i], frame, i),
            )
            for i, probability in enumerate(probabilities)
        ]

    def _reasons(
        self, effects: pd.Series[float], frame: pd.DataFrame, row: int, n: int = 3
    ) -> list[Reason]:
        strongest = effects.abs().sort_values(ascending=False, kind="stable").index[:n]
        reasons = []
        for name in strongest:
            value = frame[name].iloc[row]
            reasons.append(
                Reason(
                    field=name,
                    value=None if pd.isna(value) else value,
                    effect=round(float(effects[name]), 3),
                )
            )
        return reasons

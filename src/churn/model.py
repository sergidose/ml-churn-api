"""The model and its explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import Columns

Floats = npt.NDArray[np.float64]


def build(columns: Columns, classifier: Any = None) -> Pipeline:
    numbers = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    words = OneHotEncoder(handle_unknown="ignore")
    encode = ColumnTransformer(
        [("num", numbers, columns.numeric), ("cat", words, columns.categorical)],
        sparse_threshold=0,
    )
    return Pipeline([("encode", encode), ("clf", classifier or LogisticRegression(max_iter=2000))])


def boosted_trees() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_leaf_nodes=8, max_iter=150, random_state=0
    )


class Explainer:
    """Splits a prediction into one part per field, compared with the average customer.

    It is exact and not an approximation: in a logistic regression, the parts add up to the
    difference in log-odds. It describes the model, not the causes of churn.
    """

    def __init__(self, model: Pipeline, columns: Columns, background: pd.DataFrame) -> None:
        self.model = model
        self.fields = [*columns.numeric, *columns.categorical]
        self.mean = model["encode"].transform(background[self.fields]).mean(axis=0)
        self.owner = list(columns.numeric)
        if columns.categorical:
            encoder = model["encode"].named_transformers_["cat"]
            for field, values in zip(columns.categorical, encoder.categories_, strict=True):
                self.owner += [field] * len(values)

    def contributions(self, customers: pd.DataFrame) -> pd.DataFrame:
        encoded = self.model["encode"].transform(customers[self.fields])
        parts = pd.DataFrame((encoded - self.mean) * self.model["clf"].coef_[0])
        return parts.T.groupby(self.owner).sum().T[self.fields]


def calibration_error(probability: Floats, churned: npt.NDArray[np.int64], bins: int = 10) -> float:
    """Average gap between predicted and real churn, over groups of equal size."""
    groups = np.array_split(np.argsort(probability, kind="stable"), bins)
    gaps = [abs(probability[g].mean() - churned[g].mean()) * len(g) for g in groups if len(g)]
    return float(sum(gaps) / len(probability))

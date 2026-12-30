"""Datasets: the file that describes one, and the public example."""

from __future__ import annotations

import hashlib
import math
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Telco Customer Churn: 7,043 customers, a sample dataset published by IBM (Apache 2.0).
COMMIT = "d5371f5d83a446ad5673cbcca3b814b926491f8a"
URL = (
    f"https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/{COMMIT}"
    "/data/Telco-Customer-Churn.csv"
)
SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

MISSING = "(missing)"
Customer = dict[str, str | int | float | bool | None]


class DataError(ValueError):
    """The data does not match its description. The message is meant for the user."""


class Columns(BaseModel):
    model_config = ConfigDict(extra="forbid")
    numeric: list[str] = []
    categorical: list[str] = []


class Economics(BaseModel):
    """What a retention offer costs and what it brings."""

    offer_cost: float = Field(ge=0, le=1e6)
    customer_value: float = Field(gt=0, le=1e9)
    save_rate: float = Field(gt=0, le=1)

    def expected_profit(self, probability: float) -> float:
        return probability * self.save_rate * self.customer_value - self.offer_cost

    @property
    def threshold(self) -> float:
        """Probability from which an offer pays for itself. It needs no tuning, only maths."""
        return self.offer_cost / (self.save_rate * self.customer_value)


class Dataset(Columns, Economics):
    """Describes a CSV file, so that the same code works with any company's customers."""

    target: str
    positive: str
    left_out: Columns = Columns()

    @classmethod
    def read(cls, path: Path) -> Dataset:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    @model_validator(mode="after")
    def columns_are_clear(self) -> Dataset:
        everything = [
            *self.features,
            *self.left_out.numeric,
            *self.left_out.categorical,
            self.target,
        ]
        repeated = {name for name in everything if everything.count(name) > 1}
        if repeated:
            raise ValueError(f"columns used more than once: {', '.join(sorted(repeated))}")
        if not self.features:
            raise ValueError("list at least one numeric or categorical column")
        return self

    @property
    def features(self) -> list[str]:
        return [*self.numeric, *self.categorical]

    @property
    def economics(self) -> Economics:
        return Economics(**self.model_dump(include=set(Economics.model_fields)))

    def load(self, path: Path) -> tuple[pd.DataFrame, pd.Series[int]]:
        frame = read_csv(path)
        wanted = [*self.features, *self.left_out.numeric, *self.left_out.categorical, self.target]
        absent = [name for name in wanted if name not in frame]
        if absent:
            raise DataError(f"missing columns: {', '.join(absent)}")
        churned = (frame[self.target] == self.positive).astype(int)
        if min(churned.sum(), len(churned) - churned.sum()) < 50:
            values = ", ".join(map(repr, frame[self.target].unique()[:5]))
            raise DataError(
                f"at least 50 customers who left and 50 who stayed are needed; {churned.sum()} of"
                f" {len(churned)} have {self.target}={self.positive!r} (values found: {values})"
            )
        for name in [*self.numeric, *self.left_out.numeric]:
            numbers = pd.to_numeric(frame[name], errors="coerce")
            if numbers.isna().all():
                raise DataError(f"column {name} is listed as numeric but has no numbers")
            frame[name] = numbers
        for name in [*self.categorical, *self.left_out.categorical]:
            frame[name] = frame[name].fillna(MISSING)
        return frame, churned


def read_csv(path: Path) -> pd.DataFrame:
    """Read everything as text. "No" or "None" are values here, only an empty cell is missing."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    text = frame.apply(lambda column: column.str.strip()).astype(object)
    result: pd.DataFrame = text.where(text != "", None)
    return result


class Schema(BaseModel):
    """What the model learned to accept. Saved with it and used to check every request."""

    numeric: list[str]
    categories: dict[str, list[str]]

    @classmethod
    def learn(cls, dataset: Dataset, frame: pd.DataFrame) -> Schema:
        return cls(
            numeric=dataset.numeric,
            categories={name: sorted(frame[name].unique()) for name in dataset.categorical},
        )

    def to_frame(self, customers: list[Customer]) -> pd.DataFrame:
        """Check the customers and turn them into the table the model expects."""
        return pd.DataFrame([self._check(i, c) for i, c in enumerate(customers, start=1)])

    def _check(self, number: int, customer: Customer) -> dict[str, Any]:
        def fail(message: str) -> DataError:
            return DataError(f"customer {number}: {message}")

        row: dict[str, Any] = {}
        absent = [n for n in [*self.numeric, *self.categories] if n not in customer]
        if absent:
            raise fail(f"missing fields: {', '.join(absent)}")
        for name in self.numeric:
            value = customer[name]
            try:
                row[name] = math.nan if value is None or value == "" else float(value)
            except ValueError:
                raise fail(f"{name} must be a number, not {value!r}") from None
            if math.isinf(row[name]):
                raise fail(f"{name} must be a finite number")
        for name, known in self.categories.items():
            value = customer[name]
            text = MISSING if value is None or value == "" else str(value)
            if text not in known:
                raise fail(f"{name}={text!r} was not in the training data. Known: {known[:20]}")
            row[name] = text
        return row


def download(folder: Path) -> Path:
    """Fetch a fixed version of the example dataset and check that it is the expected one."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "telco.csv"
    if target.exists() and _sha256(target.read_bytes()) == SHA256:
        return target
    with urllib.request.urlopen(URL, timeout=60) as response:  # noqa: S310
        content = response.read()
    if _sha256(content) != SHA256:
        raise DataError("the dataset does not match the expected checksum")
    target.write_bytes(content)
    return target


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()

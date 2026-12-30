"""The tests use a made-up company with its own column names, not the public example."""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn import cli, train
from churn.api import create_app
from churn.data import DataError, Dataset, Economics
from churn.model import calibration_error
from churn.predict import Predictor

GYM = {
    "target": "estado",
    "positive": "baja",
    "numeric": ["visitas", "cuota"],
    "categorical": ["plan", "ciudad"],
    "left_out": {"numeric": ["edad"], "categorical": []},
    "offer_cost": 5,
    "customer_value": 100,
    "save_rate": 0.2,
}
RISKY = {"visitas": 0, "cuota": 45, "plan": "mensual", "ciudad": "Sabadell"}
LOYAL = {"visitas": 20, "cuota": 45, "plan": "anual", "ciudad": "Sabadell"}


@pytest.fixture(scope="module")
def dataset():
    return Dataset.model_validate(GYM)


@pytest.fixture(scope="module")
def csv(tmp_path_factory):
    rng = np.random.default_rng(0)
    n = 800
    frame = pd.DataFrame(
        {
            "socio": range(n),
            "visitas": rng.integers(0, 21, n).astype(object),
            "cuota": rng.uniform(20, 60, n).round(2),
            "plan": rng.choice(["mensual", "anual"], n),
            "ciudad": rng.choice(["Sabadell", "Terrassa", ""], n),
            "edad": rng.integers(18, 80, n),
        }
    )
    odds = 1.5 - 0.2 * frame["visitas"].astype(float) - 1.0 * (frame["plan"] == "anual")
    frame["estado"] = np.where(rng.random(n) < 1 / (1 + np.exp(-odds)), "baja", "alta")
    frame.loc[:20, "visitas"] = ""  # missing numbers
    path = tmp_path_factory.mktemp("data") / "socios.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def trained(dataset, csv, tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    train.save(train.train(dataset, *dataset.load(csv), repeats=1), folder)
    return folder


@pytest.fixture
def client(trained, monkeypatch):
    monkeypatch.setenv("API_KEYS", "old-key, new-key")
    with TestClient(create_app(trained), headers={"X-API-Key": "new-key"}) as client:
        yield client


def test_decisions_for_another_company(client):
    risky, loyal = client.post("/predict", json={"customers": [RISKY, LOYAL]}).json()
    assert risky["churn_probability"] > loyal["churn_probability"]
    assert (risky["make_offer"], loyal["make_offer"]) == (True, False)
    assert loyal["reasons"][0]["field"] == "visitas"


def test_costs_can_change_per_request(client):
    costs = {"offer_cost": 1000, "customer_value": 100, "save_rate": 0.2}
    body = {"customers": [RISKY], "economics": costs}
    assert client.post("/predict", json=body).json()[0]["make_offer"] is False


def test_missing_values_are_accepted(client):
    body = {"customers": [{**RISKY, "visitas": None, "ciudad": ""}]}
    assert client.post("/predict", json=body).status_code == 200


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"plan": "semanal"}, "plan='semanal' was not in the training data"),
        ({"visitas": "many"}, "visitas must be a number"),
        ({"visitas": "inf"}, "finite"),
        ({"plan": None}, "was not in the training data"),
    ],
)
def test_bad_values_are_explained(client, change, message):
    response = client.post("/predict", json={"customers": [RISKY, {**RISKY, **change}]})
    assert response.status_code == 422
    assert "customer 2" in response.json()["detail"]
    assert message in response.json()["detail"]


def test_missing_field_is_named(client):
    response = client.post("/predict", json={"customers": [{"visitas": 1}]})
    assert "cuota, plan, ciudad" in response.json()["detail"]


def test_api_key(client):
    body = {"customers": [RISKY]}
    assert client.post("/predict", json=body, headers={"X-API-Key": "old-key"}).status_code == 200
    assert client.post("/predict", json=body, headers={"X-API-Key": "bad"}).status_code == 401
    assert client.get("/model", headers={"X-API-Key": ""}).status_code == 401
    assert client.get("/health", headers={"X-API-Key": ""}).status_code == 200


def test_metrics_and_logs_hold_no_customer_data(client):
    lines = []
    handler = logging.Handler()
    logger = logging.getLogger("service")
    handler.emit = lambda record: lines.append(logger.handlers[0].format(record))
    logger.addHandler(handler)
    response = client.post("/predict", json={"customers": [RISKY]}, headers={"X-Request-ID": "a1"})
    client.get("/nothing/123")
    logger.removeHandler(handler)
    assert response.headers["X-Request-ID"] == "a1"
    entry = json.loads(lines[0])
    assert (entry["path"], entry["status"], entry["request_id"]) == ("/predict", 200, "a1")
    assert "Sabadell" not in "".join(lines)
    metrics = client.get("/metrics").text
    assert 'path="/predict",status="200"' in metrics
    assert 'path="unmatched",status="404"' in metrics
    assert "churn_probability_count 1.0" in metrics


def test_explanation_adds_up_exactly(trained):
    predictor = Predictor(trained)
    frame = predictor.schema.to_frame([RISKY, LOYAL])
    model, explainer = predictor.model, predictor.explainer
    average = model["clf"].intercept_[0] + explainer.mean @ model["clf"].coef_[0]
    np.testing.assert_allclose(
        explainer.contributions(frame).sum(axis=1) + average, model.decision_function(frame)
    )


def test_threshold_is_the_break_even_point():
    economics = Economics(offer_cost=20, customer_value=500, save_rate=0.2)
    assert economics.threshold == 0.2
    assert economics.expected_profit(0.2) == pytest.approx(0)


def test_calibration_error():
    churned = np.array([0, 1] * 50)
    assert calibration_error(np.full(100, 0.5), churned) == pytest.approx(0, abs=0.01)
    assert calibration_error(np.full(100, 0.9), churned) == pytest.approx(0.4, abs=0.01)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"numeric": ["nope"]}, "missing columns: nope"),
        ({"positive": "BAJA"}, "values found: "),
        ({"numeric": ["plan"], "categorical": ["ciudad"]}, "has no numbers"),
    ],
)
def test_wrong_description_is_explained(csv, change, message):
    with pytest.raises(DataError, match=message):
        Dataset.model_validate({**GYM, **change}).load(csv)


def test_column_cannot_be_used_twice():
    with pytest.raises(ValueError, match="more than once: estado"):
        Dataset.model_validate({**GYM, "numeric": ["estado"]})


def test_command_line_with_own_data(csv, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    Path("gym.yaml").write_text(json.dumps(GYM), encoding="utf-8")  # JSON is valid YAML

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["churn", *map(str, args)])
        return cli.main()

    assert run("train", "--dataset", "gym.yaml", "--csv", csv) == 0
    assert run("score", csv, "out.csv") == 0
    profit = pd.read_csv("out.csv")["expected_profit"]
    assert profit.is_monotonic_decreasing
    assert run("score", "absent.csv", "out.csv") == 1
    assert "error:" in capsys.readouterr().err


def test_example_description_is_valid():
    path = Path(__file__).parents[1] / "examples" / "telco.yaml"
    assert Dataset.read(path).economics.threshold == 0.2


def test_app_does_not_start_without_a_model(tmp_path):
    with pytest.raises(FileNotFoundError), TestClient(create_app(tmp_path)):
        pass

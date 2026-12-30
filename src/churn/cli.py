"""Command line: train and evaluate, score a file, or serve the API."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import uvicorn
from pydantic import ValidationError

from . import data, train
from .predict import Predictor


def main() -> int:
    parser = argparse.ArgumentParser(prog="churn")
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train", help="train, evaluate and save")
    fit.add_argument(
        "--dataset",
        type=Path,
        default=Path("examples/telco.yaml"),
        help="file that describes the columns",
    )
    fit.add_argument("--csv", type=Path, help="your customers. By default, the public example")
    fit.add_argument("--report", type=Path, help="write the evaluation here, in Markdown")
    fit.add_argument("--min-auc", type=float, default=0.0)
    fit.add_argument("--max-calibration-error", type=float, default=1.0)
    score = sub.add_parser("score", help="rank the customers of a CSV file by expected profit")
    score.add_argument("input", type=Path)
    score.add_argument("output", type=Path)
    for command in (fit, score):
        command.add_argument("--models", type=Path, default=Path("models"))
    serve = sub.add_parser("serve", help="run the API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "serve":
        uvicorn.run(
            "churn.api:create_app", factory=True, host=args.host, port=args.port, access_log=False
        )
        return 0
    try:
        return _train(args) if args.command == "train" else _score(args)
    except (data.DataError, ValidationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _train(args: argparse.Namespace) -> int:
    dataset = data.Dataset.read(args.dataset)
    result = train.train(dataset, *dataset.load(args.csv or data.download(Path("data"))))
    train.save(result, args.models)
    text = train.report(result["info"])
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    test = result["info"]["test"]
    if test["roc_auc"] < args.min_auc or test["calibration_error"] > args.max_calibration_error:
        print("GATE FAILED: the model is worse than the limits allow", file=sys.stderr)
        return 1
    return 0


def _score(args: argparse.Namespace) -> int:
    predictor = Predictor(args.models)
    frame = data.read_csv(args.input)
    if frame.empty:
        raise data.DataError("the file has no customers")
    customers: list[Any] = frame.to_dict("records")
    decisions = predictor.decide(customers, predictor.economics)
    frame["churn_probability"] = [round(d.churn_probability, 4) for d in decisions]
    frame["expected_profit"] = [d.expected_profit for d in decisions]
    frame["make_offer"] = [d.make_offer for d in decisions]
    frame["reasons"] = ["; ".join(f"{r.field}={r.value}" for r in d.reasons) for d in decisions]
    frame.sort_values("expected_profit", ascending=False).to_csv(args.output, index=False)
    print(f"{len(frame)} customers, {frame['make_offer'].sum()} worth an offer: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

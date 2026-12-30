# Churn

[![CI](https://github.com/sergidose/ml-churn-api/actions/workflows/ci.yml/badge.svg)](https://github.com/sergidose/ml-churn-api/actions/workflows/ci.yml)

Predicts which customers are about to leave, and **which ones are worth an offer**. It works with any company's customers: describe your CSV in a small file, without changing code.

On 1,409 customers it had not seen, with example costs:

| Strategy | Customers contacted | Profit |
|---|---|---|
| Offer to everybody | 100% | 9,220 EUR |
| Offer if probability ≥ 0.5, the usual default | 22.8% | 13,780 EUR |
| **Offer if it pays** | **47.8%** | **18,340 EUR** |

Same model in the last two rows. The difference is only the decision.

## Try it

```bash
docker compose up --build        # trains with public data, then serves on port 8000
curl localhost:8000/predict -H "Content-Type: application/json" -d @examples/request.json
```

```json
[{"churn_probability": 0.737, "make_offer": true, "expected_profit": 53.68,
  "reasons": [{"field": "tenure", "value": 2.0, "effect": 0.987}]}]
```

The reply above is shortened: it gives the three strongest reasons. The interactive documentation is at http://localhost:8000/docs.

## Use it with your company's data

1. Copy [`examples/telco.yaml`](examples/telco.yaml) and write your column names and costs.
2. Train and read the report. It tells you if the data is enough and how good the model is.
3. Score your customers, from the command line or through the API.

```bash
uv sync
uv run churn train --dataset my-company.yaml --csv customers.csv --report report.md
uv run churn score customers-today.csv ranked.csv
uv run churn serve
```

If a column is missing, a number is not a number or a category is new, the error says which one and where. Empty cells are allowed.

## Put it in production

Build an image with your model inside, so every copy answers the same and going back means deploying the previous tag:

```dockerfile
FROM churn:base
COPY models ./models
```

```bash
docker build -t churn:base .
docker build -t registry.example.com/churn:1 -f company.Dockerfile .
```

[`deploy/kubernetes.yaml`](deploy/kubernetes.yaml) runs two copies without root, with a read-only disk and health checks.

| Variable | Use |
|---|---|
| `API_KEYS` | Keys accepted in `X-API-Key`, split by commas. Without it, the API is open |
| `MODEL_DIR` | Folder with the model. Default: `models` |
| `LOG_LEVEL` | Default: `INFO` |

`/metrics` has Prometheus metrics, including the predicted probabilities: if they drift away from the training average, train again. Keep `/metrics` inside your network. Logs are JSON with a request id, and never include customer data.

## Design decisions

- **Probabilities you can multiply by money.** The first version balanced the classes, a common recipe, and predicted 41.6% average churn when the real figure was 26.5%. It now predicts 26.8%.
- **The threshold is maths, not tuning.** An offer pays when `probability × save rate × customer value` is above its cost.
- **The simpler model wins.** Boosted trees score 0.847 ROC AUC and logistic regression 0.844, with ± 0.010 of noise. The simpler one can explain each prediction exactly.
- **Some data is left out on purpose.** Gender and age do not decide who gets an offer. Leaving them out, together with a redundant total, costs 0.001 ROC AUC.

The full evaluation is in [`reports/evaluation.md`](reports/evaluation.md).

## Limits

- The costs in the example are assumptions, and the profit depends on them. Measure your real save rate with a test on a random group.
- Reasons describe the model, not causes. A short tenure does not make people leave.
- The example is a public sample dataset from IBM, one snapshot in time. With real data, train on past months and test on later ones.
- If other columns are related to gender or age, leaving those two out does not guarantee equal treatment. Check the results by group.

## Development

```bash
uv sync --all-extras && uv run pytest && uv run ruff check . && uv run mypy
```

MIT license. The example dataset is Telco Customer Churn, by IBM, Apache 2.0. It is downloaded from a fixed version, not included.

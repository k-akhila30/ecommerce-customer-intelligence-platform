# E-commerce Customer Intelligence Platform

**Which customers are at risk of churn, what revenue is at stake, and what
should retention teams do next?**

An end-to-end data analytics + ML project: DuckDB SQL and Polars analytics
(RFM segmentation, cohort retention, revenue concentration), leakage-safe
temporal churn modelling (logistic-regression baseline vs LightGBM), a
Streamlit dashboard for retention teams, and a FastAPI scoring service —
packaged with tests, CI, and Docker.

![Monthly revenue](reports/figures/monthly_revenue.svg)

## Headline findings (measured on the data below)

- **£17.07M revenue** across **36,604 orders** and **5,852 identified
  customers** (1 Dec 2009 – 9 Dec 2011, 41 countries); average order value
  **£466.31** and a **72.4% repeat-buyer rate** — this is a wholesale-heavy
  gift retailer, so baskets are large.
- Revenue is highly concentrated: the **top 10% of customers drive 63.9%
  of revenue**. Retention effort should be allocated by value at risk, not
  spread evenly.
- **Champions** (recent + frequent, 1,420 customers) account for **71.5% of
  historical revenue** at the Sep 2011 snapshot and churned at only
  **23.8%** over the next 90 days, versus **68.8%** for the smaller
  **At Risk** segment (£1.09M historical revenue) — the highest-leverage
  save target.
- Cohort retention is flat rather than decaying: about **23%** of a cohort
  is active 1 month after first purchase and about **22%** at month 12,
  consistent with seasonal/wholesale reordering rather than steady attrition.
- Revenue peaks in **November** in both years (£1.16M in Nov 2010,
  £1.14M in Nov 2011), so retention campaigns should land before Q4.

![Cohort retention](reports/figures/cohort_retention.svg)

## Churn model results

Temporal, leakage-safe design: features as of a snapshot date, label =
no purchase in the following 90 days. Train snapshot **2011-03-31**
(4,691 customers, 64.8% churn), test snapshot **2011-09-09**
(5,256 customers, 56.5% churn). Thresholds were chosen on the train
snapshot (max F1) and applied unchanged to the test snapshot.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression (baseline) | 0.793 | 0.811 | 0.669 | 0.927 | 0.778 | 0.183 |
| **LightGBM (regularised)** | **0.798** | **0.819** | **0.675** | **0.930** | **0.782** | 0.193 |

Top churn drivers: mean gap between purchase days, recency, distinct
products bought, revenue per tenure day, and average unit price — i.e.
*how overdue a customer is relative to their own rhythm* matters more than
raw spend. Probabilities rank customers well but over-estimate absolute
churn on the later snapshot (base rate fell from 64.8% to 56.5%), so
recalibrate before treating scores as literal probabilities; see
[`reports/model_card.md`](reports/model_card.md).

![Model curves](reports/figures/model_curves.svg)
![Feature importance](reports/figures/feature_importance.svg)

## Architecture

```
UCI Online Retail II (xlsx, downloaded, not committed)
        │
        ▼
Polars cleaning ──► DuckDB SQL analytics ──► data/processed/*.csv
        │                                        │
        ▼                                        ▼
Snapshot features (RFM + behaviour)      Streamlit dashboard
        │
        ├──► Logistic regression ──► models/churn_logistic.json
        └──► LightGBM ─────────────► models/churn_lightgbm.txt
                                             │
                                             ▼
                                      FastAPI /score
```

## Data

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository.
DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), licensed
**CC BY 4.0**. All transactions of a UK-based non-store online gift
retailer, 1 Dec 2009 – 9 Dec 2011 (1,067,371 invoice lines before
cleaning; 794,179 after requiring a customer id, dropping duplicates and
non-product stock codes). Raw data is downloaded by script and is **not**
committed; small processed aggregates are committed so the dashboard runs
out of the box. Details: [`reports/data_notes.md`](reports/data_notes.md).

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Rebuild everything from the source data (downloads ~44 MB from UCI)
python -m customer_intelligence.pipeline

# Dashboard (works from committed aggregates without the pipeline)
streamlit run app/streamlit_app.py

# API
uvicorn customer_intelligence.api:app --port 8000
curl -X POST localhost:8000/score -H 'Content-Type: application/json' -d '{
  "recency_days": 120, "frequency_invoices": 2, "monetary_total": 250,
  "tenure_days": 300, "mean_gap_days": 45, "recency_to_gap_ratio": 2.67
}'

# Tests
pytest -q
```

Docker:

```bash
docker build -t ecommerce-customer-intelligence .
docker run -p 8000:8000 ecommerce-customer-intelligence            # API
docker run -p 8501:8501 ecommerce-customer-intelligence \
  streamlit run app/streamlit_app.py --server.address 0.0.0.0     # dashboard
```

## Repository layout

```
src/customer_intelligence/  data, features, analytics (DuckDB), modeling, api, pipeline
app/streamlit_app.py        retention dashboard
data/processed/             committed aggregates (CSV) for the dashboard
models/                     logistic JSON + LightGBM text model (no pickles)
reports/                    metrics.json, model card, data notes, SVG figures
tests/                      pytest suite (features, leakage, API, scoring)
.github/workflows/ci.yml    install + compile + pytest on push/PR
```

## Limitations

- One retailer, 2009–2011, wholesale-heavy: patterns may not transfer to
  modern consumer e-commerce. December 2011 is a partial month.
- "Churn" here means no purchase within 90 days — a proxy, not account
  closure; seasonal buyers can look churned.
- Anonymous transactions (no customer id) are excluded from customer
  analytics, so customer revenue understates total store revenue.
- Revenue-at-risk in the dashboard is a prioritisation proxy
  (probability × historical spend), not a causal estimate of saved revenue.
- Scores need recalibration as base rates drift (see model card).

## Next steps

- Uplift modelling to target customers whose behaviour an offer can
  actually change, validated with a randomised retention experiment.
- Survival analysis (time-to-next-purchase) instead of a fixed 90-day label.
- Scheduled rescoring with drift monitoring on feature and score
  distributions, and a dbt-style tested SQL layer for the aggregates.

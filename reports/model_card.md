# Model card — 90-day churn risk

## Task

Rank existing customers by probability of making **no purchase in the
next 90 days**, so retention teams can prioritise outreach by value at
risk. This is a prioritisation model, not a causal model: a high score
does not prove an offer will save the customer.

## Training / evaluation design (leakage-safe, temporal)

- Features: behaviour on/before the snapshot only (recency, frequency,
  monetary, basket composition, purchase-gap rhythm, recent-window
  revenue, return rate, tenure-normalised rates).
- Label: no purchase in the 90 days after the snapshot.
- Train snapshot 2011-03-31: 4,691 customers, 64.8% churn.
- Test snapshot 2011-09-09: 5,256 customers, 56.5% churn
  (label window ends 2011-12-08, inside the data range).
- Decision threshold chosen on train (max F1), applied unchanged to test.

## Models and measured test results

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression (baseline) | 0.793 | 0.811 | 0.669 | 0.927 | 0.778 | 0.183 | 0.289 |
| LightGBM (regularised) | 0.798 | 0.819 | 0.675 | 0.930 | 0.782 | 0.193 | 0.483 |

LightGBM confusion matrix at its threshold: TP 2,762 · FP 1,333 ·
TN 954 · FN 207. The operating point deliberately favours recall —
missing a saveable high-value customer costs more than a wasted offer —
but a capacity-constrained team should re-threshold to its contact budget
(e.g. top-k by revenue-at-risk) rather than use the F1 threshold blindly.

A heavily regularised LightGBM (300 trees, 7 leaves, min-child 60)
generalised better across snapshots than a deeper default configuration
(ROC-AUC 0.770), which is itself a useful lesson: with ~5k customers,
variance control beats capacity.

## Calibration and drift

Ranking is good; absolute probabilities over-estimate churn on the test
snapshot in every decile (e.g. mean predicted 0.85 vs observed 0.73 in
the second-highest bin), because the churn base rate fell between
snapshots (64.8% → 56.5%). Recalibrate (Platt/isotonic on a recent
snapshot) before quoting probabilities to stakeholders, and monitor
base-rate drift in production.

## Error analysis

- False positives are concentrated among infrequent, seasonal buyers
  whose natural gap exceeds 90 days — the label cannot distinguish
  "gone" from "not due yet". The recency-to-gap-ratio feature mitigates
  but does not eliminate this.
- False negatives (207) are customers who looked active at the snapshot
  and then stopped — inherently hard without external signals.
- Top drivers: mean purchase gap, recency, distinct products,
  revenue per tenure day, average unit price.

## Artifacts

- `models/churn_lightgbm.txt` — LightGBM text model (used by the API
  when lightgbm is installed).
- `models/churn_logistic.json` — baseline coefficients/scaler as JSON
  (API fallback; no binary pickles anywhere).
- Full measured metrics: `reports/metrics.json`,
  `data/processed/model_metrics.csv`, `calibration.csv`,
  `feature_importance.csv`.

## Limitations / not for

- Not validated on modern consumer e-commerce; trained on one
  wholesale-heavy UK retailer, 2009–2011.
- Do not use scores to deny service or set individual prices; intended
  use is retention prioritisation with human review.
- No fairness audit was possible: the dataset carries no demographic
  attributes. Country is used only as a UK/non-UK flag.

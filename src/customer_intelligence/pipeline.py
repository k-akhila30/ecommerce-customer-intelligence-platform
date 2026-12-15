"""End-to-end pipeline: download -> clean -> analytics -> models -> outputs.

Outputs (all UTF-8, safe to commit):
  data/processed/*.csv      small aggregates for the dashboard
  models/churn_logistic.json, models/churn_lightgbm.txt
  reports/metrics.json, reports/figures/*.svg
Raw data stays in data/raw/ and is git-ignored.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from .analytics import (  # noqa: E402
    cohort_retention,
    headline_kpis,
    monthly_revenue,
    revenue_concentration,
)
from .data import clean_transactions, download_dataset, load_raw  # noqa: E402
from .features import build_customer_features, rfm_segments  # noqa: E402
from .modeling import save_logistic_json, train_and_evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"

TRAIN_SNAPSHOT = date(2011, 3, 31)
TEST_SNAPSHOT = date(2011, 9, 9)  # +90d label window ends 2011-12-08
HORIZON_DAYS = 90


def _save_fig(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, format="svg")
    plt.close(fig)


def _charts(monthly, cohorts, outcome) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(monthly["month"].to_list(), monthly["revenue"].to_list(),
            marker="o", linewidth=2)
    ax.set_title("Monthly revenue (GBP)")
    ax.set_ylabel("Revenue (£)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.3)
    _save_fig(fig, "monthly_revenue.svg")

    pivot = (
        cohorts.filter(pl.col("month_offset") <= 12)
        .pivot(on="month_offset", index="cohort_month", values="retention_rate")
        .sort("cohort_month")
    )
    matrix = pivot.drop("cohort_month").to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    im = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_xticklabels([str(i) for i in range(matrix.shape[1])])
    ax.set_yticks(range(len(pivot)))
    ax.set_yticklabels([str(d)[:7] for d in pivot["cohort_month"].to_list()],
                       fontsize=7)
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Cohort (first purchase month)")
    ax.set_title("Cohort retention rate")
    fig.colorbar(im, ax=ax, shrink=0.85)
    _save_fig(fig, "cohort_retention.svg")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    axes[0].plot(outcome["roc_curve"]["fpr"], outcome["roc_curve"]["tpr"])
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set_title("ROC curve (advanced model, test snapshot)")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].grid(alpha=0.3)
    axes[1].plot(outcome["pr_curve"]["recall"], outcome["pr_curve"]["precision"])
    axes[1].set_title("Precision-recall curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(alpha=0.3)
    _save_fig(fig, "model_curves.svg")

    top = outcome["feature_importance"][:10][::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh([t["feature"] for t in top], [t["importance"] for t in top])
    ax.set_title("Top churn drivers (feature importance share)")
    ax.grid(axis="x", alpha=0.3)
    _save_fig(fig, "feature_importance.svg")

    cal = outcome["calibration"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot([c["mean_predicted"] for c in cal],
            [c["observed_rate"] for c in cal], marker="o")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration (advanced model, test snapshot)")
    ax.grid(alpha=0.3)
    _save_fig(fig, "calibration.svg")


def run_pipeline() -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    raw = load_raw(download_dataset())
    tx = clean_transactions(raw)
    print(f"Clean transaction lines: {tx.height:,}")

    kpis = headline_kpis(tx)
    monthly = monthly_revenue(tx)
    cohorts = cohort_retention(tx)
    concentration = revenue_concentration(tx)

    train_df = build_customer_features(tx, TRAIN_SNAPSHOT, HORIZON_DAYS)
    test_df = build_customer_features(tx, TEST_SNAPSHOT, HORIZON_DAYS)
    outcome = train_and_evaluate(train_df, test_df)

    # RFM + scored sample at the test snapshot (ids hashed for the sample file).
    scored = rfm_segments(test_df).with_columns(
        pl.Series("churn_probability", outcome["test_probabilities"])
    ).with_columns(
        pl.when(pl.col("churn_probability") >= outcome["advanced_threshold"])
        .then(pl.lit("High"))
        .when(pl.col("churn_probability") >= 0.4)
        .then(pl.lit("Medium"))
        .otherwise(pl.lit("Low"))
        .alias("risk_band"),
        (pl.col("churn_probability") * pl.col("monetary_total"))
        .alias("revenue_at_risk_proxy"),
    )
    segment_summary = (
        scored.group_by("segment")
        .agg(
            pl.len().alias("customers"),
            pl.col("monetary_total").sum().round(2).alias("historical_revenue"),
            pl.col("churn_probability").mean().round(4).alias("avg_churn_probability"),
            pl.col("churned").mean().round(4).alias("observed_churn_rate"),
        )
        .sort("historical_revenue", descending=True)
    )
    sample = (
        scored.sort("revenue_at_risk_proxy", descending=True)
        .head(500)
        .with_columns(
            pl.col("customer_id").map_elements(
                lambda v: hashlib.sha256(str(v).encode()).hexdigest()[:12],
                return_dtype=pl.Utf8,
            ).alias("customer_ref")
        )
        .select(
            "customer_ref", "segment", "risk_band",
            pl.col("churn_probability").round(4),
            "recency_days", "frequency_invoices",
            pl.col("monetary_total").round(2),
            pl.col("revenue_at_risk_proxy").round(2),
            "churned",
        )
    )

    pl.DataFrame([kpis]).write_csv(PROCESSED / "kpis.csv")
    monthly.write_csv(PROCESSED / "monthly_revenue.csv")
    cohorts.write_csv(PROCESSED / "cohort_retention.csv")
    concentration.write_csv(PROCESSED / "revenue_concentration.csv")
    segment_summary.write_csv(PROCESSED / "rfm_segments.csv")
    sample.write_csv(PROCESSED / "customer_scores_sample.csv")
    pl.DataFrame([r.as_dict() for r in outcome["results"]]).write_csv(
        PROCESSED / "model_metrics.csv"
    )
    pl.DataFrame(outcome["feature_importance"]).write_csv(
        PROCESSED / "feature_importance.csv"
    )
    pl.DataFrame(outcome["calibration"]).write_csv(
        PROCESSED / "calibration.csv"
    )

    save_logistic_json(outcome["baseline_model"], MODELS / "churn_logistic.json")
    advanced = outcome["advanced_model"]
    if hasattr(advanced, "booster_"):
        advanced.booster_.save_model(str(MODELS / "churn_lightgbm.txt"))

    _charts(monthly, cohorts, outcome)

    top_decile_share = float(
        concentration.filter(pl.col("decile") == 1)["revenue_share"][0]
    )
    metrics = {
        "dataset": "UCI Online Retail II (CC BY 4.0, DOI 10.24432/C5CG6D)",
        "kpis": kpis,
        "top_decile_revenue_share": round(top_decile_share, 4),
        "train_snapshot": str(TRAIN_SNAPSHOT),
        "test_snapshot": str(TEST_SNAPSHOT),
        "horizon_days": HORIZON_DAYS,
        "train_customers": outcome["train_customers"],
        "test_customers": outcome["test_customers"],
        "train_churn_rate": outcome["train_churn_rate"],
        "test_churn_rate": outcome["test_churn_rate"],
        "models": [r.as_dict() for r in outcome["results"]],
        "top_features": outcome["feature_importance"][:5],
        "segments": segment_summary.to_dicts(),
    }
    (ROOT / "reports" / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, default=str))
    return metrics


def main() -> None:
    run_pipeline()


if __name__ == "__main__":
    main()

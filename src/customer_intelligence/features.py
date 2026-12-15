"""Leakage-safe customer features at a snapshot date.

Features use only transactions on/before ``snapshot``. The churn label uses
only the following ``horizon_days`` window: a customer churns if they make
no purchase in that future window.
"""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl

from .data import purchases

FEATURE_COLUMNS = [
    "recency_days",
    "frequency_invoices",
    "monetary_total",
    "avg_basket_value",
    "avg_items_per_invoice",
    "total_quantity",
    "distinct_products",
    "distinct_countries",
    "tenure_days",
    "mean_gap_days",
    "revenue_last_30d",
    "revenue_last_90d",
    "revenue_last_180d",
    "invoices_last_90d",
    "revenue_share_last_90d",
    "return_rate",
    "avg_unit_price",
    "weekend_share",
    "is_uk",
    "is_repeat_buyer",
    "recency_to_gap_ratio",
    "orders_per_year",
    "revenue_per_tenure_day",
]


def _window_revenue(df: pl.DataFrame, snapshot: date, days: int) -> pl.DataFrame:
    start = snapshot - timedelta(days=days)
    return (
        df.filter(
            (pl.col("invoice_date").dt.date() > start)
            & (pl.col("invoice_date").dt.date() <= snapshot)
        )
        .group_by("customer_id")
        .agg(
            pl.col("line_revenue").sum().alias(f"revenue_last_{days}d"),
            pl.col("invoice").n_unique().alias(f"invoices_last_{days}d"),
        )
    )


def build_customer_features(
    transactions: pl.DataFrame,
    snapshot: date,
    horizon_days: int = 90,
    with_label: bool = True,
) -> pl.DataFrame:
    """One row per customer active on/before ``snapshot``."""
    buys = purchases(transactions)
    history = buys.filter(pl.col("invoice_date").dt.date() <= snapshot)
    if history.is_empty():
        raise ValueError(f"No purchase history on/before {snapshot}")

    base = history.group_by("customer_id").agg(
        (pl.lit(snapshot) - pl.col("invoice_date").dt.date().max())
        .dt.total_days()
        .alias("recency_days"),
        pl.col("invoice").n_unique().alias("frequency_invoices"),
        pl.col("line_revenue").sum().alias("monetary_total"),
        pl.col("quantity").sum().alias("total_quantity"),
        pl.col("stock_code").n_unique().alias("distinct_products"),
        pl.col("country").n_unique().alias("distinct_countries"),
        (pl.lit(snapshot) - pl.col("invoice_date").dt.date().min())
        .dt.total_days()
        .alias("tenure_days"),
        pl.col("price").mean().alias("avg_unit_price"),
        (pl.col("invoice_date").dt.weekday() >= 6)
        .mean()
        .alias("weekend_share"),
        (pl.col("country").first() == "United Kingdom")
        .cast(pl.Int64)
        .alias("is_uk"),
    ).with_columns(
        (pl.col("monetary_total") / pl.col("frequency_invoices")).alias(
            "avg_basket_value"
        ),
        (pl.col("total_quantity") / pl.col("frequency_invoices")).alias(
            "avg_items_per_invoice"
        ),
        (pl.col("frequency_invoices") > 1).cast(pl.Int64).alias(
            "is_repeat_buyer"
        ),
    )

    # Mean gap between distinct purchase days.
    gaps = (
        history.select("customer_id", pl.col("invoice_date").dt.date().alias("d"))
        .unique()
        .sort(["customer_id", "d"])
        .with_columns(pl.col("d").diff().over("customer_id").dt.total_days().alias("gap"))
        .group_by("customer_id")
        .agg(pl.col("gap").mean().alias("mean_gap_days"))
    )
    out = base.join(gaps, on="customer_id", how="left")

    for days in (30, 90, 180):
        win = _window_revenue(history, snapshot, days).select(
            "customer_id", f"revenue_last_{days}d"
            if days != 90
            else pl.col("revenue_last_90d"),
            *([pl.col("invoices_last_90d")] if days == 90 else []),
        )
        out = out.join(win, on="customer_id", how="left")

    # Return behaviour: cancelled lines / all lines in history window.
    all_hist = transactions.filter(pl.col("invoice_date").dt.date() <= snapshot)
    returns = all_hist.group_by("customer_id").agg(
        pl.col("is_cancelled").mean().alias("return_rate")
    )
    out = out.join(returns, on="customer_id", how="left")

    out = out.with_columns(
        pl.col("revenue_last_30d").fill_null(0.0),
        pl.col("revenue_last_90d").fill_null(0.0),
        pl.col("revenue_last_180d").fill_null(0.0),
        pl.col("invoices_last_90d").fill_null(0),
        pl.col("return_rate").fill_null(0.0),
        pl.col("mean_gap_days").fill_null(pl.col("tenure_days").cast(pl.Float64)),
    ).with_columns(
        (pl.col("revenue_last_90d") / pl.col("monetary_total").clip(1e-9))
        .alias("revenue_share_last_90d"),
        (pl.col("recency_days") / pl.col("mean_gap_days").clip(1.0))
        .alias("recency_to_gap_ratio"),
        (pl.col("frequency_invoices") / pl.col("tenure_days").clip(1) * 365)
        .alias("orders_per_year"),
        (pl.col("monetary_total") / pl.col("tenure_days").clip(1))
        .alias("revenue_per_tenure_day"),
    )

    if with_label:
        future_end = snapshot + timedelta(days=horizon_days)
        future_buyers = (
            buys.filter(
                (pl.col("invoice_date").dt.date() > snapshot)
                & (pl.col("invoice_date").dt.date() <= future_end)
            )
            .select("customer_id")
            .unique()
            .with_columns(pl.lit(0).alias("churned"))
        )
        out = (
            out.join(future_buyers, on="customer_id", how="left")
            .with_columns(pl.col("churned").fill_null(1).cast(pl.Int64))
        )

    return out.sort("customer_id")


def rfm_segments(customers: pl.DataFrame) -> pl.DataFrame:
    """Assign RFM quintile scores and a named segment per customer.

    Expects recency_days, frequency_invoices, monetary_total columns
    (e.g. from build_customer_features at the latest snapshot).
    Lower recency is better, so its score is inverted.
    """

    def quintile(col: str, invert: bool = False) -> pl.Expr:
        rank = pl.col(col).rank("average") / pl.len()
        score = (rank * 5).ceil().clip(1, 5).cast(pl.Int64)
        return (6 - score) if invert else score

    out = customers.with_columns(
        quintile("recency_days", invert=True).alias("r_score"),
        quintile("frequency_invoices").alias("f_score"),
        quintile("monetary_total").alias("m_score"),
    ).with_columns(
        (pl.col("r_score") + pl.col("f_score") + pl.col("m_score")).alias(
            "rfm_total"
        )
    )
    out = out.with_columns(
        pl.when((pl.col("r_score") >= 4) & (pl.col("f_score") >= 4))
        .then(pl.lit("Champions"))
        .when((pl.col("r_score") >= 3) & (pl.col("f_score") >= 3))
        .then(pl.lit("Loyal"))
        .when((pl.col("r_score") >= 4) & (pl.col("f_score") <= 2))
        .then(pl.lit("New / Promising"))
        .when((pl.col("r_score") <= 2) & (pl.col("f_score") >= 3))
        .then(pl.lit("At Risk"))
        .when(pl.col("r_score") == 1)
        .then(pl.lit("Hibernating"))
        .otherwise(pl.lit("Needs Attention"))
        .alias("segment")
    )
    return out

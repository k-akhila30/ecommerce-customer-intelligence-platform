"""DuckDB SQL analytics over cleaned purchase lines."""

from __future__ import annotations

import duckdb
import polars as pl

from .data import purchases


def _con(buys: pl.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.register("buys", buys.to_arrow())
    return con


def _query(con, sql: str) -> pl.DataFrame:
    result = con.execute(sql)
    # DuckDB renamed this across versions (fetch_arrow_table -> to_arrow_table).
    table = (
        result.fetch_arrow_table()
        if hasattr(result, "fetch_arrow_table")
        else result.to_arrow_table()
    )
    return pl.from_arrow(table)


def monthly_revenue(transactions: pl.DataFrame) -> pl.DataFrame:
    con = _con(purchases(transactions))
    return _query(
        con,
        """
        SELECT date_trunc('month', invoice_date)::DATE AS month,
               round(sum(line_revenue), 2) AS revenue,
               count(DISTINCT invoice) AS orders,
               count(DISTINCT customer_id) AS active_customers,
               round(sum(line_revenue) / count(DISTINCT invoice), 2) AS avg_order_value
        FROM buys
        GROUP BY 1 ORDER BY 1
        """
    )


def cohort_retention(transactions: pl.DataFrame, max_offset: int = 12) -> pl.DataFrame:
    """Share of each first-purchase-month cohort active k months later."""
    con = _con(purchases(transactions))
    return _query(
        con,
        f"""
        WITH firsts AS (
            SELECT customer_id,
                   date_trunc('month', min(invoice_date))::DATE AS cohort_month
            FROM buys GROUP BY 1
        ),
        activity AS (
            SELECT DISTINCT b.customer_id, f.cohort_month,
                   date_diff('month', f.cohort_month,
                             date_trunc('month', b.invoice_date)::DATE) AS month_offset
            FROM buys b JOIN firsts f USING (customer_id)
        ),
        sizes AS (SELECT cohort_month, count(*) AS cohort_size FROM firsts GROUP BY 1)
        SELECT a.cohort_month, a.month_offset,
               count(DISTINCT a.customer_id) AS active_customers,
               s.cohort_size,
               round(count(DISTINCT a.customer_id)::DOUBLE / s.cohort_size, 4)
                   AS retention_rate
        FROM activity a JOIN sizes s USING (cohort_month)
        WHERE a.month_offset BETWEEN 0 AND {int(max_offset)}
        GROUP BY 1, 2, s.cohort_size
        ORDER BY 1, 2
        """
    )


def revenue_concentration(transactions: pl.DataFrame) -> pl.DataFrame:
    """Cumulative revenue share by customer decile (top decile first)."""
    con = _con(purchases(transactions))
    return _query(
        con,
        """
        WITH per_customer AS (
            SELECT customer_id, sum(line_revenue) AS revenue
            FROM buys GROUP BY 1
        ),
        ranked AS (
            SELECT revenue,
                   ntile(10) OVER (ORDER BY revenue DESC) AS decile
            FROM per_customer
        )
        SELECT decile,
               count(*) AS customers,
               round(sum(revenue), 2) AS revenue,
               round(sum(revenue) / sum(sum(revenue)) OVER (), 4) AS revenue_share,
               round(sum(sum(revenue)) OVER (ORDER BY decile)
                     / sum(sum(revenue)) OVER (), 4) AS cumulative_share
        FROM ranked GROUP BY 1 ORDER BY 1
        """
    )


def headline_kpis(transactions: pl.DataFrame) -> dict:
    buys = purchases(transactions)
    con = _con(buys)
    row = con.execute(
        """
        SELECT count(*) AS lines,
               count(DISTINCT invoice) AS orders,
               count(DISTINCT customer_id) AS customers,
               round(sum(line_revenue), 2) AS revenue,
               min(invoice_date)::DATE AS first_date,
               max(invoice_date)::DATE AS last_date,
               count(DISTINCT country) AS countries
        FROM buys
        """
    ).fetchone()
    repeat = con.execute(
        """
        SELECT avg(CASE WHEN n > 1 THEN 1.0 ELSE 0.0 END)
        FROM (SELECT customer_id, count(DISTINCT invoice) AS n
              FROM buys GROUP BY 1)
        """
    ).fetchone()[0]
    keys = ["purchase_lines", "orders", "customers", "revenue_gbp",
            "first_date", "last_date", "countries"]
    kpis = dict(zip(keys, row))
    kpis["first_date"] = str(kpis["first_date"])
    kpis["last_date"] = str(kpis["last_date"])
    kpis["repeat_buyer_rate"] = round(float(repeat), 4)
    kpis["avg_order_value_gbp"] = round(kpis["revenue_gbp"] / kpis["orders"], 2)
    return kpis

from datetime import date, datetime

import polars as pl

from customer_intelligence.data import clean_transactions
from customer_intelligence.features import build_customer_features, rfm_segments


def _raw() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "invoice": ["1", "2", "3", "C4", "5", "6"],
            "stock_code": ["SKU1", "SKU2", "SKU1", "SKU1", "POST", "SKU1"],
            "description": ["x"] * 6,
            "quantity": [2, 1, 3, -1, 1, 1],
            "invoice_date": [
                datetime(2011, 1, 1), datetime(2011, 2, 1),
                datetime(2011, 3, 1), datetime(2011, 3, 2),
                datetime(2011, 3, 3), datetime(2011, 5, 1),
            ],
            "price": [10.0, 20.0, 10.0, 10.0, 5.0, 10.0],
            "customer_id": [1.0, 1.0, 1.0, 1.0, 1.0, 2.0],
            "country": ["United Kingdom"] * 6,
        }
    )


def test_clean_drops_special_codes_and_flags_cancellations():
    tx = clean_transactions(_raw())
    assert "POST" not in tx["stock_code"].to_list()
    assert tx.filter(pl.col("is_cancelled")).height == 1


def test_features_are_leakage_safe_and_label_uses_future_window():
    tx = clean_transactions(_raw())
    feats = build_customer_features(tx, date(2011, 3, 31), horizon_days=90)
    cust1 = feats.filter(pl.col("customer_id") == 1).row(0, named=True)
    # History only: 2*10 + 1*20 + 3*10 = 70; the May row is customer 2.
    assert cust1["monetary_total"] == 70.0
    assert cust1["frequency_invoices"] == 3
    # No purchase in Apr-Jun 2011 -> churned.
    assert cust1["churned"] == 1
    # Customer 2 first buys after the snapshot, so is not scored.
    assert feats.height == 1


def test_rfm_segments_assigns_known_labels():
    tx = clean_transactions(_raw())
    feats = build_customer_features(tx, date(2011, 5, 31), with_label=False)
    seg = rfm_segments(feats)
    assert set(seg["segment"].to_list()) <= {
        "Champions", "Loyal", "New / Promising", "At Risk",
        "Hibernating", "Needs Attention",
    }
    assert seg["rfm_total"].min() >= 3

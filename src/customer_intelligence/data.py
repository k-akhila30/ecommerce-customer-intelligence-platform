"""Download and clean the UCI Online Retail II dataset.

Dataset: Chen, D. (2012). Online Retail II. UCI Machine Learning Repository.
DOI: 10.24432/C5CG6D. License: CC BY 4.0.
Raw data is downloaded locally and never committed to this repository.
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import polars as pl

DATA_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "online_retail_ii.zip"
XLSX_NAME = "online_retail_II.xlsx"

# Non-product stock codes (postage, manual adjustments, bank charges, etc.)
SPECIAL_STOCK_CODES = {
    "POST", "DOT", "M", "m", "AMAZONFEE", "BANK CHARGES", "PADS",
    "D", "S", "CRUK", "ADJUST", "ADJUST2", "C2", "B",
}


def download_dataset(force: bool = False) -> Path:
    """Download the UCI zip (if needed) and return the extracted xlsx path."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    xlsx_path = RAW_DIR / XLSX_NAME
    if xlsx_path.exists() and not force:
        return xlsx_path
    if force or not ZIP_PATH.exists():
        print(f"Downloading {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH)  # noqa: S310 - fixed UCI URL
    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".xlsx")]
        if not names:
            raise RuntimeError(f"No .xlsx found in archive: {zf.namelist()}")
        zf.extract(names[0], RAW_DIR)
        extracted = RAW_DIR / names[0]
        if extracted != xlsx_path:
            extracted.rename(xlsx_path)
    return xlsx_path


def load_raw(xlsx_path: Path | None = None) -> pl.DataFrame:
    """Load both yearly sheets of Online Retail II into one frame."""
    path = xlsx_path or download_dataset()
    frames = []
    for sheet in ("Year 2009-2010", "Year 2010-2011"):
        frames.append(
            pl.read_excel(path, sheet_name=sheet, engine="calamine")
        )
    df = pl.concat(frames, how="vertical_relaxed")
    return df.rename(
        {
            "Invoice": "invoice",
            "StockCode": "stock_code",
            "Description": "description",
            "Quantity": "quantity",
            "InvoiceDate": "invoice_date",
            "Price": "price",
            "Customer ID": "customer_id",
            "Country": "country",
        }
    )


def clean_transactions(df: pl.DataFrame) -> pl.DataFrame:
    """Return analysis-ready transaction lines.

    Rules (documented in reports/data_notes.md):
    - keep rows with a customer id (anonymous lines cannot be attributed);
    - drop exact duplicate lines;
    - drop non-product stock codes (postage, fees, manual adjustments);
    - require price > 0; keep cancellations flagged via ``is_cancelled``
      (invoice ids starting with ``C`` / negative quantity) so return
      behaviour can be measured, but exclude them from revenue features
      downstream via the flag.
    """
    out = (
        df.with_columns(
            pl.col("invoice").cast(pl.Utf8),
            pl.col("stock_code").cast(pl.Utf8),
            pl.col("customer_id").cast(pl.Float64, strict=False),
            pl.col("invoice_date").cast(pl.Datetime),
            pl.col("quantity").cast(pl.Int64),
            pl.col("price").cast(pl.Float64),
        )
        .filter(pl.col("customer_id").is_not_null())
        .with_columns(pl.col("customer_id").cast(pl.Int64))
        .unique()
        .filter(~pl.col("stock_code").is_in(list(SPECIAL_STOCK_CODES)))
        .filter(pl.col("price") > 0)
        .with_columns(
            pl.col("invoice").str.starts_with("C").alias("is_cancelled"),
            (pl.col("quantity") * pl.col("price")).alias("line_revenue"),
        )
        .sort("invoice_date")
    )
    return out


def purchases(df: pl.DataFrame) -> pl.DataFrame:
    """Non-cancelled, positive-quantity purchase lines only."""
    return df.filter(~pl.col("is_cancelled") & (pl.col("quantity") > 0))

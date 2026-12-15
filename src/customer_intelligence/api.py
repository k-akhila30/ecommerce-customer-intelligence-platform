"""FastAPI churn-scoring service.

Scores with the JSON logistic model by default (no binary pickle needed);
if a LightGBM text model is present and lightgbm is installed, it is used
instead and named in the response.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .features import FEATURE_COLUMNS
from .modeling import score_with_logistic_json

ROOT = Path(__file__).resolve().parents[2]
LOGISTIC_PATH = ROOT / "models" / "churn_logistic.json"
LIGHTGBM_PATH = ROOT / "models" / "churn_lightgbm.txt"
LOG_FEATURES = {
    "monetary_total", "avg_basket_value", "total_quantity",
    "revenue_last_30d", "revenue_last_90d", "revenue_last_180d",
}

app = FastAPI(
    title="E-commerce Customer Intelligence API",
    description="Churn-risk scoring for retention teams.",
    version="0.1.0",
)

_logistic = None
_booster = None


def _load_models():
    global _logistic, _booster
    if _logistic is None and LOGISTIC_PATH.exists():
        _logistic = json.loads(LOGISTIC_PATH.read_text(encoding="utf-8"))
    if _booster is None and LIGHTGBM_PATH.exists():
        try:
            import lightgbm as lgb

            _booster = lgb.Booster(model_file=str(LIGHTGBM_PATH))
        except Exception:
            _booster = False
    return _logistic, _booster or None


class CustomerFeatures(BaseModel):
    recency_days: float = Field(ge=0)
    frequency_invoices: float = Field(ge=0)
    monetary_total: float = Field(ge=0)
    avg_basket_value: float = Field(default=0, ge=0)
    avg_items_per_invoice: float = Field(default=0, ge=0)
    total_quantity: float = Field(default=0, ge=0)
    distinct_products: float = Field(default=0, ge=0)
    distinct_countries: float = Field(default=1, ge=0)
    tenure_days: float = Field(default=0, ge=0)
    mean_gap_days: float = Field(default=0, ge=0)
    revenue_last_30d: float = Field(default=0, ge=0)
    revenue_last_90d: float = Field(default=0, ge=0)
    revenue_last_180d: float = Field(default=0, ge=0)
    invoices_last_90d: float = Field(default=0, ge=0)
    revenue_share_last_90d: float = Field(default=0, ge=0, le=1)
    return_rate: float = Field(default=0, ge=0, le=1)
    avg_unit_price: float = Field(default=0, ge=0)
    weekend_share: float = Field(default=0, ge=0, le=1)
    is_uk: int = Field(default=1, ge=0, le=1)
    is_repeat_buyer: int = Field(default=0, ge=0, le=1)
    recency_to_gap_ratio: float = Field(default=0, ge=0)
    orders_per_year: float = Field(default=0, ge=0)
    revenue_per_tenure_day: float = Field(default=0, ge=0)


class ScoreResponse(BaseModel):
    churn_probability: float
    risk_band: str
    model: str
    recommended_action: str


def _band(p: float) -> tuple[str, str]:
    if p >= 0.65:
        return "High", "Personal outreach + targeted retention offer this week"
    if p >= 0.4:
        return "Medium", "Include in next lifecycle campaign; monitor recency"
    return "Low", "No intervention; keep in standard lifecycle marketing"


@app.get("/health")
def health() -> dict:
    logistic, booster = _load_models()
    return {
        "status": "ok",
        "logistic_model_loaded": logistic is not None,
        "lightgbm_model_loaded": booster is not None,
    }


@app.post("/score", response_model=ScoreResponse)
def score(features: CustomerFeatures) -> ScoreResponse:
    logistic, booster = _load_models()
    values = features.model_dump()
    if booster is not None:
        x = np.array([[float(values.get(f, 0.0)) for f in FEATURE_COLUMNS]])
        for i, name in enumerate(FEATURE_COLUMNS):
            if name in LOG_FEATURES:
                x[0, i] = np.log1p(max(x[0, i], 0.0))
        p = float(booster.predict(x)[0])
        model_name = "lightgbm"
    elif logistic is not None:
        p = score_with_logistic_json(logistic, values)
        model_name = "logistic_regression_json"
    else:
        raise RuntimeError(
            "No trained model found. Run the pipeline first: "
            "python -m customer_intelligence.pipeline"
        )
    band, action = _band(p)
    return ScoreResponse(
        churn_probability=round(p, 4), risk_band=band,
        model=model_name, recommended_action=action,
    )

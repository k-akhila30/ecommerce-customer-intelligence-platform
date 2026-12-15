import json

from fastapi.testclient import TestClient

from customer_intelligence import api
from customer_intelligence.features import FEATURE_COLUMNS
from customer_intelligence.modeling import score_with_logistic_json


def _payload() -> dict:
    return {
        "features": FEATURE_COLUMNS,
        "log_transform_features": ["monetary_total"],
        "scaler_mean": [0.0] * len(FEATURE_COLUMNS),
        "scaler_scale": [1.0] * len(FEATURE_COLUMNS),
        "coefficients": [0.01] * len(FEATURE_COLUMNS),
        "intercept": -1.0,
    }


def test_logistic_json_scoring_is_a_probability():
    p = score_with_logistic_json(
        _payload(), {"recency_days": 30, "monetary_total": 500}
    )
    assert 0.0 < p < 1.0


def test_health_and_score_endpoints(tmp_path, monkeypatch):
    model_path = tmp_path / "churn_logistic.json"
    model_path.write_text(json.dumps(_payload()), encoding="utf-8")
    monkeypatch.setattr(api, "LOGISTIC_PATH", model_path)
    monkeypatch.setattr(api, "LIGHTGBM_PATH", tmp_path / "missing.txt")
    monkeypatch.setattr(api, "_logistic", None)
    monkeypatch.setattr(api, "_booster", None)

    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    resp = client.post(
        "/score",
        json={
            "recency_days": 120,
            "frequency_invoices": 2,
            "monetary_total": 250.0,
            "tenure_days": 300,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_band"] in {"High", "Medium", "Low"}
    assert body["recommended_action"]

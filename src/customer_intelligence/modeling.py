"""Churn models: logistic-regression baseline vs LightGBM.

Temporal design: train on customers as of an earlier snapshot, test on a
later snapshot. Features never use data after their snapshot; labels use
only the following 90 days. See reports/model_card.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS


@dataclass
class ModelResult:
    name: str
    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    brier: float
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}


def _xy(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = df.select(FEATURE_COLUMNS).to_numpy().astype(float)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    # Log-transform heavy-tailed money/count features for both models.
    log_idx = [FEATURE_COLUMNS.index(c) for c in (
        "monetary_total", "avg_basket_value", "total_quantity",
        "revenue_last_30d", "revenue_last_90d", "revenue_last_180d",
    )]
    x[:, log_idx] = np.log1p(np.clip(x[:, log_idx], 0, None))
    return x, df["churned"].to_numpy().astype(int)


def _evaluate(name: str, y: np.ndarray, p: np.ndarray, threshold: float) -> ModelResult:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return ModelResult(
        name=name,
        roc_auc=float(roc_auc_score(y, p)),
        pr_auc=float(average_precision_score(y, p)),
        precision=float(precision), recall=float(recall), f1=float(f1),
        brier=float(brier_score_loss(y, p)), threshold=float(threshold),
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
    )


def _best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(f1[:-1]))]) if len(thresholds) else 0.5


def train_and_evaluate(
    train_df: pl.DataFrame, test_df: pl.DataFrame
) -> dict:
    """Train both models; threshold picked on train, metrics reported on test."""
    x_train, y_train = _xy(train_df)
    x_test, y_test = _xy(test_df)

    baseline = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    baseline.fit(x_train, y_train)
    base_train_p = baseline.predict_proba(x_train)[:, 1]
    base_test_p = baseline.predict_proba(x_test)[:, 1]
    base_thr = _best_f1_threshold(y_train, base_train_p)

    try:
        from lightgbm import LGBMClassifier

        # Regularised configuration: with ~5k training customers, a small
        # tree ensemble generalises better across snapshots than a deep one.
        advanced = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=7,
            min_child_samples=60, reg_lambda=10.0,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=42, n_jobs=2, verbose=-1,
        )
        advanced_name = "LightGBM"
    except Exception:  # pragma: no cover - fallback if wheel unavailable
        from sklearn.ensemble import HistGradientBoostingClassifier

        advanced = HistGradientBoostingClassifier(random_state=42)
        advanced_name = "HistGradientBoosting"
    advanced.fit(x_train, y_train)
    adv_train_p = advanced.predict_proba(x_train)[:, 1]
    adv_test_p = advanced.predict_proba(x_test)[:, 1]
    adv_thr = _best_f1_threshold(y_train, adv_train_p)

    results = [
        _evaluate("Logistic regression (baseline)", y_test, base_test_p, base_thr),
        _evaluate(advanced_name, y_test, adv_test_p, adv_thr),
    ]

    if hasattr(advanced, "feature_importances_"):
        importance = advanced.feature_importances_.astype(float)
    else:  # permutation-free fallback: absolute logistic coefficients
        importance = np.abs(baseline[-1].coef_[0])
    importance = importance / max(importance.sum(), 1e-12)

    # Calibration bins for the advanced model on the test snapshot.
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(adv_test_p, bins) - 1, 0, 9)
    calibration = []
    for b in range(10):
        mask = idx == b
        if mask.sum():
            calibration.append({
                "bin": b,
                "mean_predicted": round(float(adv_test_p[mask].mean()), 4),
                "observed_rate": round(float(y_test[mask].mean()), 4),
                "customers": int(mask.sum()),
            })

    fpr, tpr, _ = roc_curve(y_test, adv_test_p)
    prec, rec, _ = precision_recall_curve(y_test, adv_test_p)

    return {
        "results": results,
        "baseline_model": baseline,
        "advanced_model": advanced,
        "advanced_name": advanced_name,
        "advanced_threshold": adv_thr,
        "test_probabilities": adv_test_p,
        "feature_importance": [
            {"feature": f, "importance": round(float(v), 4)}
            for f, v in sorted(
                zip(FEATURE_COLUMNS, importance), key=lambda t: -t[1]
            )
        ],
        "calibration": calibration,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": prec.tolist(), "recall": rec.tolist()},
        "train_customers": int(len(y_train)),
        "test_customers": int(len(y_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
    }


def save_logistic_json(baseline_pipeline, path: Path) -> None:
    """Persist the baseline as JSON so the API needs no binary pickle."""
    scaler, clf = baseline_pipeline[0], baseline_pipeline[-1]
    payload = {
        "features": FEATURE_COLUMNS,
        "log_transform_features": [
            "monetary_total", "avg_basket_value", "total_quantity",
            "revenue_last_30d", "revenue_last_90d", "revenue_last_180d",
        ],
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coefficients": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def score_with_logistic_json(payload: dict, features: dict) -> float:
    """Score one customer dict with a saved logistic JSON model."""
    x = np.array([float(features.get(f, 0.0)) for f in payload["features"]])
    for name in payload["log_transform_features"]:
        i = payload["features"].index(name)
        x[i] = np.log1p(max(x[i], 0.0))
    z = (x - np.array(payload["scaler_mean"])) / np.array(payload["scaler_scale"])
    logit = float(z @ np.array(payload["coefficients"]) + payload["intercept"])
    return float(1.0 / (1.0 + np.exp(-logit)))

"""Holdout metrics for the scorecard."""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from card_support.policy import intent_title, is_high_risk
from card_support.records import ScoredRow
from card_support.routing import decide


def multiclass_brier(y_true: list[str], proba: np.ndarray, classes: list[str]) -> float:
    index = {label: i for i, label in enumerate(classes)}
    one_hot = np.zeros_like(proba, dtype=np.float64)
    for row_i, label in enumerate(y_true):
        one_hot[row_i, index[label]] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def confusion_highlights(y_true: list[str], y_pred: list[str], limit: int = 6) -> list[dict]:
    counts: Counter[tuple[str, str]] = Counter()
    for truth, pred in zip(y_true, y_pred, strict=True):
        if truth != pred:
            counts[(truth, pred)] += 1
    rows = []
    for (truth, pred), count in counts.most_common(limit):
        rows.append(
            {
                "true_intent": truth,
                "true_title": intent_title(truth),
                "pred_intent": pred,
                "pred_title": intent_title(pred),
                "count": int(count),
            }
        )
    return rows


def score_classification(rows: list[ScoredRow]) -> dict:
    paired = [row for row in rows if row.true_intent]
    if not paired:
        return {
            "labeled_rows": 0,
            "accuracy": None,
            "macro_f1": None,
            "confusion_highlights": [],
        }
    y_true = [row.true_intent or "" for row in paired]
    y_pred = [row.pred_intent for row in paired]
    return {
        "labeled_rows": len(paired),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_highlights": confusion_highlights(y_true, y_pred),
    }


def high_risk_recall(
    rows: list[ScoredRow],
    threshold: float,
    overrides: dict[str, str] | None = None,
    policies: dict | None = None,
) -> dict:
    total = 0
    caught = 0
    for row in rows:
        if not row.true_intent or not is_high_risk(row.true_intent, overrides, policies):
            continue
        total += 1
        decision = decide(row.pred_intent, row.confidence, row.top3, row.text, threshold, overrides, policies)
        if decision.escalated:
            caught += 1
    return {
        "high_risk_support": total,
        "high_risk_caught": caught,
        "high_risk_recall": None if total == 0 else caught / total,
    }

"""Train the committed Banking77 model and refresh the holdout artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from card_support.config import DEFAULT_THRESHOLD, POLICY_VERSION
from card_support.dataset import ATTRIBUTION, download_banking77
from card_support.metrics import confusion_highlights, high_risk_recall, multiclass_brier, score_classification
from card_support.model import MODEL_FILENAME, fit_intent_model, save_model
from card_support.paths import artifact_dir, cache_dir
from card_support.policy import CORE_CARD_INTENTS, POLICIES, intent_title
from card_support.records import ScoredRow

CHIP_ORDER = [
    "card_arrival",
    "card_delivery_estimate",
    "activate_my_card",
    "declined_card_payment",
    "pin_blocked",
    "card_payment_fee_charged",
    "transaction_charged_twice",
    "lost_or_stolen_card",
    "compromised_card",
    "contactless_not_working",
]


def _round(value, digits: int = 6):
    if value is None:
        return None
    return round(float(value), digits)


def _choose_samples(pairs: list[tuple[str, str]], predictions) -> list[dict]:
    buckets: dict[str, list[tuple[str, bool, float]]] = {name: [] for name in CORE_CARD_INTENTS}
    for (text, label), prediction in zip(pairs, predictions, strict=True):
        if label not in buckets:
            continue
        buckets[label].append((text, prediction.intent == label, prediction.confidence))
    ordered = [name for name in CHIP_ORDER if name in CORE_CARD_INTENTS]
    ordered.extend(sorted(set(CORE_CARD_INTENTS) - set(ordered)))
    samples = []
    for intent in ordered:
        options = buckets[intent]
        good = [item for item in options if item[1] and item[2] >= 0.45 and len(item[0]) <= 180]
        pool = good or options
        if not pool:
            continue
        pool.sort(key=lambda item: (len(item[0]), -item[2]))
        samples.append(
            {
                "text": pool[0][0],
                "intent": intent,
                "title": intent_title(intent),
                "core_card": True,
            }
        )
    return samples


def train_default() -> dict:
    print("Downloading Banking77 (cached after the first fetch)...")
    train_rows, test_rows = download_banking77(cache_dir())
    print(f"Training on {len(train_rows)} rows. The official test split is held out.")
    model = fit_intent_model(
        [text for text, _label in train_rows],
        [label for _text, label in train_rows],
        word_features=3500,
        char_features=4500,
        max_iter=400,
        min_df=2,
        calibrate=True,
    )
    test_texts = [text for text, _label in test_rows]
    test_labels = [label for _text, label in test_rows]
    print("Scoring the 3,080-row test split...")
    proba, classes = model.predict_proba(test_texts)
    predictions = model.predict_many(test_texts)
    scored = [
        ScoredRow(
            text=text,
            true_intent=label,
            pred_intent=prediction.intent,
            confidence=prediction.confidence,
            top3=prediction.top3,
        )
        for (text, label), prediction in zip(test_rows, predictions, strict=True)
    ]
    classification = score_classification(scored)
    risk = high_risk_recall(scored, DEFAULT_THRESHOLD)
    brier = multiclass_brier(test_labels, np.asarray(proba), classes)
    summary = {
        "dataset": "PolyAI Banking77",
        "attribution": ATTRIBUTION,
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "labels": len(POLICIES),
        "accuracy": _round(classification["accuracy"]),
        "macro_f1": _round(classification["macro_f1"]),
        "brier": _round(brier),
        "high_risk_recall": _round(risk["high_risk_recall"]),
        "high_risk_support": risk["high_risk_support"],
        "high_risk_caught": risk["high_risk_caught"],
        "threshold": DEFAULT_THRESHOLD,
        "temperature": _round(model.temperature, 4),
        "word_features": 3500,
        "char_features": 4500,
        "model": "Word and character TF-IDF, L2 logistic regression, temperature scaling",
        "policy_version": POLICY_VERSION,
        "confusion_highlights": confusion_highlights(test_labels, [row.pred_intent for row in scored]),
        "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    destination = artifact_dir()
    save_model(model, destination / MODEL_FILENAME)
    (destination / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    cache = [row.to_json() for row in scored]
    (destination / "banking77_test_cache.json").write_text(json.dumps(cache), encoding="utf-8")
    samples = _choose_samples(test_rows, predictions)
    (destination / "sample_queries.json").write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    _print_summary(summary, destination)
    return summary


def _print_summary(summary: dict, destination) -> None:
    print("")
    print("Banking77 test split")
    print(f"  rows                  {summary['test_rows']}")
    print(f"  accuracy              {summary['accuracy']:.3f}")
    print(f"  macro F1              {summary['macro_f1']:.3f}")
    print(f"  brier                 {summary['brier']:.3f}")
    print(f"  high-risk recall      {summary['high_risk_recall']:.3f}  (n={summary['high_risk_support']})")
    print(f"  threshold             {summary['threshold']:.2f}")
    print(f"  temperature           {summary['temperature']}")
    print(f"  artifacts             {destination}")

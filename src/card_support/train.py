"""Train the committed models and refresh the holdout artifacts."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import numpy as np
from sklearn.model_selection import train_test_split

from card_support.config import DEFAULT_THRESHOLD, POLICY_VERSION
from card_support.dataset import (
    ATTRIBUTION,
    BANKING77_TOTAL_ROWS,
    BITEXT_ATTRIBUTION,
    BITEXT_EXPECTED_LABELS,
    BITEXT_EXPECTED_ROWS,
    BITEXT_LICENSE,
    download_banking77,
    download_bitext,
)
from card_support.metrics import confusion_highlights, high_risk_recall, multiclass_brier, score_classification
from card_support.model import MODEL_FILENAME, fit_intent_model, save_model
from card_support.paths import artifact_dir, cache_dir
from card_support.policy import (
    BITEXT_CORE_INTENTS,
    BITEXT_POLICIES,
    CORE_CARD_INTENTS,
    POLICIES,
    intent_title,
)
from card_support.records import ScoredRow

_SKIP_SAMPLE = re.compile(r"\b(bloody|fuck\w*|shit\w*|damn|asshole)\b|\{\{", re.IGNORECASE)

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


def _choose_samples(
    pairs: list[tuple[str, str]],
    predictions,
    intents: set[str] | frozenset[str],
    order: list[str],
) -> list[dict]:
    buckets: dict[str, list[tuple[str, bool, float]]] = {name: [] for name in intents}
    for (text, label), prediction in zip(pairs, predictions, strict=True):
        if label not in buckets:
            continue
        buckets[label].append((text, prediction.intent == label, prediction.confidence))
    ordered = [name for name in order if name in intents]
    ordered.extend(sorted(set(intents) - set(ordered)))
    samples = []
    for intent in ordered:
        options = buckets[intent]
        clean = [
            item
            for item in options
            if item[1] and item[2] >= 0.45 and len(item[0]) <= 160 and not _SKIP_SAMPLE.search(item[0])
        ]
        good = clean or [item for item in options if item[1] and len(item[0]) <= 180]
        pool = good or options
        if not pool:
            continue
        pool.sort(key=lambda item: (len(item[0]), -item[2]))
        samples.append(
            {
                "text": pool[0][0],
                "intent": intent,
                "title": intent_title(intent),
                "core_card": intent in intents,
            }
        )
    return samples


def _choose_banking_samples(pairs, predictions) -> list[dict]:
    return _choose_samples(pairs, predictions, CORE_CARD_INTENTS, CHIP_ORDER)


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
        "dataset_id": "banking77",
        "attribution": ATTRIBUTION,
        "license": "CC BY 4.0",
        "total_rows": BANKING77_TOTAL_ROWS,
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "split": "official PolyAI train and test files",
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
    samples = _choose_banking_samples(test_rows, predictions)
    (destination / "sample_queries.json").write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    _print_summary(summary, destination)
    return summary


BITEXT_CHIP_ORDER = [
    "payment_issue",
    "get_refund",
    "track_refund",
    "delete_account",
    "complaint",
    "contact_human_agent",
    "recover_password",
    "cancel_order",
    "check_invoice",
    "delivery_period",
    "edit_account",
    "check_refund_policy",
]


def train_bitext() -> dict:
    print("Downloading Bitext Customer Support (cached after the first fetch)...")
    rows = download_bitext(cache_dir())
    texts = [text for text, _label in rows]
    labels = [label for _text, label in rows]
    missing = set(labels) - set(BITEXT_POLICIES)
    extra = set(BITEXT_POLICIES) - set(labels)
    if missing or extra:
        raise RuntimeError(f"Bitext policy map does not match the file. Missing {sorted(missing)}. Extra {sorted(extra)}.")
    if len(rows) != BITEXT_EXPECTED_ROWS or len(set(labels)) != BITEXT_EXPECTED_LABELS:
        raise RuntimeError("Bitext row or label count changed before the split.")
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    print(f"Training on {len(x_train)} rows. Holding out {len(x_test)} stratified rows.")
    model = fit_intent_model(
        list(x_train),
        list(y_train),
        word_features=3000,
        char_features=4000,
        max_iter=400,
        min_df=2,
        calibrate=True,
    )
    if set(model.labels) != set(BITEXT_POLICIES):
        raise RuntimeError("The trained Bitext model is missing an intent from the policy map.")
    print(f"Scoring the {len(x_test)}-row holdout...")
    test_pairs = list(zip(x_test, y_test, strict=True))
    proba, classes = model.predict_proba(list(x_test))
    predictions = model.predict_many(list(x_test))
    scored = [
        ScoredRow(
            text=text,
            true_intent=label,
            pred_intent=prediction.intent,
            confidence=prediction.confidence,
            top3=prediction.top3,
        )
        for (text, label), prediction in zip(test_pairs, predictions, strict=True)
    ]
    classification = score_classification(scored)
    risk = high_risk_recall(scored, DEFAULT_THRESHOLD, None, BITEXT_POLICIES)
    brier = multiclass_brier(list(y_test), np.asarray(proba), classes)
    summary = {
        "dataset": "Bitext Customer Support",
        "dataset_id": "bitext",
        "attribution": BITEXT_ATTRIBUTION,
        "license": BITEXT_LICENSE,
        "total_rows": len(rows),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "split": "stratified 80/20, random_state=42, fit only on the training rows",
        "labels": len(BITEXT_POLICIES),
        "accuracy": _round(classification["accuracy"]),
        "macro_f1": _round(classification["macro_f1"]),
        "brier": _round(brier),
        "high_risk_recall": _round(risk["high_risk_recall"]),
        "high_risk_support": risk["high_risk_support"],
        "high_risk_caught": risk["high_risk_caught"],
        "threshold": DEFAULT_THRESHOLD,
        "temperature": _round(model.temperature, 4),
        "word_features": 3000,
        "char_features": 4000,
        "model": "Word and character TF-IDF, L2 logistic regression, temperature scaling",
        "policy_version": POLICY_VERSION,
        "confusion_highlights": confusion_highlights(list(y_test), [row.pred_intent for row in scored]),
        "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    destination = artifact_dir()
    save_model(model, destination / "bitext_intent_model.joblib")
    (destination / "bitext_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    cache = []
    for row in scored:
        payload = row.to_json()
        payload["confidence"] = _round(payload["confidence"])
        payload["top3"] = [[name, _round(score)] for name, score in payload["top3"]]
        payload.pop("customer_id", None)
        cache.append(payload)
    (destination / "bitext_test_cache.json").write_text(json.dumps(cache), encoding="utf-8")
    samples = _choose_samples(test_pairs, predictions, set(BITEXT_POLICIES), BITEXT_CHIP_ORDER)
    for sample in samples:
        sample["core_card"] = sample["intent"] in BITEXT_CORE_INTENTS
    (destination / "bitext_sample_queries.json").write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    _print_summary(summary, destination)
    return summary


def train_selected(dataset: str) -> list[dict]:
    name = (dataset or "all").strip().lower()
    if name == "banking77":
        return [train_default()]
    if name == "bitext":
        return [train_bitext()]
    if name == "all":
        return [train_default(), train_bitext()]
    raise SystemExit("Dataset must be banking77, bitext, or all.")


def _print_summary(summary: dict, destination) -> None:
    print("")
    print(summary["dataset"])
    print(f"  rows                  {summary['test_rows']}")
    print(f"  accuracy              {summary['accuracy']:.3f}")
    print(f"  macro F1              {summary['macro_f1']:.3f}")
    print(f"  brier                 {summary['brier']:.3f}")
    print(f"  high-risk recall      {summary['high_risk_recall']:.3f}  (n={summary['high_risk_support']})")
    print(f"  threshold             {summary['threshold']:.2f}")
    print(f"  temperature           {summary['temperature']}")
    print(f"  artifacts             {destination}")

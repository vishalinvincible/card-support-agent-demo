"""CSV and JSONL parsing for batch triage and custom training."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter

from card_support.config import (
    MAX_BATCH_ROWS,
    MAX_TRAIN_ROWS,
    MIN_ROWS_PER_INTENT,
    MIN_TRAIN_ROWS,
)
from card_support.policy import ROUTING_TIERS


class UploadError(ValueError):
    """A file the desk can explain, not a crash."""


def parse_upload(filename: str, raw: bytes) -> list[dict]:
    if not raw or not raw.strip():
        raise UploadError("The file is empty.")
    name = (filename or "").lower()
    text = raw.decode("utf-8-sig")
    if name.endswith(".jsonl") or _looks_like_jsonl(text):
        rows = _parse_jsonl(text)
    else:
        rows = _parse_csv(text)
    if not rows:
        raise UploadError("No data rows found. Add a header and at least one row.")
    return rows


def _looks_like_jsonl(text: str) -> bool:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        return stripped.startswith("{")
    return False


def _parse_csv(text: str) -> list[dict]:
    try:
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise UploadError("This CSV needs a header row.")
        fields = _normalize_fields(reader.fieldnames)
        if "text" not in fields:
            raise UploadError(
                "This file needs a text column. Optional columns are intent, customer_id, and routing_tier."
            )
        rows = []
        for line_no, record in enumerate(reader, start=2):
            normalized = {
                fields[key]: (value or "").strip()
                for key, value in record.items()
                if key is not None and key in fields
            }
            if not any(normalized.values()):
                continue
            rows.append(_clean_row(normalized, line_no))
        return rows
    except csv.Error as exc:
        raise UploadError(f"Could not read this file as CSV. {exc}") from exc


def _parse_jsonl(text: str) -> list[dict]:
    rows = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise UploadError(f"Line {line_no} is not valid JSON. {exc.msg}.") from exc
        if not isinstance(payload, dict):
            raise UploadError(f"Line {line_no} must be a JSON object with a text field.")
        normalized = {}
        for key, raw in payload.items():
            normalized[str(key).strip().lower()] = raw
        if "text" not in normalized:
            raise UploadError(f"Line {line_no} is missing a text field.")
        stringed = {}
        for field in ("text", "intent", "customer_id", "routing_tier"):
            if field not in normalized:
                continue
            raw = normalized[field]
            stringed[field] = "" if raw is None else str(raw).strip()
        rows.append(_clean_row(stringed, line_no))
    return rows


def _normalize_fields(fieldnames: list[str]) -> dict[str, str]:
    mapping = {}
    for field in fieldnames:
        if field is None:
            continue
        cleaned = field.strip().lower()
        if cleaned in {"text", "intent", "customer_id", "routing_tier", "category", "label"}:
            canonical = {"category": "intent", "label": "intent"}.get(cleaned, cleaned)
            mapping[field] = canonical
    return mapping


def _clean_row(normalized: dict, line_no: int) -> dict:
    text = (normalized.get("text") or "").strip()
    if not text:
        raise UploadError(f"Row {line_no} has an empty text value.")
    intent = (normalized.get("intent") or "").strip()
    customer_id = (normalized.get("customer_id") or "").strip()
    routing_tier = (normalized.get("routing_tier") or "").strip()
    return {
        "text": text,
        "intent": intent or None,
        "customer_id": customer_id or None,
        "routing_tier": routing_tier or None,
        "line": line_no,
    }


def require_batch_limit(rows: list[dict]) -> None:
    if len(rows) > MAX_BATCH_ROWS:
        raise UploadError(f"Batch files are limited to {MAX_BATCH_ROWS:,} rows in this demo.")


def validate_training_rows(rows: list[dict]) -> dict[str, str]:
    if len(rows) > MAX_TRAIN_ROWS:
        raise UploadError(f"Training files are limited to {MAX_TRAIN_ROWS:,} rows in this demo.")
    if len(rows) < MIN_TRAIN_ROWS:
        raise UploadError(
            f"Training needs at least {MIN_TRAIN_ROWS} labeled rows. This file has {len(rows)}."
        )
    missing = [row["line"] for row in rows if not row.get("intent")]
    if missing:
        preview = ", ".join(str(number) for number in missing[:8])
        raise UploadError(
            "Training needs a text column and an intent column on every row. "
            f"Missing intent on row {preview}."
        )
    counts = Counter(row["intent"] for row in rows)
    if len(counts) < 2:
        raise UploadError("Training needs at least two different intents.")
    small = {name: count for name, count in counts.items() if count < MIN_ROWS_PER_INTENT}
    if small:
        detail = ", ".join(f"{name}={count}" for name, count in sorted(small.items()))
        raise UploadError(
            f"Each intent needs at least {MIN_ROWS_PER_INTENT} rows so the demo can hold out a stratified test set. "
            f"Found: {detail}."
        )
    overrides: dict[str, str] = {}
    for row in rows:
        tier = row.get("routing_tier")
        if not tier:
            continue
        if tier not in ROUTING_TIERS:
            raise UploadError(
                f"Row {row['line']}: routing_tier must be one of auto_resolve, guardrailed_action, escalate. "
                f"Found '{tier}'."
            )
        prior = overrides.get(row["intent"])
        if prior and prior != tier:
            raise UploadError(
                f"Intent '{row['intent']}' has conflicting routing_tier values ('{prior}' and '{tier}')."
            )
        overrides[row["intent"]] = tier
    return overrides

"""Rows scored by the active intent model."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ScoredRow:
    text: str
    true_intent: str | None
    pred_intent: str
    confidence: float
    top3: list[tuple[str, float]] = field(default_factory=list)
    customer_id: str | None = None

    def to_json(self) -> dict:
        return {
            "text": self.text,
            "true": self.true_intent,
            "pred": self.pred_intent,
            "confidence": self.confidence,
            "top3": self.top3,
            "customer_id": self.customer_id,
        }

    @classmethod
    def from_json(cls, payload: dict) -> "ScoredRow":
        top3 = [(str(name), float(score)) for name, score in payload.get("top3") or []]
        true_intent = payload.get("true")
        return cls(
            text=payload["text"],
            true_intent=None if true_intent in (None, "") else str(true_intent),
            pred_intent=str(payload["pred"]),
            confidence=float(payload["confidence"]),
            top3=top3,
            customer_id=payload.get("customer_id"),
        )

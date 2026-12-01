"""Explicit escalation and lost-card phrases.

These rules sit on top of the classifier. They do not depend on confidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Anger, legal, and "get me a person" language. Bare words like "fraud" are
# intentionally absent so a how-to question is not forced upstairs.
_ESCALATION = re.compile(
    r"("
    r"\b(speak|talk)\s+to\s+(a|an|the|my)?\s*(human|person|manager|supervisor|agent|representative|someone)\b"
    r"|\breal person\b"
    r"|\bhuman (agent|being)\b"
    r"|\bescalat(?:e|ion)\b"
    r"|\b(?:lawyer|attorney|lawsuit)\b"
    r"|\b(?:sue|suing)\b"
    r"|\b(?:ombudsman|regulator|cfpb)\b"
    r"|\b(?:furious|ridiculous|unacceptable)\b"
    r"|\bthis is fraud\b"
    r"|\bfraudulent\b"
    r"|\bidentity theft\b"
    r"|\bi(?:'m| am)\s+(?:so\s+)?(?:angry|mad)\b"
    r")",
    re.IGNORECASE,
)

# Card and the loss word can arrive in either order: "stolen card", "card was stolen".
_LOST_CARD = re.compile(
    r"("
    r"\b(?:lost|stolen|stole|missing)\b(?:\W+\w+){0,6}\W+\bcard\b"
    r"|\bcard\b(?:\W+\w+){0,6}\W+\b(?:lost|stolen|stole|missing)\b"
    r")",
    re.IGNORECASE,
)

_LOST_PHONE = re.compile(
    r"("
    r"\b(?:lost|stolen|stole|missing)\b(?:\W+\w+){0,6}\W+\b(?:phone|mobile)\b"
    r"|\b(?:phone|mobile)\b(?:\W+\w+){0,6}\W+\b(?:lost|stolen|stole|missing)\b"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class KeywordFlags:
    escalate: bool
    freeze_card: bool
    freeze_wallet: bool


def detect_keywords(text: str) -> KeywordFlags:
    raw = text or ""
    return KeywordFlags(
        escalate=bool(_ESCALATION.search(raw)),
        freeze_card=bool(_LOST_CARD.search(raw)),
        freeze_wallet=bool(_LOST_PHONE.search(raw)),
    )

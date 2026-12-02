"""Short follow-ups in a live chat.

The classifier sees one message. A two-word reply such as "yes freeze it"
is often below the threshold, or it lands on a neighbor intent. When the
previous turns make the meaning plain, the workbench routes that reply
on purpose. Batch scoring does not use this path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from card_support.config import HIGH_RISK_MARGIN, HIGH_RISK_MIN_PROBABILITY
from card_support.policy import is_high_risk

_WORD = re.compile(r"[A-Za-z0-9']+")
_LOST = re.compile(r"\b(lost|missing|stolen|stole|freeze)\b", re.IGNORECASE)
_REJECT_LOSS = re.compile(
    r"("
    r"\b(not|never)\s+(lost|missing|stolen)\b"
    r"|n't\s+(lost|missing|stolen)\b"
    r"|\b(do not|don't|dont)\s+freeze\b"
    r"|\bunfreeze\b"
    r")",
    re.IGNORECASE,
)
_WAIVE = re.compile(r"\b(waive|waiver)\b", re.IGNORECASE)
_CREDIT_FEE = re.compile(r"\bcredit\b", re.IGNORECASE)
_FEE_WORD = re.compile(r"\b(fee|charge)\b", re.IGNORECASE)
_REJECT_WAIVE = re.compile(r"\b(do not|don't|dont|never)\s+waive\b", re.IGNORECASE)
_PIN_WORD = re.compile(r"\bpin\b", re.IGNORECASE)
_PIN_VERB = re.compile(r"\b(unblock|blocked|clear|unlock)\b", re.IGNORECASE)
_REJECT_PIN = re.compile(r"\b(do not|don't|dont|never)\s+(unblock|clear|unlock)\b", re.IGNORECASE)
_YES = re.compile(
    r"^(?:yes|yeah|yep|yup|ok|okay|sure|please|please do(?: it)?|do it|go ahead|yes please|yes do that|do that)[.!]?$",
    re.IGNORECASE,
)

_LOSS_TOPICS = frozenset({"delivery", "freeze"})


@dataclass(frozen=True)
class Followup:
    intent: str
    confidence: float
    note: str
    keyword_suffix: str = ""


def interpret_followup(
    message: str,
    history: list[dict],
    prediction=None,
    threshold: float = 0.55,
    policies: dict | None = None,
) -> Followup | None:
    """Return a routed follow-up when the words are short and the chat explains them."""
    text = (message or "").strip()
    words = _WORD.findall(text)
    if not words or len(words) > 16:
        return None
    topics, offers = _collect(history)
    last_offers = list((history[-1].get("offers") or []) if history else [])
    desired = _desired(text, topics, offers, last_offers)
    if desired is None:
        return None
    if not _needs_help(prediction, desired.intent, threshold, policies):
        return None
    return desired


def _desired(text: str, topics: set[str], offers: set[str], last_offers: list[str]) -> Followup | None:
    if _LOST.search(text) and not _REJECT_LOSS.search(text) and (topics & _LOSS_TOPICS or "freeze_if_lost" in offers):
        return Followup(
            "lost_or_stolen_card",
            0.93,
            "The short reply continues the card conversation, so it is treated as a lost card.",
            " The card is lost.",
        )
    if (_WAIVE.search(text) or (_CREDIT_FEE.search(text) and _FEE_WORD.search(text))) and not _REJECT_WAIVE.search(text):
        if "fee" in topics or "waive_fee" in offers:
            return Followup(
                "card_payment_fee_charged",
                0.92,
                "The short reply continues the fee conversation, so the desk runs the waiver check.",
            )
    if _PIN_WORD.search(text) and _PIN_VERB.search(text) and not _REJECT_PIN.search(text):
        return Followup(
            "pin_blocked",
            0.91,
            "The short reply asks to clear a PIN, so the desk checks the PIN instead of a neighboring intent.",
        )
    if _YES.match(text) and len(last_offers) == 1:
        return _from_offer(last_offers[0])
    return None


def _from_offer(offer: str) -> Followup | None:
    if offer == "freeze_if_lost":
        return Followup(
            "lost_or_stolen_card",
            0.93,
            "The caller accepted the offer to freeze the card if it is lost.",
            " The card is lost.",
        )
    if offer == "waive_fee":
        return Followup(
            "card_payment_fee_charged",
            0.92,
            "The caller accepted the offer to waive the eligible fee.",
        )
    if offer == "unblock_pin":
        return Followup(
            "pin_blocked",
            0.91,
            "The caller accepted the offer to clear the PIN.",
        )
    return None


def _collect(history: list[dict]) -> tuple[set[str], set[str]]:
    topics: set[str] = set()
    offers: set[str] = set()
    for item in history[-4:]:
        topics.update(item.get("topics") or [])
        offers.update(item.get("offers") or [])
    return topics, offers


def _needs_help(prediction, intent: str, threshold: float, policies: dict | None = None) -> bool:
    """True when the classifier would miss this turn or send it to the wrong place."""
    if prediction is None:
        return True
    if prediction.intent != intent or prediction.confidence < threshold:
        return True
    for name, prob in prediction.top3:
        if name == prediction.intent:
            continue
        if not is_high_risk(name, None, policies):
            continue
        if prob < HIGH_RISK_MIN_PROBABILITY:
            continue
        if prediction.confidence - prob <= HIGH_RISK_MARGIN:
            return True
    return False

"""Policy router shared by the workbench, the batch scorer, and the P&L model."""

from __future__ import annotations

from dataclasses import dataclass, field

from card_support.config import HIGH_RISK_MARGIN, HIGH_RISK_MIN_PROBABILITY
from card_support.keywords import KeywordFlags, detect_keywords
from card_support.policy import (
    TIER_AUTO,
    TIER_ESCALATE,
    TIER_GUARD,
    TIER_LABELS,
    IntentPolicy,
    intent_title,
    is_high_risk,
    policy_for,
)
from card_support.replies import build_handoff, build_reply
from card_support.tools import ESCALATE_WHEN_BLOCKED, MUTATING_TOOLS, TOOL_TITLES, run_tool

SANDBOX_NOTE = (
    "In-memory synthetic sandbox on this laptop. "
    "Changes last for this chat only. Nothing real is modified. "
    "New conversation restores the starting profile."
)

_DELIVERY_INTENTS = frozenset(
    {
        "card_about_to_expire",
        "card_arrival",
        "card_delivery_estimate",
        "getting_spare_card",
        "order_physical_card",
    }
)
_FEE_INTENTS = frozenset(
    {
        "card_payment_fee_charged",
        "extra_charge_on_statement",
        "transfer_fee_charged",
    }
)
_PIN_INTENTS = frozenset({"change_pin", "pin_blocked"})


@dataclass
class Prediction:
    intent: str
    confidence: float
    top3: list[tuple[str, float]]


@dataclass
class RouteDecision:
    intent: str
    confidence: float
    top3: list[tuple[str, float]]
    tier: str
    escalated: bool
    contained: bool
    low_confidence: bool
    reason_codes: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    policy: IntentPolicy | None = None
    margin_intent: str | None = None
    keywords: KeywordFlags | None = None

    @property
    def tier_label(self) -> str:
        return TIER_LABELS.get(self.tier, self.tier)


def high_risk_runner_up(
    intent: str,
    confidence: float,
    top3: list[tuple[str, float]],
    overrides: dict[str, str] | None = None,
    policies: dict | None = None,
) -> str | None:
    """Return a close high-risk alternative, if the top guess is not already that label."""
    for name, prob in top3:
        if name == intent:
            continue
        if not is_high_risk(name, overrides, policies):
            continue
        if prob < HIGH_RISK_MIN_PROBABILITY:
            continue
        if confidence - prob <= HIGH_RISK_MARGIN:
            return name
    return None


def decide(
    intent: str,
    confidence: float,
    top3: list[tuple[str, float]],
    text: str,
    threshold: float,
    overrides: dict[str, str] | None = None,
    policies: dict | None = None,
) -> RouteDecision:
    policy = policy_for(intent, overrides, policies)
    flags = detect_keywords(text)
    low_confidence = confidence < threshold
    margin_intent = high_risk_runner_up(intent, confidence, top3, overrides, policies)

    reason_codes: list[str] = []
    reasons: list[str] = []
    escalated = False

    if policy.always_escalate:
        escalated = True
        reason_codes.append("intent_policy")
        if "freeze_card" in policy.tools:
            reasons.append("A lost or stolen card is frozen, then handed to a specialist.")
        elif "freeze_wallet" in policy.tools:
            reasons.append("A lost or stolen phone freezes the wallet, then goes to a specialist.")
        else:
            reasons.append(policy.summary)
    if flags.escalate:
        escalated = True
        reason_codes.append("keyword")
        reasons.append("The message asks for a person, or it uses escalation language.")
    if flags.freeze_card:
        escalated = True
        reason_codes.append("explicit_freeze")
        reasons.append("The caller says the card is lost or stolen, so the desk freezes it and hands off.")
    if flags.freeze_wallet and not flags.freeze_card:
        escalated = True
        reason_codes.append("explicit_freeze")
        reasons.append("The caller says the phone is lost or stolen, so the desk freezes the wallet and hands off.")
    if margin_intent is not None:
        escalated = True
        reason_codes.append("high_risk_margin")
        reasons.append(
            f"'{intent_title(margin_intent)}' is a high-risk possibility close behind the top guess."
        )
    if low_confidence and not policy.always_escalate:
        escalated = True
        reason_codes.append("low_confidence")
        reasons.append(
            f"Confidence {confidence:.0%} is below the {threshold:.0%} threshold, so a person takes the call."
        )
    elif low_confidence and policy.always_escalate:
        reason_codes.append("low_confidence")
        reasons.append(
            f"Confidence {confidence:.0%} is also below the {threshold:.0%} threshold."
        )

    if escalated:
        tier = TIER_ESCALATE
    elif policy.tier == TIER_GUARD:
        tier = TIER_GUARD
    else:
        tier = TIER_AUTO

    if not reasons and tier == TIER_AUTO:
        reasons.append("The intent is informational and the confidence clears the threshold.")
    elif not reasons and tier == TIER_GUARD:
        reasons.append("The intent allows a guarded account check, and the confidence clears the threshold.")

    return RouteDecision(
        intent=intent,
        confidence=confidence,
        top3=list(top3),
        tier=tier,
        escalated=escalated,
        contained=not escalated,
        low_confidence=low_confidence,
        reason_codes=reason_codes,
        reasons=reasons,
        policy=policy,
        margin_intent=margin_intent,
        keywords=flags,
    )


def _mutation_allowed(tool_name: str, route: RouteDecision) -> tuple[bool, str | None]:
    flags = route.keywords or KeywordFlags(False, False, False)
    if tool_name not in MUTATING_TOOLS:
        return True, None
    if tool_name in {"freeze_card", "freeze_wallet"}:
        if route.low_confidence and not (
            (tool_name == "freeze_card" and flags.freeze_card)
            or (tool_name == "freeze_wallet" and flags.freeze_wallet)
        ):
            return False, "The freeze was not run because confidence is below the threshold."
        return True, None
    if route.low_confidence:
        return False, "This change was not attempted because confidence is below the threshold."
    if flags.escalate:
        return False, "This change was not attempted because the caller asked for a person."
    if route.margin_intent is not None:
        return False, "This change was not attempted because a high-risk intent is close behind the top guess."
    return True, None


def _tool_check(call: dict) -> dict:
    name = call["name"]
    output = call["output"]
    label = call["title"]
    if output.get("blocked"):
        return {
            "id": f"tool:{name}",
            "label": label,
            "result": "block",
            "detail": output.get("message") or "The guardrail stopped this action.",
        }
    if name == "apply_fee_waiver" and output.get("applied"):
        return {
            "id": f"tool:{name}",
            "label": label,
            "result": "pass",
            "detail": output.get("message") or "The waiver posted inside the cap.",
        }
    if name in {"freeze_card", "freeze_wallet"}:
        return {
            "id": f"tool:{name}",
            "label": label,
            "result": "pass",
            "detail": output.get("message") or "The safety lock ran. The call still goes to a person.",
        }
    return {
        "id": f"tool:{name}",
        "label": label,
        "result": "pass",
        "detail": output.get("message") or call["effect"],
    }


def _route_checks(route: RouteDecision, threshold: float) -> list[dict]:
    policy = route.policy
    assert policy is not None
    checks = [
        {
            "id": "intent_route",
            "label": "Intent route",
            "result": "block" if policy.always_escalate else "pass",
            "detail": policy.summary,
        },
        {
            "id": "confidence",
            "label": "Confidence threshold",
            "result": "block" if route.low_confidence else "pass",
            "detail": (
                f"{route.confidence:.0%} is below {threshold:.0%}."
                if route.low_confidence
                else f"{route.confidence:.0%} clears {threshold:.0%}."
            ),
        },
        {
            "id": "escalation_language",
            "label": "Escalation language",
            "result": "block" if (route.keywords and route.keywords.escalate) else "pass",
            "detail": (
                "The message asks for a person or uses escalation language."
                if route.keywords and route.keywords.escalate
                else "No escalation keywords."
            ),
        },
        {
            "id": "high_risk_runner_up",
            "label": "High-risk runner-up",
            "result": "block" if route.margin_intent else "pass",
            "detail": (
                f"{intent_title(route.margin_intent)} is close enough to force a handoff."
                if route.margin_intent
                else "No high-risk intent is close behind the top guess."
            ),
        },
    ]
    return checks


def _empty_prior() -> dict:
    return {
        "turn_index": 0,
        "prior_topics": [],
        "prior_intents": [],
        "mutations": [],
        "prior_escalated": False,
    }


def conversation_signals(route: RouteDecision, tool_calls: list[dict], profile: dict) -> dict:
    """What this turn should remember for the next message in the same chat."""
    names = {call["name"] for call in tool_calls}
    topics: list[str] = []

    def add(topic: str) -> None:
        if topic not in topics:
            topics.append(topic)

    if "get_delivery_status" in names or route.intent in _DELIVERY_INTENTS:
        add("delivery")
    if "get_decline_details" in names or route.intent.startswith("declined_"):
        add("decline")
    if "lookup_fees" in names or "apply_fee_waiver" in names or route.intent in _FEE_INTENTS:
        add("fee")
    if "unblock_pin" in names or route.intent in _PIN_INTENTS:
        add("pin")
    if "freeze_card" in names or route.intent == "lost_or_stolen_card":
        add("freeze")
    if "start_passcode_reset" in names or route.intent == "passcode_forgotten":
        add("passcode")
    if "cancel_pending_transfer" in names or "get_transfer_status" in names or route.intent in {
        "cancel_transfer",
        "pending_transfer",
    }:
        add("transfer")

    offers: list[str] = []
    delivery = _find_output(tool_calls, "get_delivery_status")
    if (
        "delivery" in topics
        and not route.escalated
        and delivery
        and not delivery.get("replacement_in_flight")
        and not delivery.get("frozen")
        and not profile["card"].get("frozen")
    ):
        offers.append("freeze_if_lost")
    if "fee" in topics and not route.escalated and _open_eligible_fee(tool_calls):
        offers.append("waive_fee")
    if (
        "pin" in topics
        and not route.escalated
        and profile["card"].get("pin_blocked")
        and not profile["card"].get("frozen")
    ):
        offers.append("unblock_pin")
    return {"topics": topics, "offers": offers, "mutations": _turn_mutations(tool_calls)}


def _find_output(tool_calls: list[dict], name: str) -> dict | None:
    for call in tool_calls:
        if call["name"] == name:
            return call["output"]
    return None


def _open_eligible_fee(tool_calls: list[dict]) -> bool:
    waiver = _find_output(tool_calls, "apply_fee_waiver")
    if waiver and waiver.get("applied"):
        return False
    fees = _find_output(tool_calls, "lookup_fees")
    if not fees:
        return False
    for fee in fees.get("fees") or []:
        if not fee.get("waived") and fee.get("type_eligible") and fee.get("within_cap"):
            return True
    return False


def _turn_mutations(tool_calls: list[dict]) -> list[str]:
    done: list[str] = []
    for call in tool_calls:
        name = call["name"]
        output = call["output"]
        if name == "apply_fee_waiver" and output.get("applied"):
            done.append(name)
        elif name == "unblock_pin" and output.get("unblocked"):
            done.append(name)
        elif name == "freeze_card" and output.get("frozen") and not output.get("already_frozen"):
            done.append(name)
        elif name == "freeze_wallet" and output.get("wallet_frozen"):
            done.append(name)
        elif name == "cancel_pending_transfer" and output.get("cancelled"):
            done.append(name)
        elif name == "start_passcode_reset" and output.get("started"):
            done.append(name)
    return done


def resolve_turn(
    prediction: Prediction,
    profile: dict,
    text: str,
    threshold: float,
    overrides: dict[str, str] | None = None,
    prior: dict | None = None,
    context_note: str | None = None,
    keyword_text: str | None = None,
    policies: dict | None = None,
) -> dict:
    route = decide(
        prediction.intent,
        prediction.confidence,
        prediction.top3,
        keyword_text if keyword_text is not None else text,
        threshold,
        overrides,
        policies,
    )
    policy = route.policy
    assert policy is not None
    flags = route.keywords or KeywordFlags(False, False, False)
    checks = _route_checks(route, threshold)
    tool_calls: list[dict] = []
    ran: set[str] = set()

    planned = list(policy.tools)
    if flags.freeze_card and "freeze_card" not in planned:
        planned.append("freeze_card")
    if flags.freeze_wallet and "freeze_wallet" not in planned:
        planned.append("freeze_wallet")

    blocked_upgrade = False
    for name in planned:
        allowed, skip_reason = _mutation_allowed(name, route)
        if not allowed:
            checks.append(
                {
                    "id": f"tool:{name}",
                    "label": TOOL_TITLES.get(name, name),
                    "result": "block",
                    "detail": skip_reason or "The action was not run.",
                }
            )
            continue
        call = run_tool(name, profile)
        tool_calls.append(call)
        ran.add(name)
        checks.append(_tool_check(call))
        if call["output"].get("blocked") and name in ESCALATE_WHEN_BLOCKED:
            blocked_upgrade = True

    reasons = list(route.reasons)
    reason_codes = list(route.reason_codes)
    if context_note:
        reasons.insert(0, context_note)
        if "conversation_context" not in reason_codes:
            reason_codes.insert(0, "conversation_context")
    escalated = route.escalated
    if blocked_upgrade and "tool_guardrail" not in reason_codes:
        escalated = True
        reason_codes.append("tool_guardrail")
        reasons.append("A guardrail stopped the account change, so a person has to finish the call.")

    tier = TIER_ESCALATE if escalated else route.tier
    contained = not escalated
    final = RouteDecision(
        intent=route.intent,
        confidence=route.confidence,
        top3=route.top3,
        tier=tier,
        escalated=escalated,
        contained=contained,
        low_confidence=route.low_confidence,
        reason_codes=reason_codes,
        reasons=reasons,
        policy=policy,
        margin_intent=route.margin_intent,
        keywords=flags,
    )
    remembered = prior or _empty_prior()
    reply = build_reply(profile, final, tool_calls, remembered)
    handoff = build_handoff(profile, final, tool_calls, threshold) if escalated else None
    signals = conversation_signals(final, tool_calls, profile)
    return {
        "query": text,
        "tier": tier,
        "tier_label": TIER_LABELS[tier],
        "escalated": escalated,
        "contained": contained,
        "low_confidence": route.low_confidence,
        "reasons": reasons,
        "reason_codes": reason_codes,
        "policy_checks": checks,
        "tool_calls": tool_calls,
        "reply": reply,
        "handoff": handoff,
        "intent": {
            "name": prediction.intent,
            "title": intent_title(prediction.intent),
            "confidence": prediction.confidence,
            "core_card": policy.core_card,
            "summary": policy.summary,
            "high_risk": policy.high_risk,
        },
        "top3": [
            {"name": name, "title": intent_title(name), "confidence": score}
            for name, score in prediction.top3
        ],
        "threshold": threshold,
        "offers": signals["offers"],
        "topics": signals["topics"],
        "mutations": signals["mutations"],
        "sandbox_note": SANDBOX_NOTE,
    }

"""Tool-calling card agent with server-side guardrails.

The model may choose tools and write the reply. The fee cap, the freeze
rules, and the mandatory handoffs are applied in Python after the model
speaks. A blocked tool still escalates.
"""

from __future__ import annotations

import json
import re

from card_support.policy import TIER_AUTO, TIER_ESCALATE, TIER_GUARD, TIER_LABELS, intent_title, policy_for
from card_support.providers import LLMResponse, ProviderError, ResolvedEngine, complete_chat
from card_support.replies import build_handoff, build_reply
from card_support.routing import SANDBOX_NOTE, RouteDecision, conversation_signals, decide
from card_support.tools import ESCALATE_WHEN_BLOCKED, MUTATING_TOOLS, TOOL_TITLES, run_tool

MAX_TOOL_ROUNDS = 4

_SYSTEM = (
    "You are the card specialist on a demo desk. The cardholder is synthetic. "
    "Nothing you do changes a real account.\n\n"
    "Use the tools for every fact about the card, delivery, declines, fees, PIN, transfers, and refunds. "
    "Do not invent amounts, dates, statuses, or case numbers.\n\n"
    "If the request is ambiguous, ask one short question before you change the account. "
    "You may still read the ledger first.\n\n"
    "The server enforces the rules. You cannot bypass them.\n"
    "The fee waiver tool refuses fees over $25 and refuses fee types that are not eligible. "
    "If it refuses, say so and call escalate_to_human.\n"
    "If the card or phone is lost or stolen, call freeze_card or freeze_wallet, then call escalate_to_human.\n"
    "Fraud, a charge the caller does not recognize, a duplicate charge, a compromised card, and account closure "
    "go to a specialist. Call escalate_to_human. Do not refund.\n"
    "Do not change the caller's name, address, or phone. Call block_profile_edit instead.\n"
    "If the caller asks for a person, call escalate_to_human.\n\n"
    "Write the way a careful specialist speaks. Short sentences. Plain words. Two to four sentences. "
    "Do not use an em dash or an en dash.\n"
    "Do not say you are a language model. Do not promise a refund, a fee credit the tool refused, "
    "or that the call is finished when a specialist must take it."
)

_FALSE_WAIVER = re.compile(
    r"\b(i waived|i've waived|i have waived|waiver was applied|applied the waiver|you are all set|you're all set)\b",
    re.IGNORECASE,
)
_FALSE_REFUND = re.compile(
    r"\b(i refunded|i've refunded|i have refunded|refund has been issued|i credited the charge)\b",
    re.IGNORECASE,
)
_SPECIALIST = re.compile(r"\b(specialist|person|human)\b", re.IGNORECASE)
_FROZE = re.compile(r"\bfroz", re.IGNORECASE)

_EMPTY_PARAMETERS = {"type": "object", "properties": {}, "additionalProperties": False}

AGENT_TOOLS: list[dict] = [
    {
        "name": "get_card_status",
        "description": "Read the card status, PIN block, freeze flag, contactless setting, and virtual card.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "get_delivery_status",
        "description": "Read whether a replacement is in the mail, the delivery date, and the latest card activity.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "get_decline_details",
        "description": "Read the latest decline code and reason. This does not override the decline.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "get_recent_transactions",
        "description": "Read recent transactions. This does not refund any of them.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "get_duplicate_charges",
        "description": "Read duplicate charge groups. This does not refund them.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "lookup_fees",
        "description": "Read posted fees, the $25 cap, and whether each fee type is eligible.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "apply_fee_waiver",
        "description": "Ask the server to credit one eligible fee at or under $25. The server may refuse.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "unblock_pin",
        "description": "Clear a PIN block only when the card is not frozen. The server may refuse.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "freeze_card",
        "description": "Freeze the plastic card so new purchases decline. Use this when the card is lost or stolen.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "freeze_wallet",
        "description": "Freeze the mobile wallet. Use this when the phone is lost or stolen.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "start_passcode_reset",
        "description": "Start a passcode reset only when the card is not frozen. The server may refuse.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "cancel_pending_transfer",
        "description": "Cancel a transfer that is still pending. Posted transfers stay posted.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "get_refund_status",
        "description": "Read refund status. This does not create a credit.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "get_transfer_status",
        "description": "Read transfer status. This does not move money.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "block_profile_edit",
        "description": "Refuse an in-chat change to the name, address, or phone.",
        "parameters": _EMPTY_PARAMETERS,
    },
    {
        "name": "escalate_to_human",
        "description": "Hand the call to a human specialist. Required for fraud, disputes, lost or stolen cards, and any change the server refuses.",
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "One sentence on why a person should take the call.",
                }
            },
            "additionalProperties": False,
        },
    },
]


def run_llm_turn(
    *,
    message: str,
    profile: dict,
    history: list[dict],
    adjusted,
    keyword_text: str,
    threshold: float,
    overrides: dict | None,
    prior: dict,
    context_note: str | None,
    context: dict,
    resolved: ResolvedEngine,
    complete=None,
    policies: dict | None = None,
) -> dict:
    """Run the model, then apply the Python guardrails to the same sandbox."""
    complete_fn = complete or complete_chat
    messages = _messages(profile, history, message)
    tool_calls: list[dict] = []
    llm_escalated = False
    llm_reason = ""
    reply = ""
    model_note = None
    for _round in range(MAX_TOOL_ROUNDS):
        try:
            response = complete_fn(resolved, messages, AGENT_TOOLS)
        except ProviderError:
            if tool_calls:
                model_note = "The model stopped early. The server wrote the reply from the tool results."
                reply = ""
                break
            raise
        if not isinstance(response, LLMResponse):
            raise ProviderError("The model returned an unreadable response.")
        if not response.tool_calls:
            reply = response.content
            break
        messages.append(
            {
                "role": "assistant",
                "content": response.content,
                "tool_calls": [
                    {"id": call.id, "name": call.name, "arguments": call.arguments}
                    for call in response.tool_calls
                ],
            }
        )
        for call in response.tool_calls:
            record, llm_hit, reason = _execute_tool(call, profile)
            tool_calls.append(record)
            if llm_hit:
                llm_escalated = True
                llm_reason = reason or llm_reason
            messages.append(
                {
                    "role": "tool",
                    "tool_name": call.name,
                    "name": call.name,
                    "tool_call_id": call.id,
                    "content": json.dumps(record["output"], default=str),
                }
            )
    else:
        model_note = "The model used its tool limit. The server closed the turn from the tool results."
        reply = ""

    return _guard(
        message=message,
        profile=profile,
        adjusted=adjusted,
        keyword_text=keyword_text,
        threshold=threshold,
        overrides=overrides or {},
        prior=prior,
        context_note=context_note,
        context=context,
        resolved=resolved,
        policies=policies,
        tool_calls=tool_calls,
        llm_escalated=llm_escalated,
        llm_reason=llm_reason,
        reply=reply,
        model_note=model_note,
    )


def _messages(profile: dict, history: list[dict], message: str) -> list[dict]:
    card = profile["card"]
    delivery = profile["delivery"]
    identity = (
        f"Cardholder {profile['name']}. {card['network']} card ending {card['last4']}. "
        f"Status {card['status']}. PIN blocked: {str(bool(card['pin_blocked'])).lower()}. "
        f"Frozen: {str(bool(card['frozen'])).lower()}. "
        f"Replacement in flight: {str(bool(delivery['replacement_in_flight'])).lower()}. "
        "This is an in-memory synthetic sandbox. Nothing real is modified."
    )
    messages = [{"role": "system", "content": _SYSTEM + "\n\n" + identity}]
    for turn in history:
        messages.append({"role": "user", "content": turn.get("query") or ""})
        reply = turn.get("reply")
        text = reply.get("text") if isinstance(reply, dict) else (reply or "")
        messages.append({"role": "assistant", "content": text or ""})
    messages.append({"role": "user", "content": message})
    return messages


def _execute_tool(call, profile: dict) -> tuple[dict, bool, str]:
    if call.name == "escalate_to_human":
        reason = ""
        if isinstance(call.arguments, dict):
            reason = str(call.arguments.get("reason") or "").strip()
        record = {
            "name": "escalate_to_human",
            "title": TOOL_TITLES["escalate_to_human"],
            "mutating": False,
            "input": {"customer_id": profile["id"], "reason": reason or None, "synthetic": True},
            "output": {
                "escalated": True,
                "reason": reason or None,
                "synthetic": True,
                "message": "The agent marked this call for a specialist.",
            },
            "effect": "No ledger change. The agent asked for a specialist.",
            "forced": False,
            "source": "llm",
        }
        return record, True, reason
    if call.name not in TOOL_TITLES:
        record = {
            "name": call.name or "unknown",
            "title": "Unknown tool",
            "mutating": False,
            "input": {"arguments": call.arguments, "synthetic": True},
            "output": {"blocked": True, "message": "That tool is not on this desk.", "synthetic": True},
            "effect": "Refused. The tool is not available.",
            "forced": False,
            "source": "llm",
        }
        return record, False, ""
    record = run_tool(call.name, profile)
    record["forced"] = False
    record["source"] = "llm"
    return record, False, ""


def _guard(
    *,
    message: str,
    profile: dict,
    adjusted,
    keyword_text: str,
    threshold: float,
    overrides: dict,
    prior: dict,
    context_note: str | None,
    context: dict,
    resolved: ResolvedEngine,
    tool_calls: list[dict],
    llm_escalated: bool,
    llm_reason: str,
    reply: str,
    model_note: str | None,
    policies: dict | None = None,
) -> dict:
    decision = decide(
        adjusted.intent,
        adjusted.confidence,
        adjusted.top3,
        keyword_text,
        threshold,
        overrides,
        policies,
    )
    force_codes: list[str] = []
    if decision.keywords and decision.keywords.escalate:
        force_codes.append("keyword")
    if decision.keywords and (decision.keywords.freeze_card or decision.keywords.freeze_wallet):
        force_codes.append("explicit_freeze")
    if decision.policy and decision.policy.always_escalate and adjusted.confidence >= threshold:
        force_codes.append("intent_policy")
    if decision.margin_intent and adjusted.confidence >= threshold:
        force_codes.append("high_risk_margin")
    if any(call["output"].get("blocked") and call["name"] in ESCALATE_WHEN_BLOCKED for call in tool_calls):
        force_codes.append("tool_guardrail")

    _inject_safety_tools(profile, tool_calls, decision, adjusted.confidence, threshold)
    forced = bool(force_codes)
    escalated = forced or llm_escalated
    if llm_escalated and forced:
        source = "both"
    elif forced:
        source = "guardrail"
    elif llm_escalated:
        source = "llm"
    else:
        source = None

    reasons = []
    if context_note:
        reasons.append(context_note)
    if model_note:
        reasons.append(model_note)
    if llm_escalated:
        reasons.append(llm_reason or "The agent handed the call to a specialist.")
    if "tool_guardrail" in force_codes:
        reasons.append("A guardrail stopped the account change, so a person has to finish the call.")
    if "explicit_freeze" in force_codes:
        reasons.append("The caller says the card or phone is lost or stolen, so the desk freezes it and hands off.")
    if "keyword" in force_codes:
        reasons.append("The message asks for a person, or it uses escalation language.")
    if "intent_policy" in force_codes and decision.policy is not None:
        reasons.append(decision.policy.summary)
    if "high_risk_margin" in force_codes and decision.margin_intent:
        reasons.append(
            f"'{intent_title(decision.margin_intent)}' is a high-risk possibility close behind the top guess."
        )
    if not reasons:
        reasons.append("The agent answered from the sandbox tools, and no server guardrail forced a handoff.")

    tier = TIER_ESCALATE if escalated else _tier_for(tool_calls)
    final = RouteDecision(
        intent=decision.intent,
        confidence=decision.confidence,
        top3=decision.top3,
        tier=tier,
        escalated=escalated,
        contained=not escalated,
        low_confidence=decision.low_confidence,
        reason_codes=_reason_codes(force_codes, llm_escalated),
        reasons=reasons,
        policy=decision.policy,
        margin_intent=decision.margin_intent,
        keywords=decision.keywords,
    )
    reply_text, rewritten = _customer_reply(reply, profile, final, tool_calls, prior, escalated, forced)
    checks = _checks(final, tool_calls, threshold, forced)
    signals = conversation_signals(final, tool_calls, profile)
    handoff = build_handoff(profile, final, tool_calls, threshold) if escalated else None
    policy = decision.policy
    return {
        "query": message,
        "tier": tier,
        "tier_label": TIER_LABELS[tier],
        "escalated": escalated,
        "contained": not escalated,
        "low_confidence": decision.low_confidence,
        "reasons": reasons,
        "reason_codes": final.reason_codes,
        "policy_checks": checks,
        "tool_calls": tool_calls,
        "reply": {"text": reply_text, "source": "guardrail" if rewritten else resolved.provider},
        "handoff": handoff,
        "intent": {
            "name": adjusted.intent,
            "title": intent_title(adjusted.intent),
            "confidence": adjusted.confidence,
            "core_card": bool(policy and policy.core_card),
            "summary": policy.summary if policy else "",
            "high_risk": bool(policy and policy.high_risk),
        },
        "top3": [
            {"name": name, "title": intent_title(name), "confidence": score}
            for name, score in adjusted.top3
        ],
        "threshold": threshold,
        "offers": signals["offers"],
        "topics": signals["topics"],
        "mutations": signals["mutations"],
        "sandbox_note": SANDBOX_NOTE,
        "context": context,
        "engine": resolved.as_dict(),
        "escalation_source": source,
        "shadow": {
            "intent": adjusted.intent,
            "title": intent_title(adjusted.intent),
            "confidence": adjusted.confidence,
            "threshold": threshold,
            "low_confidence": decision.low_confidence,
            "forced_codes": force_codes,
            "role": "Server-side safety monitor. It does not write the reply unless a guardrail fires.",
        },
    }


def _inject_safety_tools(profile: dict, tool_calls: list[dict], decision, confidence: float, threshold: float) -> None:
    ran = {call["name"] for call in tool_calls}
    flags = decision.keywords
    policy = decision.policy or policy_for(decision.intent, overrides, policies)
    freeze_card = bool(flags and flags.freeze_card)
    freeze_wallet = bool(flags and flags.freeze_wallet)
    if (
        policy.always_escalate
        and confidence >= threshold
        and "freeze_card" in policy.tools
    ):
        freeze_card = True
    if (
        policy.always_escalate
        and confidence >= threshold
        and "freeze_wallet" in policy.tools
    ):
        freeze_wallet = True
    if freeze_card and "freeze_card" not in ran:
        record = run_tool("freeze_card", profile)
        record["forced"] = True
        record["source"] = "guardrail"
        tool_calls.append(record)
    if freeze_wallet and "freeze_wallet" not in ran:
        record = run_tool("freeze_wallet", profile)
        record["forced"] = True
        record["source"] = "guardrail"
        tool_calls.append(record)


def _tier_for(tool_calls: list[dict]) -> str:
    for call in tool_calls:
        if call["name"] in MUTATING_TOOLS and not call["output"].get("blocked"):
            output = call["output"]
            if any(output.get(key) for key in ("applied", "unblocked", "frozen", "wallet_frozen", "cancelled", "started")):
                return TIER_GUARD
    return TIER_AUTO


def _reason_codes(force_codes: list[str], llm_escalated: bool) -> list[str]:
    codes = []
    if llm_escalated:
        codes.append("llm_escalation")
    for code in force_codes:
        if code not in codes:
            codes.append(code)
    return codes


def _customer_reply(reply: str, profile: dict, route, tool_calls: list[dict], prior: dict, escalated: bool, forced: bool) -> tuple[str, bool]:
    text = (reply or "").strip()
    waiver = _find(tool_calls, "apply_fee_waiver")
    contradicted = False
    if waiver and not waiver.get("applied") and text and _FALSE_WAIVER.search(text):
        contradicted = True
    if text and _FALSE_REFUND.search(text):
        contradicted = True
    injected = any(call.get("forced") for call in tool_calls)
    if injected and text and not _FROZE.search(text):
        contradicted = True
    rewritten = contradicted or not text
    if rewritten:
        text = build_reply(profile, route, tool_calls, prior)
    if escalated and forced and not _SPECIALIST.search(text):
        text = text.rstrip() + " A specialist needs to take this from here."
        rewritten = True
    return text, rewritten


def _find(tool_calls: list[dict], name: str) -> dict | None:
    for call in tool_calls:
        if call["name"] == name:
            return call["output"]
    return None


def _checks(route: RouteDecision, tool_calls: list[dict], threshold: float, forced: bool) -> list[dict]:
    policy = route.policy
    summary = policy.summary if policy else "The classifier shadow is recorded beside the agent."
    checks = [
        {
            "id": "intent_route",
            "label": "Classifier shadow",
            "result": "block" if "intent_policy" in route.reason_codes or "explicit_freeze" in route.reason_codes else "pass",
            "detail": summary,
        },
        {
            "id": "confidence",
            "label": "Confidence threshold",
            "result": "pass",
            "detail": (
                f"{route.confidence:.0%} is below {threshold:.0%}. Low confidence alone does not replace the agent. "
                "The server still forces a handoff for a clear high-risk case."
                if route.low_confidence
                else f"{route.confidence:.0%} clears {threshold:.0%}. This is the classifier, not the reply writer."
            ),
        },
        {
            "id": "escalation_language",
            "label": "Escalation language",
            "result": "block" if "keyword" in route.reason_codes else "pass",
            "detail": (
                "The message asks for a person or uses escalation language."
                if "keyword" in route.reason_codes
                else "No escalation keywords."
            ),
        },
        {
            "id": "high_risk_runner_up",
            "label": "High-risk runner-up",
            "result": "block" if "high_risk_margin" in route.reason_codes else "pass",
            "detail": (
                f"{intent_title(route.margin_intent)} is close enough to force a handoff."
                if route.margin_intent and "high_risk_margin" in route.reason_codes
                else "No high-risk intent is close behind the top guess."
            ),
        },
        {
            "id": "server_guardrail",
            "label": "Server guardrail",
            "result": "block" if forced else "pass",
            "detail": (
                "Python forced the safety outcome. The model cannot undo it."
                if forced
                else "No server rule had to override the agent."
            ),
        },
    ]
    for call in tool_calls:
        output = call["output"]
        result = "block" if output.get("blocked") else "pass"
        detail = output.get("message") or call.get("effect") or call["title"]
        if call.get("source") == "llm" and call["name"] == "escalate_to_human":
            detail = f"The agent requested the handoff. {detail}"
        elif call.get("forced"):
            detail = f"Server guardrail ran this tool. {detail}"
        checks.append(
            {
                "id": f"tool:{call['name']}",
                "label": call["title"],
                "result": result,
                "detail": detail,
            }
        )
    return checks

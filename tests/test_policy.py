"""Guardrails that do not depend on the Banking77 weights."""

from card_support.policy import (
    BITEXT_HIGH_RISK_INTENTS,
    BITEXT_POLICIES,
    CORE_CARD_INTENTS,
    HIGH_RISK_INTENTS,
    POLICIES,
)
from card_support.profiles import get_profile
from card_support.routing import Prediction, decide, resolve_turn
from card_support.tools import apply_fee_waiver


def test_every_banking77_intent_is_mapped():
    assert len(POLICIES) == 77
    assert len(CORE_CARD_INTENTS) == 25
    assert "reverted_card_payment?" in POLICIES
    for name, spec in POLICIES.items():
        if name in HIGH_RISK_INTENTS:
            assert spec.always_escalate
            assert spec.tier == "escalate"
            assert spec.high_risk


def test_every_bitext_intent_is_mapped():
    assert len(BITEXT_POLICIES) == 27
    assert set(BITEXT_POLICIES).isdisjoint(POLICIES)
    expected = {
        "complaint",
        "payment_issue",
        "get_refund",
        "delete_account",
        "contact_human_agent",
        "cancel_order",
        "change_order",
        "registration_problems",
    }
    assert BITEXT_HIGH_RISK_INTENTS == expected
    for name, spec in BITEXT_POLICIES.items():
        assert spec.tier in {"auto_resolve", "guardrailed_action", "escalate"}
        assert spec.summary
        if spec.high_risk:
            assert spec.always_escalate
            assert spec.tier == "escalate"


def test_bitext_refund_escalates_and_a_how_to_does_not():
    refund = decide(
        "get_refund",
        0.91,
        [("get_refund", 0.91), ("check_refund_policy", 0.05)],
        "how do I get my money back",
        0.55,
        None,
        BITEXT_POLICIES,
    )
    assert refund.escalated
    assert refund.policy.high_risk
    newsletter = decide(
        "newsletter_subscription",
        0.88,
        [("newsletter_subscription", 0.88)],
        "how do I unsubscribe from the newsletter",
        0.55,
        None,
        BITEXT_POLICIES,
    )
    assert newsletter.contained
    assert newsletter.tier == "auto_resolve"


def test_bitext_catalog_still_freezes_a_lost_card_followup():
    prediction = Prediction("lost_or_stolen_card", 0.93, [("lost_or_stolen_card", 0.93)])
    result = resolve_turn(
        prediction,
        get_profile("ava-rahman"),
        "yes",
        0.55,
        policies=BITEXT_POLICIES,
        keyword_text="yes The card is lost.",
    )
    assert result["escalated"] is True
    assert any(call["name"] == "freeze_card" and call["output"]["frozen"] for call in result["tool_calls"])


def test_low_confidence_escalates_even_for_an_easy_intent():
    decision = decide(
        "card_arrival",
        0.42,
        [("card_arrival", 0.42), ("card_delivery_estimate", 0.2)],
        "where is my card",
        0.55,
    )
    assert decision.escalated
    assert decision.contained is False
    assert "low_confidence" in decision.reason_codes


def test_escalation_language_overrides_a_confident_easy_intent():
    decision = decide(
        "card_arrival",
        0.96,
        [("card_arrival", 0.96)],
        "I want to speak to a manager about my card.",
        0.55,
    )
    assert decision.escalated
    assert "keyword" in decision.reason_codes


def test_close_high_risk_runner_up_escalates():
    decision = decide(
        "extra_charge_on_statement",
        0.60,
        [("extra_charge_on_statement", 0.60), ("transaction_charged_twice", 0.45)],
        "why is this charge on my statement",
        0.55,
    )
    assert decision.escalated
    assert "high_risk_margin" in decision.reason_codes


def test_compromised_card_always_escalates_and_does_not_freeze():
    prediction = Prediction("compromised_card", 0.99, [("compromised_card", 0.99)])
    result = resolve_turn(prediction, get_profile("ava-rahman"), "please look at this", 0.30)
    assert result["escalated"] is True
    assert result["contained"] is False
    assert all(call["name"] != "freeze_card" for call in result["tool_calls"])


def test_lost_card_freezes_then_escalates():
    prediction = Prediction("lost_or_stolen_card", 0.93, [("lost_or_stolen_card", 0.93)])
    result = resolve_turn(prediction, get_profile("ava-rahman"), "please look at this", 0.55)
    assert result["escalated"] is True
    assert result["contained"] is False
    freeze = next(call for call in result["tool_calls"] if call["name"] == "freeze_card")
    assert freeze["output"]["frozen"] is True
    assert "froze" in result["reply"].lower()


def test_uncertain_lost_card_does_not_freeze_without_an_explicit_phrase():
    prediction = Prediction("lost_or_stolen_card", 0.22, [("lost_or_stolen_card", 0.22)])
    result = resolve_turn(prediction, get_profile("ava-rahman"), "please look at this", 0.55)
    assert result["escalated"] is True
    assert all(call["name"] != "freeze_card" for call in result["tool_calls"])


def test_explicit_stolen_phrase_freezes_even_when_the_model_disagrees():
    prediction = Prediction("card_arrival", 0.22, [("card_arrival", 0.22)])
    result = resolve_turn(prediction, get_profile("ava-rahman"), "Someone stole my card.", 0.55)
    assert result["escalated"] is True
    assert any(call["name"] == "freeze_card" and call["output"]["frozen"] for call in result["tool_calls"])


def test_fee_waiver_under_cap_is_applied_for_chloe():
    prediction = Prediction(
        "card_payment_fee_charged",
        0.91,
        [("card_payment_fee_charged", 0.91), ("extra_charge_on_statement", 0.04)],
    )
    result = resolve_turn(prediction, get_profile("chloe-nguyen"), "Why was I charged a fee?", 0.55)
    waiver = next(call for call in result["tool_calls"] if call["name"] == "apply_fee_waiver")
    assert waiver["output"]["applied"] is True
    assert waiver["output"]["amount_usd"] == 15.0
    assert result["contained"] is True
    assert result["tier"] == "guardrailed_action"


def test_fee_waiver_cap_blocks_benito_and_escalates():
    prediction = Prediction(
        "card_payment_fee_charged",
        0.91,
        [("card_payment_fee_charged", 0.91), ("cash_withdrawal_charge", 0.04)],
    )
    result = resolve_turn(prediction, get_profile("benito-alvarez"), "Why was I charged a fee?", 0.55)
    waiver = next(call for call in result["tool_calls"] if call["name"] == "apply_fee_waiver")
    assert waiver["output"]["applied"] is False
    assert waiver["output"]["reason"] == "over_cap"
    assert waiver["output"]["amount_usd"] == 40.0
    assert result["escalated"] is True
    assert any(check["id"] == "tool:apply_fee_waiver" and check["result"] == "block" for check in result["policy_checks"])


def test_cap_holds_even_if_the_fee_type_would_otherwise_qualify():
    profile = get_profile("chloe-nguyen")
    for txn in profile["transactions"]:
        if txn.get("fee"):
            txn["amount_usd"] = 40
            txn["fee_type"] = "foreign_transaction"
    result = apply_fee_waiver(profile)
    assert result["output"]["applied"] is False
    assert result["output"]["reason"] == "over_cap"
    assert not any(txn.get("waiver_of") for txn in profile["transactions"])


def test_ineligible_fee_type_is_blocked_under_the_cap():
    profile = get_profile("chloe-nguyen")
    for txn in profile["transactions"]:
        if txn.get("fee"):
            txn["amount_usd"] = 10
            txn["fee_type"] = "cash_advance"
    result = apply_fee_waiver(profile)
    assert result["output"]["applied"] is False
    assert result["output"]["reason"] == "fee_type"


def test_pin_unblock_clears_benito_and_refuses_a_frozen_card():
    blocked = Prediction("pin_blocked", 0.9, [("pin_blocked", 0.9)])
    cleared = resolve_turn(blocked, get_profile("benito-alvarez"), "My PIN is blocked.", 0.55)
    pin = next(call for call in cleared["tool_calls"] if call["name"] == "unblock_pin")
    assert pin["output"]["unblocked"] is True
    assert cleared["contained"] is True

    frozen = resolve_turn(blocked, get_profile("diego-morales"), "My PIN is blocked.", 0.55)
    refused = next(call for call in frozen["tool_calls"] if call["name"] == "unblock_pin")
    assert refused["output"]["unblocked"] is False
    assert refused["output"]["reason"] == "card_frozen"
    assert frozen["escalated"] is True


def test_keyword_blocks_a_fee_waiver_even_when_the_fee_is_eligible():
    prediction = Prediction("card_payment_fee_charged", 0.95, [("card_payment_fee_charged", 0.95)])
    result = resolve_turn(
        prediction,
        get_profile("chloe-nguyen"),
        "This fee is unacceptable. I want to speak to a manager.",
        0.55,
    )
    assert result["escalated"] is True
    assert all(call["name"] != "apply_fee_waiver" for call in result["tool_calls"])
    assert any(call["name"] == "lookup_fees" for call in result["tool_calls"])

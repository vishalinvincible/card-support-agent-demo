"""Multi-turn workbench: sandbox memory, follow-ups, isolation, and reset."""

import pytest
from fastapi.testclient import TestClient

from card_support.context import interpret_followup
from card_support.profiles import get_profile
from card_support.routing import Prediction, resolve_turn
from card_support.server import app

PROFILES = ("ava-rahman", "benito-alvarez", "chloe-nguyen", "diego-morales")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def _reset(client):
    client.post("/api/reset")
    yield
    client.post("/api/reset")


def _send(client, text, customer_id="ava-rahman", threshold=0.55):
    response = client.post(
        "/api/triage",
        json={"text": text, "customer_id": customer_id, "threshold": threshold},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _tool(body, name):
    return next(call for call in body["tool_calls"] if call["name"] == name)


def test_page_offers_a_chat_instead_of_a_single_turn(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "New conversation" in page.text
    assert "Enter sends" in page.text
    assert ">Send<" in page.text


def test_short_followups_use_the_prior_turn_only_when_it_explains_them():
    weak_loss = Prediction(
        "lost_or_stolen_card",
        0.18,
        [("lost_or_stolen_card", 0.18), ("card_payment_not_recognised", 0.16)],
    )
    delivery = [
        {
            "intent": "card_arrival",
            "topics": ["delivery"],
            "offers": ["freeze_if_lost"],
            "mutations": [],
            "escalated": False,
        }
    ]
    assert interpret_followup("yes freeze it", [], weak_loss) is None
    lost = interpret_followup("yes freeze it", delivery, weak_loss)
    assert lost is not None
    assert lost.intent == "lost_or_stolen_card"
    assert "card is lost" in lost.keyword_suffix
    agreed = interpret_followup(
        "yes",
        delivery,
        Prediction("lost_or_stolen_phone", 0.04, [("lost_or_stolen_phone", 0.04)]),
    )
    assert agreed is not None
    assert agreed.intent == "lost_or_stolen_card"
    assert interpret_followup("do not freeze it", delivery, weak_loss) is None
    assert interpret_followup(
        "yes",
        [{"topics": ["delivery"], "offers": ["freeze_if_lost", "waive_fee"]}],
        weak_loss,
    ) is None

    fee_turn = [{"intent": "card_payment_fee_charged", "topics": ["fee"], "offers": [], "mutations": []}]
    waive = interpret_followup(
        "waive it",
        fee_turn,
        Prediction("transfer_not_received_by_recipient", 0.22, [("transfer_not_received_by_recipient", 0.22)]),
    )
    assert waive is not None
    assert waive.intent == "card_payment_fee_charged"
    assert interpret_followup("waive it", [], weak_loss) is None

    already_clear = Prediction(
        "lost_or_stolen_card",
        0.9,
        [("lost_or_stolen_card", 0.9), ("card_linking", 0.01)],
    )
    assert interpret_followup("it's lost", delivery, already_clear) is None

    pin = interpret_followup(
        "clear the pin",
        [],
        Prediction("get_physical_card", 0.99, [("get_physical_card", 0.99), ("pin_blocked", 0.01)]),
    )
    assert pin is not None
    assert pin.intent == "pin_blocked"


def test_delivery_replies_use_each_profiles_own_ledger():
    prediction = Prediction("card_arrival", 0.9, [("card_arrival", 0.9)])
    replies = {
        profile_id: resolve_turn(prediction, get_profile(profile_id), "where is my card", 0.55)["reply"]
        for profile_id in PROFILES
    }
    assert len(set(replies.values())) == 4
    assert "there is no replacement in the mail" not in " ".join(replies.values())
    assert "Metro Market" in replies["ava-rahman"]
    assert "14 Aug 2026" in replies["ava-rahman"]
    assert "ATM 4th & Main" in replies["benito-alvarez"]
    assert "PIN on this card is blocked" in replies["benito-alvarez"]
    assert "2 Mar 2025" in replies["benito-alvarez"]
    assert "CloudBooks" in replies["chloe-nguyen"]
    assert "5501" in replies["chloe-nguyen"]
    assert "Contactless on the plastic is off" in replies["chloe-nguyen"]
    assert "6620" in replies["diego-morales"]
    assert "4 Dec 2026" in replies["diego-morales"]
    assert "9044" in replies["diego-morales"]
    assert "freeze" in replies["ava-rahman"].lower()
    assert "freeze it" not in replies["diego-morales"].lower()


def test_same_profile_dict_keeps_a_freeze_for_the_next_turn():
    profile = get_profile("ava-rahman")
    lost = Prediction("lost_or_stolen_card", 0.95, [("lost_or_stolen_card", 0.95)])
    first = resolve_turn(lost, profile, "My card is lost.", 0.55)
    freeze = _tool(first, "freeze_card")
    assert freeze["output"]["frozen"] is True
    assert freeze["output"]["already_frozen"] is False
    assert "I froze" in first["reply"]

    prior = {
        "turn_index": 1,
        "prior_topics": ["freeze"],
        "prior_intents": ["lost_or_stolen_card"],
        "mutations": ["freeze_card"],
        "prior_escalated": True,
    }
    pin = resolve_turn(
        Prediction("pin_blocked", 0.95, [("pin_blocked", 0.95)]),
        profile,
        "Please unblock my PIN.",
        0.55,
        prior=prior,
    )
    refused = _tool(pin, "unblock_pin")
    assert refused["output"]["reason"] == "card_frozen"
    assert "earlier in this chat" in pin["reply"]

    again = resolve_turn(lost, profile, "It is still lost.", 0.55, prior=prior)
    assert _tool(again, "freeze_card")["output"]["already_frozen"] is True
    assert "already frozen from earlier in this chat" in again["reply"]


def test_missing_card_then_lost_then_pin_and_passcode_see_the_freeze(client):
    opened = _send(client, "i have not received it the card")
    assert opened["intent"]["name"] == "card_arrival"
    assert opened["escalated"] is False
    assert "Metro Market" in opened["reply"]["text"]
    assert "freeze_if_lost" in opened["offers"]
    assert "in-memory" in opened["sandbox_note"].lower()
    assert "Nothing was saved" not in opened["sandbox_note"]

    lost = _send(client, "Yes, it's lost")
    assert lost["escalated"] is True
    assert any(call["name"] == "freeze_card" and call["output"]["frozen"] for call in lost["tool_calls"])
    assert lost["profile"]["frozen"] is True
    assert lost["handoff"]["card_last4"] == "4412"
    assert "froze" in lost["reply"]["text"].lower()

    pinned = _send(client, "My PIN is blocked.")
    assert _tool(pinned, "unblock_pin")["output"]["reason"] == "card_frozen"
    assert "earlier in this chat" in pinned["reply"]["text"]

    reset = _send(client, "reset my passcode")
    assert _tool(reset, "start_passcode_reset")["output"]["reason"] == "card_frozen"
    assert "earlier in this chat" in reset["reply"]["text"]

    repeated = _send(client, "yes freeze it")
    assert repeated["context"]["applied"] is True
    assert _tool(repeated, "freeze_card")["output"]["already_frozen"] is True
    assert "already frozen from earlier in this chat" in repeated["reply"]["text"]

    benito = _send(client, "Can I unblock my pin?", "benito-alvarez")
    assert _tool(benito, "unblock_pin")["output"]["unblocked"] is True
    assert benito["profile"]["frozen"] is False

    ava = client.get("/api/conversation", params={"customer_id": "ava-rahman"}).json()
    ben = client.get("/api/conversation", params={"customer_id": "benito-alvarez"}).json()
    assert [turn["query"] for turn in ava["turns"]] == [
        "i have not received it the card",
        "Yes, it's lost",
        "My PIN is blocked.",
        "reset my passcode",
        "yes freeze it",
    ]
    assert ava["profile"]["frozen"] is True
    assert [turn["query"] for turn in ben["turns"]] == ["Can I unblock my pin?"]
    assert ben["profile"]["pin_blocked"] is False
    assert all("Ava" not in turn["reply"]["text"] for turn in ben["turns"])


def test_yes_freeze_it_is_low_confidence_until_the_card_chat_explains_it(client):
    alone = _send(client, "yes freeze it")
    assert alone["context"]["applied"] is False
    assert all(call["name"] != "freeze_card" for call in alone["tool_calls"])
    assert alone["escalated"] is True

    client.post("/api/conversation/reset", json={"customer_id": "ava-rahman"})
    _send(client, "i have not received it the card")
    agreed = _send(client, "yes")
    assert agreed["context"]["applied"] is True
    assert agreed["intent"]["name"] == "lost_or_stolen_card"
    assert agreed["context"]["classifier_intent"] != "lost_or_stolen_card" or agreed["context"]["classifier_confidence"] < 0.55
    freeze = _tool(agreed, "freeze_card")
    assert freeze["output"]["frozen"] is True
    assert agreed["handoff"] is not None

    client.post("/api/conversation/reset", json={"customer_id": "ava-rahman"})
    _send(client, "How do I track my card?")
    explicit = _send(client, "yes freeze it")
    assert explicit["context"]["applied"] is True
    assert explicit["intent"]["name"] == "lost_or_stolen_card"
    assert _tool(explicit, "freeze_card")["output"]["already_frozen"] is False
    assert "I froze" in explicit["reply"]["text"]


def test_profiles_keep_separate_threads_and_reset_restores_one_sandbox(client):
    _send(client, "How do I track my card?", "ava-rahman")
    _send(client, "How do I track my card?", "benito-alvarez")
    second = _send(client, "where is my card", "ava-rahman")
    assert "still the same delivery record" in second["reply"]["text"]
    assert "Metro Market" in second["reply"]["text"]
    assert "ATM" not in second["reply"]["text"]

    ava = client.get("/api/conversation", params={"customer_id": "ava-rahman"}).json()
    ben = client.get("/api/conversation", params={"customer_id": "benito-alvarez"}).json()
    assert len(ava["turns"]) == 2
    assert len(ben["turns"]) == 1
    assert ben["turns"][0]["reply"]["text"] != ava["turns"][0]["reply"]["text"]
    assert "PIN on this card is blocked" in ben["turns"][0]["reply"]["text"]

    cleared = client.post("/api/conversation/reset", json={"customer_id": "ava-rahman"})
    assert cleared.status_code == 200
    body = cleared.json()
    assert body["turns"] == []
    assert body["profile"]["frozen"] is False
    assert body["profile"]["id"] == "ava-rahman"
    ben_after = client.get("/api/conversation", params={"customer_id": "benito-alvarez"}).json()
    assert len(ben_after["turns"]) == 1

    unknown = client.post("/api/conversation/reset", json={"customer_id": "not-a-person"})
    assert unknown.status_code == 400


def test_fee_waiver_and_transfer_cancel_persist_until_that_chat_is_reset(client):
    waived = _send(client, "Why was I charged a fee?", "chloe-nguyen")
    assert _tool(waived, "apply_fee_waiver")["output"]["applied"] is True
    assert _tool(waived, "apply_fee_waiver")["output"]["amount_usd"] == 15.0
    again = _send(client, "waive it", "chloe-nguyen")
    assert again["context"]["applied"] is True
    assert _tool(again, "apply_fee_waiver")["output"]["reason"] == "already_waived"
    assert "already waived" in again["reply"]["text"]
    assert _tool(again, "lookup_fees")["output"]["fees"][0]["waived"] is True

    benito = _send(client, "Why was I charged a fee?", "benito-alvarez")
    blocked = _tool(benito, "apply_fee_waiver")["output"]
    assert blocked["applied"] is False
    assert blocked["reason"] == "over_cap"
    assert blocked["amount_usd"] == 40.0
    repeat = _send(client, "credit the fee", "benito-alvarez")
    assert repeat["context"]["applied"] is True
    assert repeat["intent"]["name"] == "card_payment_fee_charged"
    assert _tool(repeat, "apply_fee_waiver")["output"]["reason"] == "over_cap"
    assert repeat["escalated"] is True
    assert "cap" in repeat["reply"]["text"].lower()

    cancelled = _send(client, "I want to cancel that transfer", "ava-rahman")
    assert _tool(cancelled, "cancel_pending_transfer")["output"]["cancelled"] is True
    assert _tool(cancelled, "cancel_pending_transfer")["output"]["amount_usd"] == 200.0
    empty = _send(client, "I want to cancel that transfer", "ava-rahman")
    assert _tool(empty, "cancel_pending_transfer")["output"]["reason"] == "nothing_pending"
    assert "already cancelled" in empty["reply"]["text"]

    client.post("/api/conversation/reset", json={"customer_id": "ava-rahman"})
    restored = _send(client, "I want to cancel that transfer", "ava-rahman")
    assert _tool(restored, "cancel_pending_transfer")["output"]["cancelled"] is True
    chloe = client.get("/api/conversation", params={"customer_id": "chloe-nguyen"}).json()
    assert len(chloe["turns"]) == 2
    assert chloe["profile"]["id"] == "chloe-nguyen"


def test_clear_the_pin_follows_the_words_and_then_remembers_it(client):
    cleared = _send(client, "clear the pin", "benito-alvarez")
    assert cleared["context"]["applied"] is True
    assert cleared["context"]["classifier_intent"] != "pin_blocked"
    assert cleared["intent"]["name"] == "pin_blocked"
    assert _tool(cleared, "unblock_pin")["output"]["unblocked"] is True
    second = _send(client, "clear the pin", "benito-alvarez")
    assert _tool(second, "unblock_pin")["output"]["reason"] == "not_blocked"
    assert "earlier in this chat" in second["reply"]["text"]


def test_full_reset_drops_every_chat(client):
    _send(client, "Someone stole my card and I need it blocked.", "ava-rahman")
    client.post("/api/reset")
    ava = client.get("/api/conversation", params={"customer_id": "ava-rahman"}).json()
    assert ava["turns"] == []
    assert ava["profile"]["frozen"] is False
    pinned = _send(client, "My PIN is blocked.", "ava-rahman")
    assert _tool(pinned, "unblock_pin")["output"]["reason"] == "not_blocked"

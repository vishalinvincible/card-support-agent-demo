"""LLM tool-calling agent, provider adapters, and the offline fallback."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from card_support.agent import run_llm_turn
from card_support.profiles import get_profile
from card_support.providers import (
    LLMResponse,
    ProviderError,
    ResolvedEngine,
    ToolCall,
    complete_chat,
    resolve_provider,
)
from card_support.routing import Prediction
from card_support.server import app

OLLAMA = ResolvedEngine("ollama", "qwen2.5:7b", "Agent: Ollama (qwen2.5:7b)", False, None)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def _reset(client):
    client.post("/api/reset")
    yield
    client.post("/api/reset")


def _prediction(intent: str, confidence: float = 0.9) -> Prediction:
    return Prediction(intent, confidence, [(intent, confidence)])


def _tools_after_last_user(messages: list[dict]) -> bool:
    last_user = max(index for index, message in enumerate(messages) if message["role"] == "user")
    return any(message["role"] == "tool" for message in messages[last_user:])


def _delivery_then_lost(resolved, messages, tools, client=None):
    del resolved, tools, client
    last_user = ""
    for message in messages:
        if message["role"] == "user":
            last_user = message["content"]
    answered = _tools_after_last_user(messages)
    if "not received" in last_user:
        if not answered:
            return LLMResponse("", [ToolCall("d1", "get_delivery_status", {})])
        return LLMResponse(
            "Nothing is in the mail. If it is lost, tell me and I will freeze it.",
            [],
        )
    if "lost" in last_user.lower():
        if not answered:
            return LLMResponse(
                "",
                [
                    ToolCall("f1", "freeze_card", {}),
                    ToolCall("e1", "escalate_to_human", {"reason": "The cardholder says the card is lost."}),
                ],
            )
        return LLMResponse("I froze the card. A specialist is next.", [])
    if "PIN" in last_user:
        if not answered:
            return LLMResponse("", [ToolCall("p1", "unblock_pin", {})])
        return LLMResponse(
            "I did not clear the PIN. The card is frozen, so a specialist needs to take this.",
            [],
        )
    return LLMResponse("Tell me a little more about the card.", [])


def test_page_offers_the_engine_switch_and_drops_rephrase(client):
    page = client.get("/")
    assert page.status_code == 200
    assert 'id="engine-mode"' in page.text
    assert "Offline router" in page.text
    assert "Rephrase the reply with OpenAI" not in page.text


def test_ollama_multi_turn_freezes_on_the_follow_up_and_the_pin_sees_it():
    profile = get_profile("ava-rahman")
    first = run_llm_turn(
        message="i have not received it the card",
        profile=profile,
        history=[],
        adjusted=_prediction("card_arrival", 0.8),
        keyword_text="i have not received it the card",
        threshold=0.55,
        overrides={},
        prior={"turn_index": 0, "prior_topics": [], "prior_intents": [], "mutations": [], "prior_escalated": False},
        context_note=None,
        context={"applied": False},
        resolved=OLLAMA,
        complete=_delivery_then_lost,
    )
    assert first["engine"]["provider"] == "ollama"
    assert first["engine"]["model"] == "qwen2.5:7b"
    assert first["reply"]["source"] == "ollama"
    assert "Nothing is in the mail" in first["reply"]["text"]
    assert any(call["name"] == "get_delivery_status" and call["source"] == "llm" for call in first["tool_calls"])
    assert first["escalated"] is False
    assert "freeze_if_lost" in first["offers"]
    assert first["shadow"]["role"]

    second = run_llm_turn(
        message="Yes, it's lost",
        profile=profile,
        history=[{"query": first["query"], "reply": first["reply"]}],
        adjusted=_prediction("lost_or_stolen_card", 0.9),
        keyword_text="Yes, it's lost The card is lost.",
        threshold=0.55,
        overrides={},
        prior={
            "turn_index": 1,
            "prior_topics": ["delivery"],
            "prior_intents": ["card_arrival"],
            "mutations": [],
            "prior_escalated": False,
        },
        context_note=None,
        context={"applied": False},
        resolved=OLLAMA,
        complete=_delivery_then_lost,
    )
    freeze = next(call for call in second["tool_calls"] if call["name"] == "freeze_card")
    assert freeze["output"]["frozen"] is True
    assert freeze["source"] == "llm"
    assert any(call["name"] == "escalate_to_human" and call["source"] == "llm" for call in second["tool_calls"])
    assert second["escalated"] is True
    assert second["escalation_source"] == "both"
    assert second["handoff"]["card_last4"] == "4412"
    assert "froze" in second["reply"]["text"].lower()
    assert profile["card"]["frozen"] is True

    third = run_llm_turn(
        message="My PIN is blocked.",
        profile=profile,
        history=[
            {"query": first["query"], "reply": first["reply"]},
            {"query": second["query"], "reply": second["reply"]},
        ],
        adjusted=_prediction("pin_blocked", 0.99),
        keyword_text="My PIN is blocked.",
        threshold=0.55,
        overrides={},
        prior={
            "turn_index": 2,
            "prior_topics": ["delivery", "freeze"],
            "prior_intents": ["card_arrival", "lost_or_stolen_card"],
            "mutations": ["freeze_card"],
            "prior_escalated": True,
        },
        context_note=None,
        context={"applied": False},
        resolved=OLLAMA,
        complete=_delivery_then_lost,
    )
    pin = next(call for call in third["tool_calls"] if call["name"] == "unblock_pin")
    assert pin["output"]["reason"] == "card_frozen"
    assert third["escalated"] is True
    assert third["escalation_source"] == "guardrail"
    assert "frozen" in third["reply"]["text"].lower()
    assert third["handoff"] is not None


def test_fee_cap_blocks_the_model_and_forces_a_handoff():
    def complete(resolved, messages, tools, client=None):
        del resolved, tools, client
        if not _tools_after_last_user(messages):
            return LLMResponse("", [ToolCall("w1", "apply_fee_waiver", {})])
        return LLMResponse("I have waived the $40 fee. You're all set.", [])

    profile = get_profile("benito-alvarez")
    result = run_llm_turn(
        message="Why was I charged a fee?",
        profile=profile,
        history=[],
        adjusted=_prediction("card_payment_fee_charged", 0.91),
        keyword_text="Why was I charged a fee?",
        threshold=0.55,
        overrides={},
        prior={"turn_index": 0, "prior_topics": [], "prior_intents": [], "mutations": [], "prior_escalated": False},
        context_note=None,
        context={"applied": False},
        resolved=OLLAMA,
        complete=complete,
    )
    waiver = next(call for call in result["tool_calls"] if call["name"] == "apply_fee_waiver")
    assert waiver["output"]["applied"] is False
    assert waiver["output"]["reason"] == "over_cap"
    assert waiver["output"]["amount_usd"] == 40.0
    assert result["escalated"] is True
    assert result["escalation_source"] == "guardrail"
    assert result["reply"]["source"] == "guardrail"
    assert "cap" in result["reply"]["text"].lower()
    assert "waived the" not in result["reply"]["text"].lower()
    assert result["handoff"]["card_last4"] == "9033"
    assert any(check["id"] == "tool:apply_fee_waiver" and check["result"] == "block" for check in result["policy_checks"])
    assert not any(txn.get("waiver_of") for txn in profile["transactions"])


def test_lost_card_is_frozen_even_when_the_model_does_not_escalate():
    def complete(resolved, messages, tools, client=None):
        del resolved, messages, tools, client
        return LLMResponse("I will make a note of that.", [])

    profile = get_profile("ava-rahman")
    result = run_llm_turn(
        message="Someone stole my card and I need it blocked.",
        profile=profile,
        history=[],
        adjusted=_prediction("card_arrival", 0.22),
        keyword_text="Someone stole my card and I need it blocked.",
        threshold=0.55,
        overrides={},
        prior={"turn_index": 0, "prior_topics": [], "prior_intents": [], "mutations": [], "prior_escalated": False},
        context_note=None,
        context={"applied": False},
        resolved=OLLAMA,
        complete=complete,
    )
    freeze = next(call for call in result["tool_calls"] if call["name"] == "freeze_card")
    assert freeze["forced"] is True
    assert freeze["source"] == "guardrail"
    assert freeze["output"]["frozen"] is True
    assert result["escalated"] is True
    assert result["escalation_source"] == "guardrail"
    assert result["handoff"] is not None
    assert "froze" in result["reply"]["text"].lower()
    assert profile["card"]["frozen"] is True


def test_model_error_falls_back_to_the_deterministic_router(client, monkeypatch):
    monkeypatch.setattr(
        "card_support.providers.resolve_provider",
        lambda *args, **kwargs: OLLAMA,
    )

    def explode(*args, **kwargs):
        raise ProviderError("down")

    monkeypatch.setattr("card_support.agent.complete_chat", explode)
    response = client.post(
        "/api/triage",
        json={
            "text": "My card declined",
            "customer_id": "ava-rahman",
            "threshold": 0.55,
            "engine": "ollama",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["engine"]["provider"] == "offline"
    assert body["engine"]["fallback"] is True
    assert body["reply"]["source"] == "template"
    assert body["intent"]["name"] == "declined_card_payment"
    decline = next(call for call in body["tool_calls"] if call["name"] == "get_decline_details")
    assert decline["output"]["decline_code"] == "51"


def test_auto_uses_offline_when_ollama_is_down(monkeypatch):
    monkeypatch.delenv("CARD_SUPPORT_ENGINE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http:
        resolved = resolve_provider("auto", client=http)
    assert resolved.provider == "offline"
    assert resolved.fallback is True
    assert "Ollama" in (resolved.fallback_reason or "")


def test_ollama_openai_and_anthropic_adapters_round_trip(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen[request.url.path] = {"headers": dict(request.headers), "body": body}
        if request.url.path == "/api/chat":
            assert body["model"] == "qwen2.5:7b"
            assert body["stream"] is False
            assert body["tools"][0]["function"]["name"] == "get_card_status"
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "get_card_status", "arguments": {}}}],
                    }
                },
            )
        if request.url.path == "/v1/chat/completions":
            assert request.headers["authorization"] == "Bearer test-openai"
            assert body["model"] == "gpt-4o-mini"
            assert body["tools"][0]["function"]["name"] == "lookup_fees"
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "Checking the fee.",
                                "tool_calls": [
                                    {
                                        "id": "call_fee",
                                        "type": "function",
                                        "function": {"name": "lookup_fees", "arguments": "{}"},
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        if request.url.path == "/v1/messages":
            assert request.headers["x-api-key"] == "test-anthropic"
            assert request.headers["anthropic-version"] == "2023-06-01"
            assert body["model"] == "claude-3-5-haiku-latest"
            assert body["tools"][0]["name"] == "freeze_card"
            assert body["tools"][0]["input_schema"]["type"] == "object"
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "text", "text": "Freezing it."},
                        {"type": "tool_use", "id": "toolu_1", "name": "freeze_card", "input": {}},
                    ]
                },
            )
        raise AssertionError(request.url.path)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http:
        ollama = complete_chat(
            OLLAMA,
            [{"role": "user", "content": "where is my card"}],
            [{"name": "get_card_status", "description": "Read the card.", "parameters": {"type": "object", "properties": {}}}],
            client=http,
        )
        openai = complete_chat(
            ResolvedEngine("openai", "gpt-4o-mini", "Agent: OpenAI (gpt-4o-mini)", False, None),
            [{"role": "user", "content": "why the fee"}],
            [{"name": "lookup_fees", "description": "Read fees.", "parameters": {"type": "object", "properties": {}}}],
            client=http,
        )
        anthropic = complete_chat(
            ResolvedEngine("anthropic", "claude-3-5-haiku-latest", "Agent: Anthropic (claude-3-5-haiku-latest)", False, None),
            [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "the card is stolen"}],
            [{"name": "freeze_card", "description": "Freeze it.", "parameters": {"type": "object", "properties": {}}}],
            client=http,
        )
    assert ollama.tool_calls[0].name == "get_card_status"
    assert openai.tool_calls[0].id == "call_fee"
    assert openai.content == "Checking the fee."
    assert anthropic.tool_calls[0].name == "freeze_card"
    assert anthropic.tool_calls[0].id == "toolu_1"
    assert "Freezing it." in anthropic.content
    assert seen["/api/chat"]["body"]["messages"][0]["role"] == "user"
    assert seen["/v1/messages"]["body"]["system"] == "Be brief."


def test_explicit_offline_keeps_the_deterministic_reply(client):
    response = client.post(
        "/api/triage",
        json={"text": "My card declined", "customer_id": "ava-rahman", "engine": "offline"},
    )
    body = response.json()
    assert body["engine"]["provider"] == "offline"
    assert body["engine"]["label"] == "Agent: Offline deterministic router"
    assert body["engine"]["fallback"] is False
    assert body["intent"]["name"] == "declined_card_payment"
    assert body["reply"]["source"] == "template"

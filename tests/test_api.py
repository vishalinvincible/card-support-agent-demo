"""HTTP desk: triage, P&L, eval, upload, and reset."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from card_support.server import app

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_TRIAGE = ROOT / "src" / "card_support" / "samples" / "sample_triage.csv"
SAMPLE_LABELED = ROOT / "src" / "card_support" / "samples" / "sample_labeled.csv"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def _reset(client):
    client.post("/api/reset")
    yield
    client.post("/api/reset")


def test_health_and_home_page(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["ok"] is True
    page = client.get("/")
    assert page.status_code == 200
    assert "Card Desk" in page.text
    assert "Book a free 20-minute call" in page.text
    assert "\u2014" not in page.text
    assert "\u2013" not in page.text


def test_bootstrap_lists_profiles_and_the_full_policy(client):
    body = client.get("/api/bootstrap").json()
    assert len(body["profiles"]) == 4
    assert all(profile["synthetic"] for profile in body["profiles"])
    assert body["intent_count"] == 77
    assert body["core_card_count"] == 25
    assert len(body["policy"]) == 77
    assert body["defaults"]["threshold"] == pytest.approx(0.55)


def test_triage_decline_and_stolen_card(client):
    declined = client.post(
        "/api/triage",
        json={"text": "My credit card was declined.", "customer_id": "ava-rahman", "threshold": 0.55},
    )
    assert declined.status_code == 200
    body = declined.json()
    assert body["intent"]["name"] == "declined_card_payment"
    assert body["tier"] == "guardrailed_action"
    decline = next(call for call in body["tool_calls"] if call["name"] == "get_decline_details")
    assert decline["output"]["decline_code"] == "51"
    assert body["reply"]["source"] == "template"
    assert body["handoff"] is None

    stolen = client.post(
        "/api/triage",
        json={
            "text": "Someone stole my card and I need it blocked.",
            "customer_id": "ava-rahman",
            "threshold": 0.55,
        },
    )
    stolen_body = stolen.json()
    assert stolen_body["escalated"] is True
    assert any(call["name"] == "freeze_card" and call["output"]["frozen"] for call in stolen_body["tool_calls"])
    assert stolen_body["handoff"]["card_last4"] == "4412"


def test_high_threshold_and_bad_inputs(client):
    vague = client.post(
        "/api/triage",
        json={"text": "hello", "customer_id": "ava-rahman", "threshold": 0.95},
    )
    body = vague.json()
    assert body["escalated"] is True
    assert any(check["id"] == "confidence" and check["result"] == "block" for check in body["policy_checks"])

    missing = client.post("/api/triage", json={"text": "   ", "customer_id": "ava-rahman"})
    assert missing.status_code == 400
    unknown = client.post("/api/triage", json={"text": "where is my card", "customer_id": "not-a-person"})
    assert unknown.status_code == 400
    assert "Unknown customer_id" in unknown.json()["detail"]


def test_eval_and_simulate_use_the_banking77_holdout(client):
    evaluation = client.get("/api/eval").json()
    assert evaluation["dataset_id"] == "banking77"
    assert evaluation["rows"] == 3080
    assert evaluation["accuracy"] >= 0.89
    assert evaluation["macro_f1"] >= 0.88
    assert evaluation["brier"] <= 0.20
    assert evaluation["high_risk_recall"] >= 0.95
    assert evaluation["high_risk_support"] > 0

    summary = (ROOT / "src" / "card_support" / "artifacts" / "eval_summary.json").read_text(encoding="utf-8")
    import json

    committed = json.loads(summary)
    assert committed["test_rows"] == 3080
    assert committed["train_rows"] == 10003
    assert abs(evaluation["accuracy"] - committed["accuracy"]) < 1e-6
    assert abs(evaluation["high_risk_recall"] - committed["high_risk_recall"]) < 1e-4

    simulated = client.post(
        "/api/simulate",
        json={"monthly_volume": 50000, "human_cost": 12, "auto_cost": 0.35, "threshold": 0.55},
    )
    assert simulated.status_code == 200
    payload = simulated.json()
    assert payload["rows"] == 3080
    assert payload["curve"]
    assert payload["annual_savings"] > 0
    assert "Illustrative" in payload["assumptions_note"]
    bad = client.post("/api/simulate", json={"monthly_volume": 10, "human_cost": 12, "auto_cost": 0.35, "threshold": 0.99})
    assert bad.status_code == 400


def test_batch_upload_jsonl_and_csv_validation(client):
    missing = client.get("/api/upload/scored.csv")
    assert missing.status_code == 404

    bad = client.post(
        "/api/upload/batch",
        files={"file": ("notes.csv", b"foo,bar\n1,2\n", "text/csv")},
    )
    assert bad.status_code == 400
    assert "text" in bad.json()["detail"].lower()

    empty = client.post("/api/upload/batch", files={"file": ("empty.csv", b"", "text/csv")})
    assert empty.status_code == 400

    jsonl = (
        '{"text":"Where is my new card?","intent":"card_arrival","customer_id":"diego-morales"}\n'
        '{"text":"My card was declined at the store","intent":"declined_card_payment"}\n'
    )
    scored = client.post(
        "/api/upload/batch?threshold=0.55",
        files={"file": ("batch.jsonl", jsonl.encode(), "application/jsonl")},
    )
    assert scored.status_code == 200
    body = scored.json()
    assert body["total_rows"] == 2
    assert body["labeled_rows"] == 2
    assert "auto_resolve_pct" in body
    download = client.get("/api/upload/scored.csv")
    assert download.status_code == 200
    assert "intent_pred" in download.text.splitlines()[0]
    assert "Where is my new card?" in download.text

    sample = client.post(
        "/api/upload/batch",
        files={"file": ("sample_triage.csv", SAMPLE_TRIAGE.read_bytes(), "text/csv")},
    )
    assert sample.status_code == 200
    assert sample.json()["total_rows"] == 15
    assert sample.json()["accuracy"] is not None


def test_custom_train_hot_swap_and_reset(client):
    too_small = client.post(
        "/api/upload/train",
        files={"file": ("tiny.csv", b"text,intent\nhello,card_arrival\n", "text/csv")},
    )
    assert too_small.status_code == 400
    assert "at least" in too_small.json()["detail"].lower()

    conflict = "\n".join(
        [
            "text,intent,routing_tier",
            "one,card_arrival,auto_resolve",
            "two,card_arrival,escalate",
            "three,card_arrival,auto_resolve",
            "four,card_arrival,auto_resolve",
            "five,pin_blocked,guardrailed_action",
            "six,pin_blocked,guardrailed_action",
            "seven,pin_blocked,guardrailed_action",
            "eight,pin_blocked,guardrailed_action",
        ]
    )
    bad_tiers = client.post(
        "/api/upload/train",
        files={"file": ("conflict.csv", conflict.encode(), "text/csv")},
    )
    assert bad_tiers.status_code == 400
    assert "conflicting" in bad_tiers.json()["detail"].lower()

    trained = client.post(
        "/api/upload/train",
        files={"file": ("sample_labeled.csv", SAMPLE_LABELED.read_bytes(), "text/csv")},
    )
    assert trained.status_code == 200, trained.text
    body = trained.json()
    assert body["test_rows"] > 0
    assert body["train_rows"] > body["test_rows"]
    assert body["evaluation"]["dataset_id"] == "custom"
    assert body["evaluation"]["accuracy"] is not None

    live = client.get("/api/eval").json()
    assert live["dataset_id"] == "custom"
    triage = client.post(
        "/api/triage",
        json={"text": "My card was declined at the grocery store.", "customer_id": "ava-rahman", "threshold": 0.55},
    )
    assert triage.status_code == 200
    assert triage.json()["intent"]["name"]

    banking = client.post(
        "/api/simulate",
        json={"monthly_volume": 1000, "human_cost": 12, "auto_cost": 0.35, "threshold": 0.55, "dataset": "banking77"},
    )
    assert banking.status_code == 200
    assert banking.json()["dataset_id"] == "banking77"
    assert banking.json()["rows"] == 3080

    reset = client.post("/api/reset")
    assert reset.status_code == 200
    assert reset.json()["model_custom"] is False
    restored = client.get("/api/eval").json()
    assert restored["dataset_id"] == "banking77"
    assert restored["rows"] == 3080


def test_sample_downloads(client):
    triage = client.get("/api/samples/triage.csv")
    labeled = client.get("/api/samples/labeled.csv")
    assert triage.status_code == 200
    assert labeled.status_code == 200
    assert "text,intent,customer_id" in triage.text.splitlines()[0]
    assert "routing_tier" in labeled.text.splitlines()[0]
    missing = client.get("/api/samples/nope.csv")
    assert missing.status_code == 404

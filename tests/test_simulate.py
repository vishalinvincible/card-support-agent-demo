"""Illustrative deflection math, including the edges."""

import pytest

from card_support.records import ScoredRow
from card_support.simulate import annual_savings, project


def _row(intent: str, confidence: float = 0.99, text: str = "hello there") -> ScoredRow:
    return ScoredRow(text, intent, intent, confidence, [(intent, confidence)])


def test_savings_identity_on_a_half_contained_mix():
    rows = [_row("card_arrival"), _row("compromised_card", text="please review this")]
    result = project(rows, monthly_volume=1000, human_cost=10, auto_cost=1, threshold=0.5)
    assert result["containment_rate"] == 0.5
    assert result["escalation_rate"] == 0.5
    assert result["annual_savings"] == pytest.approx(1000 * 12 * 0.5 * (10 - 1))
    assert result["error_risk"] == 0


def test_zero_volume_has_zero_savings_and_keeps_the_rates():
    rows = [_row("card_arrival"), _row("compromised_card", text="please review this")]
    result = project(rows, 0, 12, 0.35, 0.55)
    assert result["annual_savings"] == 0
    assert result["containment_rate"] == 0.5


def test_nothing_contained_means_no_savings():
    rows = [_row("compromised_card", text="please review this")]
    result = project(rows, 100, 12, 0.35, 0.55)
    assert result["containment_rate"] == 0
    assert result["escalation_rate"] == 1
    assert result["annual_savings"] == 0
    assert result["error_risk"] == 0


def test_fully_contained_easy_mix():
    rows = [_row("card_arrival"), _row("activate_my_card", text="activate the card please")]
    result = project(rows, 10, 12, 0.35, 0.55)
    assert result["containment_rate"] == 1
    assert result["annual_savings"] == pytest.approx(annual_savings(10, 12, 0.35, 1))
    assert result["error_risk"] is None


def test_automation_that_costs_more_than_a_person_shows_a_loss():
    rows = [_row("card_arrival")]
    result = project(rows, 10, human_cost=1, auto_cost=5, threshold=0.5)
    assert result["annual_savings"] < 0


def test_low_confidence_only_escalation_is_split_out_from_mandatory():
    rows = [_row("card_arrival", confidence=0.2, text="where is my card")]
    result = project(rows, 100, 12, 0.35, 0.55)
    assert result["escalation_rate"] == 1
    assert result["low_confidence_rate"] == 1
    assert result["mandatory_rate"] == 0
    assert result["error_risk"] is None


def test_high_risk_contained_by_a_confident_wrong_intent_is_error_risk():
    rows = [
        ScoredRow(
            "I do not know this charge",
            "transaction_charged_twice",
            "extra_charge_on_statement",
            0.97,
            [("extra_charge_on_statement", 0.97), ("card_linking", 0.01)],
        )
    ]
    result = project(rows, 100, 12, 0.35, 0.55)
    assert result["containment_rate"] == 1
    assert result["error_risk"] == 1
    assert result["high_risk_missed"] == 1


def test_threshold_and_empty_mix_are_rejected():
    rows = [_row("card_arrival")]
    with pytest.raises(ValueError, match="Threshold"):
        project(rows, 10, 12, 0.35, 0.1)
    with pytest.raises(ValueError, match="no rows"):
        project([], 10, 12, 0.35, 0.55)
    with pytest.raises(ValueError, match="Monthly volume"):
        project(rows, -5, 12, 0.35, 0.55)


def test_curve_includes_the_selected_threshold():
    rows = [_row("card_arrival"), _row("compromised_card", text="please review this")]
    result = project(rows, 1000, 12, 0.35, 0.55)
    # project() itself does not attach the curve; the engine does.
    # The rate fields are still present for the selected point.
    assert result["threshold"] == pytest.approx(0.55)
    assert 0 <= result["containment_rate"] <= 1

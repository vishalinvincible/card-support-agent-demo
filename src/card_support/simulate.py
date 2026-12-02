"""Illustrative call-center deflection math.

A contained call costs the automated rate.
An escalated call costs the human rate.
Baseline is every call handled by a person.

Annual savings equal contained calls per year times the gap between those rates.

The volume and the two costs are assumptions for the conversation. They are
not a forecast and not a quote.
"""

from __future__ import annotations

from collections import Counter

from card_support.config import THRESHOLD_MAX, THRESHOLD_MIN, THRESHOLD_STEP
from card_support.policy import TIER_AUTO, TIER_ESCALATE, TIER_GUARD
from card_support.routing import decide


def _as_float(value, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be a finite number.")
    return number


def validate_pnl(volume, human_cost, auto_cost, threshold) -> tuple[float, float, float, float]:
    volume_n = _as_float(volume, "Monthly volume")
    human_n = _as_float(human_cost, "Human cost")
    auto_n = _as_float(auto_cost, "Automated cost")
    threshold_n = _as_float(threshold, "Threshold")
    if volume_n < 0 or volume_n > 10_000_000:
        raise ValueError("Monthly volume must be between 0 and 10,000,000.")
    if human_n < 0 or human_n > 500:
        raise ValueError("Human cost must be between 0 and 500.")
    if auto_n < 0 or auto_n > 500:
        raise ValueError("Automated cost must be between 0 and 500.")
    if threshold_n < THRESHOLD_MIN or threshold_n > THRESHOLD_MAX:
        raise ValueError(
            f"Threshold must be between {THRESHOLD_MIN:.2f} and {THRESHOLD_MAX:.2f}."
        )
    return volume_n, human_n, auto_n, threshold_n


def route_stats(
    rows: list,
    threshold: float,
    overrides: dict[str, str] | None = None,
    policies: dict | None = None,
) -> dict:
    if not rows:
        raise ValueError("There are no rows to simulate.")
    contained = 0
    mandatory = 0
    low_only = 0
    high_total = 0
    high_miss = 0
    freeze_handoffs = 0
    tiers: Counter[str] = Counter()
    for row in rows:
        decision = decide(
            row.pred_intent,
            row.confidence,
            row.top3,
            row.text,
            threshold,
            overrides,
            policies,
        )
        if decision.contained:
            contained += 1
        elif "low_confidence" in decision.reason_codes and not any(
            code != "low_confidence" for code in decision.reason_codes
        ):
            low_only += 1
        else:
            mandatory += 1
        if "explicit_freeze" in decision.reason_codes or (
            decision.policy and "freeze_card" in decision.policy.tools and decision.escalated
        ):
            freeze_handoffs += 1
        if row.true_intent and _row_is_high_risk(row, overrides, policies):
            high_total += 1
            if not decision.escalated:
                high_miss += 1
        tiers[decision.tier] += 1
    total = len(rows)
    containment_rate = contained / total
    escalation_rate = (mandatory + low_only) / total
    return {
        "rows": total,
        "contained": contained,
        "containment_rate": containment_rate,
        "escalation_rate": escalation_rate,
        "mandatory_rate": mandatory / total,
        "low_confidence_rate": low_only / total,
        "mandatory_count": mandatory,
        "low_confidence_count": low_only,
        "high_risk_rows": high_total,
        "high_risk_missed": high_miss,
        "error_risk": None if high_total == 0 else high_miss / high_total,
        "freeze_handoffs": freeze_handoffs,
        "auto_resolve_count": tiers[TIER_AUTO],
        "guardrailed_count": tiers[TIER_GUARD],
        "escalated_count": tiers[TIER_ESCALATE],
        "auto_resolve_pct": tiers[TIER_AUTO] / total,
        "guardrailed_pct": tiers[TIER_GUARD] / total,
        "escalated_pct": tiers[TIER_ESCALATE] / total,
    }


def _row_is_high_risk(row, overrides: dict[str, str] | None, policies: dict | None = None) -> bool:
    from card_support.policy import is_high_risk

    return is_high_risk(row.true_intent, overrides, policies)


def annual_savings(monthly_volume: float, human_cost: float, auto_cost: float, containment_rate: float) -> float:
    contained_calls = monthly_volume * 12 * containment_rate
    return contained_calls * (human_cost - auto_cost)


def project(
    rows: list,
    monthly_volume: float,
    human_cost: float,
    auto_cost: float,
    threshold: float,
    overrides: dict[str, str] | None = None,
    policies: dict | None = None,
) -> dict:
    volume, human, auto, threshold_n = validate_pnl(monthly_volume, human_cost, auto_cost, threshold)
    stats = route_stats(rows, threshold_n, overrides, policies)
    savings = annual_savings(volume, human, auto, stats["containment_rate"])
    baseline = volume * 12 * human
    with_desk = baseline - savings
    return {
        **stats,
        "threshold": threshold_n,
        "monthly_volume": volume,
        "human_cost": human,
        "auto_cost": auto,
        "annual_baseline_cost": baseline,
        "annual_desk_cost": with_desk,
        "annual_savings": savings,
        "assumptions_note": (
            "Illustrative assumptions. Monthly volume and cost per call are round numbers "
            "for the conversation. They are not a forecast, a quote, or a client result. "
            "A contained call costs the automated rate. An escalated call costs the human rate. "
            "Ledger rules such as the $25 fee cap are enforced in the live workbench, not in this mix, "
            "because they depend on a specific account."
        ),
    }


def threshold_curve(
    rows: list,
    monthly_volume: float,
    human_cost: float,
    auto_cost: float,
    selected: float,
    overrides: dict[str, str] | None = None,
    policies: dict | None = None,
) -> list[dict]:
    points = []
    seen = set()
    value = THRESHOLD_MIN
    while value <= THRESHOLD_MAX + 1e-9:
        points.append(round(value, 2))
        seen.add(round(value, 2))
        value += THRESHOLD_STEP
    selected_r = round(float(selected), 2)
    if selected_r not in seen and THRESHOLD_MIN <= selected_r <= THRESHOLD_MAX:
        points.append(selected_r)
    curve = []
    for point in sorted(points):
        stats = project(rows, monthly_volume, human_cost, auto_cost, point, overrides, policies)
        curve.append(
            {
                "threshold": point,
                "containment_rate": stats["containment_rate"],
                "escalation_rate": stats["escalation_rate"],
                "annual_savings": stats["annual_savings"],
                "error_risk": stats["error_risk"],
                "selected": abs(point - round(float(selected), 2)) < 1e-9,
            }
        )
    return curve


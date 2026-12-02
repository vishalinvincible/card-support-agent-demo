"""Intent policy for all 77 Banking77 labels.

Tiers
-----
auto_resolve
    Low-risk information or a self-service step. The call counts as contained.
guardrailed_action
    A narrow server-side tool may run. Caps and status checks are enforced in code.
escalate
    A person must take the call. Lost or stolen cards freeze first, then escalate.
    Those calls are not counted as contained.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

TIER_AUTO = "auto_resolve"
TIER_GUARD = "guardrailed_action"
TIER_ESCALATE = "escalate"

TIER_LABELS = {
    TIER_AUTO: "Auto-Resolve",
    TIER_GUARD: "Guardrailed Action",
    TIER_ESCALATE: "Human Escalation",
}

ROUTING_TIERS = frozenset({TIER_AUTO, TIER_GUARD, TIER_ESCALATE})


@dataclass(frozen=True)
class IntentPolicy:
    tier: str
    always_escalate: bool
    tools: tuple[str, ...]
    core_card: bool
    high_risk: bool
    summary: str

    @property
    def tier_label(self) -> str:
        if "freeze_card" in self.tools or "freeze_wallet" in self.tools:
            return "Freeze, then human escalation"
        return TIER_LABELS[self.tier]


def _auto(summary: str, tools: tuple[str, ...] = (), core: bool = False) -> IntentPolicy:
    return IntentPolicy(TIER_AUTO, False, tools, core, False, summary)


def _guard(summary: str, tools: tuple[str, ...], core: bool = False) -> IntentPolicy:
    return IntentPolicy(TIER_GUARD, False, tools, core, False, summary)


def _escalate(summary: str, tools: tuple[str, ...] = (), core: bool = False) -> IntentPolicy:
    return IntentPolicy(TIER_ESCALATE, True, tools, core, True, summary)


def _freeze(summary: str, tool: str, core: bool = False) -> IntentPolicy:
    return IntentPolicy(TIER_ESCALATE, True, (tool,), core, True, summary)


# Every official Banking77 category, including the label that ends in "?".
POLICIES: dict[str, IntentPolicy] = {
    "activate_my_card": _auto(
        "Tell the caller how to activate the card. Confirm the card status first.",
        ("get_card_status",),
        True,
    ),
    "age_limit": _auto("Explain the age rule for an account. No account change."),
    "apple_pay_or_google_pay": _auto(
        "Explain how to add the card to Apple Pay or Google Pay.",
        ("get_card_status",),
        True,
    ),
    "atm_support": _auto("Explain which ATMs work with the card."),
    "automatic_top_up": _auto("Explain how automatic top up works."),
    "balance_not_updated_after_bank_transfer": _guard(
        "Look up the transfer before telling the caller the balance is final.",
        ("get_transfer_status",),
    ),
    "balance_not_updated_after_cheque_or_cash_deposit": _guard(
        "Look up the deposit before telling the caller the balance is final.",
        ("get_transfer_status",),
    ),
    "beneficiary_not_allowed": _escalate(
        "A refused beneficiary can be a compliance hold. A specialist reviews it."
    ),
    "cancel_transfer": _guard(
        "Cancel only when the transfer is still pending.",
        ("get_transfer_status", "cancel_pending_transfer"),
    ),
    "card_about_to_expire": _auto(
        "Explain expiry and whether a replacement is already on the way.",
        ("get_delivery_status",),
        True,
    ),
    "card_acceptance": _auto(
        "Explain where the card is accepted.",
        ("get_card_status",),
    ),
    "card_arrival": _auto(
        "Answer with the delivery record. Do not treat a late card as lost unless the caller says so.",
        ("get_delivery_status",),
        True,
    ),
    "card_delivery_estimate": _auto(
        "Give the shipment estimate from the delivery record.",
        ("get_delivery_status",),
        True,
    ),
    "card_linking": _auto(
        "Explain how to link the card. Confirm it is active first.",
        ("get_card_status",),
        True,
    ),
    "card_not_working": _guard(
        "Run a card status check before suggesting a retry.",
        ("get_card_status",),
        True,
    ),
    "card_payment_fee_charged": _guard(
        "Look up the fee and waive it only when the server cap and fee type allow it.",
        ("lookup_fees", "apply_fee_waiver"),
        True,
    ),
    "card_payment_not_recognised": _escalate(
        "An unrecognized card payment is a dispute. Do not decide it on this desk.",
        ("get_recent_transactions",),
        True,
    ),
    "card_payment_wrong_exchange_rate": _escalate(
        "A wrong exchange rate on a card payment is a billing dispute.",
        ("get_recent_transactions",),
    ),
    "card_swallowed": _escalate(
        "A card kept by an ATM needs a person to confirm the capture and order a replacement.",
        ("get_card_status",),
        True,
    ),
    "cash_withdrawal_charge": _auto(
        "Explain cash withdrawal charges from the posted transactions.",
        ("get_recent_transactions",),
    ),
    "cash_withdrawal_not_recognised": _escalate(
        "An unrecognized cash withdrawal is treated as fraud until a specialist reviews it.",
        ("get_recent_transactions",),
        True,
    ),
    "change_pin": _auto(
        "Give the self-service steps for a PIN change. Do not set a new PIN in chat.",
        ("get_card_status",),
        True,
    ),
    "compromised_card": _escalate(
        "A compromised card goes straight to a specialist. This desk does not auto-freeze it.",
        ("get_card_status", "get_recent_transactions"),
        True,
    ),
    "contactless_not_working": _guard(
        "Check whether contactless is enabled before troubleshooting.",
        ("get_card_status",),
        True,
    ),
    "country_support": _auto("Explain country coverage. No account change."),
    "declined_card_payment": _guard(
        "Read the decline code and the reason. Do not override the decline.",
        ("get_decline_details",),
        True,
    ),
    "declined_cash_withdrawal": _guard(
        "Read the ATM decline code. Do not override the decline.",
        ("get_decline_details",),
        True,
    ),
    "declined_transfer": _guard(
        "Read the transfer decline before advising a retry.",
        ("get_transfer_status",),
    ),
    "direct_debit_payment_not_recognised": _escalate(
        "An unrecognized direct debit is a dispute.",
        ("get_recent_transactions",),
    ),
    "disposable_card_limits": _auto(
        "Explain disposable virtual card limits.",
        ("get_card_status",),
    ),
    "edit_personal_details": _guard(
        "Block in-chat edits. Send the caller to the verified profile flow.",
        ("block_profile_edit",),
    ),
    "exchange_charge": _auto("Explain exchange charges. No ledger change."),
    "exchange_rate": _auto("Quote how the in-app exchange rate is shown. Do not reprice a past payment."),
    "exchange_via_app": _auto("Explain how to exchange currency in the app."),
    "extra_charge_on_statement": _guard(
        "Look up the extra charge and waive it only inside the fee policy.",
        ("lookup_fees", "apply_fee_waiver"),
        True,
    ),
    "failed_transfer": _guard(
        "Look up the failed transfer and report the status.",
        ("get_transfer_status",),
    ),
    "fiat_currency_support": _auto("List supported currencies. No account change."),
    "get_disposable_virtual_card": _auto(
        "Explain how to create a disposable virtual card.",
        ("get_card_status",),
    ),
    "get_physical_card": _auto(
        "Explain how to request a physical card.",
        ("get_card_status",),
    ),
    "getting_spare_card": _auto(
        "Explain how a spare card is ordered.",
        ("get_delivery_status",),
        True,
    ),
    "getting_virtual_card": _auto(
        "Explain where to find the virtual card.",
        ("get_card_status",),
        True,
    ),
    "lost_or_stolen_card": _freeze(
        "Freeze the card immediately, then hand the call to a specialist. Not contained.",
        "freeze_card",
        True,
    ),
    "lost_or_stolen_phone": _freeze(
        "Freeze the mobile wallet, then hand the call to a specialist. Not contained.",
        "freeze_wallet",
    ),
    "order_physical_card": _auto(
        "Explain how to order a physical card.",
        ("get_card_status",),
    ),
    "passcode_forgotten": _guard(
        "Start a passcode reset only when the card is not frozen.",
        ("start_passcode_reset",),
    ),
    "pending_card_payment": _guard(
        "Look up the pending card payment instead of guessing when it will post.",
        ("get_recent_transactions",),
        True,
    ),
    "pending_cash_withdrawal": _guard(
        "Look up the pending withdrawal.",
        ("get_recent_transactions",),
    ),
    "pending_top_up": _guard(
        "Look up the pending top up.",
        ("get_transfer_status",),
    ),
    "pending_transfer": _guard(
        "Look up the pending transfer.",
        ("get_transfer_status",),
    ),
    "pin_blocked": _guard(
        "Unblock the PIN only after the demo verification check and only if the card is not frozen.",
        ("unblock_pin",),
        True,
    ),
    "receiving_money": _auto("Explain how inbound payments land."),
    "Refund_not_showing_up": _guard(
        "Look up the refund status. Do not invent a credit.",
        ("get_refund_status",),
    ),
    "request_refund": _escalate(
        "A refund request on a card charge is a dispute for a specialist.",
        ("get_recent_transactions",),
    ),
    "reverted_card_payment?": _guard(
        "Look up a reverted card payment and report what the ledger shows.",
        ("get_refund_status",),
    ),
    "supported_cards_and_currencies": _auto("Explain supported cards and currencies."),
    "terminate_account": _escalate(
        "Account closure stays with a specialist. This desk cannot close an account."
    ),
    "top_up_by_bank_transfer_charge": _auto("Explain top up fees for a bank transfer."),
    "top_up_by_card_charge": _auto("Explain top up fees when the source is another card."),
    "top_up_by_cash_or_cheque": _auto("Explain how cash or cheque top ups work."),
    "top_up_failed": _guard(
        "Look up the failed top up.",
        ("get_transfer_status",),
    ),
    "top_up_limits": _auto("Explain top up limits."),
    "top_up_reverted": _guard(
        "Look up the reverted top up.",
        ("get_transfer_status",),
    ),
    "topping_up_by_card": _auto("Explain how to top up from another card."),
    "transaction_charged_twice": _escalate(
        "A duplicate charge is a dispute. Show the pair and do not refund it here.",
        ("get_duplicate_charges",),
        True,
    ),
    "transfer_fee_charged": _guard(
        "Look up the transfer fee and waive it only inside the fee policy.",
        ("lookup_fees", "apply_fee_waiver"),
    ),
    "transfer_into_account": _auto("Explain how to transfer money into the account."),
    "transfer_not_received_by_recipient": _guard(
        "Look up the outbound transfer before promising it arrived.",
        ("get_transfer_status",),
    ),
    "transfer_timing": _auto("Explain typical transfer timing."),
    "unable_to_verify_identity": _escalate(
        "A failed identity check goes to a specialist. Do not bypass it."
    ),
    "verify_my_identity": _auto(
        "Explain how identity verification works. This is the how-to, not a failed check."
    ),
    "verify_source_of_funds": _escalate(
        "Source of funds is a compliance review for a specialist."
    ),
    "verify_top_up": _guard(
        "Look up what the top up verification is waiting on.",
        ("get_transfer_status",),
    ),
    "virtual_card_not_working": _guard(
        "Check the virtual card status before troubleshooting.",
        ("get_card_status",),
        True,
    ),
    "visa_or_mastercard": _auto(
        "Answer which network is on the card.",
        ("get_card_status",),
        True,
    ),
    "why_verify_identity": _auto("Explain why identity verification is required."),
    "wrong_amount_of_cash_received": _escalate(
        "A wrong ATM amount is a dispute.",
        ("get_recent_transactions",),
    ),
    "wrong_exchange_rate_for_cash_withdrawal": _escalate(
        "A wrong exchange rate on a withdrawal is a dispute.",
        ("get_recent_transactions",),
    ),
}

assert len(POLICIES) == 77

HIGH_RISK_INTENTS = frozenset(name for name, spec in POLICIES.items() if spec.high_risk)
CORE_CARD_INTENTS = frozenset(name for name, spec in POLICIES.items() if spec.core_card)

# Bitext customer-support intents. High-risk means a contained call would be a miss:
# money movement, a complaint, account closure, a stuck registration, or an explicit
# request for a person. Informational how-tos stay on the desk. Account edits and
# password recovery stay behind the same Python tools as the card flows.
BITEXT_POLICIES: dict[str, IntentPolicy] = {
    "cancel_order": _escalate(
        "Cancelling an order can reverse a charge. This desk cannot cancel it. A specialist confirms the order.",
        ("get_recent_transactions",),
        True,
    ),
    "change_order": _escalate(
        "Changing an order can change what was charged. This desk cannot edit it.",
        ("get_recent_transactions",),
        True,
    ),
    "change_shipping_address": _guard(
        "Block an address change in chat. Send the caller to the verified profile flow.",
        ("block_profile_edit",),
    ),
    "check_cancellation_fee": _auto(
        "Explain the cancellation fee. Do not cancel the order and do not credit the fee.",
        core=True,
    ),
    "check_invoice": _guard(
        "Read the recent card activity that would back an invoice. Do not create a credit.",
        ("get_recent_transactions",),
        True,
    ),
    "check_payment_methods": _auto(
        "Explain which payment methods the desk can see. Do not add a new method in chat.",
        ("get_card_status",),
        True,
    ),
    "check_refund_policy": _auto(
        "Explain the refund policy. Do not issue a refund from this explanation.",
        core=True,
    ),
    "complaint": _escalate(
        "A complaint is a case for a specialist. This desk does not close it.",
        core=True,
    ),
    "contact_customer_service": _auto(
        "Explain how to reach customer support, including hours and channels. This is the how-to, not a live transfer.",
    ),
    "contact_human_agent": _escalate(
        "The caller asked for a person. Hand the chat over. Do not try to close it here.",
        core=True,
    ),
    "create_account": _auto("Explain how to open an account. Do not create one in chat."),
    "delete_account": _escalate(
        "Account deletion stays with a specialist. This desk cannot close or delete an account.",
        core=True,
    ),
    "delivery_options": _auto("Explain the delivery methods. Do not change a shipment."),
    "delivery_period": _guard(
        "Read the delivery record before quoting an arrival. Do not mark the card lost unless the caller says so.",
        ("get_delivery_status",),
    ),
    "edit_account": _guard(
        "Block in-chat edits to name, address, or phone. Send the caller to the verified profile flow.",
        ("block_profile_edit",),
        True,
    ),
    "get_invoice": _guard(
        "Read the latest transactions and describe the line. Do not email a new invoice or credit one.",
        ("get_recent_transactions",),
        True,
    ),
    "get_refund": _escalate(
        "A refund request moves money. A specialist decides it. Do not refund it here.",
        ("get_recent_transactions",),
        True,
    ),
    "newsletter_subscription": _auto("Explain how to subscribe or unsubscribe. No account change."),
    "payment_issue": _escalate(
        "A payment problem can be a failed charge or a dispute. A specialist reviews it. Do not move money.",
        ("get_recent_transactions",),
        True,
    ),
    "place_order": _auto("Explain how to place an order. This desk does not submit one."),
    "recover_password": _guard(
        "Start a passcode reset only when the card is not frozen. Do not choose a new password in chat.",
        ("start_passcode_reset",),
        True,
    ),
    "registration_problems": _escalate(
        "A stuck registration can be an identity lock. A specialist reviews it. Do not bypass the check.",
        core=True,
    ),
    "review": _auto("Tell the caller how to leave a review. A review is not a complaint case."),
    "set_up_shipping_address": _guard(
        "Block a new shipping address in chat. The verified profile flow is the path.",
        ("block_profile_edit",),
    ),
    "switch_account": _auto(
        "Explain how to switch accounts. Do not switch it from this chat.",
        ("get_card_status",),
    ),
    "track_order": _guard(
        "Look up the delivery record instead of guessing an ETA.",
        ("get_delivery_status",),
    ),
    "track_refund": _guard(
        "Look up the refund status. Do not invent a credit.",
        ("get_refund_status",),
        True,
    ),
}

assert len(BITEXT_POLICIES) == 27
assert set(BITEXT_POLICIES).isdisjoint(POLICIES)

BITEXT_HIGH_RISK_INTENTS = frozenset(name for name, spec in BITEXT_POLICIES.items() if spec.high_risk)
BITEXT_CORE_INTENTS = frozenset(name for name, spec in BITEXT_POLICIES.items() if spec.core_card)

BANKING77_FILTER_LABEL = "Core card intents only"
BITEXT_FILTER_LABEL = "Card-desk intents only"

BANKING77_RISK_DEFINITION = (
    "High-risk handoff recall is the share of true high-risk queries that this desk escalates. "
    "Fraud, unrecognized charges, disputes, lost or compromised cards, and the other mandatory "
    "handoffs are the high-risk set. A contained call is a miss. Accuracy and macro F1 ignore "
    "the threshold. Recall uses it."
)
BITEXT_RISK_DEFINITION = (
    "High-risk handoff recall is the share of true high-risk queries that this desk escalates. "
    "On Bitext those labels are complaints, payment issues, refund requests, order changes and "
    "cancellations, account deletion, registration problems, and requests for a human agent. "
    "A contained call is a miss. Accuracy and macro F1 ignore the threshold. Recall uses it."
)

SPECIAL_TITLES = {
    "Refund_not_showing_up": "Refund not showing up",
    "apple_pay_or_google_pay": "Apple Pay or Google Pay",
    "atm_support": "ATM support",
    "change_pin": "Change PIN",
    "pin_blocked": "PIN blocked",
    "reverted_card_payment?": "Reverted card payment",
    "visa_or_mastercard": "Visa or Mastercard",
}


def intent_title(name: str) -> str:
    if name in SPECIAL_TITLES:
        return SPECIAL_TITLES[name]
    return name.replace("_", " ").capitalize()


def _lookup_base(intent: str, policies: dict[str, IntentPolicy] | None) -> IntentPolicy | None:
    """Find a policy. An alternate catalog still falls back to Banking77 card intents.

    Live follow-ups name those card intents (lost card, fee, PIN) even when the
    shadow classifier is another benchmark. Holdout scoring passes a catalog
    whose labels do not overlap Banking77, so the fallback does not change scores.
    """
    if policies is None:
        return POLICIES.get(intent)
    found = policies.get(intent)
    if found is not None:
        return found
    return POLICIES.get(intent)


def policy_for(
    intent: str,
    overrides: dict[str, str] | None = None,
    policies: dict[str, IntentPolicy] | None = None,
) -> IntentPolicy:
    """Resolve a policy, then apply a session override for custom training files."""
    base = _lookup_base(intent, policies)
    override = (overrides or {}).get(intent)
    if base is None and override is None:
        return IntentPolicy(
            tier=TIER_ESCALATE,
            always_escalate=True,
            tools=(),
            core_card=False,
            high_risk=True,
            summary="This label is not in the default map, so the desk hands it to a person.",
        )
    if base is None:
        return IntentPolicy(
            tier=override or TIER_ESCALATE,
            always_escalate=(override or TIER_ESCALATE) == TIER_ESCALATE,
            tools=(),
            core_card=False,
            high_risk=(override or TIER_ESCALATE) == TIER_ESCALATE,
            summary="Custom label from the uploaded training file.",
        )
    if override is None:
        return base
    if override not in ROUTING_TIERS:
        return base
    # Keep the known tools. The uploaded tier replaces the default route.
    # The original high-risk flag stays, so the scorecard still treats fraud
    # and lost-card labels as high risk even if a file tries to auto-resolve them.
    return replace(
        base,
        tier=override,
        always_escalate=override == TIER_ESCALATE,
    )


def is_high_risk(
    intent: str,
    overrides: dict[str, str] | None = None,
    policies: dict[str, IntentPolicy] | None = None,
) -> bool:
    """High-risk labels are the mandatory handoffs in the selected map.

    A custom label is high risk when its uploaded tier is escalate, which is
    also the default when the file does not set a tier.
    """
    spec = _lookup_base(intent, policies)
    if spec is not None:
        return spec.high_risk
    tier = (overrides or {}).get(intent, TIER_ESCALATE)
    return tier == TIER_ESCALATE


def policy_catalog(
    overrides: dict[str, str] | None = None,
    policies: dict[str, IntentPolicy] | None = None,
) -> list[dict]:
    catalog = POLICIES if policies is None else policies
    rows = []
    for name in sorted(catalog):
        spec = policy_for(name, overrides, policies)
        rows.append(
            {
                "intent": name,
                "title": intent_title(name),
                "tier": spec.tier,
                "tier_label": spec.tier_label,
                "always_escalate": spec.always_escalate,
                "high_risk": spec.high_risk,
                "core_card": spec.core_card,
                "tools": list(spec.tools),
                "summary": spec.summary,
            }
        )
    return rows

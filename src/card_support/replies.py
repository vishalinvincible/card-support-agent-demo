"""Deterministic customer replies and specialist briefs.

Templates state only facts that came back from tools or from the policy.
"""

from __future__ import annotations

from card_support.policy import intent_title

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def pretty_date(value: str | None) -> str:
    if not value or len(value) < 10:
        return value or "an unknown date"
    year, month, day = value[:10].split("-")
    return f"{int(day)} {_MONTHS[int(month) - 1]} {year}"


def money(amount: float) -> str:
    return f"${amount:,.2f}"


def _first(profile: dict) -> str:
    return profile["name"].split()[0]


def _card_line(profile: dict) -> str:
    card = profile["card"]
    return f"{card['network']} card ending {card['last4']}"


def _find(tool_calls: list[dict], name: str) -> dict | None:
    for call in tool_calls:
        if call["name"] == name:
            return call["output"]
    return None


def build_reply(profile: dict, route, tool_calls: list[dict]) -> str:
    who = _first(profile)
    card = _card_line(profile)
    frozen = _find(tool_calls, "freeze_card")
    wallet = _find(tool_calls, "freeze_wallet")
    waiver = _find(tool_calls, "apply_fee_waiver")
    pin = _find(tool_calls, "unblock_pin")
    decline = _find(tool_calls, "get_decline_details")
    delivery = _find(tool_calls, "get_delivery_status")
    duplicates = _find(tool_calls, "get_duplicate_charges")
    status = _find(tool_calls, "get_card_status")
    edit = _find(tool_calls, "block_profile_edit")
    reset = _find(tool_calls, "start_passcode_reset")
    cancel = _find(tool_calls, "cancel_pending_transfer")

    if frozen and frozen.get("frozen"):
        return (
            f"{who}, I froze the {card} just now. It will decline new purchases. "
            "A specialist is next, with a brief on this call. I did not refund any charges."
        )
    if wallet and wallet.get("wallet_frozen"):
        return (
            f"{who}, I froze the mobile wallet for the {card}. "
            "A specialist will confirm the phone loss and any charges. I did not change the PIN."
        )
    if waiver and waiver.get("applied"):
        return (
            f"{who}, I found a {money(waiver['amount_usd'])} fee from {waiver['merchant']}. "
            f"It is within the {money(waiver['cap_usd'])} auto-waiver cap, and the fee type is eligible. "
            "I applied the waiver on this demo profile. A specialist does not need to take this call."
        )
    if waiver and waiver.get("reason") == "over_cap":
        return (
            f"{who}, I found a {money(waiver['amount_usd'])} fee from {waiver['merchant']}. "
            f"The auto-waiver cap is {money(waiver['cap_usd'])}, so I did not credit it. "
            "A specialist needs to review anything above that cap."
        )
    if waiver and waiver.get("reason") == "fee_type":
        return (
            f"{who}, I found a {money(waiver['amount_usd'])} {waiver.get('fee_type', 'fee').replace('_', ' ')} "
            f"from {waiver['merchant']}. That fee type is outside the auto-waiver list, so I did not credit it. "
            "A specialist can still review it."
        )
    if waiver and waiver.get("reason") == "no_fee":
        return (
            f"{who}, I checked the {card} and did not find a fee on the recent transactions. "
            "There is nothing for me to waive. If a charge posts later, we can look again."
        )
    if pin and pin.get("unblocked"):
        return (
            f"{who}, the PIN on the {card} was blocked. "
            "This demo treats the selected profile as already verified. "
            "I cleared the block and reset the try count to 3. You can retry the current PIN."
        )
    if pin and pin.get("reason") == "card_frozen":
        return (
            f"{who}, I did not clear the PIN. The {card} is frozen, so a PIN change has to wait. "
            "A specialist will take it from here."
        )
    if pin and pin.get("reason") == "not_blocked":
        return (
            f"{who}, the PIN on the {card} is not blocked. I did not change it. "
            "If a purchase is failing for another reason, tell me the decline and I will look that up."
        )
    if decline and decline.get("found") and not route.escalated:
        return (
            f"{who}, I checked the {card}. The latest decline is {decline['merchant']} for "
            f"{money(decline['amount_usd'])} on {pretty_date(decline['date'])}. "
            f"The network code is {decline['decline_code']}, which means {decline['decline_reason']}. "
            f"The card status is {decline['card_status']}. I did not override the decline."
        )
    if duplicates and duplicates.get("found") and route.escalated:
        group = duplicates["groups"][0]
        return (
            f"{who}, I am handing this to a specialist. I can see {group['count']} "
            f"{group['merchant']} charges of {money(group['amount_usd'])}. "
            "I did not refund either one. The specialist will confirm whether one is a duplicate."
        )
    if delivery and not route.escalated:
        return _delivery_reply(who, card, profile, delivery)
    if edit and not route.escalated:
        return (
            f"{who}, I cannot change your name, address, or phone in this chat. "
            "Open the app, go to profile, and confirm the edit with the one-time code. "
            "That keeps the change on a verified path."
        )
    if reset and reset.get("started") and not route.escalated:
        return (
            f"{who}, I started a passcode reset for the {card}. "
            "The code goes to the mobile number on file. I did not set a new passcode in this chat."
        )
    if reset and reset.get("reason") == "card_frozen":
        return (
            f"{who}, I did not start a passcode reset. The {card} is frozen. "
            "A specialist needs to confirm the account before a reset."
        )
    if cancel and cancel.get("cancelled") and not route.escalated:
        return (
            f"{who}, I cancelled the pending transfer of {money(cancel['amount_usd'])}. "
            "It will not be sent. This change is on the demo ledger for this request only."
        )
    if cancel and cancel.get("reason") == "nothing_pending" and not route.escalated:
        return (
            f"{who}, there is no pending transfer to cancel on the {card}. "
            "Posted transfers stay posted. I did not reverse one."
        )
    if route.escalated:
        return _escalation_reply(who, card, route, status, decline)
    if status and route.intent == "visa_or_mastercard":
        return (
            f"{who}, the card on this profile is a {profile['card']['network']} ending {profile['card']['last4']}. "
            "Product changes are not done from this desk."
        )
    if status and route.intent in {"card_not_working", "contactless_not_working", "virtual_card_not_working"}:
        contactless = "on" if status["contactless_enabled"] else "off"
        return (
            f"{who}, I checked the {card}. Status is {status['status']}. "
            f"Contactless is {contactless}. The virtual card is {status['virtual_status']}. "
            "I did not replace the card. If a terminal still fails, a specialist can look at the merchant decline."
        )
    if route.tier == "auto_resolve":
        return (
            f"{who}, I can answer this from the card desk. "
            f"{route.policy.summary} I did not change the account."
        )
    return (
        f"{who}, I completed the guarded check on the {card}. "
        "I did not hand this to a specialist, and I did not change anything beyond that check."
    )


def _delivery_reply(who: str, card: str, profile: dict, delivery: dict) -> str:
    if delivery.get("replacement_in_flight"):
        eta = pretty_date(delivery.get("eta"))
        shipped = pretty_date(delivery.get("shipped_on"))
        carrier = delivery.get("carrier") or "the carrier"
        new_last4 = delivery.get("new_card_last4")
        return (
            f"{who}, a replacement card ending {new_last4} shipped with {carrier} on {shipped}. "
            f"The estimate is {eta}. The old {card} stays {profile['card']['status']}. "
            f"The virtual card ending {profile['card']['virtual_last4']} is {profile['card']['virtual_status']}."
        )
    delivered = pretty_date(delivery.get("current_card_delivered_on"))
    return (
        f"{who}, there is no replacement in the mail for the {card}. "
        f"That card shows as delivered on {delivered}. "
        "If you still do not have it, tell me it is lost and I will freeze it and bring in a specialist."
    )


def _escalation_reply(who: str, card: str, route, status: dict | None, decline: dict | None) -> str:
    lead = f"{who}, I am handing this to a specialist. I am not closing it out from this desk."
    if route.intent == "compromised_card":
        return (
            f"{lead} I did not freeze the {card} automatically. "
            "The specialist will confirm the report and lock the card if you have not already done that. "
            "I did not refund any charges."
        )
    if route.intent == "terminate_account":
        return (
            f"{lead} I cannot close the account, move a remaining balance, or delete the profile from this desk."
        )
    if route.intent == "unable_to_verify_identity":
        return (
            f"{lead} I cannot skip identity verification, and I cannot unlock the account from this chat."
        )
    if decline and decline.get("found"):
        return (
            f"{lead} The latest decline I can see is {decline['merchant']} for {money(decline['amount_usd'])} "
            f"on {pretty_date(decline['date'])}, code {decline['decline_code']}."
        )
    if status:
        return f"{lead} The {card} is currently {status['status']}."
    return lead


def build_handoff(profile: dict, route, tool_calls: list[dict], threshold: float) -> dict:
    card = profile["card"]
    tools = [call["name"] for call in tool_calls]
    next_step = _next_step(route.intent, tool_calls, card)
    return {
        "title": "Human agent handoff brief",
        "customer_name": profile["name"],
        "customer_id": profile["id"],
        "customer_note": "Synthetic demo profile. Not a real customer.",
        "card_network": card["network"],
        "card_last4": card["last4"],
        "card_status": card["status"],
        "intent": route.intent,
        "intent_title": intent_title(route.intent),
        "confidence": route.confidence,
        "threshold": threshold,
        "why": list(route.reasons),
        "tools_already_run": tools,
        "recommended_next_step": next_step,
        "do_not": "Do not promise a refund, a fee credit above $25, or an account closure from this desk.",
    }


def _next_step(intent: str, tool_calls: list[dict], card: dict) -> str:
    steps = {
        "lost_or_stolen_card": "Confirm the freeze, review charges since the loss, and order the replacement if one is not already in the mail.",
        "lost_or_stolen_phone": "Confirm the wallet freeze, then reissue mobile tokens only after identity is checked.",
        "compromised_card": "Verify the caller, freeze the card if it is still open, and review charges the caller does not recognize.",
        "transaction_charged_twice": "Compare the duplicate pair with the cardholder and open a dispute if one charge is not theirs. Do not refund both.",
        "card_payment_not_recognised": "Read the recent card payments with the caller and open a dispute for any charge they deny.",
        "cash_withdrawal_not_recognised": "Treat the withdrawal as possible fraud. Freeze if needed and open a case before any credit.",
        "card_swallowed": "Confirm the ATM capture with the operator notes, then order a replacement if the card cannot be returned.",
        "terminate_account": "Verify identity, explain any remaining balance, and complete closure only on the approved path.",
        "unable_to_verify_identity": "Run the manual identity review. Do not bypass the failed check.",
        "verify_source_of_funds": "Continue the source of funds review on the compliance path.",
        "beneficiary_not_allowed": "Review the beneficiary hold before any new payee is added.",
        "request_refund": "Confirm the charge and open a dispute if the cardholder did not receive the goods or the service.",
        "card_payment_fee_charged": "Review the fee that the cap refused. A goodwill credit above $25 needs a person.",
        "extra_charge_on_statement": "Review the statement line that the auto-waiver would not credit.",
        "transfer_fee_charged": "Review the transfer fee. The auto-waiver cap still applies.",
        "pin_blocked": "The card is frozen or the unblock did not run. Verify the caller, then clear the PIN if policy allows.",
    }
    if intent in steps:
        return steps[intent]
    if card["status"] == "frozen":
        return f"The card ending {card['last4']} is frozen. Confirm whether that freeze should stay before any other change."
    if any(call["output"].get("blocked") for call in tool_calls):
        return "A guardrail stopped an account change. Decide that change only after you verify the caller."
    return "Review the intent, the confidence, and the tool output, then finish the call. Do not undo a freeze from this brief alone."

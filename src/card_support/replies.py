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


def build_reply(profile: dict, route, tool_calls: list[dict], prior: dict | None = None) -> str:
    who = _first(profile)
    card = _card_line(profile)
    prior = prior or {}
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
    froze_earlier = "freeze_card" in (prior.get("mutations") or [])

    if frozen and frozen.get("frozen") and frozen.get("already_frozen"):
        if froze_earlier:
            lead = f"{who}, the {card} is already frozen from earlier in this chat."
        elif frozen.get("frozen_reason"):
            lead = f"{who}, the {card} is already frozen. {frozen['frozen_reason']}"
        else:
            lead = f"{who}, the {card} is already frozen."
        return (
            f"{lead} I left that lock in place, so new purchases will keep declining. "
            "A specialist still has this call. I did not refund any charges."
        )
    if frozen and frozen.get("frozen"):
        return (
            f"{who}, I froze the {card}. New purchases will decline. "
            "A specialist is next, with the notes from this chat. I did not refund any charges."
        )
    if wallet and wallet.get("wallet_frozen"):
        return (
            f"{who}, I froze the mobile wallet for the {card}. "
            "A specialist will confirm the phone and any charges you do not recognize. I did not change the PIN."
        )
    if waiver and waiver.get("applied"):
        return (
            f"{who}, the {money(waiver['amount_usd'])} {_fee_name(waiver.get('fee_type'))} from {waiver['merchant']} "
            f"is inside the {money(waiver['cap_usd'])} waiver cap, so I credited it. "
            "A specialist is not needed for this one."
        )
    if waiver and waiver.get("reason") == "already_waived":
        merchant = waiver.get("merchant") or "that merchant"
        return (
            f"{who}, the {money(waiver['amount_usd'])} fee from {merchant} was already waived earlier in this chat. "
            "I did not credit it again."
        )
    if waiver and waiver.get("reason") == "over_cap":
        return (
            f"{who}, the {money(waiver['amount_usd'])} fee from {waiver['merchant']} "
            f"is over the {money(waiver['cap_usd'])} auto-waiver cap, so I did not credit it. "
            "A specialist has to review anything above that line."
        )
    if waiver and waiver.get("reason") == "fee_type":
        return (
            f"{who}, the {money(waiver['amount_usd'])} {_fee_name(waiver.get('fee_type'))} from {waiver['merchant']} "
            "is outside the auto-waiver list, so I did not credit it. A specialist can still review it."
        )
    if waiver and waiver.get("reason") == "no_fee":
        return (
            f"{who}, I do not see a fee on the recent transactions for the {card}, so there is nothing to waive."
        )
    if pin and pin.get("unblocked"):
        return (
            f"{who}, I cleared the PIN block on the {card} and reset the tries to 3. "
            "You can use the current PIN again. I did not choose a new one."
        )
    if pin and pin.get("reason") == "card_frozen":
        if froze_earlier:
            return (
                f"{who}, I did not clear the PIN. The {card} was frozen earlier in this chat, "
                "so that waits for the specialist."
            )
        return (
            f"{who}, I did not clear the PIN. The {card} is frozen, so that waits for a specialist."
        )
    if pin and pin.get("reason") == "not_blocked":
        if "unblock_pin" in (prior.get("mutations") or []):
            tries = pin.get("pin_attempts_remaining")
            return (
                f"{who}, I already cleared the PIN on the {card} earlier in this chat. "
                f"It still has {tries} tries left. I did not change it again."
            )
        return (
            f"{who}, the PIN on the {card} is not blocked. I did not change it. "
            "If a purchase is failing for another reason, tell me the decline and I will look that up."
        )
    if decline and decline.get("found") and not route.escalated:
        extra = ""
        if decline.get("card_status") == "frozen" and froze_earlier:
            extra = " The card is frozen from earlier in this chat, so new purchases will decline too."
        return (
            f"{who}, the {card} declined at {decline['merchant']} for {money(decline['amount_usd'])} "
            f"on {pretty_date(decline['date'])}. Code {decline['decline_code']} means {decline['decline_reason']}."
            f"{extra} I did not override the decline."
        )
    if duplicates and duplicates.get("found") and route.escalated:
        group = duplicates["groups"][0]
        return (
            f"{who}, a specialist needs to take the duplicate. I can see {group['count']} "
            f"{group['merchant']} charges of {money(group['amount_usd'])}. "
            "I did not refund either one."
        )
    if delivery and not route.escalated:
        return _delivery_reply(who, card, delivery, prior)
    if edit and not route.escalated:
        return (
            f"{who}, I cannot change your name, address, or phone in this chat. "
            "Use the app profile screen and the one-time code so the change stays on a verified path."
        )
    if reset and reset.get("started") and not route.escalated:
        return (
            f"{who}, I started a passcode reset for the {card}. "
            "The code goes to the mobile number on file. I did not set a new passcode here."
        )
    if reset and reset.get("reason") == "card_frozen":
        if froze_earlier:
            return (
                f"{who}, I did not start a passcode reset. The {card} was frozen earlier in this chat, "
                "so a specialist has to confirm the account first."
            )
        return (
            f"{who}, I did not start a passcode reset. The {card} is frozen, "
            "so a specialist has to confirm the account first."
        )
    if cancel and cancel.get("cancelled") and not route.escalated:
        return (
            f"{who}, I cancelled the pending transfer of {money(cancel['amount_usd'])}. It will not be sent."
        )
    if cancel and cancel.get("reason") == "nothing_pending" and not route.escalated:
        if "cancel_pending_transfer" in (prior.get("mutations") or []):
            return (
                f"{who}, I already cancelled the pending transfer earlier in this chat. "
                "There is nothing else pending, and I did not reverse a posted transfer."
            )
        return (
            f"{who}, there is no pending transfer to cancel on the {card}. "
            "Posted transfers stay posted. I did not reverse one."
        )
    if not route.escalated and route.intent in {"check_invoice", "get_invoice"}:
        transactions = _find(tool_calls, "get_recent_transactions")
        if transactions is not None:
            return _transaction_reply(who, card, transactions)
    if not route.escalated and route.intent == "track_refund":
        refunds = _find(tool_calls, "get_refund_status")
        if refunds is not None:
            return _refund_status_reply(who, card, refunds)
    if route.escalated:
        return _escalation_reply(who, card, route, status, decline, prior)
    if status and route.intent == "visa_or_mastercard":
        return (
            f"{who}, the card on this profile is a {profile['card']['network']} ending {profile['card']['last4']}. "
            "I cannot change the card network from this desk."
        )
    if status and route.intent in {"card_not_working", "contactless_not_working", "virtual_card_not_working"}:
        contactless = "on" if status["contactless_enabled"] else "off"
        if status.get("frozen") and froze_earlier:
            return (
                f"{who}, the {card} is frozen from earlier in this chat, so it will decline. "
                f"Contactless is {contactless}. The virtual card is {status['virtual_status']}. "
                "I did not replace the card."
            )
        return (
            f"{who}, the {card} is {status['status']}. Contactless is {contactless}. "
            f"The virtual card is {status['virtual_status']}. I did not replace the card."
        )
    if route.tier == "auto_resolve":
        same = prior.get("prior_intents") and prior["prior_intents"][-1] == route.intent
        if same:
            return f"{who}, same answer as a moment ago. {route.policy.summary} I did not change the account."
        return f"{who}, {route.policy.summary} I did not change the account."
    return (
        f"{who}, I finished the guarded check on the {card}. Nothing else on the account was changed."
    )


def _fee_name(value: str | None) -> str:
    label = (value or "fee").replace("_", " ")
    if label.endswith(" fee"):
        return label
    return f"{label} fee"


def _activity_sentence(activity: dict | None) -> str | None:
    if not activity:
        return None
    when = pretty_date(activity.get("date"))
    amount = money(activity.get("amount_usd") or 0)
    merchant = activity.get("merchant")
    if activity.get("status") == "declined":
        return f"The latest activity on file is a decline at {merchant} for {amount} on {when}."
    if activity.get("status") == "posted":
        return f"The latest activity on file is a posted purchase at {merchant} for {amount} on {when}."
    return f"The latest activity on file is {merchant} for {amount} on {when}."


def _delivery_reply(who: str, card: str, delivery: dict, prior: dict) -> str:
    continued = "delivery" in (prior.get("prior_topics") or [])
    activity = _activity_sentence(delivery.get("latest_activity"))
    if delivery.get("replacement_in_flight"):
        eta = pretty_date(delivery.get("eta"))
        shipped = pretty_date(delivery.get("shipped_on"))
        carrier = delivery.get("carrier") or "the carrier"
        new_last4 = delivery.get("new_card_last4")
        parts = []
        if continued:
            parts.append(f"{who}, still the same shipment for the replacement ending {new_last4}.")
        else:
            parts.append(f"{who}, a replacement ending {new_last4} is on the way with {carrier}.")
        parts.append(f"It shipped on {shipped}, and the estimate is {eta}.")
        parts.append(
            f"The card ending {delivery.get('current_card_last4')} stays {delivery.get('current_card_status')}."
        )
        if delivery.get("virtual_last4"):
            parts.append(
                f"The virtual card ending {delivery['virtual_last4']} is {delivery.get('virtual_status')} "
                "until the new card arrives."
            )
        if delivery.get("frozen_reason"):
            parts.append(str(delivery["frozen_reason"]))
        if activity:
            parts.append(activity)
        return " ".join(parts)

    delivered = pretty_date(delivery.get("current_card_delivered_on"))
    parts = []
    if continued:
        parts.append(f"{who}, still the same delivery record for the {card}.")
    else:
        parts.append(f"{who}, nothing is in the mail for the {card}.")
    parts.append(f"It shows as delivered on {delivered}.")
    if activity:
        parts.append(activity)
    if delivery.get("pin_blocked"):
        parts.append("The PIN on this card is blocked.")
    if delivery.get("virtual_distinct"):
        contactless = "on" if delivery.get("contactless_enabled") else "off"
        parts.append(
            f"Contactless on the plastic is {contactless}. "
            f"The virtual card ending {delivery.get('virtual_last4')} is {delivery.get('virtual_status')}."
        )
    if delivery.get("frozen"):
        if "freeze_card" in (prior.get("mutations") or []):
            parts.append("The card is still frozen from earlier in this chat.")
        else:
            parts.append("The card is already frozen.")
    else:
        parts.append("If you still do not have it, say it is lost and I will freeze it and bring in a specialist.")
    return " ".join(parts)


def _transaction_reply(who: str, card: str, transactions: dict) -> str:
    rows = transactions.get("transactions") or []
    if not rows:
        return (
            f"{who}, I do not see recent transactions on the {card}, "
            "so there is no invoice line to read from this desk. I did not create a credit."
        )
    first = rows[0]
    return (
        f"{who}, the latest line on the {card} is {first['merchant']} for {money(first['amount_usd'])} "
        f"on {pretty_date(first['date'])}, status {first['status']}. I did not create an invoice or a credit."
    )


def _refund_status_reply(who: str, card: str, refunds: dict) -> str:
    rows = refunds.get("refunds") or []
    if not rows:
        return f"{who}, I do not see a refund in progress on the {card}. I did not create one."
    item = rows[0]
    detail = item.get("detail") or ""
    extra = f" {detail}" if detail else ""
    return (
        f"{who}, the refund from {item['merchant']} for {money(item['amount_usd'])} "
        f"is {item['status']}.{extra} I did not create a new credit."
    )


def _escalation_reply(who: str, card: str, route, status: dict | None, decline: dict | None, prior: dict) -> str:
    if prior.get("prior_escalated"):
        lead = f"{who}, the specialist still has this call."
    else:
        lead = f"{who}, a specialist needs to take this from here."
    if route.intent == "delete_account":
        return f"{lead} I cannot delete the account or close the profile from this desk."
    if route.intent == "get_refund":
        return f"{lead} I did not refund any charge. A specialist has to approve money back."
    if route.intent == "payment_issue":
        return f"{lead} I did not move any money. They will review the payment problem."
    if route.intent == "complaint":
        return f"{lead} I logged that this is a complaint. I did not decide it."
    if route.intent == "contact_human_agent":
        return f"{lead} You asked for a person, so I am handing this chat over."
    if route.intent in {"cancel_order", "change_order"}:
        return f"{lead} I cannot cancel or change an order from this desk."
    if route.intent == "registration_problems":
        return f"{lead} I cannot finish a stuck registration or bypass the sign-up check from this chat."
    if route.intent == "compromised_card":
        return (
            f"{lead} I did not freeze the {card} from this report. "
            "They will confirm it and lock the card if it is still open. I did not refund any charges."
        )
    if route.intent == "terminate_account":
        return f"{lead} I cannot close the account, move a remaining balance, or delete the profile from this desk."
    if route.intent == "unable_to_verify_identity":
        return f"{lead} I cannot skip identity verification, and I cannot unlock the account from this chat."
    if decline and decline.get("found"):
        return (
            f"{lead} The latest decline I can see is {decline['merchant']} for {money(decline['amount_usd'])} "
            f"on {pretty_date(decline['date'])}, code {decline['decline_code']}."
        )
    if status:
        frozen_note = " It is frozen from earlier in this chat." if status.get("frozen") and "freeze_card" in (prior.get("mutations") or []) else ""
        return f"{lead} The {card} is currently {status['status']}.{frozen_note}"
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
        "delete_account": "Verify identity, explain any remaining balance, and complete closure only on the approved path.",
        "get_refund": "Confirm the charge and open a refund only if policy allows. Do not credit it from this brief alone.",
        "payment_issue": "Review the payment error with the caller. Do not move money until the case is confirmed.",
        "complaint": "Take the complaint as a case. Do not close it from this desk.",
        "contact_human_agent": "The caller asked for a person. Continue the call yourself.",
        "cancel_order": "Confirm the order and cancel it only on the approved path. Do not reverse a posted charge here.",
        "change_order": "Confirm which item should change. Do not edit the order from this brief alone.",
        "registration_problems": "Run the manual sign-up review. Do not bypass the failed check.",
    }
    if intent in steps:
        return steps[intent]
    if card["status"] == "frozen":
        return f"The card ending {card['last4']} is frozen. Confirm whether that freeze should stay before any other change."
    if any(call["output"].get("blocked") for call in tool_calls):
        return "A guardrail stopped an account change. Decide that change only after you verify the caller."
    return "Review the intent, the confidence, and the tool output, then finish the call. Do not undo a freeze from this brief alone."

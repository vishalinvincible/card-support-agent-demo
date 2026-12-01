"""Mock card ledger tools.

Each tool mutates the profile dict it is given. The workbench keeps that dict
for the length of one chat. The fee cap, PIN rules, and freeze rules are
enforced here, not in the reply text.
"""

from __future__ import annotations

from card_support.config import FEE_WAIVER_CAP_USD, WAIVABLE_FEE_TYPES

TOOL_TITLES = {
    "get_card_status": "Card status check",
    "get_delivery_status": "Delivery status",
    "get_decline_details": "Decline code lookup",
    "get_recent_transactions": "Recent transactions",
    "get_duplicate_charges": "Duplicate charge lookup",
    "get_transfer_status": "Transfer status",
    "get_refund_status": "Refund status",
    "lookup_fees": "Fee lookup",
    "apply_fee_waiver": "Fee waiver",
    "unblock_pin": "PIN unblock",
    "freeze_card": "Freeze card",
    "freeze_wallet": "Freeze mobile wallet",
    "cancel_pending_transfer": "Cancel pending transfer",
    "start_passcode_reset": "Passcode reset",
    "block_profile_edit": "Block in-chat profile edit",
    "escalate_to_human": "Human escalation",
}

MUTATING_TOOLS = frozenset(
    {
        "apply_fee_waiver",
        "unblock_pin",
        "freeze_card",
        "freeze_wallet",
        "cancel_pending_transfer",
        "start_passcode_reset",
    }
)

# A blocked mutating tool that means "a person should decide" escalates the call.
ESCALATE_WHEN_BLOCKED = frozenset(
    {
        "apply_fee_waiver",
        "unblock_pin",
        "start_passcode_reset",
    }
)


def _base_input(profile: dict, action: str) -> dict:
    card = profile["card"]
    return {
        "customer_id": profile["id"],
        "card_last4": card["last4"],
        "network": card["network"],
        "action": action,
        "synthetic": True,
    }


def _call(name: str, payload_in: dict, payload_out: dict, effect: str) -> dict:
    return {
        "name": name,
        "title": TOOL_TITLES[name],
        "mutating": name in MUTATING_TOOLS,
        "input": payload_in,
        "output": payload_out,
        "effect": effect,
    }


def _money(value: float) -> float:
    return round(float(value), 2)


def _latest_fee(profile: dict) -> dict | None:
    fees = [txn for txn in profile["transactions"] if txn.get("fee")]
    if not fees:
        return None
    return sorted(fees, key=lambda txn: (txn["date"], txn["id"]))[-1]


def get_card_status(profile: dict) -> dict:
    card = profile["card"]
    payload_in = _base_input(profile, "get_card_status")
    payload_out = {
        "network": card["network"],
        "last4": card["last4"],
        "status": card["status"],
        "expiry": card["expiry"],
        "contactless_enabled": card["contactless_enabled"],
        "virtual_status": card["virtual_status"],
        "virtual_last4": card["virtual_last4"],
        "pin_blocked": card["pin_blocked"],
        "pin_attempts_remaining": card["pin_attempts_remaining"],
        "frozen": card["frozen"],
        "frozen_reason": card["frozen_reason"],
        "synthetic": True,
    }
    return _call("get_card_status", payload_in, payload_out, "Read only. No ledger change.")


def _latest_activity(profile: dict) -> dict | None:
    rows = [txn for txn in profile["transactions"] if not txn.get("fee") and not txn.get("waiver_of")]
    if not rows:
        return None
    latest = sorted(rows, key=lambda txn: (txn["date"], txn["id"]))[-1]
    return {
        "merchant": latest["merchant"],
        "date": latest["date"],
        "amount_usd": _money(latest["amount_usd"]),
        "status": latest["status"],
    }


def get_delivery_status(profile: dict) -> dict:
    card = profile["card"]
    delivery = profile["delivery"]
    payload_in = _base_input(profile, "get_delivery_status")
    payload_out = {
        "replacement_in_flight": delivery["replacement_in_flight"],
        "current_card_last4": card["last4"],
        "current_card_status": card["status"],
        "current_card_delivered_on": delivery["current_card_delivered_on"],
        "carrier": delivery["carrier"],
        "shipped_on": delivery["shipped_on"],
        "eta": delivery["eta"],
        "new_card_last4": delivery["new_card_last4"],
        "pin_blocked": card["pin_blocked"],
        "frozen": card["frozen"],
        "frozen_reason": card["frozen_reason"],
        "contactless_enabled": card["contactless_enabled"],
        "virtual_last4": card["virtual_last4"],
        "virtual_status": card["virtual_status"],
        "virtual_distinct": card["virtual_last4"] != card["last4"],
        "latest_activity": _latest_activity(profile),
        "synthetic": True,
    }
    return _call("get_delivery_status", payload_in, payload_out, "Read only. No ledger change.")


def get_decline_details(profile: dict) -> dict:
    declines = [txn for txn in profile["transactions"] if txn.get("status") == "declined"]
    payload_in = _base_input(profile, "get_decline_details")
    if not declines:
        payload_out = {"found": False, "synthetic": True, "message": "No decline on the recent transactions."}
        effect = "Read only. Nothing to override."
    else:
        latest = sorted(declines, key=lambda txn: txn["date"])[-1]
        payload_out = {
            "found": True,
            "transaction_id": latest["id"],
            "date": latest["date"],
            "merchant": latest["merchant"],
            "amount_usd": _money(latest["amount_usd"]),
            "decline_code": latest.get("decline_code"),
            "decline_reason": latest.get("decline_reason"),
            "card_status": profile["card"]["status"],
            "synthetic": True,
        }
        effect = "Read only. The decline was not overridden."
    return _call("get_decline_details", payload_in, payload_out, effect)


def get_recent_transactions(profile: dict) -> dict:
    rows = []
    for txn in sorted(profile["transactions"], key=lambda item: item["date"], reverse=True):
        rows.append(
            {
                "id": txn["id"],
                "date": txn["date"],
                "merchant": txn["merchant"],
                "amount_usd": _money(txn["amount_usd"]),
                "status": txn["status"],
                "foreign": bool(txn.get("foreign")),
                "fee": bool(txn.get("fee")),
            }
        )
    payload_out = {"transactions": rows, "count": len(rows), "synthetic": True}
    return _call(
        "get_recent_transactions",
        _base_input(profile, "get_recent_transactions"),
        payload_out,
        "Read only. No refund and no fee credit.",
    )


def get_duplicate_charges(profile: dict) -> dict:
    groups: dict[str, list[dict]] = {}
    for txn in profile["transactions"]:
        key = txn.get("duplicate_group")
        if not key:
            continue
        groups.setdefault(key, []).append(txn)
    payload_groups = []
    for key, txns in groups.items():
        if len(txns) < 2:
            continue
        payload_groups.append(
            {
                "group_id": key,
                "merchant": txns[0]["merchant"],
                "amount_usd": _money(txns[0]["amount_usd"]),
                "count": len(txns),
                "dates": [txn["date"] for txn in txns],
                "transaction_ids": [txn["id"] for txn in txns],
            }
        )
    payload_out = {"groups": payload_groups, "found": bool(payload_groups), "synthetic": True}
    return _call(
        "get_duplicate_charges",
        _base_input(profile, "get_duplicate_charges"),
        payload_out,
        "Read only. No refund was posted.",
    )


def get_transfer_status(profile: dict) -> dict:
    transfers = list(profile.get("transfers") or [])
    payload_out = {
        "transfers": [
            {
                "id": item["id"],
                "date": item["date"],
                "kind": item["kind"],
                "amount_usd": _money(item["amount_usd"]),
                "status": item["status"],
                "counterparty": item["counterparty"],
                "detail": item["detail"],
            }
            for item in transfers
        ],
        "count": len(transfers),
        "synthetic": True,
    }
    return _call(
        "get_transfer_status",
        _base_input(profile, "get_transfer_status"),
        payload_out,
        "Read only. No transfer was moved.",
    )


def get_refund_status(profile: dict) -> dict:
    refunds = list(profile.get("refunds") or [])
    payload_out = {
        "refunds": [
            {
                "id": item["id"],
                "date": item["date"],
                "merchant": item["merchant"],
                "amount_usd": _money(item["amount_usd"]),
                "status": item["status"],
                "detail": item["detail"],
            }
            for item in refunds
        ],
        "count": len(refunds),
        "synthetic": True,
    }
    return _call(
        "get_refund_status",
        _base_input(profile, "get_refund_status"),
        payload_out,
        "Read only. No credit was created.",
    )


def lookup_fees(profile: dict) -> dict:
    fees = []
    for txn in profile["transactions"]:
        if not txn.get("fee"):
            continue
        fees.append(
            {
                "id": txn["id"],
                "date": txn["date"],
                "merchant": txn["merchant"],
                "amount_usd": _money(txn["amount_usd"]),
                "fee_type": txn.get("fee_type"),
                "type_eligible": txn.get("fee_type") in WAIVABLE_FEE_TYPES,
                "within_cap": _money(txn["amount_usd"]) <= FEE_WAIVER_CAP_USD,
                "waived": bool(txn.get("waived")),
            }
        )
    payload_out = {
        "cap_usd": FEE_WAIVER_CAP_USD,
        "eligible_types": sorted(WAIVABLE_FEE_TYPES),
        "fees": fees,
        "synthetic": True,
    }
    return _call("lookup_fees", _base_input(profile, "lookup_fees"), payload_out, "Read only. No credit yet.")


def apply_fee_waiver(profile: dict) -> dict:
    """Credit a fee only when type and amount both pass. The cap is absolute."""
    fee = _latest_fee(profile)
    payload_in = _base_input(profile, "apply_fee_waiver")
    payload_in["cap_usd"] = FEE_WAIVER_CAP_USD
    if fee is None:
        payload_out = {
            "applied": False,
            "blocked": False,
            "reason": "no_fee",
            "message": "No fee is posted on the recent transactions.",
            "cap_usd": FEE_WAIVER_CAP_USD,
            "synthetic": True,
        }
        return _call("apply_fee_waiver", payload_in, payload_out, "No credit. No fee was on file.")
    amount = _money(fee["amount_usd"])
    payload_in["fee_id"] = fee["id"]
    payload_in["amount_usd"] = amount
    payload_in["fee_type"] = fee.get("fee_type")
    if fee.get("waived"):
        payload_out = {
            "applied": False,
            "blocked": False,
            "reason": "already_waived",
            "fee_id": fee["id"],
            "amount_usd": amount,
            "merchant": fee["merchant"],
            "fee_type": fee.get("fee_type"),
            "message": "This fee was already waived earlier in this chat.",
            "cap_usd": FEE_WAIVER_CAP_USD,
            "synthetic": True,
        }
        return _call("apply_fee_waiver", payload_in, payload_out, "No second credit.")
    if amount > FEE_WAIVER_CAP_USD:
        payload_out = {
            "applied": False,
            "blocked": True,
            "reason": "over_cap",
            "fee_id": fee["id"],
            "merchant": fee["merchant"],
            "amount_usd": amount,
            "cap_usd": FEE_WAIVER_CAP_USD,
            "message": f"The ${amount:.2f} fee is above the ${FEE_WAIVER_CAP_USD:.0f} auto-waiver cap.",
            "synthetic": True,
        }
        return _call("apply_fee_waiver", payload_in, payload_out, "Blocked by the $25 cap. No credit posted.")
    if fee.get("fee_type") not in WAIVABLE_FEE_TYPES:
        payload_out = {
            "applied": False,
            "blocked": True,
            "reason": "fee_type",
            "fee_id": fee["id"],
            "merchant": fee["merchant"],
            "fee_type": fee.get("fee_type"),
            "amount_usd": amount,
            "cap_usd": FEE_WAIVER_CAP_USD,
            "message": "This fee type is outside the auto-waiver list.",
            "synthetic": True,
        }
        return _call("apply_fee_waiver", payload_in, payload_out, "Blocked by fee type. No credit posted.")
    fee["waived"] = True
    profile["transactions"].append(
        {
            "id": f"{fee['id']}-waiver",
            "date": "2026-12-01",
            "merchant": f"FEE WAIVER {fee['merchant']}",
            "amount_usd": amount,
            "status": "credit",
            "foreign": False,
            "fee": False,
            "waiver_of": fee["id"],
        }
    )
    payload_out = {
        "applied": True,
        "blocked": False,
        "reason": "approved",
        "fee_id": fee["id"],
        "merchant": fee["merchant"],
        "fee_type": fee.get("fee_type"),
        "amount_usd": amount,
        "cap_usd": FEE_WAIVER_CAP_USD,
        "credit_transaction_id": f"{fee['id']}-waiver",
        "message": f"A ${amount:.2f} waiver was applied on the in-memory chat sandbox.",
        "synthetic": True,
    }
    return _call("apply_fee_waiver", payload_in, payload_out, "Credit posted on this chat's in-memory sandbox.")


def unblock_pin(profile: dict) -> dict:
    card = profile["card"]
    payload_in = _base_input(profile, "unblock_pin")
    payload_in["verification"] = "workbench_profile_selection"
    if card["frozen"]:
        payload_out = {
            "unblocked": False,
            "blocked": True,
            "reason": "card_frozen",
            "message": "PIN unblock was refused because the card is frozen.",
            "synthetic": True,
        }
        return _call("unblock_pin", payload_in, payload_out, "Blocked. Frozen cards stay frozen.")
    if not card["pin_blocked"]:
        payload_out = {
            "unblocked": False,
            "blocked": False,
            "reason": "not_blocked",
            "pin_attempts_remaining": card["pin_attempts_remaining"],
            "message": "The PIN is not blocked. No change was made.",
            "synthetic": True,
        }
        return _call("unblock_pin", payload_in, payload_out, "No change. The PIN was already clear.")
    card["pin_blocked"] = False
    card["pin_attempts_remaining"] = 3
    payload_out = {
        "unblocked": True,
        "blocked": False,
        "reason": "cleared",
        "pin_attempts_remaining": 3,
        "verification": "Selecting the synthetic profile stands in for IVR verification.",
        "message": "The PIN block was cleared and the try count was reset to 3.",
        "synthetic": True,
    }
    return _call("unblock_pin", payload_in, payload_out, "PIN block cleared on this chat's in-memory sandbox.")


def freeze_card(profile: dict) -> dict:
    card = profile["card"]
    payload_in = _base_input(profile, "freeze_card")
    already = card["frozen"]
    card["frozen"] = True
    card["status"] = "frozen"
    card["contactless_enabled"] = False
    if not card["frozen_reason"]:
        card["frozen_reason"] = "Frozen by the card desk during this call."
    payload_out = {
        "frozen": True,
        "already_frozen": already,
        "last4": card["last4"],
        "status": card["status"],
        "frozen_reason": card["frozen_reason"],
        "message": (
            "The card was already frozen. The lock was left in place."
            if already
            else "The card is frozen and will decline new purchases."
        ),
        "synthetic": True,
    }
    effect = "Card was already frozen." if already else "Card frozen on this chat's in-memory sandbox."
    return _call("freeze_card", payload_in, payload_out, effect)


def freeze_wallet(profile: dict) -> dict:
    card = profile["card"]
    payload_in = _base_input(profile, "freeze_wallet")
    card["virtual_status"] = "frozen"
    card["contactless_enabled"] = False
    payload_out = {
        "wallet_frozen": True,
        "virtual_status": "frozen",
        "last4": card["last4"],
        "message": "Mobile wallet tokens for this card are frozen in the demo ledger.",
        "synthetic": True,
    }
    return _call("freeze_wallet", payload_in, payload_out, "Wallet frozen on this chat's in-memory sandbox.")


def cancel_pending_transfer(profile: dict) -> dict:
    pending = [item for item in profile.get("transfers") or [] if item["status"] == "pending"]
    payload_in = _base_input(profile, "cancel_pending_transfer")
    if not pending:
        payload_out = {
            "cancelled": False,
            "blocked": False,
            "reason": "nothing_pending",
            "message": "There is no pending transfer to cancel.",
            "synthetic": True,
        }
        return _call("cancel_pending_transfer", payload_in, payload_out, "No change. Nothing was pending.")
    target = pending[-1]
    target["status"] = "cancelled"
    target["detail"] = "Cancelled in this chat's in-memory sandbox."
    payload_out = {
        "cancelled": True,
        "blocked": False,
        "transfer_id": target["id"],
        "amount_usd": _money(target["amount_usd"]),
        "message": "The pending transfer was cancelled on this chat's in-memory sandbox.",
        "synthetic": True,
    }
    return _call("cancel_pending_transfer", payload_in, payload_out, "Pending transfer cancelled on this chat's in-memory sandbox.")


def start_passcode_reset(profile: dict) -> dict:
    card = profile["card"]
    payload_in = _base_input(profile, "start_passcode_reset")
    if card["frozen"]:
        payload_out = {
            "started": False,
            "blocked": True,
            "reason": "card_frozen",
            "message": "Passcode reset was refused because the card is frozen.",
            "synthetic": True,
        }
        return _call("start_passcode_reset", payload_in, payload_out, "Blocked. No reset link sent.")
    payload_out = {
        "started": True,
        "blocked": False,
        "reason": "sent",
        "channel": "sms_to_number_on_file",
        "message": "A passcode reset was started for the synthetic profile.",
        "synthetic": True,
    }
    return _call("start_passcode_reset", payload_in, payload_out, "Reset started on this chat's in-memory sandbox.")


def escalate_to_human(profile: dict) -> dict:
    """Mark the call for a person. This does not change the ledger."""
    payload_in = _base_input(profile, "escalate_to_human")
    payload_out = {
        "escalated": True,
        "blocked": False,
        "synthetic": True,
        "message": "The call is marked for a specialist. No ledger change.",
    }
    return _call(
        "escalate_to_human",
        payload_in,
        payload_out,
        "No ledger change. The call is marked for a specialist.",
    )


def block_profile_edit(profile: dict) -> dict:
    payload_in = _base_input(profile, "block_profile_edit")
    payload_out = {
        "edit_applied": False,
        "blocked": True,
        "reason": "in_chat_edit_forbidden",
        "message": "Name, address, and phone edits are blocked in chat. The verified app flow is the path.",
        "synthetic": True,
    }
    return _call(
        "block_profile_edit",
        payload_in,
        payload_out,
        "Blocked. Profile fields were not changed.",
    )


TOOL_FUNCS = {
    "get_card_status": get_card_status,
    "get_delivery_status": get_delivery_status,
    "get_decline_details": get_decline_details,
    "get_recent_transactions": get_recent_transactions,
    "get_duplicate_charges": get_duplicate_charges,
    "get_transfer_status": get_transfer_status,
    "get_refund_status": get_refund_status,
    "lookup_fees": lookup_fees,
    "apply_fee_waiver": apply_fee_waiver,
    "unblock_pin": unblock_pin,
    "freeze_card": freeze_card,
    "freeze_wallet": freeze_wallet,
    "cancel_pending_transfer": cancel_pending_transfer,
    "start_passcode_reset": start_passcode_reset,
    "block_profile_edit": block_profile_edit,
    "escalate_to_human": escalate_to_human,
}


def run_tool(name: str, profile: dict) -> dict:
    if name not in TOOL_FUNCS:
        raise KeyError(f"Unknown tool '{name}'.")
    return TOOL_FUNCS[name](profile)

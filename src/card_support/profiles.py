"""Four synthetic cardholders for the live workbench.

Nothing in this module is a real customer, card, or transaction.
"""

from __future__ import annotations

import copy

PROFILES: dict[str, dict] = {
    "ava-rahman": {
        "id": "ava-rahman",
        "name": "Ava Rahman",
        "synthetic": True,
        "blurb": "Declined purchase on file",
        "card": {
            "network": "Visa",
            "last4": "4412",
            "status": "active",
            "expiry": "08/28",
            "contactless_enabled": True,
            "virtual_status": "active",
            "virtual_last4": "4412",
            "pin_blocked": False,
            "pin_attempts_remaining": 3,
            "frozen": False,
            "frozen_reason": None,
        },
        "delivery": {
            "replacement_in_flight": False,
            "current_card_delivered_on": "2026-08-14",
            "carrier": None,
            "shipped_on": None,
            "eta": None,
            "new_card_last4": None,
        },
        "transactions": [
            {
                "id": "ava-txn-1",
                "date": "2026-12-01",
                "merchant": "Metro Market",
                "amount_usd": 64.20,
                "status": "declined",
                "decline_code": "51",
                "decline_reason": "Insufficient funds",
                "foreign": False,
                "fee": False,
            },
            {
                "id": "ava-txn-2",
                "date": "2026-11-28",
                "merchant": "Blue Bottle Coffee",
                "amount_usd": 6.40,
                "status": "posted",
                "foreign": False,
                "fee": False,
            },
            {
                "id": "ava-txn-3",
                "date": "2026-11-21",
                "merchant": "City Transit",
                "amount_usd": 2.75,
                "status": "posted",
                "foreign": False,
                "fee": False,
            },
        ],
        "transfers": [
            {
                "id": "ava-tr-1",
                "date": "2026-11-30",
                "kind": "top_up",
                "amount_usd": 200.00,
                "status": "pending",
                "counterparty": "Bank account ending 8821",
                "detail": "Waiting on the sending bank.",
            }
        ],
        "refunds": [],
    },
    "benito-alvarez": {
        "id": "benito-alvarez",
        "name": "Benito Alvarez",
        "synthetic": True,
        "blurb": "PIN blocked, and a $40 fee over the waiver cap",
        "card": {
            "network": "Mastercard",
            "last4": "9033",
            "status": "active",
            "expiry": "03/29",
            "contactless_enabled": True,
            "virtual_status": "active",
            "virtual_last4": "9033",
            "pin_blocked": True,
            "pin_attempts_remaining": 0,
            "frozen": False,
            "frozen_reason": None,
        },
        "delivery": {
            "replacement_in_flight": False,
            "current_card_delivered_on": "2025-03-02",
            "carrier": None,
            "shipped_on": None,
            "eta": None,
            "new_card_last4": None,
        },
        "transactions": [
            {
                "id": "ben-txn-1",
                "date": "2026-12-01",
                "merchant": "ATM 4th & Main",
                "amount_usd": 200.00,
                "status": "declined",
                "decline_code": "75",
                "decline_reason": "Allowable PIN tries exceeded",
                "foreign": False,
                "fee": False,
            },
            {
                "id": "ben-txn-2",
                "date": "2026-11-20",
                "merchant": "CASH ADVANCE FEE",
                "amount_usd": 40.00,
                "status": "posted",
                "foreign": False,
                "fee": True,
                "fee_type": "cash_advance",
            },
            {
                "id": "ben-txn-3",
                "date": "2026-11-27",
                "merchant": "Corner Pharmacy",
                "amount_usd": 18.16,
                "status": "posted",
                "foreign": False,
                "fee": False,
            },
        ],
        "transfers": [
            {
                "id": "ben-tr-1",
                "date": "2026-11-18",
                "kind": "transfer_out",
                "amount_usd": 150.00,
                "status": "posted",
                "counterparty": "Sam Alvarez",
                "detail": "Already posted. It cannot be cancelled here.",
            }
        ],
        "refunds": [],
    },
    "chloe-nguyen": {
        "id": "chloe-nguyen",
        "name": "Chloe Nguyen",
        "synthetic": True,
        "blurb": "A $15 foreign fee and a duplicate charge",
        "card": {
            "network": "Visa",
            "last4": "2271",
            "status": "active",
            "expiry": "11/28",
            "contactless_enabled": False,
            "virtual_status": "active",
            "virtual_last4": "5501",
            "pin_blocked": False,
            "pin_attempts_remaining": 3,
            "frozen": False,
            "frozen_reason": None,
        },
        "delivery": {
            "replacement_in_flight": False,
            "current_card_delivered_on": "2024-11-19",
            "carrier": None,
            "shipped_on": None,
            "eta": None,
            "new_card_last4": None,
        },
        "transactions": [
            {
                "id": "chloe-txn-1",
                "date": "2026-11-29",
                "merchant": "CloudBooks",
                "amount_usd": 29.99,
                "status": "posted",
                "foreign": False,
                "fee": False,
                "duplicate_group": "cloudbooks-2999",
            },
            {
                "id": "chloe-txn-2",
                "date": "2026-11-29",
                "merchant": "CloudBooks",
                "amount_usd": 29.99,
                "status": "posted",
                "foreign": False,
                "fee": False,
                "duplicate_group": "cloudbooks-2999",
            },
            {
                "id": "chloe-txn-3",
                "date": "2026-11-18",
                "merchant": "Hotel Kumo Tokyo",
                "amount_usd": 200.00,
                "status": "posted",
                "foreign": True,
                "fee": False,
            },
            {
                "id": "chloe-txn-4",
                "date": "2026-11-18",
                "merchant": "INTL TXN FEE",
                "amount_usd": 15.00,
                "status": "posted",
                "foreign": True,
                "fee": True,
                "fee_type": "foreign_transaction",
            },
        ],
        "transfers": [],
        "refunds": [
            {
                "id": "chloe-ref-1",
                "date": "2026-11-12",
                "merchant": "Northline Goods",
                "amount_usd": 24.00,
                "status": "pending",
                "detail": "Merchant refund is pending. It has not posted.",
            }
        ],
    },
    "diego-morales": {
        "id": "diego-morales",
        "name": "Diego Morales",
        "synthetic": True,
        "blurb": "Replacement card shipped, ETA 4 Dec 2026",
        "card": {
            "network": "Visa",
            "last4": "1180",
            "status": "frozen",
            "expiry": "01/27",
            "contactless_enabled": False,
            "virtual_status": "active",
            "virtual_last4": "9044",
            "pin_blocked": False,
            "pin_attempts_remaining": 3,
            "frozen": True,
            "frozen_reason": "Cardholder reported the card lost on 28 Nov 2026.",
        },
        "delivery": {
            "replacement_in_flight": True,
            "current_card_delivered_on": "2024-01-20",
            "carrier": "USPS",
            "shipped_on": "2026-11-29",
            "eta": "2026-12-04",
            "new_card_last4": "6620",
        },
        "transactions": [
            {
                "id": "diego-txn-1",
                "date": "2026-11-27",
                "merchant": "Green Grocer",
                "amount_usd": 54.10,
                "status": "posted",
                "foreign": False,
                "fee": False,
            },
            {
                "id": "diego-txn-2",
                "date": "2026-11-26",
                "merchant": "Streamflix",
                "amount_usd": 11.99,
                "status": "posted",
                "foreign": False,
                "fee": False,
            },
        ],
        "transfers": [],
        "refunds": [],
    },
}


def list_profiles() -> list[dict]:
    return [public_profile(copy.deepcopy(profile)) for profile in PROFILES.values()]


def get_profile(profile_id: str) -> dict:
    if profile_id not in PROFILES:
        known = ", ".join(PROFILES)
        raise KeyError(f"Unknown customer_id '{profile_id}'. Known synthetic profiles: {known}.")
    return copy.deepcopy(PROFILES[profile_id])


def public_profile(profile: dict) -> dict:
    card = profile["card"]
    delivery = profile["delivery"]
    return {
        "id": profile["id"],
        "name": profile["name"],
        "synthetic": True,
        "label": "Synthetic demo profile. Not a real customer.",
        "blurb": profile["blurb"],
        "network": card["network"],
        "last4": card["last4"],
        "status": card["status"],
        "contactless_enabled": card["contactless_enabled"],
        "virtual_status": card["virtual_status"],
        "pin_blocked": card["pin_blocked"],
        "frozen": card["frozen"],
        "replacement_in_flight": delivery["replacement_in_flight"],
        "replacement_eta": delivery["eta"],
    }

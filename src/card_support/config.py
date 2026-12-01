"""Shared defaults for routing, uploads, and the illustrative P&L model."""

from __future__ import annotations

# Operating point for the committed Banking77 scorecard.
# A query below this confidence is handed to a person.
DEFAULT_THRESHOLD = 0.55
THRESHOLD_MIN = 0.30
THRESHOLD_MAX = 0.95
THRESHOLD_STEP = 0.05

# If a high-risk intent sits this close behind the top guess, escalate.
HIGH_RISK_MARGIN = 0.18
HIGH_RISK_MIN_PROBABILITY = 0.12

FEE_WAIVER_CAP_USD = 25.0
WAIVABLE_FEE_TYPES = frozenset({"foreign_transaction", "extra_statement"})

DEFAULT_MONTHLY_VOLUME = 50_000
DEFAULT_HUMAN_COST = 12.0
DEFAULT_AUTO_COST = 0.35

MAX_UPLOAD_BYTES = 5_000_000
MAX_BATCH_ROWS = 20_000
MAX_TRAIN_ROWS = 10_000
MIN_TRAIN_ROWS = 8
MIN_ROWS_PER_INTENT = 4

POLICY_VERSION = "2026.12.1"

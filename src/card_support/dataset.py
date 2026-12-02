"""Download the public datasets used by the desk.

Banking77: PolyAI, CC BY 4.0.
Mirror: https://github.com/PolyAI-LDN/task-specific-datasets

Bitext Customer Support: bitext/Bitext-customer-support-llm-chatbot-training-dataset,
CDLA-Sharing-1.0, from the Hugging Face dataset repo.
"""

from __future__ import annotations

import csv
from pathlib import Path

import httpx

TRAIN_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/train.csv"
)
TEST_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/test.csv"
)
ATTRIBUTION = (
    "Banking77 by PolyAI, licensed CC BY 4.0. "
    "Train and test CSV files are fetched from the PolyAI task-specific-datasets repository."
)
EXPECTED_ROWS = {"train": 10003, "test": 3080}
EXPECTED_LABELS = 77
BANKING77_TOTAL_ROWS = EXPECTED_ROWS["train"] + EXPECTED_ROWS["test"]

BITEXT_URL = (
    "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/"
    "resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)
BITEXT_ATTRIBUTION = (
    "Bitext Customer Support "
    "(bitext/Bitext-customer-support-llm-chatbot-training-dataset), "
    "26,872 customer-support instructions across 27 intents, "
    "licensed CDLA-Sharing-1.0. "
    "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset"
)
BITEXT_LICENSE = "CDLA-Sharing-1.0"
BITEXT_EXPECTED_ROWS = 26872
BITEXT_EXPECTED_LABELS = 27
BITEXT_ID = "bitext"


def _fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        response = client.get(url)
        response.raise_for_status()
        dest.write_bytes(response.content)


def _read_split(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "text" not in reader.fieldnames or "category" not in reader.fieldnames:
            raise RuntimeError(f"{path.name} is missing text or category columns.")
        for record in reader:
            text = (record.get("text") or "").strip()
            label = (record.get("category") or "").strip()
            if text and label:
                rows.append((text, label))
    return rows


def download_banking77(cache_dir: Path) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_path = cache_dir / "banking77_train.csv"
    test_path = cache_dir / "banking77_test.csv"
    _fetch(TRAIN_URL, train_path)
    _fetch(TEST_URL, test_path)
    train_rows = _read_split(train_path)
    test_rows = _read_split(test_path)
    if len(train_rows) != EXPECTED_ROWS["train"] or len(test_rows) != EXPECTED_ROWS["test"]:
        raise RuntimeError(
            "Banking77 file sizes changed. "
            f"Expected {EXPECTED_ROWS['train']} train and {EXPECTED_ROWS['test']} test rows. "
            f"Got {len(train_rows)} and {len(test_rows)}."
        )
    labels = {label for _, label in train_rows}
    if len(labels) != EXPECTED_LABELS:
        raise RuntimeError(f"Expected {EXPECTED_LABELS} intents, found {len(labels)}.")
    return train_rows, test_rows


def download_bitext(cache_dir: Path) -> list[tuple[str, str]]:
    """Download the published Bitext customer-support file. No rows are added."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "bitext_customer_support.csv"
    _fetch(BITEXT_URL, path)
    rows: list[tuple[str, str]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        if "instruction" not in fields or "intent" not in fields:
            raise RuntimeError(f"{path.name} is missing instruction or intent columns.")
        for record in reader:
            text = (record.get("instruction") or "").strip()
            label = (record.get("intent") or "").strip()
            if text and label:
                rows.append((text, label))
    if len(rows) != BITEXT_EXPECTED_ROWS:
        raise RuntimeError(
            "Bitext file size changed. "
            f"Expected {BITEXT_EXPECTED_ROWS} rows, got {len(rows)}. "
            "This loader does not add or drop rows to force a count."
        )
    labels = {label for _, label in rows}
    if len(labels) != BITEXT_EXPECTED_LABELS:
        raise RuntimeError(f"Expected {BITEXT_EXPECTED_LABELS} Bitext intents, found {len(labels)}.")
    return rows

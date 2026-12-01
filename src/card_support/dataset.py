"""Download the public Banking77 splits.

Source: PolyAI, Banking77, CC BY 4.0.
Mirror: https://github.com/PolyAI-LDN/task-specific-datasets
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

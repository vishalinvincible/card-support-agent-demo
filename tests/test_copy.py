"""Pitch copy stays plain: no em dashes or en dashes in the words we wrote."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {".venv", "data", "__pycache__", ".pytest_cache"}
SKIP_FILES = {"banking77_test_cache.json", "uv.lock"}
SUFFIXES = {".py", ".js", ".css", ".html", ".md", ".csv", ".json", ".toml"}
FORBIDDEN = ("\u2014", "\u2013")


def test_authored_copy_has_no_em_or_en_dashes():
    offenders = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in SUFFIXES:
            continue
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        if path.name in SKIP_FILES:
            continue
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN:
            if token in text:
                offenders.append(f"{path.relative_to(ROOT)} contains {token!r}")
    assert offenders == []

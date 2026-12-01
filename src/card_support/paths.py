"""Locate package artifacts whether the command runs from a checkout or a venv."""

from __future__ import annotations

from pathlib import Path


def package_dir() -> Path:
    return Path(__file__).resolve().parent


def repo_root() -> Path:
    for candidate in [Path.cwd(), *Path(__file__).resolve().parents]:
        if (candidate / "pyproject.toml").exists() and (candidate / "src" / "card_support").exists():
            return candidate
    return Path.cwd()


def artifact_dir() -> Path:
    source = repo_root() / "src" / "card_support" / "artifacts"
    if (repo_root() / "src" / "card_support").exists():
        source.mkdir(parents=True, exist_ok=True)
        return source
    bundled = package_dir() / "artifacts"
    bundled.mkdir(parents=True, exist_ok=True)
    return bundled


def cache_dir() -> Path:
    path = repo_root() / "data" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def samples_dir() -> Path:
    return package_dir() / "samples"

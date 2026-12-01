"""Optional reply rephrasing through an OpenAI-compatible chat endpoint.

The router, the tools, and the tier never move. If the call fails, the
template reply is what the caller hears.
"""

from __future__ import annotations

import os

import httpx

_SYSTEM = (
    "You rewrite a credit card call center reply. "
    "Keep every fact, amount, date, and decision in the draft. "
    "Do not add facts, refunds, or promises. "
    "If the draft says a specialist is next, keep that. "
    "Use short sentences and plain words. "
    "Do not use em dashes or en dashes. "
    "Return only the reply text."
)


def phrasing_available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY", "").strip())


def maybe_rephrase(draft: str, facts: dict, enabled: bool) -> dict:
    if not enabled or not phrasing_available():
        return {"text": draft, "source": "template"}
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    key = os.environ["OPENAI_API_KEY"].strip()
    user = (
        "Rewrite this reply.\n\n"
        f"Draft:\n{draft}\n\n"
        "Facts you may use, and must not go beyond:\n"
        f"{facts}"
    )
    try:
        response = httpx.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": user},
                ],
            },
            timeout=12.0,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"].strip()
        if not text:
            return {"text": draft, "source": "template"}
        return {"text": text, "source": "openai"}
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
        return {"text": draft, "source": "template"}

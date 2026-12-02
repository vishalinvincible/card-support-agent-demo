"""LLM providers for the live workbench.

Ollama is the primary local engine. OpenAI and Anthropic are optional.
Every call goes through httpx. If nothing is reachable, the desk stays on
the deterministic router.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import httpx

DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-haiku-latest"
DEFAULT_ANTHROPIC_BASE = "https://api.anthropic.com"

# Prefer models that follow tool calls. The first installed match wins.
_PREFERRED_MODELS = (
    "qwen2.5:7b",
    "qwen2.5",
    "llama3.1",
    "llama3.2",
    "mistral",
    "gemma2",
    "gemma3",
)

OFFLINE_LABEL = "Agent: Offline fallback (start Ollama for LLM mode)"
OFFLINE_EXPLICIT_LABEL = "Agent: Offline deterministic router"


class ProviderError(RuntimeError):
    """The selected model did not return a usable chat completion."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass(frozen=True)
class ResolvedEngine:
    provider: str
    model: str | None
    label: str
    fallback: bool
    fallback_reason: str | None = None

    def as_dict(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "label": self.label,
            "fallback": self.fallback,
            "fallback_reason": self.fallback_reason,
        }


def ollama_base_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE).rstrip("/")


def openai_base_url() -> str:
    return os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")


def anthropic_base_url() -> str:
    return os.environ.get("ANTHROPIC_BASE_URL", DEFAULT_ANTHROPIC_BASE).rstrip("/")


def openai_configured() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY", "").strip())


def anthropic_configured() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


def openai_model() -> str:
    return os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL


def anthropic_model() -> str:
    return os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL).strip() or DEFAULT_ANTHROPIC_MODEL


def requested_ollama_model(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    return os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL


def list_ollama_models(client: httpx.Client | None = None) -> tuple[bool, list[str]]:
    """Return (reachable, model names). A refused connection is not an error."""
    url = f"{ollama_base_url()}/api/tags"
    try:
        if client is None:
            response = httpx.get(url, timeout=0.6)
        else:
            response = client.get(url)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError, TypeError):
        return False, []
    names = []
    for row in payload.get("models") or []:
        name = row.get("name") if isinstance(row, dict) else None
        if name:
            names.append(str(name))
    return True, names


def pick_ollama_model(installed: list[str], explicit: str | None = None) -> str | None:
    if not installed:
        return None
    wanted = requested_ollama_model(explicit)
    exact = _match_model(installed, wanted)
    if exact:
        return exact
    for pref in _PREFERRED_MODELS:
        found = _match_model(installed, pref)
        if found:
            return found
    return installed[0]


def _match_model(installed: list[str], wanted: str) -> str | None:
    for name in installed:
        if name == wanted:
            return name
    prefix = wanted + ":" if ":" not in wanted else wanted
    for name in installed:
        if name.startswith(prefix) or name.startswith(wanted):
            return name
    return None


def _offline(reason: str, *, explicit: bool = False) -> ResolvedEngine:
    return ResolvedEngine(
        provider="offline",
        model=None,
        label=OFFLINE_EXPLICIT_LABEL if explicit else OFFLINE_LABEL,
        fallback=not explicit,
        fallback_reason=None if explicit else reason,
    )


def resolve_provider(
    choice: str | None,
    ollama_model: str | None = None,
    client: httpx.Client | None = None,
) -> ResolvedEngine:
    """Pick the engine for one turn. Auto prefers a local Ollama model."""
    selected = (choice or "auto").strip().lower()
    if selected == "auto":
        forced = os.environ.get("CARD_SUPPORT_ENGINE", "").strip().lower()
        if forced in {"offline", "ollama", "openai", "anthropic"}:
            selected = forced
    if selected == "offline":
        return _offline("The workbench is on the deterministic router.", explicit=True)
    if selected == "openai":
        if not openai_configured():
            return _offline("OPENAI_API_KEY is not set.")
        model = openai_model()
        return ResolvedEngine("openai", model, f"Agent: OpenAI ({model})", False, None)
    if selected == "anthropic":
        if not anthropic_configured():
            return _offline("ANTHROPIC_API_KEY is not set.")
        model = anthropic_model()
        return ResolvedEngine("anthropic", model, f"Agent: Anthropic ({model})", False, None)
    if selected not in {"auto", "ollama"}:
        return _offline(f"Unknown engine '{selected}'.")

    reachable, installed = list_ollama_models(client)
    if reachable:
        model = pick_ollama_model(installed, ollama_model if selected == "ollama" or ollama_model else None)
        if model:
            return ResolvedEngine("ollama", model, f"Agent: Ollama ({model})", False, None)
        if selected == "ollama":
            return _offline("Ollama is running, but no model is installed. Pull one with: ollama pull qwen2.5:7b")
    elif selected == "ollama":
        return _offline(f"Ollama is not reachable at {ollama_base_url()}.")

    if openai_configured():
        model = openai_model()
        return ResolvedEngine("openai", model, f"Agent: OpenAI ({model})", False, None)
    if anthropic_configured():
        model = anthropic_model()
        return ResolvedEngine("anthropic", model, f"Agent: Anthropic ({model})", False, None)
    if not reachable:
        reason = "Ollama is not reachable and no cloud API key is set."
    else:
        reason = "No Ollama model is installed and no cloud API key is set."
    return _offline(reason)


def provider_catalog(choice: str | None = "auto", ollama_model: str | None = None, client: httpx.Client | None = None) -> dict:
    reachable, installed = list_ollama_models(client)
    selected = pick_ollama_model(installed, ollama_model) if installed else None
    resolved = resolve_provider(choice, ollama_model, client=client)
    return {
        "resolved": resolved.as_dict(),
        "ollama": {
            "reachable": reachable,
            "base_url": ollama_base_url(),
            "models": installed,
            "selected": selected,
            "default_model": requested_ollama_model(None),
        },
        "openai": {"configured": openai_configured(), "model": openai_model()},
        "anthropic": {"configured": anthropic_configured(), "model": anthropic_model()},
    }


def complete_chat(
    resolved: ResolvedEngine,
    messages: list[dict],
    tools: list[dict],
    client: httpx.Client | None = None,
) -> LLMResponse:
    if resolved.provider == "ollama":
        return _ollama_chat(resolved.model or DEFAULT_OLLAMA_MODEL, messages, tools, client)
    if resolved.provider == "openai":
        return _openai_chat(resolved.model or DEFAULT_OPENAI_MODEL, messages, tools, client)
    if resolved.provider == "anthropic":
        return _anthropic_chat(resolved.model or DEFAULT_ANTHROPIC_MODEL, messages, tools, client)
    raise ProviderError("No language model is selected.")


def _post(client: httpx.Client | None, url: str, headers: dict, payload: dict, timeout: float) -> dict:
    try:
        if client is None:
            response = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        else:
            response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        raise ProviderError("The model request failed.") from exc


def _parse_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _openai_tools(tools: list[dict]) -> list[dict]:
    converted = []
    for tool in tools:
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                },
            }
        )
    return converted


def _openai_messages(messages: list[dict]) -> list[dict]:
    converted = []
    for message in messages:
        role = message["role"]
        if role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": message.get("tool_call_id") or message.get("name") or "tool",
                    "content": message.get("content") or "",
                }
            )
            continue
        if role == "assistant" and message.get("tool_calls"):
            converted.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call.get("arguments") or {}),
                            },
                        }
                        for call in message["tool_calls"]
                    ],
                }
            )
            continue
        converted.append({"role": role, "content": message.get("content") or ""})
    return converted


def _from_openai_message(message: dict) -> LLMResponse:
    calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function") or {}
        calls.append(
            ToolCall(
                id=str(call.get("id") or f"call_{index}"),
                name=str(function.get("name") or ""),
                arguments=_parse_arguments(function.get("arguments")),
            )
        )
    content = message.get("content") or ""
    return LLMResponse(content=str(content).strip(), tool_calls=[call for call in calls if call.name])


def _openai_chat(model: str, messages: list[dict], tools: list[dict], client: httpx.Client | None) -> LLMResponse:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise ProviderError("OPENAI_API_KEY is not set.")
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": _openai_messages(messages),
    }
    if tools:
        payload["tools"] = _openai_tools(tools)
        payload["tool_choice"] = "auto"
    data = _post(
        client,
        f"{openai_base_url()}/chat/completions",
        {"Authorization": f"Bearer {key}"},
        payload,
        45.0,
    )
    try:
        return _from_openai_message(data["choices"][0]["message"])
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError("OpenAI returned an unreadable response.") from exc


def _ollama_messages(messages: list[dict]) -> list[dict]:
    converted = []
    for message in messages:
        role = message["role"]
        if role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "content": message.get("content") or "",
                    "tool_name": message.get("tool_name") or message.get("name") or "",
                }
            )
            continue
        if role == "assistant" and message.get("tool_calls"):
            converted.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": [
                        {"function": {"name": call["name"], "arguments": call.get("arguments") or {}}}
                        for call in message["tool_calls"]
                    ],
                }
            )
            continue
        converted.append({"role": role, "content": message.get("content") or ""})
    return converted


def _ollama_chat(model: str, messages: list[dict], tools: list[dict], client: httpx.Client | None) -> LLMResponse:
    payload = {
        "model": model,
        "stream": False,
        "messages": _ollama_messages(messages),
    }
    if tools:
        payload["tools"] = _openai_tools(tools)
    data = _post(client, f"{ollama_base_url()}/api/chat", {}, payload, 60.0)
    message = data.get("message") if isinstance(data, dict) else None
    if not isinstance(message, dict):
        raise ProviderError("Ollama returned an unreadable response.")
    calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function") or {}
        name = function.get("name") or call.get("name") or ""
        if not name:
            continue
        calls.append(
            ToolCall(
                id=str(call.get("id") or f"call_{index}"),
                name=str(name),
                arguments=_parse_arguments(function.get("arguments")),
            )
        )
    return LLMResponse(content=str(message.get("content") or "").strip(), tool_calls=calls)


def _anthropic_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    system = []
    converted: list[dict] = []
    for message in messages:
        role = message["role"]
        if role == "system":
            if message.get("content"):
                system.append(message["content"])
            continue
        if role == "assistant" and message.get("tool_calls"):
            blocks = []
            if message.get("content"):
                blocks.append({"type": "text", "text": message["content"]})
            for call in message["tool_calls"]:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["name"],
                        "input": call.get("arguments") or {},
                    }
                )
            converted.append({"role": "assistant", "content": blocks})
            continue
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.get("tool_call_id") or "",
                "content": message.get("content") or "",
            }
            if converted and converted[-1]["role"] == "user" and isinstance(converted[-1]["content"], list):
                converted[-1]["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})
            continue
        converted.append({"role": "user" if role == "user" else "assistant", "content": message.get("content") or ""})
    return "\n\n".join(system), converted


def _anthropic_chat(model: str, messages: list[dict], tools: list[dict], client: httpx.Client | None) -> LLMResponse:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise ProviderError("ANTHROPIC_API_KEY is not set.")
    system, converted = _anthropic_messages(messages)
    payload = {
        "model": model,
        "max_tokens": 700,
        "temperature": 0.2,
        "system": system,
        "messages": converted,
    }
    if tools:
        payload["tools"] = [
            {
                "name": tool["name"],
                "description": tool["description"],
                "input_schema": tool["parameters"],
            }
            for tool in tools
        ]
    data = _post(
        client,
        f"{anthropic_base_url()}/v1/messages",
        {"x-api-key": key, "anthropic-version": "2023-06-01"},
        payload,
        45.0,
    )
    text = []
    calls = []
    try:
        for index, block in enumerate(data.get("content") or []):
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text") or "")
            elif kind == "tool_use":
                calls.append(
                    ToolCall(
                        id=str(block.get("id") or f"call_{index}"),
                        name=str(block.get("name") or ""),
                        arguments=_parse_arguments(block.get("input")),
                    )
                )
    except (AttributeError, TypeError) as exc:
        raise ProviderError("Anthropic returned an unreadable response.") from exc
    return LLMResponse(content="\n".join(part for part in text if part).strip(), tool_calls=[call for call in calls if call.name])

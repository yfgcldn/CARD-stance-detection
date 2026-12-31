"""OpenAI-SDK chat completion client.

Endpoint, credentials and model identifiers are read from environment
variables or an interactive prompt and are never stored in the repository.
"""

from __future__ import annotations

import getpass
import json
import os
import sys
import threading
import time
from typing import Any

from openai import OpenAI

from .config import Settings

_CLIENT_CACHE: dict[tuple[str, str, int], Any] = {}
_CLIENT_LOCK = threading.Lock()


def resolve_api_key(settings: Settings) -> str:
    """Resolve an API key from configured env var, OPENAI_API_KEY, or prompt."""
    key = (settings.api_key or os.environ.get(settings.api_key_env, "") or "").strip()
    if not key:
        key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key and settings.prompt_if_missing and sys.stdin.isatty():
        key = getpass.getpass("API key: ").strip()
    if not key:
        raise RuntimeError(
            "API key is not configured. Set the configured environment variable "
            f"(currently {settings.api_key_env}) or provide it interactively."
        )
    settings.api_key = key
    return key


def _client(settings: Settings) -> OpenAI:
    with _CLIENT_LOCK:
        key = resolve_api_key(settings)
        cache_key = (settings.api_base, key, settings.timeout)
        client = _CLIENT_CACHE.get(cache_key)
        if client is None:
            kwargs: dict[str, Any] = {
                "api_key": key,
                "timeout": settings.timeout,
                "max_retries": 0,
            }
            if settings.api_base:
                kwargs["base_url"] = settings.api_base
            client = OpenAI(**kwargs)
            _CLIENT_CACHE[cache_key] = client
        return client


def chat_completion(
    settings: Settings,
    messages: list[dict[str, str]],
    model: str,
    temperature: float | None = None,
    max_tokens: int | None = None,
    retries: int | None = None,
    top_p: float | None = None,
    json_mode: bool = False,
    enable_thinking: bool | None = None,
) -> str:
    settings.require_api(model)
    retries = settings.retries if retries is None else retries
    client = _client(settings)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens or settings.max_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if top_p is not None:
        kwargs["top_p"] = top_p
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if enable_thinking is not None:
        kwargs["extra_body"] = {"enable_thinking": bool(enable_thinking)}

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(stream=False, **kwargs)
            content = (response.choices[0].message.content or "").strip()
            if content:
                return content
            last_err = RuntimeError("API returned empty content")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        if attempt < retries:
            status = getattr(last_err, "status_code", None)
            wait = min(60, 5 * (2 ** attempt)) if status == 429 else min(30, 2 ** attempt)
            time.sleep(wait)
    status = getattr(last_err, "status_code", "")
    raise RuntimeError(
        f"API request failed after {retries} retries: "
        f"{type(last_err).__name__} {status}"
    )


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from a model response or raise JSONDecodeError."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise json.JSONDecodeError("No JSON object found", cleaned, 0)
    return json.loads(cleaned[start:end + 1])

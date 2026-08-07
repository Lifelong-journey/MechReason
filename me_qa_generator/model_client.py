"""Model client wrapper for the QA generator."""
from __future__ import annotations

import json
import os
import re
import time
import sys
from typing import Any

from json_repair import repair_json


DEFAULT_BASE_URL = os.getenv("BASE_URL", "https://api.openai.com/v1")
DEFAULT_MODEL = "kimi-k2.6"

_CODE_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL)


class ModelConfigError(RuntimeError):
    pass


def build_client(api_key: str | None = None, base_url: str | None = None):
    api_key = api_key or os.getenv("API_KEY")
    if not api_key:
        raise ModelConfigError("Missing API key. Set API_KEY before running.")
    try:
        from openai import OpenAI
    except ImportError:
        raise RuntimeError("openai package is required. Install with: pip install openai")
    return OpenAI(
        api_key=api_key,
        base_url=base_url or os.getenv("BASE_URL", DEFAULT_BASE_URL),
    )


def chat_completion(
    messages: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    max_tokens: int = 8192,
    api_key: str | None = None,
    base_url: str | None = None,
) -> str:
    client = build_client(api_key=api_key, base_url=base_url)
    attempts = 0
    while True:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            if not _is_rate_limit_error(exc):
                raise
            attempts += 1
            print(
                f"429 rate limit; retrying in 10 seconds (attempt {attempts})",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(10)


def chat_completion_with_images(
    messages: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    max_tokens: int = 8192,
    api_key: str | None = None,
    base_url: str | None = None,
) -> str:
    """Send a multi-modal message with images and return the text response."""
    return chat_completion(
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
        base_url=base_url,
    )


def parse_json_response(text: str) -> dict[str, Any]:
    candidate = extract_json_candidate(text)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        repaired = repair_json(candidate)
        return json.loads(repaired)


def extract_json_candidate(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    match = _CODE_BLOCK_RE.search(stripped)
    if match:
        return match.group(1).strip()
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first >= 0 and last > first:
        return stripped[first : last + 1]
    raise ValueError("Model response did not contain a JSON object.")


def _is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    return "429" in str(exc)

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any

from json_repair import repair_json
from openai import OpenAI


DEFAULT_BASE_URL = os.getenv("BASE_URL", "https://api.openai.com/v1")
DEFAULT_MODEL = "kimi-k2.6"


class ModelConfigError(RuntimeError):
    pass


def build_client(api_key: str | None = None, base_url: str | None = None) -> OpenAI:
    api_key = api_key or os.getenv("API_KEY")
    if not api_key:
        raise ModelConfigError("Missing API key. Set API_KEY before running extraction.")
    return OpenAI(
        api_key=api_key,
        base_url=base_url or os.getenv("BASE_URL", DEFAULT_BASE_URL),
    )


def chat_completion(
    messages: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    max_tokens: int = 10000,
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
            print(f"429 rate limit/congestion from model API; retrying in 10 seconds (attempt {attempts})", file=sys.stderr, flush=True)
            time.sleep(10)


def parse_json_response(text: str) -> dict[str, Any]:
    candidate = extract_json_candidate(text)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        repaired = repair_json(candidate)
        return json.loads(repaired)


def parse_multi_json_response(text: str) -> list[dict[str, Any]]:
    """Parse response that may contain multiple JSON objects (one per conclusion)."""
    stripped = text.strip()

    # If it's a single JSON array, parse directly
    if stripped.startswith("["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            repaired = repair_json(stripped)
            return json.loads(repaired)

    # If it's a single JSON object with chains array
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                if "chains" in obj:
                    return obj["chains"]
                if "reasoning_chain" in obj:
                    return [obj]
        except json.JSONDecodeError:
            pass

    # Split by "}\n{" pattern and parse each object
    chains = []
    # Add back the delimiters we split on
    segments = re.split(r"}\s*\n\s*\{", stripped)
    
    for i, segment in enumerate(segments):
        if i == 0 and not segment.endswith("}"):
            segment = segment + "}"
        elif i > 0:
            segment = "{" + segment
        elif not segment.startswith("{"):
            segment = "{" + segment
            
        segment = segment.strip()
        if not segment:
            continue
            
        try:
            obj = json.loads(segment)
        except json.JSONDecodeError:
            try:
                repaired = repair_json(segment)
                obj = json.loads(repaired)
            except json.JSONDecodeError:
                continue
                
        if isinstance(obj, dict) and "reasoning_chain" in obj:
            chains.append(obj)
        elif isinstance(obj, dict) and "chains" in obj:
            chains.extend(obj["chains"])

    if chains:
        return chains

    raise ValueError("Model response did not contain valid JSON objects with reasoning_chain.")


def extract_json_candidate(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.S)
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

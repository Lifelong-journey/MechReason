"""Processor: core validation logic."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .collector import (
    build_image_lines,
    build_multimodal_content,
    resolve_image_paths,
)
from .model_client import chat_completion_with_images, parse_json_response
from .prompts import EVALUATION_USER_PROMPT, SYSTEM_PROMPT


def validate_qa(
    qa_data: dict[str, Any],
    root: Path,
    model: str,
    base_url: str | None,
    temperature: float,
    max_tokens: int,
    raw_dir: Path | None,
    task_id: str,
) -> dict[str, Any]:
    """
    Validate a single QA pair using the model with visual materials.

    Returns the validation result dict with decision and metadata.
    """
    question = qa_data.get("question", "")
    answer = qa_data.get("answer", "")
    chain_of_thought = qa_data.get("chain_of_thought", "")
    images_used: list[str] = qa_data.get("images_used", [])

    resolved_images = resolve_image_paths(images_used, root)

    if raw_dir:
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / "input.json").write_text(
            json.dumps(qa_data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    image_lines = build_image_lines(resolved_images)
    image_text = "\n".join(image_lines) if image_lines else "(No images available)"

    if not resolved_images or all(not img["exists"] for img in resolved_images):
        raise ValueError(f"No valid images found for {task_id}. Cannot evaluate without visuals.")

    multimodal_content = build_multimodal_content(resolved_images)

    user_prompt = EVALUATION_USER_PROMPT.format(
        question=question,
        answer=answer,
        chain_of_thought=chain_of_thought,
        image_lines=image_text,
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": multimodal_content + [{"type": "text", "text": user_prompt}],
        },
    ]

    if raw_dir:
        (raw_dir / "prompt.json").write_text(
            json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    raw_response = chat_completion_with_images(
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        base_url=base_url,
    )

    if raw_dir:
        (raw_dir / "response.txt").write_text(raw_response, encoding="utf-8")

    parsed = parse_json_response(raw_response)

    decision = parsed.get("decision", {})
    accept = bool(decision.get("accept", False))

    image_count = sum(1 for img in resolved_images if img["exists"])

    result: dict[str, Any] = {
        "task_id": task_id,
        "paper_id": qa_data.get("paper_id", ""),
        "conclusion_id": qa_data.get("conclusion_id", ""),
        "accept": accept,
        "failed_criteria": decision.get("failed_criteria", []) if not accept else [],
        "explanation": decision.get("explanation", ""),
        "images_count": image_count,
    }

    if accept:
        metadata = parsed.get("metadata", {})
        result.update({
            "question_type": metadata.get("question_type", ""),
            "required_abilities": metadata.get("required_abilities", []),
            "domain_knowledge": metadata.get("domain_knowledge", []),
            "visual_types": metadata.get("visual_types", []),
        })

    return result

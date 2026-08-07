"""Main QA generation pipeline."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from .collector import (
    collect_chains_from_dir,
    load_parsed_summary,
    match_images_for_premises,
)
from .model_client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    chat_completion_with_images,
    parse_json_response,
)
from .prompts import (
    SINGLE_CALL_SYSTEM_PROMPT,
    SINGLE_CALL_USER_PROMPT,
)


def image_to_data_url(path: Path) -> str:
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    ext = path.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64,{data}"


def build_single_call_messages(
    chain: dict[str, Any],
    matched_images: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build multi-modal messages for the single-call filter+generate prompt."""

    image_lines = []
    content: list[dict[str, Any]] = []

    for idx, img_info in enumerate(matched_images, start=1):
        json_path_str = img_info.get("json_path", "")
        json_path = Path(json_path_str)
        caption = img_info.get("caption", "")
        source_loc = img_info.get("source_location", "")

        img_path = json_path.with_suffix(".image.png")

        if img_path.exists():
            data_url = image_to_data_url(img_path)
            content.append({"type": "image_url", "image_url": {"url": data_url}})
            image_lines.append(f"- **[Image {idx}]** `{img_path}` — {caption} (Location: {source_loc})")
        else:
            image_lines.append(f"- **[Image {idx}]** (NOT FOUND) — {caption} (Location: {source_loc})")

    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": SINGLE_CALL_USER_PROMPT.format(
            available_images="\n".join(image_lines),
            chain_json=json.dumps(chain, ensure_ascii=False, indent=2),
        )}
    ]
    user_content.extend(content)

    return [
        {"role": "system", "content": SINGLE_CALL_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def run_single_call(
    chain: dict[str, Any],
    matched_images: list[dict[str, Any]],
    model: str,
    base_url: str | None,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    """
    Run the single-call model: evaluate chain suitability and generate QA if accepted.
    """
    messages = build_single_call_messages(chain, matched_images)
    raw = chat_completion_with_images(
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        base_url=base_url,
    )
    return parse_json_response(raw)


def process_chain(
    chain: dict[str, Any],
    parsed_root: Path,
    model: str,
    base_url: str | None,
    temperature: float,
    max_tokens: int,
    raw_dir: Path,
    root: Path | None = None,
    task_id: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """
    Process a single reasoning chain end-to-end with ONE model call.

    Returns:
        (status, result_or_error_info)
        status: "ok" | "skipped" | "rejected" | "error"
    """
    # task_id can be passed in to handle nested-chain unwrapping
    if task_id is None:
        paper_id = chain.get("paper_id", "")
        conclusion_id = chain.get("conclusion_id", "unknown")
        task_id = f"{paper_id}_{conclusion_id}"
    else:
        paper_id = chain.get("paper_id", "")
        conclusion_id = chain.get("conclusion_id", "unknown")

    raw_task_dir = raw_dir / task_id
    raw_task_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Match images for premises
    matched_images, unmatched = match_images_for_premises(chain, parsed_root)

    if not matched_images:
        return "error", {"reason": "no_images_matched", "task_id": task_id}

    # Ensure ALL matched images have actual image files
    if not all(img_info.get("images") for img_info in matched_images):
        return "rejected", {"reason": "some_images_not_found", "task_id": task_id}

    # Save intermediate data
    (raw_task_dir / "chain.json").write_text(
        json.dumps(chain, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (raw_task_dir / "matched_images.json").write_text(
        json.dumps(matched_images, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Build messages and save prompt BEFORE calling model
    messages = build_single_call_messages(chain, matched_images)
    (raw_task_dir / "generation_prompt.json").write_text(
        json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Step 2: Single model call — evaluate + generate
    result = run_single_call(
        chain=chain,
        matched_images=matched_images,
        model=model,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    # Save response
    (raw_task_dir / "generation_response.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Parse decision
    decision = result.get("decision", {})
    accept = bool(decision.get("accept", False))
    reason = str(decision.get("reason", "unknown"))

    if not accept:
        return "rejected", {"reason": reason, "explanation": str(decision.get("explanation", "")), "task_id": task_id}

    # Build images_used — filter to only the visuals the model actually used
    root_path = root or parsed_root
    qa = result.get("qa", {})
    visuals_used: list[str] = qa.get("visuals_used", [])

    # Normalize visual names so "Table 2" matches "Table 2. Basic parameters..."
    # and "Figure 1" / "Fig. 1" both match "Fig. 1. Chevron pattern..."
    # Canonical form: "Fig N" or "Table N"
    def _strip_caption(name: str) -> str:
        import re
        m = re.match(
            r"(Fig(?:ure)?|Table)\.?\s*(\d+)",
            name.strip(),
            re.IGNORECASE,
        )
        if m:
            label = m.group(1)
            num = m.group(2)
            # Normalize "Figure" → "Fig"
            label = re.sub(r"Figure", "Fig", label, flags=re.IGNORECASE)
            return f"{label} {num}"
        return name.strip()

    used_keys = {_strip_caption(v) for v in visuals_used}

    images_used: list[str] = []
    for img_info in matched_images:
        caption = img_info.get("caption", "").strip()
        if not used_keys or _strip_caption(caption) in used_keys:
            json_path = Path(img_info.get("json_path", ""))
            img_path = json_path.with_suffix(".image.png")
            try:
                rel = img_path.relative_to(root_path).as_posix()
            except ValueError:
                rel = img_path.as_posix()
            images_used.append(rel)

    # Build clean result for results/
    clean: dict[str, Any] = {
        "task_id": task_id,
        "paper_id": paper_id,
        "conclusion_id": conclusion_id,
        "question": qa.get("question", ""),
        "answer": qa.get("answer", ""),
        "chain_of_thought": qa.get("chain_of_thought", ""),
        "images_used": images_used,
    }

    return "ok", clean


def validate_result(result: dict[str, Any]) -> list[str]:
    """Validate the generated QA result. Returns list of error messages."""
    errors = []
    required = ["question", "answer", "chain_of_thought"]
    for field in required:
        if field not in result or not result[field]:
            errors.append(f"Missing required field: {field}")
    return errors


def generate(
    root: Path,
    parsed_root: Path,
    model: str = DEFAULT_MODEL,
    base_url: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 8192,
    workers: int = 1,
    output_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, int]:
    """
    Main entry point: collect chains and process them.
    Returns stats dict.
    """
    root = root.resolve()
    if output_dir is None:
        output_dir = root / "outputs" / "me_qa"
    output_dir = output_dir.resolve()

    chains = collect_chains_from_dir(root)
    print(f"Found {len(chains)} chains")

    # Load parsed summary for image matching
    parsed_summary = load_parsed_summary(parsed_root)

    # Match images for each chain
    tasks: list[tuple[Path, dict[str, Any]]] = []
    for chain in chains:
        task_id = f"{chain['paper_id']}_{chain['conclusion_id']}"
        result_file = results_dir / f"{task_id}.json"
        if result_file.exists() and not overwrite:
            continue
        tasks.append((parsed_summary, chain))

    if not tasks:
        print("All chains already processed. Use --overwrite to re-run.")
        return {"ok": 0, "rejected": 0, "error": 0, "skipped": 0}

    print(f"Processing {len(tasks)} chains with {workers} workers")

    def worker(task: tuple[Path, dict[str, Any]]) -> tuple[str, dict[str, Any] | None]:
        parsed_root_path, chain = task
        paper_id = chain.get("paper_id", "")
        conc_id = chain.get("conclusion_id", "unknown")
        task_id = f"{paper_id}_{conc_id}" if conc_id else paper_id
        status, result = process_chain(
            chain=chain,
            parsed_root=parsed_root_path,
            model=model,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            raw_dir=raw_dir,
            root=root,
            task_id=task_id,
        )
        return status, result

    max_workers = max(1, workers)
    stats = {"ok": 0, "rejected": 0, "error": 0, "skipped": 0}
    all_results = []

    if max_workers == 1 or len(tasks) <= 1:
        for task in tasks:
            status, result = worker(task)
            task_id = result.get("task_id", "") if result else ""
            _log_and_print(status, result, stats, all_results, results_dir, task_id)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(worker, task): task for task in tasks}
            for future in futures:
                status, result = future.result()
                task_id = result.get("task_id", "") if result else ""
                _log_and_print(status, result, stats, all_results, results_dir, task_id)

    print(f"\nDone. ok={stats['ok']} rejected={stats['rejected']} error={stats['error']} skipped={stats['skipped']}")
    return stats


def _log_and_print(
    status: str,
    result: dict[str, Any] | None,
    stats: dict[str, int],
    all_results: list[dict[str, Any]],
    results_dir: Path,
    task_id: str,
) -> None:
    if status == "ok" and result:
        result_path = results_dir / f"{task_id}.json"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        all_results.append(result)

    stats[status] = stats.get(status, 0) + 1

    if status == "ok":
        print(f"  ok   {task_id}")
    elif status == "rejected":
        reason = result.get("reason", "") if result else ""
        print(f"  skip {task_id} (rejected: {reason})")
    elif status == "error":
        reason = result.get("reason", "") if result else ""
        print(f"  err  {task_id} ({reason})")
    else:
        print(f"  {status} {task_id}")

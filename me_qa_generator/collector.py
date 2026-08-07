"""Collector module: discovers chain files and matches premise images."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_chain_file(path: Path) -> dict[str, Any]:
    return load_json(path)


def load_parsed_summary(parsed_root: Path) -> dict[str, Any]:
    """Load all summary.json files under parsed_root. Returns a dict keyed by paper_id."""
    summaries: dict[str, Any] = {}
    if not parsed_root.exists():
        return summaries
    for summary_path in parsed_root.glob("*/summary.json"):
        paper_id = summary_path.parent.name
        summaries[paper_id] = load_json(summary_path)
    return summaries


def match_images_for_premises(
    chain: dict[str, Any],
    parsed_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Match premises (by their `location` field) against available figure/table images.

    Returns:
        (matched_images, unmatched_premises)
    """
    paper_id = chain.get("paper_id", "")
    paper_dir = parsed_root / paper_id

    premise_list = chain.get("premises", [])
    inference_steps = chain.get("inference_steps", [])

    all_premises = list(premise_list)
    for step in inference_steps:
        step_premises = step.get("premises", [])
        all_premises.extend(step_premises)

    available_images = _discover_available_images(paper_dir)
    image_map = _build_image_map(available_images)

    matched: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []

    for premise in all_premises:
        location = premise.get("location", "")
        matched_imgs = _find_matching_image(location, image_map)
        if matched_imgs:
            matched.extend(matched_imgs)
        else:
            unmatched.append(premise)

    deduped = _deduplicate_images(matched)
    return deduped, unmatched


def _discover_available_images(paper_dir: Path) -> list[Path]:
    if not paper_dir.exists():
        return []
    return sorted(paper_dir.glob("Page.*-Cap.*.json"))


def _build_image_map(available: list[Path]) -> dict[str, dict[str, Any]]:
    """
    Build a map from canonical key (e.g. "Fig1", "Table4") to image info.

    JSON file naming convention:
      Page.<num>-Group.<num>-Cap.<Key>.json
    e.g. Page.006-Group.01-Cap.Table4.json -> Table4

    JSON fields:
      - asset_key: "Fig1", "Table4", etc.
      - captions[0]: caption string
      - No images array — image path is derived from JSON filename:
        Page.XXX-Group.YY-Cap.<Key>.json -> Page.XXX-Group.YY-Cap.<Key>.image.png
    """
    image_map: dict[str, dict[str, Any]] = {}
    for path in available:
        try:
            data = load_json(path)
            key = data.get("asset_key", "")
            if not key:
                continue
            caption = (data.get("captions") or [""])[0]
            # Derive image path from JSON filename
            img_path = path.with_suffix(".image.png")
            image_map[key] = {
                "key": key,
                "caption": caption,
                "images": [str(img_path)] if img_path.exists() else [],
                "json_path": str(path),
            }
        except Exception:
            continue
    return image_map


def _find_matching_image(location: str, image_map: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Try to find all matching images from the location string like 'Figure 1, Page 2' or 'Table 2, Page 5'.
    Returns a list (may be empty) of matched image info dicts.
    """
    location_lower = location.lower()

    fig_matches = re.findall(r"fig(?:ure)?\.?\s*(\d+)", location_lower)
    table_matches = re.findall(r"table\s*(\d+)", location_lower)

    results: list[dict[str, Any]] = []

    for fig_num in fig_matches:
        key = f"Fig{fig_num}"
        if key in image_map:
            results.append({**image_map[key], "source_location": location})

    for table_num in table_matches:
        key = f"Table{table_num}"
        if key in image_map:
            results.append({**image_map[key], "source_location": location})

    return results


def _deduplicate_images(images: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for img in images:
        key = img.get("key", "")
        if key not in seen:
            seen.add(key)
            result.append(img)
    return result


def collect_chains_from_dir(chains_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    """
    Discover all chain JSON files and load them.
    Returns list of (file_path, chain_data) tuples.
    """
    results: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(chains_dir.glob("*_chain.json")):
        try:
            data = load_json(path)
            chains = data.get("chains", [])
            for chain in chains:
                if isinstance(chain, dict) and "reasoning_chain" in chain:
                    reasoning = chain["reasoning_chain"]
                    # Preserve metadata from parent chain object
                    reasoning["paper_id"] = chain.get("paper_id", "")
                    reasoning["conclusion_id"] = chain.get("conclusion_id", "")
                    results.append((path, reasoning))
        except Exception:
            continue
    return results

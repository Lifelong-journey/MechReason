"""Collector: load QA result files and resolve image paths."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def collect_qa_results(results_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Discover all QA result JSON files under results_dir."""
    results: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = load_json(path)
            if data.get("task_id"):
                results.append((path, data))
        except Exception:
            continue
    return results


def resolve_image_paths(images_used: list[str], root: Path) -> list[dict[str, Any]]:
    """Resolve relative image paths to absolute paths, checking existence.

    Returns a list of dicts with: {"relative": ..., "absolute": Path|None, "exists": bool}
    """
    resolved = []
    for rel_path in images_used:
        abs_path = (root / rel_path).resolve()
        resolved.append({
            "relative": rel_path,
            "absolute": abs_path,
            "exists": abs_path.exists(),
        })
    return resolved


def image_to_data_url(path: Path, max_edge: int = 1400, quality: int = 85) -> str:
    """Convert an image file to a base64 data URL."""
    from io import BytesIO

    try:
        from PIL import Image
    except ImportError:
        raise RuntimeError("PIL is required for image encoding. Install with: pip install pillow")

    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_edge, max_edge))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
    import base64
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def build_image_lines(resolved_images: list[dict[str, Any]]) -> list[str]:
    """Build text lines describing each image for the prompt."""
    lines = []
    for idx, img_info in enumerate(resolved_images, start=1):
        if img_info["exists"]:
            lines.append(f"- **[Image {idx}]** `{img_info['relative']}` — EXISTS")
        else:
            lines.append(f"- **[Image {idx}]** `{img_info['relative']}` — NOT FOUND")
    return lines


def build_multimodal_content(resolved_images: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build content list for multi-modal API call (text + images)."""
    content: list[dict[str, Any]] = []
    for img_info in resolved_images:
        if img_info["exists"]:
            data_url = image_to_data_url(img_info["absolute"])
            content.append({"type": "image_url", "image_url": {"url": data_url}})
    return content

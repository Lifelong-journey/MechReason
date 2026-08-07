from __future__ import annotations

import base64
import json
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import pdfplumber
from PIL import Image


def paper_id_from_pdf(pdf_path: Path) -> str:
    return pdf_path.stem


def discover_papers(root: Path, parsed_root: Path) -> list[Path]:
    pdfs = sorted(root.glob("*.pdf"))
    return [pdf for pdf in pdfs if (parsed_root / paper_id_from_pdf(pdf)).exists()]


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_text(pdf_path: Path, max_chars: int = 60000) -> dict[str, Any]:
    pages: list[dict[str, Any]] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            raw = page.extract_text(x_tolerance=1, y_tolerance=3) or ""
            text = normalize_text(raw)
            if text:
                pages.append({"page": idx, "text": text})

    full_text = "\n\n".join(f"[PAGE {p['page']}]\n{p['text']}" for p in pages)
    truncated = len(full_text) > max_chars
    if truncated:
        head = int(max_chars * 0.62)
        tail = max_chars - head
        full_text = (
            full_text[:head]
            + "\n\n[...TEXT TRUNCATED: middle omitted to control cost...]\n\n"
            + full_text[-tail:]
        )

    return {
        "page_count": len(pages),
        "text": full_text,
        "truncated": truncated,
        "max_chars": max_chars,
    }


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_figures(parsed_paper_dir: Path, max_context_chars: int = 1800, path_base: Path | None = None) -> list[dict[str, Any]]:
    figures: list[dict[str, Any]] = []
    path_base = path_base or parsed_paper_dir.parent.parent
    for json_path in sorted(parsed_paper_dir.glob("*.json")):
        if json_path.name == "summary.json":
            continue
        data = load_json(json_path)
        image_path = json_path.with_suffix(".image.png")
        pipeline = data.get("_self_pipeline", {})
        captions = data.get("captions") or []
        contexts = data.get("contexts") or []
        figure_id = _infer_figure_id(json_path.name, captions)
        figures.append(
            {
                "figure_id": figure_id,
                "json_file": _relative_path(json_path, path_base),
                "image_file": _relative_path(image_path, path_base) if image_path.exists() else None,
                "page": pipeline.get("page"),
                "caption": normalize_text(" ".join(captions)),
                "contexts": [normalize_text(ctx)[:max_context_chars] for ctx in contexts if ctx],
                "caption_status": data.get("caption_status", {}),
                "subfigures_info": data.get("subfigures_info", []),
                "bbox": pipeline.get("bbox"),
                "context_anchor_pages": pipeline.get("context_anchor_pages", []),
            }
        )
    return figures


def _infer_figure_id(filename: str, captions: list[str]) -> str:
    match = re.search(r"Cap\.(Fig\d+)", filename, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    joined = " ".join(captions)
    match = re.search(r"\bFig\.?\s*(\d+)", joined, flags=re.IGNORECASE)
    if match:
        return f"Fig{match.group(1)}"
    return Path(filename).stem


def image_to_data_url(path: Path, max_edge: int = 1400, quality: int = 85) -> str:
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_edge, max_edge))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def build_paper_package(
    root: Path,
    parsed_root: Path,
    pdf_path: Path,
    max_fulltext_chars: int = 60000,
) -> dict[str, Any]:
    paper_id = paper_id_from_pdf(pdf_path)
    parsed_paper_dir = parsed_root / paper_id
    summary_path = parsed_paper_dir / "summary.json"
    summary = load_json(summary_path) if summary_path.exists() else {}
    return {
        "paper_id": paper_id,
        "pdf_file": _relative_path(pdf_path, root),
        "parsed_dir": _relative_path(parsed_paper_dir, root),
        "summary": summary,
        "pdf_text": extract_pdf_text(pdf_path, max_chars=max_fulltext_chars),
        "figures": load_figures(parsed_paper_dir, path_base=root),
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def resolve_workspace_path(path_value: str | None, root: Path) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value.replace("\\", "/"))
    if path.is_absolute():
        return path
    return root / path


def _relative_path(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path)

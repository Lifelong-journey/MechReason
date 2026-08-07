from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, TypeVar

from .chain_validator import (
    validate_batch_chains_data,
    validate_reasoning_chain_data,
)
from .collector import (
    build_paper_package,
    discover_papers,
    image_to_data_url,
    load_json,
    paper_id_from_pdf,
    resolve_workspace_path,
    write_json,
)
from .model_client import DEFAULT_BASE_URL, DEFAULT_MODEL, chat_completion, parse_json_response
from .prompts import SYSTEM_PROMPT, build_text_prompt, build_vision_prompt
from .reasoning_chain import build_reasoning_chain_prompt
from .validator import normalize_result_data, normalize_result_file, validate_result_data, validate_result_file

T = TypeVar("T")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="me-conclusions",
        description="Extract mechanical engineering conclusions from papers.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root.")
    common.add_argument("--pdf-dir", type=Path, default=None, help="Directory containing PDF files (default: <root>/pdfs).")
    common.add_argument("--parsed-root", type=Path, default=None, help="Root containing parsed figure folders (default: <root>/parsed).")
    common.add_argument("--output-dir", type=Path, default=None, help="Directory for outputs.")
    common.add_argument("--paper-id", action="append", help="Only process matching paper id. Repeatable.")
    common.add_argument("--limit-papers", type=int, default=None, help="Limit number of papers.")
    common.add_argument("--workers", type=int, default=1, help="Number of parallel workers for batch processing.")

    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", parents=[common], help="Build model input packages without calling the model.")
    collect.add_argument("--max-fulltext-chars", type=int, default=60000)

    extract = sub.add_parser("extract", parents=[common], help="Call the model and write conclusion JSON.")
    extract.add_argument("--max-fulltext-chars", type=int, default=60000)
    extract.add_argument("--model", default=DEFAULT_MODEL)
    extract.add_argument("--base-url", default=DEFAULT_BASE_URL)
    extract.add_argument("--temperature", type=float, default=0.1)
    extract.add_argument("--max-tokens", type=int, default=12000)
    extract.add_argument(
        "--vision-mode",
        choices=["off", "lazy"],
        default="off",
        help="off = text-only conclusion extraction; lazy = add one call with only figures referenced by candidate conclusions.",
    )
    extract.add_argument("--max-images", type=int, default=4, help="Max selected figures sent in lazy vision call.")
    extract.add_argument("--dry-run", action="store_true", help="Write prompts/packages but do not call model.")
    extract.add_argument("--overwrite", action="store_true", help="Re-run even if result JSON already exists.")

    validate = sub.add_parser("validate", parents=[common], help="Validate extracted conclusion JSON files.")
    validate.add_argument("--results-dir", type=Path, default=None, help="Directory containing result JSON files.")
    validate.add_argument("--normalize", action="store_true", help="Apply safe normalizations in-place before validation.")

    chain = sub.add_parser("chain", parents=[common], help="Build reasoning chains for extracted conclusions.")
    chain.add_argument("--conclusions-dir", type=Path, default=None, help="Directory containing conclusion result JSON files.")
    chain.add_argument("--packages-dir", type=Path, default=None, help="Directory containing paper packages.")
    chain.add_argument("--results-dir", type=Path, default=None, help="Directory for chain results.")
    chain.add_argument("--raw-dir", type=Path, default=None, help="Directory for raw model outputs.")
    chain.add_argument("--model", default=DEFAULT_MODEL)
    chain.add_argument("--base-url", default=DEFAULT_BASE_URL)
    chain.add_argument("--temperature", type=float, default=0.1)
    chain.add_argument("--max-tokens", type=int, default=8000)
    chain.add_argument("--dry-run", action="store_true", help="Write prompts but do not call model.")
    chain.add_argument("--overwrite", action="store_true", help="Re-run even if result JSON already exists.")

    validate_chain = sub.add_parser("validate-chain", parents=[common], help="Validate reasoning chain JSON files.")
    validate_chain.add_argument("--results-dir", type=Path, default=None, help="Directory containing chain result JSON files.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.resolve()
    pdf_dir = (args.pdf_dir or (root / "pdfs")).resolve()
    parsed_root = (args.parsed_root or (root / "parsed")).resolve()
    output_dir = (args.output_dir or (root / "outputs" / "me_conclusions")).resolve()

    if args.command == "validate":
        return _run_validate(args, output_dir)

    if args.command == "validate-chain":
        return _run_validate_chain(args, output_dir)

    papers = discover_papers(pdf_dir, parsed_root)
    if args.paper_id:
        wanted = set(args.paper_id)
        papers = [p for p in papers if paper_id_from_pdf(p) in wanted]
    if args.limit_papers is not None:
        papers = papers[: args.limit_papers]
    if not papers:
        raise SystemExit("No matching PDFs with parsed figure directories were found.")

    if args.command == "collect":
        for message in _run_parallel(papers, lambda pdf_path: _collect_one(pdf_path, root, parsed_root, output_dir, args), args.workers):
            print(message)
        return 0

    if args.command == "extract":
        for message in _run_parallel(papers, lambda pdf_path: _extract_one(pdf_path, root, parsed_root, output_dir, args), args.workers):
            print(message)
        return 0

    if args.command == "chain":
        return _run_chain(args, output_dir)

    raise SystemExit(f"Unknown command: {args.command}")


def _collect_one(pdf_path: Path, root: Path, parsed_root: Path, output_dir: Path, args: argparse.Namespace) -> str:
    package = build_paper_package(
        root=root,
        parsed_root=parsed_root,
        pdf_path=pdf_path,
        max_fulltext_chars=args.max_fulltext_chars,
    )
    write_json(output_dir / "packages" / f"{package['paper_id']}.json", package)
    return f"collected {package['paper_id']}"


def _extract_one(pdf_path: Path, root: Path, parsed_root: Path, output_dir: Path, args: argparse.Namespace) -> str:
    package = build_paper_package(
        root=root,
        parsed_root=parsed_root,
        pdf_path=pdf_path,
        max_fulltext_chars=args.max_fulltext_chars,
    )
    result_path = output_dir / "results" / f"{package['paper_id']}.json"
    if args.dry_run:
        _write_dry_run(output_dir, package, args)
        return f"dry-run {package['paper_id']}"
    if result_path.exists() and not args.overwrite:
        return f"skip existing {package['paper_id']} ({result_path})"
    result = _run_extraction(package, args, output_dir, root)
    write_json(result_path, result)
    return f"extracted {package['paper_id']}"


def _run_extraction(package: dict[str, Any], args: argparse.Namespace, output_dir: Path, root: Path) -> dict[str, Any]:
    raw_dir = output_dir / "raw" / package["paper_id"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    text_prompt = build_text_prompt(package)
    (raw_dir / "text_prompt.txt").write_text(text_prompt, encoding="utf-8")
    text_raw = chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text_prompt},
        ],
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        base_url=args.base_url,
    )
    text_raw_path = raw_dir / "text_response.txt"
    text_raw_path.write_text(text_raw, encoding="utf-8")
    try:
        text_result = normalize_result_data(
            parse_json_response(text_raw),
            fallback_paper_id=package["paper_id"],
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to parse text response. Raw saved at {text_raw_path}") from exc
    _raise_if_invalid_result(text_result, text_raw_path, stage="text")

    if args.vision_mode == "off":
        return text_result

    selected_figures = select_figures_for_vision(package, text_result, max_images=args.max_images)
    if not selected_figures:
        return text_result

    vision_prompt = build_vision_prompt(package, text_result, selected_figures)
    (raw_dir / "vision_prompt.txt").write_text(vision_prompt, encoding="utf-8")
    vision_messages = _build_vision_messages(vision_prompt, selected_figures, root)
    vision_raw = chat_completion(
        messages=vision_messages,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        base_url=args.base_url,
    )
    vision_raw_path = raw_dir / "vision_response.txt"
    vision_raw_path.write_text(vision_raw, encoding="utf-8")
    try:
        vision_result = normalize_result_data(
            parse_json_response(vision_raw),
            fallback_paper_id=package["paper_id"],
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to parse vision response. Raw saved at {vision_raw_path}") from exc
    _raise_if_invalid_result(vision_result, vision_raw_path, stage="vision")
    return vision_result


def select_figures_for_vision(
    package: dict[str, Any],
    text_result: dict[str, Any],
    max_images: int,
) -> list[dict[str, Any]]:
    figure_by_id = {fig["figure_id"]: fig for fig in package.get("figures", []) if fig.get("image_file")}
    scores: dict[str, int] = {}
    for conclusion in text_result.get("conclusions", []) or []:
        if not isinstance(conclusion, dict):
            continue
        refs = _figures_from_conclusion(conclusion)
        for ref in refs:
            normalized = _normalize_figure_ref(ref)
            if normalized in figure_by_id:
                scores[normalized] = scores.get(normalized, 0) + 2

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [figure_by_id[fig_id] for fig_id, _ in ranked[:max_images]]


def _figures_from_conclusion(conclusion: dict[str, Any]) -> set[str]:
    refs: set[str] = set()
    for source in conclusion.get("evidence_sources", []) or []:
        if not isinstance(source, dict):
            continue
        desc = str(source.get("source_description", ""))
        for match in re.finditer(r"Fig\.?\s*(\d+)", desc, flags=re.IGNORECASE):
            refs.add(f"Fig{match.group(1)}")
    return refs


def _normalize_figure_ref(ref: str) -> str:
    match = re.search(r"Fig\.?\s*(\d+)", str(ref), flags=re.IGNORECASE)
    if match:
        return f"Fig{match.group(1)}"
    return str(ref)


def _build_vision_messages(prompt: str, selected_figures: list[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for fig in selected_figures:
        image_file = fig.get("image_file")
        if not image_file:
            continue
        path = resolve_workspace_path(str(image_file), root)
        if path and path.exists():
            content.append({"type": "image_url", "image_url": {"url": image_to_data_url(path)}})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _write_dry_run(output_dir: Path, package: dict[str, Any], args: argparse.Namespace) -> None:
    dry_dir = output_dir / "dry_run" / package["paper_id"]
    write_json(dry_dir / "package.json", package)
    text_prompt = build_text_prompt(package)
    dry_dir.mkdir(parents=True, exist_ok=True)
    (dry_dir / "text_prompt.txt").write_text(text_prompt, encoding="utf-8")
    if args.vision_mode == "lazy":
        mock_text_result = {"paper_id": package["paper_id"], "conclusions": []}
        vision_prompt = build_vision_prompt(package, mock_text_result, package.get("figures", [])[: args.max_images])
        (dry_dir / "vision_prompt.txt").write_text(vision_prompt, encoding="utf-8")


def _run_validate(args: argparse.Namespace, output_dir: Path) -> int:
    results_dir = (args.results_dir or (output_dir / "results")).resolve()
    files = sorted(results_dir.glob("*.json"))
    if args.paper_id:
        wanted = set(args.paper_id)
        files = [path for path in files if path.stem in wanted]
    if args.limit_papers is not None:
        files = files[: args.limit_papers]
    if not files:
        raise SystemExit(f"No result JSON files found in {results_dir}")

    had_error = False
    for path in files:
        if args.normalize:
            normalize_result_file(path)
        report = validate_result_file(path)
        had_error = had_error or not report.ok
        _print_validation_report(report)
    return 1 if had_error else 0


def _print_validation_report(report: Any) -> None:
    status = "OK" if report.ok else "ERROR"
    print(f"\n[{status}] {Path(report.file).name}")
    print(f"  paper_id: {report.paper_id}")
    print(f"  conclusions: {report.conclusion_count}")
    print(f"  type_counts: {report.type_counts}")
    print(f"  scope_counts: {report.scope_counts}")
    if report.issues:
        print("  issues:")
        for issue in report.issues:
            print(f"    - {issue.severity}: {issue.path}: {issue.message}")


def _raise_if_invalid_result(result: dict[str, Any], raw_path: Path, stage: str) -> None:
    report = validate_result_data(result, file_label=str(raw_path))
    if report.ok:
        return
    errors = [issue for issue in report.issues if issue.severity == "error"]
    preview = "; ".join(f"{issue.path}: {issue.message}" for issue in errors[:5])
    raise RuntimeError(
        f"Parsed {stage} response failed structural validation. "
        f"Raw saved at {raw_path}. First errors: {preview}"
    )


def _run_parallel(items: list[T], worker: Callable[[T], str], workers: int) -> list[str]:
    max_workers = max(1, workers)
    if max_workers == 1 or len(items) <= 1:
        return [worker(item) for item in items]
    messages: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker, item) for item in items]
        for future in as_completed(futures):
            messages.append(future.result())
    return messages


# =============================================================================
# Reasoning Chain Commands
# =============================================================================


def _run_chain(args: argparse.Namespace, output_dir: Path) -> int:
    root = args.root.resolve()
    conclusions_dir = (args.conclusions_dir or (output_dir / "results")).resolve()
    packages_dir = (args.packages_dir or (output_dir / "packages")).resolve()
    reasoning_dir = (args.results_dir or (root / "outputs" / "reasoning_chains")).resolve()
    results_dir = reasoning_dir / "results"
    raw_dir = reasoning_dir / "raw"

    # Discover all (paper_id, conclusion_id) pairs to process
    tasks: list[tuple[str, str, Path, Path, Path, Path, dict]] = []
    conclusion_files = sorted(conclusions_dir.glob("*.json"))
    if args.paper_id:
        wanted = set(args.paper_id)
        conclusion_files = [f for f in conclusion_files if f.stem in wanted]
    if args.limit_papers is not None:
        conclusion_files = conclusion_files[: args.limit_papers]
    if not conclusion_files:
        raise SystemExit(f"No conclusion files found in {conclusions_dir}")

    for cf in conclusion_files:
        paper_id = cf.stem
        package_path = packages_dir / f"{paper_id}.json"
        if not package_path.exists():
            print(f"skip {paper_id}: no package found at {package_path}")
            continue
        conclusions_data = load_json(cf)
        conclusions = conclusions_data.get("conclusions", [])
        if not conclusions:
            print(f"skip {paper_id}: no conclusions")
            continue
        for conclusion in conclusions:
            conc_id = conclusion.get("conclusion_id", "")
            if not conc_id:
                continue
            tasks.append((paper_id, conc_id, cf, package_path, results_dir, raw_dir, vars(args)))

    if not tasks:
        raise SystemExit("No tasks to process")

    print(f"Processing {len(tasks)} conclusions across {len(conclusion_files)} papers with {args.workers} workers")

    results = _run_parallel_chain(tasks, args.workers)
    for msg in results:
        print(msg)

    return 0


def _run_parallel_chain(tasks: list[tuple], workers: int) -> list[str]:
    """Run chain extraction tasks in parallel using ThreadPoolExecutor (I/O bound)."""
    max_workers = max(1, workers)
    if max_workers == 1 or len(tasks) <= 1:
        return [_process_single_conclusion(task) for task in tasks]

    messages: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_single_conclusion, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                messages.append(future.result())
            except Exception as exc:
                paper_id, conc_id = task[0], task[1]
                messages.append(f"error {paper_id} {conc_id}: {exc}")
    return messages


def _process_single_conclusion(task: tuple) -> str:
    """Process a single conclusion and extract its reasoning chain."""
    paper_id, conc_id, conclusion_file, package_path, results_dir, raw_dir, args_dict = task

    # Load data
    package = load_json(package_path)

    # Find the conclusion in the file
    conclusions_data = load_json(conclusion_file)
    conclusions = conclusions_data.get("conclusions", [])
    conclusion = None
    for c in conclusions:
        if c.get("conclusion_id") == conc_id:
            conclusion = c
            break
    if not conclusion:
        return f"error {paper_id} {conc_id}: conclusion not found"

    # Check if already processed
    result_path = results_dir / f"{paper_id}_{conc_id}_chain.json"
    if result_path.exists() and not args_dict.get("overwrite"):
        return f"skip {paper_id} {conc_id}: result exists"

    # Build prompt
    prompt = build_reasoning_chain_prompt(package, conclusion)
    raw_conclusion_dir = raw_dir / paper_id / conc_id
    raw_conclusion_dir.mkdir(parents=True, exist_ok=True)

    if args_dict.get("dry_run"):
        (raw_conclusion_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        return f"dry-run {paper_id} {conc_id}"

    (raw_conclusion_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    # Call model
    from .model_client import chat_completion
    raw_response = chat_completion(
        messages=[
            {"role": "system", "content": "You are an expert mechanical-engineering paper analyst."},
            {"role": "user", "content": prompt},
        ],
        model=args_dict.get("model") or DEFAULT_MODEL,
        temperature=args_dict.get("temperature") if args_dict.get("temperature") is not None else 0.1,
        max_tokens=args_dict.get("max_tokens") if args_dict.get("max_tokens") is not None else 8000,
        base_url=args_dict.get("base_url") or DEFAULT_BASE_URL,
    )
    (raw_conclusion_dir / "response.txt").write_text(raw_response, encoding="utf-8")

    # Parse and validate
    from .model_client import parse_json_response
    try:
        parsed = parse_json_response(raw_response)
        normalized = {"paper_id": paper_id, "chains": [parsed]}
        write_json(result_path, normalized)
        return f"ok {paper_id} {conc_id}"
    except Exception as exc:
        return f"error {paper_id} {conc_id}: {exc}"


def _run_validate_chain(args: argparse.Namespace, output_dir: Path) -> int:
    root = args.root.resolve()
    reasoning_dir = (args.results_dir or (root / "outputs" / "reasoning_chains")).resolve()
    results_dir = reasoning_dir / "results"

    chain_files = sorted(results_dir.glob("*_chains.json"))
    if args.paper_id:
        wanted = set(args.paper_id)
        chain_files = [f for f in chain_files if f.stem.replace("_chains", "") in wanted]
    if args.limit_papers is not None:
        chain_files = chain_files[: args.limit_papers]
    if not chain_files:
        raise SystemExit(f"No chain files found in {results_dir}")

    had_error = False
    for path in chain_files:
        data = load_json(path)
        report = validate_batch_chains_data(data, file_label=str(path))
        had_error = had_error or not report.ok
        _print_chain_validation_report(report)

    return 1 if had_error else 0


def _print_chain_validation_report(report: Any) -> None:
    status = "OK" if report.ok else "ERROR"
    print(f"\n[{status}] {Path(report.file).name}")
    print(f"  paper_id: {report.paper_id}")
    print(f"  chains: {report.chain_count}")
    if report.issues:
        print("  issues:")
        for issue in report.issues:
            print(f"    - {issue.severity}: {issue.path}: {issue.message}")


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI for the me_qa_generator pipeline."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .collector import collect_chains_from_dir
from .generator import process_chain
from .model_client import DEFAULT_BASE_URL, DEFAULT_MODEL


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="me-qa-gen",
        description="Generate mechanical engineering multi-hop QA pairs from reasoning chains.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root.")
    common.add_argument("--pdf-dir", type=Path, default=None, help="Directory containing PDF files (default: <root>/pdfs).")
    common.add_argument("--parsed-root", type=Path, default=None, help="Root containing parsed figure folders (default: <root>/parsed).")
    common.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: <root>/outputs/me_qa).")
    common.add_argument("--workers", type=int, default=1, help="Number of parallel workers.")

    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", parents=[common], help="Generate QA pairs.")
    gen.add_argument("--model", default=None)
    gen.add_argument("--base-url", default=None)
    gen.add_argument("--temperature", type=float, default=0.1)
    gen.add_argument("--max-tokens", type=int, default=8192)
    gen.add_argument("--overwrite", action="store_true", help="Re-run even if result already exists.")
    gen.add_argument("--dry-run", action="store_true", help="Write prompts but do not call model.")
    gen.add_argument("--chain-id", action="append", help="Only process matching chain ID. Repeatable.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.resolve()
    pdf_dir = (args.pdf_dir or (root / "pdfs")).resolve()
    parsed_root = (args.parsed_root or (root / "parsed")).resolve()
    output_dir = (args.output_dir or (root / "outputs" / "me_qa")).resolve()
    chains_dir = (root / "outputs" / "reasoning_chains" / "results").resolve()

    raw_dir = output_dir / "raw"
    results_dir = output_dir / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "generate":
        return _run_generate(args, chains_dir, parsed_root, raw_dir, results_dir)
    return 0


def _run_generate(
    args: argparse.Namespace,
    chains_dir: Path,
    parsed_root: Path,
    raw_dir: Path,
    results_dir: Path,
) -> int:
    chains = collect_chains_from_dir(chains_dir)

    if args.chain_id:
        wanted = set(args.chain_id)
        chains = [(p, c) for p, c in chains if c.get("conclusion_id", "") in wanted]

    if not chains:
        raise SystemExit("No chains found to process.")

    tasks: list[tuple[Path, dict[str, Any]]] = []
    for chain_path, chain_data in chains:
        conc_id = chain_data.get("conclusion_id", "")
        paper_id = chain_data.get("paper_id", "")
        task_id = f"{paper_id}_{conc_id}" if conc_id else paper_id
        result_path = results_dir / f"{task_id}.json"
        if result_path.exists() and not args.overwrite:
            continue
        tasks.append((chain_path, chain_data))

    if not tasks:
        print("All chains already processed. Use --overwrite to re-run.")
        return 0

    print(f"Processing {len(tasks)} chains with {args.workers} workers")

    def worker(task: tuple[Path, dict[str, Any]]) -> tuple[str, dict[str, Any] | None]:
        _, chain_data = task
        conc_id = chain_data.get("conclusion_id", "")
        paper_id = chain_data.get("paper_id", "")
        task_id = f"{paper_id}_{conc_id}" if conc_id else paper_id

        if args.dry_run:
            result = {"dry_run": True, "task_id": task_id}
            return "ok", result

        root_path = args.root.resolve()
        model = args.model if args.model is not None else DEFAULT_MODEL
        base_url = args.base_url if args.base_url is not None else DEFAULT_BASE_URL
        status, result = process_chain(
            chain=chain_data,
            parsed_root=parsed_root,
            model=model,
            base_url=base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            raw_dir=raw_dir,
            root=root_path,
            task_id=task_id,
        )
        return status, result

    max_workers = max(1, args.workers)
    stats = {"ok": 0, "rejected": 0, "error": 0, "skipped": 0}

    if max_workers == 1 or len(tasks) <= 1:
        for task in tasks:
            status, result = worker(task)
            task_id = result.get("task_id", "") if result else ""
            _log_and_print(status, result, stats, results_dir, task_id)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(worker, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    status, result = future.result()
                    task_id = result.get("task_id", "") if result else ""
                    _log_and_print(status, result, stats, results_dir, task_id)
                except Exception as exc:
                    _, chain_data = task
                    print(f"error {chain_data.get('conclusion_id', '')}: {exc}")

    print(f"\nDone. ok={stats['ok']} rejected={stats['rejected']} error={stats['error']} skipped={stats['skipped']}")
    return 0


def _log_and_print(
    status: str,
    result: dict[str, Any] | None,
    stats: dict[str, int],
    results_dir: Path,
    task_id: str,
) -> None:
    if status == "ok" and result and task_id:
        result_path = results_dir / f"{task_id}.json"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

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


if __name__ == "__main__":
    raise SystemExit(main())

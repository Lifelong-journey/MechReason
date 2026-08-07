"""CLI for the me_qa_validator pipeline."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .collector import collect_qa_results
from .model_client import DEFAULT_BASE_URL, DEFAULT_MODEL
from .processor import validate_qa


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="me-qa-validator",
        description="Validate mechanical engineering QA pairs against six quality criteria.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root.")
    common.add_argument("--results-dir", type=Path, default=None,
        help="Directory containing QA result JSON files (default: <root>/outputs/me_qa/results).")
    common.add_argument("--output-dir", type=Path, default=None,
        help="Output directory (default: <root>/outputs/me_qa_validation).")
    common.add_argument("--workers", type=int, default=1, help="Number of parallel workers.")

    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", parents=[common], help="Run validation on QA pairs.")
    validate.add_argument("--model", default=None)
    validate.add_argument("--base-url", default=None)
    validate.add_argument("--temperature", type=float, default=0.1)
    validate.add_argument("--max-tokens", type=int, default=8192)
    validate.add_argument("--task-id", action="append", help="Only process matching task ID. Repeatable.")
    validate.add_argument("--overwrite", action="store_true", help="Re-run even if result already exists.")
    validate.add_argument("--dry-run", action="store_true", help="Write prompts but do not call model.")

    report = sub.add_parser("report", parents=[common],
        help="Generate statistics report from validation results.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.resolve()

    if args.command == "validate":
        return _run_validate(args, root)
    if args.command == "report":
        return _run_report(args, root)

    return 0


def _run_validate(args: argparse.Namespace, root: Path) -> int:
    results_dir = (args.results_dir or (root / "outputs" / "me_qa" / "results")).resolve()
    output_dir = (args.output_dir or (root / "outputs" / "me_qa_validation")).resolve()
    raw_dir = output_dir / "raw"

    qa_files = collect_qa_results(results_dir)
    if args.task_id:
        wanted = set(args.task_id)
        qa_files = [(p, d) for p, d in qa_files if d.get("task_id", "") in wanted]

    if not qa_files:
        raise SystemExit(f"No QA result files found in {results_dir}")

    tasks: list[tuple[Path, dict[str, Any], Path]] = []
    for qa_path, qa_data in qa_files:
        task_id = qa_data.get("task_id", qa_path.stem)
        accept_dir = output_dir / "accepted"
        reject_dir = output_dir / "rejected"
        out_dir = accept_dir if _would_be_accepted(task_id, accept_dir) else reject_dir
        result_path = out_dir / f"{task_id}.json"

        if result_path.exists() and not args.overwrite:
            continue
        tasks.append((qa_path, qa_data, raw_dir / task_id))

    if not tasks:
        print("All QA pairs already validated. Use --overwrite to re-run.")
        return 0

    print(f"Validating {len(tasks)} QA pairs with {args.workers} workers")

    model = args.model if args.model is not None else DEFAULT_MODEL
    base_url = args.base_url if args.base_url is not None else DEFAULT_BASE_URL

    stats = {"accepted": 0, "rejected": 0, "error": 0, "skipped": 0}
    messages: list[str] = []

    def worker(task: tuple[Path, dict[str, Any], Path]) -> tuple[str, dict[str, Any] | None]:
        qa_path, qa_data, task_raw_dir = task
        task_id = qa_data.get("task_id", qa_path.stem)

        if args.dry_run:
            task_raw_dir.mkdir(parents=True, exist_ok=True)
            (task_raw_dir / "dry_run.json").write_text(
                json.dumps(qa_data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return "ok", {"task_id": task_id, "dry_run": True}

        try:
            result = validate_qa(
                qa_data=qa_data,
                root=root,
                model=model,
                base_url=base_url,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                raw_dir=task_raw_dir,
                task_id=task_id,
            )
            return "ok", result
        except Exception as exc:
            return "error", {"task_id": task_id, "error": str(exc)}

    max_workers = max(1, args.workers)
    if max_workers == 1 or len(tasks) <= 1:
        for task in tasks:
            status, result = worker(task)
            task_id = result.get("task_id", "") if result else ""
            _write_result(result, output_dir, stats)
            _print_status(status, result, task_id)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(worker, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    status, result = future.result()
                    task_id = result.get("task_id", "") if result else ""
                    _write_result(result, output_dir, stats)
                    _print_status(status, result, task_id)
                except Exception as exc:
                    _, _, task_raw_dir = task
                    print(f"  err  {task_raw_dir.name}: {exc}")

    print(f"\nDone. accepted={stats['accepted']} rejected={stats['rejected']} error={stats['error']}")
    return 0


def _would_be_accepted(task_id: str, accept_dir: Path) -> bool:
    """Check if a result file exists in the accepted dir (used to pick output dir)."""
    return (accept_dir / f"{task_id}.json").exists()


def _write_result(result: dict[str, Any] | None, output_dir: Path, stats: dict[str, int]) -> None:
    if not result:
        return
    task_id = result.get("task_id", "")
    accept = result.get("accept", False)
    out_dir = output_dir / ("accepted" if accept else "rejected")
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"{task_id}.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    stats["accepted" if accept else "rejected"] += 1


def _print_status(status: str, result: dict[str, Any] | None, task_id: str) -> None:
    if status == "ok" and result:
        accept = result.get("accept", False)
        verdict = "PASS" if accept else "REJECT"
        reason = result.get("explanation", "")[:60]
        print(f"  {verdict:6s}  {task_id} — {reason}")
    elif status == "error":
        err = result.get("error", "") if result else ""
        print(f"  ERROR  {task_id} — {err}")


# =============================================================================
# Report
# =============================================================================

def _run_report(args: argparse.Namespace, root: Path) -> int:
    output_dir = (args.output_dir or (root / "outputs" / "me_qa_validation")).resolve()
    results_dir = (args.results_dir or output_dir).resolve()

    accepted_files = sorted(results_dir.glob("accepted/*.json"))
    rejected_files = sorted(results_dir.glob("rejected/*.json"))
    all_files = accepted_files + rejected_files

    if not all_files:
        raise SystemExit(f"No validation results found in {results_dir}")

    stats = _compute_stats(all_files)
    _print_report(stats, accepted_files, rejected_files, results_dir)

    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSummary saved to {summary_path}")
    return 0


def _compute_stats(files: list[Path]) -> dict[str, Any]:
    total = len(files)
    accepted = rejected = 0
    question_types: dict[str, int] = {}
    required_abilities: dict[str, int] = {}
    domain_knowledge: dict[str, int] = {}
    visual_types: dict[str, int] = {}
    image_counts: list[int] = []
    failed_criteria: dict[str, int] = {}
    errors = 0

    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            errors += 1
            continue

        if data.get("accept"):
            accepted += 1
            # question_type is a single string
            qt = data.get("question_type", "")
            if qt:
                question_types[qt] = question_types.get(qt, 0) + 1
            # required_abilities, domain_knowledge, visual_types are lists
            for k, counter in [
                ("required_abilities", required_abilities),
                ("domain_knowledge", domain_knowledge),
                ("visual_types", visual_types),
            ]:
                values = data.get(k, [])
                if isinstance(values, list):
                    for v in values:
                        counter[v] = counter.get(v, 0) + 1
            img_count = data.get("images_count", 0)
            if isinstance(img_count, int) and img_count > 0:
                image_counts.append(img_count)
        else:
            rejected += 1
            for fc in data.get("failed_criteria", []):
                failed_criteria[fc] = failed_criteria.get(fc, 0) + 1

    avg_images = round(sum(image_counts) / len(image_counts), 2) if image_counts else 0
    max_images = max(image_counts) if image_counts else 0

    return {
        "total": total,
        "accepted": accepted,
        "rejected": rejected,
        "acceptance_rate": round(accepted / total * 100, 1) if total else 0,
        "avg_images_required": avg_images,
        "max_images_required": max_images,
        "question_type_counts": dict(sorted(question_types.items(), key=lambda x: -x[1])),
        "required_ability_counts": dict(sorted(required_abilities.items(), key=lambda x: -x[1])),
        "domain_knowledge_counts": dict(sorted(domain_knowledge.items(), key=lambda x: -x[1])),
        "visual_type_counts": dict(sorted(visual_types.items(), key=lambda x: -x[1])),
        "failed_criteria_counts": dict(sorted(failed_criteria.items(), key=lambda x: -x[1])),
        "parse_errors": errors,
    }


def _print_report(stats: dict[str, Any], accepted_files: list[Path], rejected_files: list[Path], results_dir: Path) -> None:
    print("=" * 60)
    print("  MECHANICAL ENGINEERING QA VALIDATION REPORT")
    print("=" * 60)
    print(f"  Results dir : {results_dir}")
    print(f"  Total       : {stats['total']}")
    print(f"  Accepted    : {stats['accepted']} ({stats['acceptance_rate']}%)")
    print(f"  Rejected    : {stats['rejected']}")
    print(f"  Avg images  : {stats['avg_images_required']} (max: {stats['max_images_required']})")
    print(f"  Parse errors: {stats['parse_errors']}")

    print()
    print("--- Question Types ---")
    for k, v in stats["question_type_counts"].items():
        print(f"  {k}: {v}")

    print()
    print("--- Required Abilities ---")
    for k, v in stats["required_ability_counts"].items():
        print(f"  {k}: {v}")

    print()
    print("--- Domain Knowledge ---")
    for k, v in stats["domain_knowledge_counts"].items():
        print(f"  {k}: {v}")

    print()
    print("--- Visual Types ---")
    for k, v in stats["visual_type_counts"].items():
        print(f"  {k}: {v}")

    if stats["failed_criteria_counts"]:
        print()
        print("--- Failed Criteria (rejected questions) ---")
        for k, v in stats["failed_criteria_counts"].items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    raise SystemExit(main())

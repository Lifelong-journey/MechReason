from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .collector import load_json, write_json


VALID_CONCLUSION_TYPES = {
    "counterintuitive_finding",
    "design_effectiveness",
    "performance_dominance",
    "mechanism_explanation",
    "comparative_advantage",
}

VALID_SCOPES = {
    "paper-wide",
    "specific_component",
    "operating_condition",
}

VALID_EVIDENCE_TYPES = {
    "experimental_data",
    "simulation",
    "theoretical_analysis",
    "literature_comparison",
}

VALID_CONFIDENCE_LEVELS = {
    "high",
    "medium",
    "low",
}


@dataclass
class ValidationIssue:
    severity: str
    path: str
    message: str


@dataclass
class ValidationReport:
    file: str
    paper_id: str | None = None
    conclusion_count: int = 0
    type_counts: dict[str, int] = field(default_factory=dict)
    scope_counts: dict[str, int] = field(default_factory=dict)
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)


def validate_result_file(path: Path) -> ValidationReport:
    try:
        data = load_json(path)
    except Exception as exc:
        report = ValidationReport(file=str(path))
        report.issues.append(ValidationIssue("error", "$", f"Invalid JSON: {exc}"))
        return report
    return validate_result_data(data, file_label=str(path))


def validate_result_data(data: dict[str, Any], file_label: str = "<memory>") -> ValidationReport:
    report = ValidationReport(file=file_label, paper_id=data.get("paper_id"))
    for key in ["paper_id", "conclusions"]:
        if key not in data:
            report.issues.append(ValidationIssue("error", f"$.{key}", "Missing required top-level key"))

    conclusions = data.get("conclusions", [])
    if not isinstance(conclusions, list):
        report.issues.append(ValidationIssue("error", "$.conclusions", "conclusions must be a list"))
        conclusions = []

    report.conclusion_count = len(conclusions)
    conclusion_ids: list[str] = []
    for idx, conclusion in enumerate(conclusions):
        _validate_conclusion(conclusion, idx, report)
        if isinstance(conclusion, dict) and conclusion.get("conclusion_id"):
            conclusion_ids.append(conclusion["conclusion_id"])

    duplicates = [cid for cid, count in Counter(conclusion_ids).items() if count > 1]
    for cid in duplicates:
        report.issues.append(ValidationIssue("error", "$.conclusions", f"Duplicate conclusion_id: {cid}"))

    report.type_counts = dict(Counter(c.get("conclusion_type") for c in conclusions if isinstance(c, dict)))
    report.scope_counts = dict(Counter(c.get("scope") for c in conclusions if isinstance(c, dict)))
    return report


def normalize_result_file(path: Path, output_path: Path | None = None) -> dict[str, Any]:
    data = normalize_result_data(load_json(path), fallback_paper_id=path.stem)
    target = output_path or path
    write_json(target, data)
    return data


def normalize_result_data(data: dict[str, Any], fallback_paper_id: str | None = None) -> dict[str, Any]:
    paper_id = str(data.get("paper_id") or fallback_paper_id or "")
    normalized_conclusions: list[dict[str, Any]] = []
    raw_conclusions = data.get("conclusions", [])
    if not isinstance(raw_conclusions, list):
        raw_conclusions = []

    for idx, raw_conclusion in enumerate(raw_conclusions, start=1):
        if not isinstance(raw_conclusion, dict):
            continue
        conclusion = {
            "conclusion_id": f"{paper_id}_C{idx:03d}" if paper_id else f"C{idx:03d}",
            "conclusion_text": str(raw_conclusion.get("conclusion_text", "")).strip(),
            "location": str(raw_conclusion.get("location", "")).strip(),
            "conclusion_type": str(raw_conclusion.get("conclusion_type", "")).strip(),
            "scope": str(raw_conclusion.get("scope", "")).strip(),
            "evidence_sources": _normalize_evidence_sources(raw_conclusion.get("evidence_sources", [])),
            "implications": str(raw_conclusion.get("implications", "")).strip(),
            "counterintuitive_aspects": str(raw_conclusion.get("counterintuitive_aspects", "")).strip(),
        }
        normalized_conclusions.append(conclusion)

    result = {
        "paper_id": paper_id,
        "conclusions": normalized_conclusions,
    }

    if "abstract_summary" in data:
        result["abstract_summary"] = str(data["abstract_summary"]).strip()
    if "limitation_notes" in data:
        result["limitation_notes"] = str(data["limitation_notes"]).strip()

    return result


def _normalize_evidence_sources(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    sources = []
    for item in value:
        if not isinstance(item, dict):
            continue
        source = {
            "source_type": str(item.get("source_type", "")).strip(),
            "source_description": str(item.get("source_description", "")).strip(),
            "confidence": str(item.get("confidence", "")).strip(),
        }
        sources.append(source)
    return sources


def _validate_conclusion(conclusion: Any, idx: int, report: ValidationReport) -> None:
    path = f"$.conclusions[{idx}]"
    if not isinstance(conclusion, dict):
        report.issues.append(ValidationIssue("error", path, "Conclusion must be an object"))
        return

    required = [
        "conclusion_id",
        "conclusion_text",
        "location",
        "conclusion_type",
        "scope",
        "evidence_sources",
        "implications",
    ]
    for key in required:
        if key not in conclusion:
            report.issues.append(ValidationIssue("error", f"{path}.{key}", "Missing required conclusion key"))

    if conclusion.get("conclusion_type") not in VALID_CONCLUSION_TYPES:
        report.issues.append(
            ValidationIssue(
                "warning",
                f"{path}.conclusion_type",
                f"Unexpected conclusion_type: {conclusion.get('conclusion_type')}",
            )
        )

    if conclusion.get("scope") not in VALID_SCOPES:
        report.issues.append(
            ValidationIssue(
                "warning",
                f"{path}.scope",
                f"Unexpected scope: {conclusion.get('scope')}",
            )
        )

    evidence_sources = conclusion.get("evidence_sources", [])
    if not isinstance(evidence_sources, list):
        report.issues.append(ValidationIssue("error", f"{path}.evidence_sources", "evidence_sources must be a list"))
    elif len(evidence_sources) < 2:
        report.issues.append(
            ValidationIssue(
                "warning",
                f"{path}.evidence_sources",
                "Conclusion should have at least 2 evidence sources",
            )
        )
    else:
        for src_idx, source in enumerate(evidence_sources):
            _validate_evidence_source(source, f"{path}.evidence_sources[{src_idx}]", report)

    if not isinstance(conclusion.get("implications"), str):
        report.issues.append(ValidationIssue("error", f"{path}.implications", "implications must be a string"))


def _validate_evidence_source(source: Any, path: str, report: ValidationReport) -> None:
    if not isinstance(source, dict):
        report.issues.append(ValidationIssue("error", path, "Evidence source must be an object"))
        return
    for key in ["source_type", "source_description", "confidence"]:
        if key not in source:
            report.issues.append(ValidationIssue("error", f"{path}.{key}", f"Missing required evidence key: {key}"))

    if source.get("source_type") not in VALID_EVIDENCE_TYPES:
        report.issues.append(
            ValidationIssue(
                "warning",
                f"{path}.source_type",
                f"Unexpected source_type: {source.get('source_type')}",
            )
        )

    if source.get("confidence") not in VALID_CONFIDENCE_LEVELS:
        report.issues.append(
            ValidationIssue(
                "warning",
                f"{path}.confidence",
                f"Unexpected confidence: {source.get('confidence')}",
            )
        )

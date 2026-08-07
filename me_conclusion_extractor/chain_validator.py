from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .collector import load_json, write_json


VALID_BASIS_TYPES = {
    "derived_conclusion",
    "established_knowledge",
    "author_original",
}

VALID_EVIDENCE_TYPES = {
    "design_spec",
    "boundary_condition",
    "observed_phenomenon",
    "inherent_property",
}

VALID_VERIFICATION_TYPES = {
    "experimental",
    "simulation",
    "comparison_with_literature",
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
    chain_count: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)


def validate_reasoning_chain_file(path: Path) -> ValidationReport:
    try:
        data = load_json(path)
    except Exception as exc:
        report = ValidationReport(file=str(path))
        report.issues.append(ValidationIssue("error", "$", f"Invalid JSON: {exc}"))
        return report
    return validate_reasoning_chain_data(data, file_label=str(path))


def validate_reasoning_chain_data(data: dict[str, Any], file_label: str = "<memory>") -> ValidationReport:
    report = ValidationReport(file=file_label, paper_id=data.get("paper_id"))

    required_top_keys = ["paper_id", "reasoning_chain"]
    for key in required_top_keys:
        if key not in data:
            report.issues.append(ValidationIssue("error", f"$.{key}", "Missing required top-level key"))

    chain = data.get("reasoning_chain", {})
    if not isinstance(chain, dict):
        report.issues.append(ValidationIssue("error", "$.reasoning_chain", "reasoning_chain must be an object"))
        return report

    _validate_premises(chain.get("premises", []), report)
    _validate_inference_steps(chain.get("inference_steps", []), report)
    _validate_final_conclusion(chain.get("final_conclusion"), report)
    _validate_verifications(chain.get("verifications", []), report)

    report.chain_count = 1
    return report


def normalize_reasoning_chain_data(data: dict[str, Any]) -> dict[str, Any]:
    paper_id = str(data.get("paper_id", ""))
    conclusion_id = str(data.get("conclusion_id", ""))

    chain = data.get("reasoning_chain", {})
    if not isinstance(chain, dict):
        chain = {}

    return {
        "paper_id": paper_id,
        "conclusion_id": conclusion_id,
        "conclusion_text": str(data.get("conclusion_text", "")).strip(),
        "location": str(data.get("location", "")).strip(),
        "reasoning_chain": {
            "premises": _normalize_premises(chain.get("premises", [])),
            "inference_steps": _normalize_inference_steps(chain.get("inference_steps", [])),
            "final_conclusion": _normalize_final_conclusion(chain.get("final_conclusion")),
            "verifications": _normalize_verifications(chain.get("verifications", [])),
        },
    }


def _normalize_premises(premises: Any) -> list[dict[str, Any]]:
    if not isinstance(premises, list):
        return []
    result = []
    for idx, p in enumerate(premises, start=1):
        if not isinstance(p, dict):
            continue
        result.append({
            "premise_id": p.get("premise_id") or f"P{idx}",
            "content": str(p.get("content", "")).strip(),
            "location": str(p.get("location", "")).strip(),
            "evidence_type": str(p.get("evidence_type", "")).strip(),
        })
    return result


def _normalize_inference_steps(steps: Any) -> list[dict[str, Any]]:
    if not isinstance(steps, list):
        return []
    result = []
    for idx, s in enumerate(steps, start=1):
        if not isinstance(s, dict):
            continue
        basis = s.get("reasoning_basis", {})
        if not isinstance(basis, dict):
            basis = {}
        result.append({
            "step_id": s.get("step_id") or f"I{idx}",
            "reasoning_basis": {
                "type": str(basis.get("type", "")).strip(),
                "description": str(basis.get("description", "")).strip(),
                "source_reference": str(basis.get("source_reference", "")).strip(),
                "location": str(basis.get("location", "")).strip(),
                "content": str(basis.get("content", "")).strip(),
            },
            "inference_logic": str(s.get("inference_logic", "")).strip(),
            "single_step_conclusion": str(s.get("single_step_conclusion", "")).strip(),
            "location": str(s.get("location", "")).strip(),
        })
    return result


def _normalize_final_conclusion(fc: Any) -> dict[str, str]:
    if not isinstance(fc, dict):
        return {"content": "", "location": ""}
    return {
        "content": str(fc.get("content", "")).strip(),
        "location": str(fc.get("location", "")).strip(),
    }


def _normalize_verifications(verifications: Any) -> list[dict[str, Any]]:
    if not isinstance(verifications, list):
        return []
    result = []
    for idx, v in enumerate(verifications, start=1):
        if not isinstance(v, dict):
            continue
        result.append({
            "verification_id": v.get("verification_id") or f"V{idx}",
            "type": str(v.get("type", "")).strip(),
            "purpose": str(v.get("purpose", "")).strip(),
            "method": str(v.get("method", "")).strip(),
            "result": str(v.get("result", "")).strip(),
            "location": str(v.get("location", "")).strip(),
        })
    return result


def _validate_premises(premises: Any, report: ValidationReport) -> None:
    path = "$.reasoning_chain.premises"
    if not isinstance(premises, list):
        report.issues.append(ValidationIssue("error", path, "premises must be a list"))
        return

    premise_ids: list[str] = []
    for idx, p in enumerate(premises):
        p_path = f"{path}[{idx}]"
        if not isinstance(p, dict):
            report.issues.append(ValidationIssue("error", p_path, "Premise must be an object"))
            continue
        for key in ["premise_id", "content", "location", "evidence_type"]:
            if key not in p:
                report.issues.append(ValidationIssue("error", f"{p_path}.{key}", f"Missing required key: {key}"))
        if p.get("evidence_type") and p["evidence_type"] not in VALID_EVIDENCE_TYPES:
            report.issues.append(
                ValidationIssue("warning", f"{p_path}.evidence_type", f"Unexpected evidence_type: {p['evidence_type']}")
            )
        if p.get("premise_id"):
            premise_ids.append(p["premise_id"])

    if len(premise_ids) != len(set(premise_ids)):
        duplicates = [pid for pid, count in Counter(premise_ids).items() if count > 1]
        report.issues.append(ValidationIssue("error", path, f"Duplicate premise_ids: {duplicates}"))


def _validate_inference_steps(steps: Any, report: ValidationReport) -> None:
    path = "$.reasoning_chain.inference_steps"
    if not isinstance(steps, list):
        report.issues.append(ValidationIssue("error", path, "inference_steps must be a list"))
        return

    step_ids: list[str] = []
    for idx, s in enumerate(steps):
        s_path = f"{path}[{idx}]"
        if not isinstance(s, dict):
            report.issues.append(ValidationIssue("error", s_path, "Inference step must be an object"))
            continue
        for key in ["step_id", "reasoning_basis", "inference_logic", "single_step_conclusion", "location"]:
            if key not in s:
                report.issues.append(ValidationIssue("error", f"{s_path}.{key}", f"Missing required key: {key}"))

        basis = s.get("reasoning_basis", {})
        if not isinstance(basis, dict):
            report.issues.append(ValidationIssue("error", f"{s_path}.reasoning_basis", "reasoning_basis must be an object"))
        else:
            for key in ["type", "description", "location"]:
                if key not in basis:
                    report.issues.append(ValidationIssue("error", f"{s_path}.reasoning_basis.{key}", f"Missing required key: {key}"))
            if basis.get("type") not in VALID_BASIS_TYPES:
                report.issues.append(
                    ValidationIssue("warning", f"{s_path}.reasoning_basis.type", f"Unexpected basis type: {basis.get('type')}")
                )

        if s.get("step_id"):
            step_ids.append(s["step_id"])

    if len(step_ids) != len(set(step_ids)):
        duplicates = [sid for sid, count in Counter(step_ids).items() if count > 1]
        report.issues.append(ValidationIssue("error", path, f"Duplicate step_ids: {duplicates}"))


def _validate_final_conclusion(fc: Any, report: ValidationReport) -> None:
    path = "$.reasoning_chain.final_conclusion"
    if not isinstance(fc, dict):
        report.issues.append(ValidationIssue("error", path, "final_conclusion must be an object"))
        return
    for key in ["content", "location"]:
        if key not in fc:
            report.issues.append(ValidationIssue("error", f"{path}.{key}", f"Missing required key: {key}"))


def _validate_verifications(verifications: Any, report: ValidationReport) -> None:
    path = "$.reasoning_chain.verifications"
    if not isinstance(verifications, list):
        report.issues.append(ValidationIssue("error", path, "verifications must be a list"))
        return

    for idx, v in enumerate(verifications):
        v_path = f"{path}[{idx}]"
        if not isinstance(v, dict):
            report.issues.append(ValidationIssue("error", v_path, "Verification must be an object"))
            continue
        for key in ["verification_id", "type", "purpose", "method", "result", "location"]:
            if key not in v:
                report.issues.append(ValidationIssue("error", f"{v_path}.{key}", f"Missing required key: {key}"))
        if v.get("type") and v["type"] not in VALID_VERIFICATION_TYPES:
            report.issues.append(
                ValidationIssue("warning", f"{v_path}.type", f"Unexpected verification type: {v['type']}")
            )


def validate_batch_chains_data(data: dict[str, Any], file_label: str = "<memory>") -> ValidationReport:
    report = ValidationReport(file=file_label, paper_id=data.get("paper_id"))

    chains = data.get("chains", [])
    if not isinstance(chains, list):
        report.issues.append(ValidationIssue("error", "$.chains", "chains must be a list"))
        return report

    report.chain_count = len(chains)

    for idx, chain in enumerate(chains):
        chain_report = validate_reasoning_chain_data(chain, file_label=f"{file_label}[{idx}]")
        for issue in chain_report.issues:
            issue.path = f"$.chains[{idx}].{issue.path}"
            report.issues.append(issue)

    return report


def normalize_batch_chains_data(data: dict[str, Any]) -> list[dict[str, Any]]:
    paper_id = str(data.get("paper_id", ""))
    chains = data.get("chains", [])
    if not isinstance(chains, list):
        return []

    result = []
    for chain in chains:
        if not isinstance(chain, dict):
            continue
        normalized = normalize_reasoning_chain_data(chain)
        if not paper_id and normalized.get("paper_id"):
            normalized["paper_id"] = paper_id
        result.append(normalized)

    return result

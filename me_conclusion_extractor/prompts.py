from __future__ import annotations

import json
from typing import Any


SYSTEM_PROMPT = """You are a mechanical engineering paper analysis expert.
Your task is to extract the main conclusions that have been substantiated through the paper's argumentation; these conclusions represent the paper's primary contributions to mechanical engineering.
Return only valid JSON. Do not include Markdown code blocks or prose outside the JSON."""


CONCLUSION_SCHEMA = {
    "paper_id": "string",
    "conclusions": [
        {
            "conclusion_id": "string (automatically assigned)",
            "conclusion_text": "Core mechanical engineering conclusion drawn from the paper",
            "location": "string, e.g., Section 4.1, Table 3, Fig. 5, or page 12",
            "conclusion_type": "e.g., counter‑intuitive finding | design effectiveness | performance advantage | mechanistic explanation | comparative advantage",
            "scope": "full‑paper scope | specific component | operating condition",
            "evidence_sources": [
                {
                    "source_type": "experimental data | simulation | theoretical analysis | literature comparison",
                    "source_description": "Brief description of the evidence supporting this conclusion",
                    "confidence": "high | medium | low",
                }
            ],
            "implications": "Significance of this conclusion for mechanical engineering practice or theory",
            "counterintuitive_aspects": "If applicable, explain why this conclusion might surprise a typical mechanical engineering practitioner",
        }
    ],
    "abstract_summary": "Brief summary of the paper's main contributions as stated in the abstract",
    "limitation_notes": "Known limitations or boundary conditions of the conclusions",
}


CONCLUSION_TASK = """Task:
The main conclusions that the paper substantiates through argumentation; these conclusions represent the paper's primary contributions to mechanical engineering.

A valid conclusion must satisfy all of the following conditions:

1. Core significance: The conclusion must represent a major contribution of the paper, not a peripheral observation.
2. Reasoning complexity: The conclusion should synthesise multiple aspects of the paper (design, analysis, experimental results) and be formed by the authors through complex reasoning into an important insight.
3. Mechanical engineering relevance: The conclusion must pertain to mechanical engineering aspects, for example:
   - What are the outstanding advantages or effects of the designed component or system?
   - Why does a certain design outperform alternatives?
   - Unique physical mechanisms derived or proved by the paper.
4. Conclusion types:
   - Counter‑intuitive finding: A result that contradicts common engineering intuition or prior assumptions, as discovered and argued by the paper.
   - Design effectiveness: Demonstrated effect and function of the proposed design/method.
   - Performance advantage: The paper's design or method outperforms previous designs in some aspects.
   - Mechanistic explanation: Physical explanation of why a phenomenon occurs.
   - Other: Other important conclusions or focal points of the paper's argumentation.

5. Scope classification:
   - Full‑paper scope: Widely applicable to the paper's overall contribution.
   - Specific component: Pertains to a particular component or aspect.
   - Operating condition: Valid only under specific conditions.

Prioritise conclusions that:
- Reveal counter‑intuitive or surprising findings that challenge conventional mechanical engineering wisdom.
- Demonstrate the effectiveness of a novel structure/design in achieving its goals.
- Explain the underlying physical mechanisms leading to the observed behaviour.
- Provide actionable insights for mechanical engineering practice.

For each conclusion, output:
- "conclusion_text": The exact conclusion stated in clear, professional mechanical engineering language.
- "location": The specific location in the paper where this conclusion is directly stated or derived from. Use a concise format such as "Section 4.1", "Table 3", "Fig. 5", "page 12", or "Sections 3.2-3.4". If the conclusion synthesizes multiple locations, use the primary one.
- "conclusion_type": One of the six types above; if "Other", specify the actual type.
- "scope": Full‑paper scope, specific component, or operating condition.
- "evidence_sources": A list of supporting evidence, including type, description, and confidence.
- "implications": What this means for mechanical engineering practice/theory.
- "counterintuitive_aspects": If applicable, explain why this might be surprising.

All content must be in English.
"""


HARD_CONSTRAINTS = """
Hard constraints:
1. Do not extract conclusions that merely paraphrase the abstract/conclusion sections verbatim. Synthesise from evidence across the full paper.
2. Each conclusion must have at least two distinct evidence sources from different categories (e.g., experiment + simulation, or theory + literature).
3. For counter‑intuitive findings, explicitly explain why the finding contradicts typical mechanical engineering expectations.
4. Only draw conclusions that are directly proven by the paper, not speculative implications beyond the evidence.
5. Focus on mechanical engineering conclusions, not general scientific findings unrelated to mechanical engineering practice.
6. Prefer 2–7 strong conclusions that represent the paper's major mechanical engineering contributions.
7. For abstract terms such as diversity, convergence, stability, efficiency, and optimality, they must be concretely defined in engineering/physical terms, rather than being vaguely stated as "producing different effects" or "having comparative advantages."

"""


def build_text_prompt(package: dict[str, Any]) -> str:
    compact = {
        "paper_id": package["paper_id"],
        "pdf_text": package["pdf_text"],
        "figures": [
            {
                "figure_id": fig["figure_id"],
                "page": fig.get("page"),
                "caption": fig.get("caption"),
                "contexts": fig.get("contexts", [])[:3],
            }
            for fig in package.get("figures", [])
        ],
    }
    return f"""{CONCLUSION_TASK}

{json.dumps(CONCLUSION_SCHEMA, ensure_ascii=False, indent=2)}

{HARD_CONSTRAINTS}

Paper data package:
{json.dumps(compact, ensure_ascii=False)}
"""


def build_vision_prompt(
    package: dict[str, Any],
    text_result: dict[str, Any],
    selected_figures: list[dict[str, Any]],
) -> str:
    seed = {
        "paper_id": package["paper_id"],
        "candidate_conclusions": text_result.get("conclusions", []),
        "abstract_summary": text_result.get("abstract_summary", ""),
        "limitation_notes": text_result.get("limitation_notes", ""),
        "selected_figures": [
            {
                "figure_id": fig["figure_id"],
                "page": fig.get("page"),
                "caption": fig.get("caption"),
                "contexts": fig.get("contexts", [])[:2],
                "image_file": fig.get("image_file"),
            }
            for fig in selected_figures
        ],
    }
    return f"""{CONCLUSION_TASK}

Use the provided figure images to refine the candidate conclusions. Retain only those with strong visual evidence. Merge related conclusions where appropriate.

{json.dumps(CONCLUSION_SCHEMA, ensure_ascii=False, indent=2)}

Seed data package:
{json.dumps(seed, ensure_ascii=False)}
"""
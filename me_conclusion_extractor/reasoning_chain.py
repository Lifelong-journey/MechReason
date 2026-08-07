from __future__ import annotations

import json
from typing import Any


SYSTEM_PROMPT = """You are an expert in mechanical engineering paper analysis.
Your task is to reconstruct the complete reasoning chain from the initial premises to the final conclusion from the paper.
Return only valid JSON. Do not include Markdown code blocks or any prose outside the JSON."""


# ==================== 修改点1：合并任务与约束，加入示例 ====================
REASONING_CHAIN_TASK = """
INSTRUCTION MANUAL (STRICT - NO EXCEPTIONS):

Your task: Reconstruct the complete reasoning chain from INITIAL STATIC PREMISES to FINAL CONCLUSION.
You MUST produce a chain that explains HOW the conclusion was derived, not just repeat what the paper says.

---

### CRITICAL RULES (VIOLATIONS WILL BE PENALIZED):

1. Premises should include only the most fundamental conditions necessary for deriving the conclusion, such as dimensions, material properties, boundary conditions, figures, tables, and formulas originally proposed by the authors. 
    - It is prohibited to place in the premises any definitions, formulas, or mechanisms from professional domains such as physics, mechanics, or mathematics(eg. ). 
    - It is also prohibited to place any computational results or reasoning conclusions—even simple calculations or simple conclusions—in the premises.

2. **Inference steps MUST explicitly write out formulas**:
   - **CRITICAL**: Whenever an inference step involves a mathematical or physical formula, you MUST write the complete formula explicitly (e.g., `Q = h · A · (T_s - T_f)` or `ΔT = Q_ambient / (ṁ · C_p)`).
   - DO NOT write vague references like "using formula (4)" or "based on Eq.(3)". If the paper does not give the explicit formula but uses a known physical law, you must still write it out explicitly.

3. **Reasoning Basis Types (STRICTLY DEFINED)**:
   - `"established_knowledge"`: Standard physics/mathematics (e.g., Newton's law of cooling, Clausius-Clapeyron relation, continuity equation). These are general domain facts.
   - `"narrative_logic"`: The authors' logical reasoning process to connect pieces of evidence (e.g., "Since the folded structure increases surface area and h, the heat transfer rate increases"). This covers the *storytelling/causal reasoning* that the authors build using their own words. **This is the most common type.**
   - `"author_contribution"`: ONLY for the authors' truly original contributions: brand-new formulas they derived, novel empirical correlations they proposed, or unique intermediate experimental data they generated. NOT for narrative reasoning.

4. **Verifications MUST be strictly post-hoc proofs**:
   - Put ALL "Figure X shows the experiment confirms..." statements here.
   - Performance comparison tables (like efficiency values) should go here if they are used to *prove* the conclusion, not to *derive* it.

5. **"Mechanism vs. Procedure" Rule**:
   - MECHANISM explains WHY something works (e.g., "geometric coverage of boundary ensures diversity").
   - PROCEDURE describes WHAT happens in the code (e.g., "partition space, save headers").
   - Every `narrative_logic` step should contain a MECHANISM.

---

### FEW-SHOT EXAMPLE (CRITICAL - USE THIS AS FORMAT TEMPLATE):

Given Conclusion: "The chevron pattern absorber achieves ~20% higher efficiency than flat plate under typical operating conditions."

Premises (P):
[
  {"premise_id": "P0", "content": "Figure 1 shows the continuous folding technique: a flat sheet passes through grooved rollers and cross-folding rollers to create the chevron (zig-zag) 3D geometry.", "location": "Figure 1", "evidence_type": "structural_layout"},
  {"premise_id": "P1", "content": "Chevron pattern surface area = 0.68 m²; Flat plate surface area = 0.48 m².", "location": "Table 4", "evidence_type": "design_spec"},
  {"premise_id": "P2", "content": "Chevron pattern convective heat transfer coefficient h = 45 W/m²·K; Flat plate h = 10 W/m²·K.", "location": "Table 4", "evidence_type": "observed_phenomenon"},
  {"premise_id": "P3", "content": "Ambient temperature = 38°C; Inlet temperature = 42°C; Mass flow rate = 0.030 kg/s·m².", "location": "Sec 4.3.1", "evidence_type": "boundary_condition"},
  {"premise_id": "P4", "content": "The folded geometry (P0) creates flow separation and reattachment that disrupts the thermal boundary layer, enhancing convective mixing.", "location": "Sec 3.2", "evidence_type": "structural_layout"}
]

Inference Steps (I):
[
  {
    "step_id": "I1",
    "reasoning_basis": {
      "type": "established_knowledge",
      "description": "Newton's law of cooling for heat transfer rate",
      "source_reference": "General thermodynamics",
      "location": "Sec 4.3.1",
      "content": "Complete formula: Q = h · A · (T_surface - T_fluid). Useful heat gain is proportional to both h and A."
    },
    "inference_logic": "Substitute P1 (A) and P2 (h): Chevron: h·A = 45 × 0.68 = 30.6; Flat: h·A = 10 × 0.48 = 4.8. Chevron has 30.6 / 4.8 ≈ 6.4× higher heat transfer capability.",
    "single_step_conclusion": "The chevron geometry has significantly higher intrinsic heat transfer capability than the flat plate.",
    "location": "Sec 4.3.1"
  },
  {
    "step_id": "I2",
    "reasoning_basis": {
      "type": "narrative_logic",
      "description": "Authors' causal reasoning linking geometry to heat transfer enhancement",
      "source_reference": "P0, P4, I1",
      "location": "Sec 3.2, Sec 4.3.1",
      "content": "The chevron geometry (P0) increases surface area (P1) and disrupts the boundary layer (P4). These two effects jointly increase h and A, leading to the higher Q predicted in I1."
    },
    "inference_logic": "Combine structural effect (P0/P4) with heat transfer equation (I1): The performance gain is driven by BOTH area increase AND boundary layer disruption, not area alone.",
    "single_step_conclusion": "The 6.4× higher h·A product translates directly into higher useful heat gain under identical operating conditions.",
    "location": "Sec 4.3.1"
  },
  {
    "step_id": "I3",
    "reasoning_basis": {
      "type": "derived_conclusion",
      "description": "Derive efficiency improvement from heat transfer gain",
      "source_reference": "I1, I2",
      "location": "Sec 4.3.1",
      "content": "Thermal efficiency is defined as η = Qu / (I · A_collector). With higher Qu (from I1/I2), η increases proportionally."
    },
    "inference_logic": "Applying the heat gain ratio (6.4×) to the thermal efficiency definition, the predicted efficiency improvement over the flat plate is approximately 20% under the given operating conditions (P3).",
    "single_step_conclusion": "The chevron pattern absorber achieves ~20% higher thermal efficiency than the flat plate absorber.",
    "location": "Sec 4.3.1"
  }
]

Final Conclusion:
{"content": "The chevron pattern absorber achieves ~20% higher efficiency than flat plate under typical operating conditions.", "location": "Sec 4.3.1, Table 4"}

Verifications (V - DISCARD LATER):
[
  {
    "verification_id": "V1",
    "type": "experimental",
    "purpose": "Confirm the efficiency improvement claim with actual test data.",
    "method": "Measured thermal efficiency under the standard conditions (P3).",
    "result": "Table 4 shows Flat = 61%, Chevron = 81%. The ~20 percentage point difference confirms the predicted improvement. [DISCARD_FOR_QUESTION]",
    "location": "Table 4"
  }
]

---

### YOUR TASK NOW:

Process the given Paper Content and Conclusion(s) using the EXACT SAME LOGIC above.

**BEFORE OUTPUTTING, VERIFY THESE CHECKPOINTS:**
[ ] Premises include structural diagram references (e.g., Figure 1) if the paper describes geometric configurations.
[ ] All formulas are written out COMPLETELY (e.g., `Q = h · A · ΔT`), not just cited as "(Eq. 4)".
[ ] Inference steps with causal storytelling use `type: "narrative_logic"`, NOT `author_contribution`.
[ ] `author_contribution` is used ONLY for brand-new formulas/models or unique experimental data from the authors.
[ ] All efficiency/performance comparison data from tables are placed in Verifications with `[DISCARD_FOR_QUESTION]`.
"""

# 注意：原来的 HARD_CONSTRAINTS 变量现在不需要单独使用了，因为内容已合并进 TASK。
# 为了兼容你的代码结构，保留它但置空，或者直接删除均可。
# 这里我保留 HARD_CONSTRAINTS = "" 以便不破坏你现有的引用逻辑（如果有的话）
HARD_CONSTRAINTS = ""  # Merged into REASONING_CHAIN_TASK above. Keeping this to avoid NameError in older code.

# 修改点2：优化了Schema中的注释，明确“复证”用途
REASONING_CHAIN_SCHEMA = {
    "paper_id": "string",
    "conclusion_id": "string",
    "conclusion_text": "string",
    "location": "string",
    "reasoning_chain": {
        "premises": [
            {
                "premise_id": "P1",
                "content": "Static facts that do not require reasoning (e.g., inherent parameters, design specifications, boundary conditions, observed phenomena)",
                "location": "Section X, Table Y, Figure Z, or page N",
                "evidence_type": "design_spec | boundary_condition | observed_phenomenon | structural_layout",
            }
        ],
        "inference_steps": [
            {
                "step_id": "I1",
                "reasoning_basis": {
                    "type": "derived_conclusion | established_knowledge | author_contribution | narrative_logic",
                    "description": "Description of what this step is based on",
                    "source_reference": "e.g., Eq.(3), Table 2, Figure 6, or step P2, I1, etc.",
                    "location": "Section X, Table Y, Figure Z, or page N",
                    "content": "Specific content of the reasoning basis (equations, data, observations, etc.)",
                },
                "inference_logic": "The exact logical or mathematical operation performed (e.g., substitution, proportionality analysis)",
                "single_step_conclusion": "The conclusion derived in this step",
                "location": "Section X, Table Y, Figure Z, or page N",
            }
        ],
        "final_conclusion": {
            "content": "Final conclusion (must match conclusion_text exactly)",
            "location": "Section X, Table Y, Figure Z, or page N",
        },
        "verifications": [
            {
                "verification_id": "V1",
                "type": "experimental | simulation | comparison_with_literature",
                "purpose": "Purpose of performing this verification",
                "method": "Method employed",
                "result": "Observed/concluded result. Append '[DISCARD_FOR_QUESTION]' here.",
                "location": "Section X, Table Y, Figure Z, or page N",
            }
        ],
    },
}


# ==================== 修改点3 & 4：构建函数不变，但内部提示词引用新的 TASK ====================
def build_reasoning_chain_prompt(
    package: dict[str, Any],
    conclusion: dict[str, Any],
) -> str:
    paper_content = {
        "paper_id": package["paper_id"],
        "pdf_text": package["pdf_text"],
        "figures": [
            {
                "figure_id": fig["figure_id"],
                "page": fig.get("page"),
                "caption": fig.get("caption"),
                "contexts": fig.get("contexts", [])[:2],
            }
            for fig in package.get("figures", [])
        ],
    }

    conclusion_context = {
        "conclusion_id": conclusion.get("conclusion_id", ""),
        "conclusion_text": conclusion.get("conclusion_text", ""),
        "location": conclusion.get("location", ""),
    }

    # 这里直接引用合并后的 REASONING_CHAIN_TASK
    return f"""{REASONING_CHAIN_TASK}

JSON Schema to follow (strictly):
{json.dumps(REASONING_CHAIN_SCHEMA, ensure_ascii=False, indent=2)}

Conclusion to process:
{json.dumps(conclusion_context, ensure_ascii=False, indent=2)}

Paper content (text + figure captions):
{json.dumps(paper_content, ensure_ascii=False)}
"""


def build_batch_reasoning_chain_prompt(
    package: dict[str, Any],
    conclusions: list[dict[str, Any]],
) -> str:
    paper_content = {
        "paper_id": package["paper_id"],
        "pdf_text": package["pdf_text"],
        "figures": [
            {
                "figure_id": fig["figure_id"],
                "page": fig.get("page"),
                "caption": fig.get("caption"),
                "contexts": fig.get("contexts", [])[:2],
            }
            for fig in package.get("figures", [])
        ],
    }

    conclusions_context = [
        {
            "conclusion_id": c.get("conclusion_id", ""),
            "conclusion_text": c.get("conclusion_text", ""),
            "location": c.get("location", ""),
        }
        for c in conclusions
    ]

    return f"""{REASONING_CHAIN_TASK}

Note: Process all given conclusions. Return a JSON object containing a "chains" array, with one reasoning chain per conclusion.

JSON Schema to follow (strictly):
{json.dumps(REASONING_CHAIN_SCHEMA, ensure_ascii=False, indent=2)}

Conclusions to process:
{json.dumps(conclusions_context, ensure_ascii=False, indent=2)}

Paper content (text + figure captions):
{json.dumps(paper_content, ensure_ascii=False)}
"""
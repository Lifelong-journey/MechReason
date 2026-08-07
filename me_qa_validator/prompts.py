"""Prompts for QA quality validation."""

SYSTEM_PROMPT = """You are an expert mechanical engineering professor specializing in curriculum design and question quality assessment. Your role is to rigorously evaluate generated exam questions against academic standards and provide detailed metadata annotations."""

EVALUATION_USER_PROMPT = """## Task

You will receive a question, its answer, chain-of-thought reasoning, and visual materials (images). Your job is to:

1. **Evaluate** whether this question passes six quality criteria.
2. **Annotate** the question with fine-grained metadata if accepted.

Return ONLY valid JSON. No preamble, no explanation outside the JSON.

---

## Question to Evaluate

**Question:**
{question}

**Answer:**
{answer}

**Chain of Thought:**
{chain_of_thought}

---

## Visual Materials

{image_lines}

---

## OUTPUT SCHEMA

```json
{{
  "decision": {{
    "accept": boolean,              // true if ALL six criteria pass, false otherwise
    "reason": "pass | rejected",    // one-word verdict
    "failed_criteria": [            // list all failed criterion names; empty if accept=true
    ],
    "explanation": "string"        // concise explanation of the decision
  }},
  "metadata": {{                    // only required when accept=true
    "question_type": "string",      // ONE concise type label you assign freely,
                                    // e.g. "mechanism analysis" / "design optimization" /
                                    //      "process reasoning" / "fault diagnosis"
    "required_abilities": [         // list ALL abilities this question demands (open-ended)
                                    // e.g. "causal reasoning" / "spatial understanding" /
                                    //      "formula manipulation" / "chart interpretation" /
                                    //      "comparative analysis" / "qualitative judgment"
    ],
    "domain_knowledge": [            // list ALL domain knowledge areas involved (open-ended)
                                    // e.g. "thermodynamics" / "fluid mechanics" /
                                    //      "heat transfer" / "control theory" /
                                    //      "manufacturing processes" / "materials science"
    ],
    "visual_types": [                // list ALL visual types the question relies on (open-ended)
                                    // e.g. "schematic diagram" / "engineering drawing" /
                                    //      "photograph" / "data table" / "simulation plot" /
                                    //      "3D render" / "flowchart" / "statistical chart"
    ]
  }}
}}
```

If `accept` is false, include the `decision` object but **omit the `metadata` field entirely**.

---

## Six Quality Criteria — ALL must pass

### Criterion 1: Premise Sufficiency
A domain expert with sufficient domain knowledge must be able to derive the final answer from the question plus the visual materials using domain knowledge alone. If any critical condition, assumption, or prerequisite is missing, implied without justification, or cannot be inferred, **reject**.

### Criterion 2: Visual Enforcement
The question **must** require reading and interpreting the provided visual materials. If a domain expert could answer correctly from the text alone, **reject**.

### Criterion 4: Difficulty Requirement
The question must be a genuinely difficult inference problem. **Reject** if it can be answered by:
- Directly reading a number or value from a table or figure.
- A single-step arithmetic calculation with given values.
- Simple pattern matching without any substantive reasoning.

### Criterion 6: Mechanical Relevance
The core of the question **must** belong to real mechanical engineering. **Reject** if it is primarily about:
- Pure physics derivations (show how an equation is derived from first principles).
- Abstract mathematics (theorem proving, algebraic manipulation without mechanical context).
- Other non-mechanical domains (e.g. biology, chemistry, economics, finance, etc.).

---

## Metadata Annotation Guidelines (Open-Ended)

Do **not** restrict yourself to any fixed taxonomy. Use your judgment to assign labels that accurately describe the question.

### question_type
Assign **one** concise type label. Examples: "mechanism analysis", "design optimization", "process reasoning", "fault diagnosis", "performance evaluation", "material selection".

### required_abilities
Assign **all** abilities this question demands. Examples: "causal reasoning", "spatial understanding", "formula manipulation", "chart interpretation", "comparative analysis", "qualitative judgment", "quantitative reasoning", "reverse reasoning", "analogical reasoning", "holistic synthesis".

### domain_knowledge
Assign **all** domain knowledge areas involved. Examples: "thermodynamics", "fluid mechanics", "solid mechanics", "heat transfer", "vibration theory", "control theory", "mechanical design", "manufacturing processes", "materials science", "lubrication theory", "fatigue and fracture", "reliability engineering".

### visual_types
Assign **all** visual types the question relies on. Examples: "schematic diagram", "engineering drawing", "photograph", "data table", "statistical chart", "simulation plot", "3D render", "flowchart", "system architecture diagram", "industrial scene photo".
"""

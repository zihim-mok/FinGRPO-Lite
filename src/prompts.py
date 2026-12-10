"""Prompt variants for Phase 3C calibration. The <answer> tag protocol is constant
across all variants; only the instruction text differs."""

SYSTEM = "You are a financial numerical reasoning assistant."

USER_P0 = (
    "Answer the question using only the provided financial information. "
    "Perform the necessary calculations concisely. Place exactly one final "
    "numerical answer inside <answer>...</answer>. Preserve the appropriate unit when required."
)

USER_P1 = (
    "Answer the question using only the provided financial information. "
    "Follow this output format, using an unrelated example:\n"
    "Calculation: 20 divided by 100 equals 0.2.\n"
    "Final answer: <answer>20%</answer>\n"
    "Give exactly one final numerical answer inside <answer>...</answer>. "
    "Keep the answer unit (%, $, thousand/million/billion) INSIDE the tag when the "
    "question requires a unit. At most two short lines of calculation. "
    "Do not use LaTeX formatting."
)

USER_P2 = (
    "Answer the question using only the provided financial information. "
    "Output the single final numerical answer inside <answer>...</answer> as the "
    "VERY FIRST line of your reply, including its unit (%, $, thousand/million/billion) "
    "inside the tag when required. After that line you may add one short plain-text "
    "calculation. Do not use LaTeX formatting."
)

VARIANTS = {"p0": USER_P0, "p1": USER_P1, "p2": USER_P2}


def messages(context: str, question: str, variant: str = "p0") -> list[dict[str, str]]:
    user = VARIANTS[variant]
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{user}\n\nFinancial information:\n{context}\n\nQuestion: {question}"},
    ]


USER_P5 = (
    "Answer the question using ONLY the provided financial information. "
    "Write a calculation program that references the financial numbers by their "
    "evidence IDs (C1, C2, ... shown next to each number in the financial "
    "information), intermediate results as #0, #1, ..., and the whitelist "
    "constants CONST_100 or CONST_1000 when a percent conversion is needed. "
    "Allowed operators: add, subtract, multiply, divide, exp. "
    "Do NOT write bare numbers: every operand must be an evidence ID, a #N "
    "result, or a whitelisted constant. Output exactly one line:/n"
    "PROGRAM: op(arg, arg), op(arg, arg)\n"
    "Example (unrelated): PROGRAM: divide(C2, C1), multiply(#0, CONST_100)"
)

VARIANTS["p5"] = USER_P5


def messages_grounded(annotated_context: str, question: str) -> list[dict[str, str]]:
    """P5 grounded-program protocol: model emits an evidence-referenced program."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{USER_P5}\n\nFinancial information:/n{annotated_context}/n/nQuestion: {question}"},
    ]

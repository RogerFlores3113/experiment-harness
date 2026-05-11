"""Shared prompt templates for Experiment 002 — LoRA vs API.

Both eval_local.py and eval_api.py import from this module.
Plain-text JSON prompting for ALL conditions (D-12): no structured outputs API.
"""

from __future__ import annotations

import json

SYSTEM_PROMPT = (
    "You are a structured data extraction assistant. Extract the requested fields from the "
    "customer support email and output ONLY valid JSON matching the schema exactly. Do not "
    "include any explanation, markdown, or text outside the JSON object."
)

SCHEMA_DOC = """\
Output schema (all fields required):
{
  "customer_name": "<string or null if not mentioned>",
  "issue_category": "<billing | technical | account | shipping | other>",
  "urgency": <integer 1-5 where 1=low and 5=critical>,
  "primary_request": "<one sentence summarizing what the customer wants>",
  "mentioned_products": ["<list of product names mentioned, empty list if none>"],
  "sentiment": "<positive | neutral | negative>"
}\
"""


def build_prompt(email_text: str) -> str:
    """Build a zero-shot extraction prompt for a single email.

    Used by both eval_local.py (as the full prompt passed to the LoRA model
    via tokenizer.apply_chat_template) and eval_api.py (as the user turn).
    """
    return f"""{SCHEMA_DOC}

Customer support email:
---
{email_text}
---

Output JSON:"""


def build_few_shot_prompt(email_text: str, examples: list[dict]) -> str:
    """Build a few-shot extraction prompt with N examples from the train set.

    Args:
        email_text: The email to extract from.
        examples: List of dicts with keys 'email' and 'extraction'.
                  Drawn from train set only — never from test set.
    """
    shots = []
    for ex in examples:
        shots.append(
            f"Email:\n---\n{ex['email']}\n---\nJSON:\n{json.dumps(ex['extraction'], indent=2)}"
        )
    shots_text = "\n\n".join(shots)
    return f"""{SCHEMA_DOC}

Here are {len(examples)} examples:

{shots_text}

Now extract from this email:

Customer support email:
---
{email_text}
---

Output JSON:"""


# Pool for few-shot selection: loaded lazily from train split in eval_api.py
# Caller selects N examples with fixed seed for reproducibility.
FEW_SHOT_POOL: list[dict] = []  # populated by eval_api.py at runtime

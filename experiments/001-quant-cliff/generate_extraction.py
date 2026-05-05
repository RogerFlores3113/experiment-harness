"""
generate_extraction.py — One-time extraction dataset generator.

Generates 200 synthetic customer support email + extraction pairs using
gpt-5.4-mini (with fallback to gpt-4o-mini) via the OpenAI Responses API.

Usage (from repo root):
    OPENAI_API_KEY=sk-... .venv/bin/python experiments/001-quant-cliff/generate_extraction.py

Spend cap: $3.00 (enforced via token usage tracking).
Outputs:
    experiments/001-quant-cliff/data/extraction.jsonl      — parsed examples
    experiments/001-quant-cliff/data/extraction_raw.jsonl  — raw API responses

Idempotent: exits with a warning if output files already exist.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Load .env from repo root if present (allows OPENAI_API_KEY=... in .env file)
_env_file = Path(__file__).parent.parent.parent / ".env"
if _env_file.exists():
    for _line in _env_file.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

SPEND_CAP_USD = 3.00
N_EXAMPLES = 200

# Cost per output token for each model (USD, approximate)
# gpt-5.4-mini: ~$0.000060 / output token ($0.60 / 1M)
# gpt-4o-mini:  ~$0.000060 / output token ($0.60 / 1M)
# Both models are priced similarly; use gpt-4o-mini cost as conservative estimate.
COST_PER_OUTPUT_TOKEN = 0.00000060  # $0.60 / 1M output tokens

GENERATION_PROMPT = """Generate a realistic customer support email and its structured extraction.
Output ONLY valid JSON in this exact format (no markdown, no explanation):
{
  "email": "<a realistic multi-sentence customer support email>",
  "gold": {
    "customer_name": "<first and last name of the customer>",
    "issue_category": "<one of exactly: billing, technical, shipping, returns, other>",
    "urgency": <integer from 1 to 5>,
    "requested_action": "<what the customer is asking for, in one sentence>"
  }
}"""

VARIATIONS = [
    "Billing dispute about an incorrect charge.",
    "Technical problem with software not loading.",
    "Shipping delay for an order.",
    "Return request for a damaged item.",
    "General complaint.",
    "Urgent account access issue.",
    "Subscription cancellation request.",
    "Wrong item delivered.",
    "Refund not received.",
    "Password reset help.",
]

DATA_DIR = Path("experiments/001-quant-cliff/data")
EXTRACTION_PATH = DATA_DIR / "extraction.jsonl"
RAW_PATH = DATA_DIR / "extraction_raw.jsonl"


def detect_model(client) -> str:
    """Try gpt-5.4-mini; fall back to gpt-4o-mini on any not-found error."""
    import openai

    try:
        client.responses.create(model="gpt-5.4-mini", input="ping", max_output_tokens=16)
        print("Model: gpt-5.4-mini (primary)", flush=True)
        return "gpt-5.4-mini"
    except openai.NotFoundError:
        print("gpt-5.4-mini not found — falling back to gpt-4o-mini", flush=True)
        return "gpt-4o-mini"
    except Exception as exc:
        if "not found" in str(exc).lower() or "model" in str(exc).lower():
            print(
                f"gpt-5.4-mini unavailable ({exc}) — falling back to gpt-4o-mini",
                flush=True,
            )
            return "gpt-4o-mini"
        raise


def main() -> None:
    # Idempotency guard — don't overwrite existing dataset.
    if EXTRACTION_PATH.exists():
        print(
            f"WARNING: {EXTRACTION_PATH} already exists. "
            "Delete it first if you want to regenerate the dataset.",
            file=sys.stderr,
        )
        sys.exit(0)
    if RAW_PATH.exists():
        print(
            f"WARNING: {RAW_PATH} already exists. "
            "Delete it first if you want to regenerate the dataset.",
            file=sys.stderr,
        )
        sys.exit(0)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    from openai import OpenAI

    client = OpenAI()  # reads OPENAI_API_KEY from environment
    model = detect_model(client)

    examples: list[dict] = []
    total_output_tokens = 0
    estimated_spend = 0.0

    with RAW_PATH.open("w", encoding="utf-8") as raw_f:
        for i in range(N_EXAMPLES):
            # Spend cap check before each call.
            if estimated_spend >= SPEND_CAP_USD:
                print(
                    f"\nSpend cap ${SPEND_CAP_USD:.2f} reached after {i} examples. Stopping.",
                    file=sys.stderr,
                )
                break

            variation = VARIATIONS[i % len(VARIATIONS)]
            prompt = GENERATION_PROMPT + f"\n\nVariation hint: {variation}"

            try:
                response = client.responses.create(model=model, input=prompt, max_output_tokens=512)
            except Exception as exc:
                print(f"  [WARNING] API call {i} failed: {exc}", file=sys.stderr)
                continue

            raw_text = response.output_text

            # Track token usage for spend cap.
            try:
                usage = response.usage
                if usage is not None:
                    out_tokens = getattr(usage, "output_tokens", 0) or 0
                    total_output_tokens += out_tokens
                    estimated_spend = total_output_tokens * COST_PER_OUTPUT_TOKEN
            except Exception:
                pass  # usage tracking is best-effort

            # Write raw response.
            raw_f.write(json.dumps({"i": i, "raw": raw_text}) + "\n")
            raw_f.flush()

            # Parse and validate.
            try:
                parsed = json.loads(raw_text.strip())
                assert "email" in parsed and "gold" in parsed
                gold = parsed["gold"]
                assert "customer_name" in gold
                assert "issue_category" in gold
                assert "urgency" in gold
                assert "requested_action" in gold
            except Exception as exc:
                print(
                    f"  [WARNING] Example {i}: JSON parse/validation failed ({exc}). Skipping.",
                    file=sys.stderr,
                )
                continue

            examples.append(parsed)

            if i % 10 == 0:
                print(
                    f"Generated {i}/{N_EXAMPLES} "
                    f"(valid={len(examples)}, "
                    f"est_spend=${estimated_spend:.4f})",
                    flush=True,
                )

    # Write parsed examples.
    with EXTRACTION_PATH.open("w", encoding="utf-8") as out_f:
        for ex in examples:
            out_f.write(json.dumps(ex) + "\n")

    print(
        f"\nDone. {len(examples)} valid examples written to {EXTRACTION_PATH}",
        flush=True,
    )
    print(f"Raw responses written to {RAW_PATH}", flush=True)
    print(
        f"Estimated spend: ${estimated_spend:.4f} ({total_output_tokens} output tokens)",
        flush=True,
    )

    if len(examples) < 190:
        print(
            f"WARNING: only {len(examples)} valid examples (expected >= 190). "
            "Check stderr for parse failures or spend cap hit.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()

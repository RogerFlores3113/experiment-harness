"""ChatML prompt templates for Experiment 001 — Quantization Cliff.

All functions return a string formatted with the Qwen2.5-Instruct ChatML
template, ending with the assistant turn header. The model completes from
that point using raw llama.cpp completion (no chat template auto-applied).

Critical: make_llama_cpp_client uses raw completion mode. The ChatML tokens
must be embedded manually here — without them, an instruct-tuned model
receives malformed input and produces degraded output.
"""

SYSTEM_MATH = (
    "You are a math tutor. Solve the problem step by step. "
    "At the end, write your final answer as a single number on the last line."
)

SYSTEM_QA = "Answer the question with a short, direct response. One line only."

SYSTEM_EXT = (
    "Extract structured information from the email and output ONLY valid JSON "
    "with these exact fields: customer_name (string), issue_category (one of: "
    "billing, technical, shipping, returns, other), urgency (integer 1-5), "
    "requested_action (string)."
)

CHATML_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def format_gsm8k_prompt(question: str) -> str:
    """Return a ChatML-formatted math reasoning prompt."""
    return CHATML_TEMPLATE.format(system=SYSTEM_MATH, user=question)


def format_triviaqa_prompt(question: str) -> str:
    """Return a ChatML-formatted factual QA prompt."""
    return CHATML_TEMPLATE.format(system=SYSTEM_QA, user=question)


def format_extraction_prompt(email_text: str) -> str:
    """Return a ChatML-formatted structured extraction prompt."""
    return CHATML_TEMPLATE.format(system=SYSTEM_EXT, user=email_text)

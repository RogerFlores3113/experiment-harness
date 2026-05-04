from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)


def make_openai_client(model: str) -> Callable[[str], str]:
    """Return a callable. Uses client.responses.create (Responses API)."""
    from openai import OpenAI

    client = OpenAI()  # reads OPENAI_API_KEY from environment

    def generate(prompt: str, **kwargs) -> str:
        response = client.responses.create(model=model, input=prompt, **kwargs)
        if response.status == "incomplete":
            logger.warning(
                "OpenAI response incomplete (max_output_tokens hit?); output_text may be empty"
            )
        return response.output_text

    return generate


def make_llama_cpp_client(
    model_path: Path,
    n_gpu_layers: int = -1,
    context_length: int = 4096,
    seed: int = 0,
) -> Callable[[str], str]:
    """Return a callable: prompt -> output text. Wraps llama-cpp-python."""
    from llama_cpp import Llama

    llm = Llama(
        model_path=str(model_path),
        n_gpu_layers=n_gpu_layers,
        n_ctx=context_length,
        seed=seed,
        verbose=False,
    )

    def generate(prompt: str, **kwargs) -> str:
        max_tokens = kwargs.pop("max_tokens", 256)
        result = llm(prompt, max_tokens=max_tokens, **kwargs)
        return result["choices"][0]["text"]

    return generate


def make_hf_client(
    model_name: str,
    device: str = "cuda",
    dtype: str = "bf16",
) -> Callable[[str], str]:
    """Return a callable. Uses transformers.AutoModelForCausalLM."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
    model = model.to(device)
    model.eval()

    def generate(prompt: str, **kwargs) -> str:
        max_new_tokens = kwargs.pop("max_new_tokens", 256)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                **kwargs,
            )
        # Decode only the newly generated tokens (not the prompt)
        new_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        return tokenizer.decode(new_ids, skip_special_tokens=True)

    return generate

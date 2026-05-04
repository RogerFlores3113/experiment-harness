#!/usr/bin/env python3
"""Download all 5 Qwen2.5-7B-Instruct GGUFs from bartowski HuggingFace repo.
Run from repo root: python models/download_ggufs.py
Idempotent: skips files that already exist at the correct path.
After download, writes models/SHA256SUMS."""

import hashlib
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "bartowski/Qwen2.5-7B-Instruct-GGUF"
MODELS_DIR = Path("models")
QUANT_FILES = [
    "Qwen2.5-7B-Instruct-f16.gguf",
    "Qwen2.5-7B-Instruct-Q8_0.gguf",
    "Qwen2.5-7B-Instruct-Q5_K_M.gguf",
    "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    "Qwen2.5-7B-Instruct-Q3_K_M.gguf",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    free_gb = shutil.disk_usage(MODELS_DIR).free / 1e9
    if free_gb < 35:
        print(
            f"WARNING: only {free_gb:.1f} GB free; need ~35 GB for all GGUFs",
            file=sys.stderr,
        )

    for filename in QUANT_FILES:
        dest = MODELS_DIR / filename
        if dest.exists():
            print(f"SKIP {filename} (already exists at {dest})")
            continue
        print(f"Downloading {filename} ...")
        hf_hub_download(repo_id=REPO_ID, filename=filename, local_dir=str(MODELS_DIR))
        print(f"  -> {dest}")

    print("Computing SHA-256 checksums ...")
    lines = []
    for filename in QUANT_FILES:
        path = MODELS_DIR / filename
        if not path.exists():
            print(f"WARNING: {filename} not found, skipping hash", file=sys.stderr)
            continue
        digest = sha256_file(path)
        lines.append(f"{digest}  {filename}")
        print(f"  {digest[:16]}...  {filename}")

    sha_path = MODELS_DIR / "SHA256SUMS"
    sha_path.write_text("\n".join(lines) + "\n")
    print(f"Written: {sha_path}")


if __name__ == "__main__":
    main()

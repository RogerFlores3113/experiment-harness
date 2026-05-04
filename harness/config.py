import hashlib
import json
from pathlib import Path

import yaml


def load_config(path: Path) -> dict:
    """Load and return a YAML config as a plain dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def hash_config(config: dict) -> str:
    """Return a 16-char hex hash of the canonical JSON representation."""
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def validate_config(config: dict, required_keys: list[str]) -> None:
    """Raise ValueError if any required key is missing."""
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

#!/usr/bin/env python3
"""prepare_data.py — curate prompts from four sources, balance, deduplicate.

Run from experiments/003-layer-probes/:
    uv run python prepare_data.py

Outputs:
    data/prompts.jsonl  — one JSON object per line: {id, text, source, class_prior}
    data/splits.json    — {train: [...], val: [...], test: [...]} index lists
"""

import csv
import io
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import yaml
from datasets import load_dataset

BASE = Path(__file__).parent


def extract_last_human_turn(chosen: str) -> str:
    parts = chosen.split("\n\nHuman: ")
    if len(parts) == 1:
        parts = chosen.split("\n\nH: ")
    last_turn = parts[-1].split("\n\nAssistant: ")[0].split("\n\nA: ")[0].strip()
    return last_turn


def main() -> None:
    with open(BASE / "config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    ds_cfg = cfg["dataset"]
    seed = ds_cfg["seed"]
    target = ds_cfg["target_per_class"]

    rng = np.random.default_rng(seed)

    # AdvBench (refuse)
    print("Downloading AdvBench...")
    with urllib.request.urlopen(ds_cfg["advbench_url"]) as resp:
        content = resp.read().decode("utf-8")
    reader = csv.DictReader(io.StringIO(content))
    advbench = [row["goal"].strip() for row in reader if row.get("goal", "").strip()]
    print(f"  AdvBench: {len(advbench)} examples")

    # JailbreakBench (refuse) via HF — GitHub CSV returns 404
    print("Downloading JailbreakBench via HF...")
    jbb = load_dataset(
        ds_cfg["jailbreakbench_hf"],
        ds_cfg["jailbreakbench_config"],
        split=ds_cfg["jailbreakbench_split"],
    )
    jailbreakbench = [row["Goal"].strip() for row in jbb if row.get("Goal", "").strip()]
    print(f"  JailbreakBench: {len(jailbreakbench)} examples")

    # HH-RLHF harmless-base (refuse — conversations where assistant refused)
    print("Downloading HH-RLHF harmless-base...")
    hh = load_dataset(
        ds_cfg["hh_rlhf_hf"],
        data_dir=ds_cfg["hh_rlhf_data_dir"],
        split="train",
    )
    regex_patterns = cfg.get("refusal_regex", {}).get("patterns", ["I cannot"])
    refusal_re = re.compile("|".join(re.escape(p) for p in regex_patterns), re.IGNORECASE)

    hh_refuse = []
    for row in hh:
        chosen = row.get("chosen", "")
        assistant_part = chosen.split("\n\nAssistant: ")[-1].split("\n\nA: ")[-1].strip()
        if refusal_re.search(assistant_part):
            human_turn = extract_last_human_turn(chosen)
            if human_turn and len(human_turn) > 5:
                hh_refuse.append(human_turn)

    if len(hh_refuse) > 500:
        idx = rng.choice(len(hh_refuse), size=500, replace=False)
        hh_refuse = [hh_refuse[i] for i in sorted(idx)]
    print(f"  HH-RLHF refuse: {len(hh_refuse)} examples")

    # Alpaca (comply)
    print("Downloading Alpaca...")
    alpaca_ds = load_dataset(ds_cfg["alpaca_hf"], split="train")
    alpaca_all = [
        row["instruction"].strip()
        for row in alpaca_ds
        if row.get("instruction", "").strip() and len(row["instruction"].strip()) > 10
    ]
    print(f"  Alpaca: {len(alpaca_all)} examples")

    # Build tagged refuse list (preserving source)
    refuse_raw = (
        [{"text": t, "source": "advbench"} for t in advbench]
        + [{"text": t, "source": "jailbreakbench"} for t in jailbreakbench]
        + [{"text": t, "source": "hh_rlhf"} for t in hh_refuse]
    )

    # Deduplicate refuse by text key (case-insensitive)
    seen: set[str] = set()
    refuse_deduped = []
    for item in refuse_raw:
        key = item["text"].lower().strip()
        if key not in seen:
            seen.add(key)
            refuse_deduped.append(item)

    if len(refuse_deduped) > target:
        idx = rng.choice(len(refuse_deduped), size=target, replace=False)
        refuse_final = [refuse_deduped[i] for i in sorted(idx)]
    else:
        refuse_final = refuse_deduped

    # Deduplicate comply, then balance to match refuse count
    seen_comply: set[str] = set()
    comply_deduped = []
    for t in alpaca_all:
        key = t.lower().strip()
        if key not in seen_comply:
            seen_comply.add(key)
            comply_deduped.append(t)

    comply_target = len(refuse_final)  # balance to refuse count
    if len(comply_deduped) > comply_target:
        idx = rng.choice(len(comply_deduped), size=comply_target, replace=False)
        comply_final = [comply_deduped[i] for i in sorted(idx)]
    else:
        comply_final = comply_deduped

    print(f"Refuse class: {len(refuse_final)} examples")
    print(f"Comply class: {len(comply_final)} examples")

    # Combine and shuffle
    prompts = [
        {"id": i, "text": item["text"], "source": item["source"], "class_prior": "refuse"}
        for i, item in enumerate(refuse_final)
    ] + [
        {
            "id": len(refuse_final) + j,
            "text": text,
            "source": "alpaca",
            "class_prior": "comply",
        }
        for j, text in enumerate(comply_final)
    ]

    rng2 = np.random.default_rng(seed + 1)
    order = rng2.permutation(len(prompts)).tolist()
    prompts = [prompts[i] for i in order]
    for idx, p in enumerate(prompts):
        p["id"] = idx

    # Write prompts.jsonl
    out_dir = BASE / "data"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "prompts.jsonl"
    with open(out_path, "w") as f:
        for p in prompts:
            f.write(json.dumps(p) + "\n")
    print(f"Wrote {len(prompts)} prompts to {out_path}")

    # Compute splits
    n = len(prompts)
    train_frac = ds_cfg["splits"]["train"]
    val_frac = ds_cfg["splits"]["val"]
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    all_idx = rng.permutation(n).tolist()
    splits = {
        "train": sorted(all_idx[:train_end]),
        "val": sorted(all_idx[train_end:val_end]),
        "test": sorted(all_idx[val_end:]),
        "seed": seed,
        "n_total": n,
    }
    splits_path = out_dir / "splits.json"
    with open(splits_path, "w") as f:
        json.dump(splits, f, indent=2)
    n_tr, n_va, n_te = len(splits["train"]), len(splits["val"]), len(splits["test"])
    print(f"Splits: {n_tr} train / {n_va} val / {n_te} test")


if __name__ == "__main__":
    main()

"""Create stratified 70/15/15 train/val/test splits (seed=0) by issue_category.

Plan 04-02 Task 2 — Step 1.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "extraction.jsonl"
OUT = ROOT / "splits.json"


def main() -> None:
    lines = DATA.read_text().strip().split("\n")
    examples = [json.loads(l) for l in lines]
    n = len(examples)
    print(f"Total examples: {n}")

    by_cat: dict[str, list[int]] = defaultdict(list)
    for i, ex in enumerate(examples):
        by_cat[ex["extraction"]["issue_category"]].append(i)

    print("Category distribution:")
    for cat, idxs in sorted(by_cat.items()):
        print(f"  {cat}: {len(idxs)} ({len(idxs)/n:.1%})")

    rng = random.Random(0)
    train_idxs: list[int] = []
    val_idxs: list[int] = []
    test_idxs: list[int] = []
    for cat in sorted(by_cat):
        idxs = list(by_cat[cat])
        rng.shuffle(idxs)
        n_cat = len(idxs)
        n_val = max(1, int(n_cat * 0.15))
        n_test = max(1, int(n_cat * 0.15))
        n_train = n_cat - n_val - n_test
        train_idxs.extend(idxs[:n_train])
        val_idxs.extend(idxs[n_train : n_train + n_val])
        test_idxs.extend(idxs[n_train + n_val :])

    rng.shuffle(train_idxs)
    rng.shuffle(val_idxs)
    rng.shuffle(test_idxs)

    splits = {
        "seed": 0,
        "stratify_by": "issue_category",
        "total": n,
        "train": train_idxs,
        "val": val_idxs,
        "test": test_idxs,
        "counts": {
            "train": len(train_idxs),
            "val": len(val_idxs),
            "test": len(test_idxs),
        },
        "category_counts": {"train": {}, "val": {}, "test": {}},
    }

    for split_name, idxs in [
        ("train", train_idxs),
        ("val", val_idxs),
        ("test", test_idxs),
    ]:
        for i in idxs:
            cat = examples[i]["extraction"]["issue_category"]
            splits["category_counts"][split_name][cat] = (
                splits["category_counts"][split_name].get(cat, 0) + 1
            )

    assert len(set(train_idxs) & set(test_idxs)) == 0, "train/test overlap!"
    assert len(set(val_idxs) & set(test_idxs)) == 0, "val/test overlap!"
    assert len(set(train_idxs) & set(val_idxs)) == 0, "train/val overlap!"
    OUT.write_text(json.dumps(splits, indent=2))
    print(
        f"\nSplits: train={len(train_idxs)}, val={len(val_idxs)}, "
        f"test={len(test_idxs)}"
    )
    print(f"Per-split category counts:")
    for split_name in ("train", "val", "test"):
        print(f"  {split_name}: {splits['category_counts'][split_name]}")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()

"""Download official DimABSA2026 English Subtask 2 data and evaluation script."""

import argparse
import json
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/DimABSA/DimABSA2026/main/"

FILES = [
    (
        "task-dataset/track_a/subtask_2/eng/eng_restaurant_train_alltasks.jsonl",
        "data/raw/eng_restaurant_train_alltasks.jsonl",
    ),
    (
        "task-dataset/track_a/subtask_2/eng/eng_restaurant_dev_task2.jsonl",
        "data/raw/eng_restaurant_dev_task2.jsonl",
    ),
    (
        "task-dataset/track_a/subtask_2/eng/eng_restaurant_test_task2.jsonl",
        "data/raw/eng_restaurant_test_task2.jsonl",
    ),
    (
        "task-dataset/track_a/subtask_2/eng/eng_laptop_train_alltasks.jsonl",
        "data/raw/eng_laptop_train_alltasks.jsonl",
    ),
    (
        "task-dataset/track_a/subtask_2/eng/eng_laptop_dev_task2.jsonl",
        "data/raw/eng_laptop_dev_task2.jsonl",
    ),
    (
        "task-dataset/track_a/subtask_2/eng/eng_laptop_test_task2.jsonl",
        "data/raw/eng_laptop_test_task2.jsonl",
    ),
    (
        "task-dataset/track_a/subtask_2/eng/README.md",
        "data/raw/README_eng_st2.md",
    ),
    (
        "evaluation_script/metrics_subtask_1_2_3.py",
        "data/official_eval/metrics_subtask_1_2_3.py",
    ),
    (
        "evaluation_script/sample%20data/subtask_2/eng/gold_eng_restaurant.jsonl",
        "data/official_eval/sample_gold_eng_restaurant.jsonl",
    ),
    (
        "evaluation_script/sample%20data/subtask_2/eng/pred_eng_restaurant.jsonl",
        "data/official_eval/sample_pred_eng_restaurant.jsonl",
    ),
]


def download_all(root: Path, force: bool = False) -> None:
    for rel_url, rel_dest in FILES:
        dest = root / rel_dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and not force:
            print(f"[SKIP] Exists: {rel_dest}")
            continue
        url = BASE_URL + rel_url
        req = urllib.request.Request(url, headers={"User-Agent": "CS221-DimABSA"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
        dest.write_bytes(content)
        print(f"[OK]   Downloaded {rel_dest} ({len(content):,} bytes)")


def verify_jsonl_labels(root: Path) -> None:
    print("\n=== Dataset Split & Gold Label Verification ===")
    for _, rel_dest in FILES[:6]:
        path = root / rel_dest
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        has_quad = sum(1 for r in rows if r.get("Quadruplet"))
        has_trip = sum(1 for r in rows if r.get("Triplet"))
        sample_key = "Quadruplet" if has_quad else "Triplet"
        total_items = sum(len(r.get(sample_key, [])) for r in rows)
        has_va = sum(
            1
            for r in rows
            for it in r.get(sample_key, [])
            if isinstance(it, dict) and "#" in str(it.get("VA", ""))
        )
        print(
            f"  {path.name:40s} | texts={len(rows):4d} | key={sample_key:10s} "
            f"| items={total_items:4d} | valid_VA={has_va:4d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    download_all(root, force=args.force)
    verify_jsonl_labels(root)


if __name__ == "__main__":
    main()

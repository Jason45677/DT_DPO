"""Merge preference-pair JSONL files from several generation runs into one dataset.

build_math_preference_data.py is run in separate parts (for example even and odd
problem indices, or resumed runs). This script combines their outputs:
pairs are keyed by source_index, the first occurrence wins (files are read in
the order given), and the result is sorted by source_index and written as a
JSON array that train_dpo.py can read directly.

Example:
  python merge_preference_data.py \
    data/bpo_math_preference_even.jsonl data/bpo_math_preference_odd.jsonl \
    --output data/bpo_math_preference_28k.json --max_pairs 28000
"""

import argparse
import json
from pathlib import Path

FIELDS = ("system_prompt", "prompt", "chosen", "rejected", "source_index")


def read_records(path: Path):
    text = path.read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="JSONL (or JSON array) files from generation runs.")
    ap.add_argument("--output", type=Path, required=True, help="Merged JSON array.")
    ap.add_argument("--max_pairs", type=int, default=0,
                    help="Keep only the first N pairs after sorting by source_index (0 = keep all).")
    args = ap.parse_args()

    merged = {}
    for path in args.inputs:
        records = read_records(path)
        added = duplicates = 0
        for i, rec in enumerate(records, start=1):
            missing = [k for k in FIELDS if k not in rec]
            if missing:
                raise ValueError(f"{path} record {i} is missing fields: {missing}")
            idx = int(rec["source_index"])
            if idx in merged:
                duplicates += 1
                continue
            merged[idx] = {k: rec[k] for k in FIELDS}
            added += 1
        print(f"{path}: {len(records)} records, {added} added, {duplicates} duplicate source_index skipped")

    pairs = [merged[i] for i in sorted(merged)]
    if args.max_pairs and len(pairs) > args.max_pairs:
        pairs = pairs[: args.max_pairs]
    elif args.max_pairs and len(pairs) < args.max_pairs:
        print(f"Warning: only {len(pairs)} pairs available (requested {args.max_pairs}).")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(pairs)} pairs to {args.output}")


if __name__ == "__main__":
    main()

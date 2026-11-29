"""Count normalized exact question matches between preference training data and MATH500.

Example:
  python check_math500_overlap.py ../training/data/bpo_math_preference_28k.json
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen


MATH500_URL = (
    "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
)
HEADER = re.compile(r"\A(?:The following is the math problem:\s*)?\[Math Problem\]\s*")
FOOTER = re.compile(
    r"\n\s*Let['’]s think step by step and output the final answer "
    r"within \\boxed\{\}\.\s*\Z"
)


def load_training_rows(path):
    data = path.read_text(encoding="utf-8-sig")
    if data.lstrip().startswith("["):
        return json.loads(data)
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def normalize(question):
    return " ".join(unicodedata.normalize("NFC", question).split())


def training_question(prompt):
    prompt = prompt.replace("\r\n", "\n").strip()
    return FOOTER.sub("", HEADER.sub("", prompt))


def index_training(rows):
    index = defaultdict(list)
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or not isinstance(row.get("prompt"), str):
            raise ValueError(f"Training record {row_number} needs a string prompt.")
        question = normalize(training_question(row["prompt"]))
        if not question:
            raise ValueError(f"Training record {row_number} has an empty question.")
        index[question].append(row_number)
    if not index:
        raise ValueError("The training file contains no questions.")
    return index


def load_math500(path):
    if path is None:
        with urlopen(MATH500_URL, timeout=45) as response:
            data = response.read().decode("utf-8-sig")
    else:
        data = path.read_text(encoding="utf-8-sig")

    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if len(rows) != 500:
        raise ValueError(f"Expected 500 MATH500 records, found {len(rows)}.")
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or not isinstance(row.get("problem"), str):
            raise ValueError(f"MATH500 record {row_number} needs a string problem.")
        if not normalize(row["problem"]):
            raise ValueError(f"MATH500 record {row_number} has an empty problem.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_file", type=Path, help="Full training JSON or JSONL")
    parser.add_argument("--math500", type=Path, help="Optional local MATH500 test.jsonl")
    parser.add_argument("--output", type=Path, default=Path("math500_overlaps.csv"))
    args = parser.parse_args()

    try:
        training_rows = load_training_rows(args.training_file)
        index = index_training(training_rows)
        eval_rows = load_math500(args.math500)
        matches = []
        for row_number, row in enumerate(eval_rows, start=1):
            training_ids = index.get(normalize(row["problem"]))
            if training_ids:
                matches.append(
                    (row_number, row.get("unique_id", ""), len(training_ids),
                     " ".join(map(str, training_ids)), row["problem"])
                )

        with args.output.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                ["math500_row", "math500_id", "training_pair_count",
                 "training_record_numbers", "math500_problem"]
            )
            writer.writerows(matches)
    except json.JSONDecodeError as error:
        parser.exit(1, f"Invalid or incomplete JSON: {error}\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(f"Training pairs: {len(training_rows):,}")
    print(f"Unique training questions: {len(index):,}")
    print(f"MATH500 exact matches: {len(matches)} / {len(eval_rows)} "
          f"({len(matches) / len(eval_rows):.2%})")
    print(f"Match details: {args.output}")


if __name__ == "__main__":
    main()

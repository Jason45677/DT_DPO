"""Build the BPO math preference dataset (Section 4.1.3.1).

Qwen2.5-Math-7B (base) samples solutions for problems from the
Open-Reasoner-Zero orz_math_57k_collection. Each solution receives reward 1 if
its \\boxed{} answer is symbolically equal to the ground truth and 0 otherwise.
Sampling for a problem stops as soon as both a correct and an incorrect
solution exist, or after --max_attempts samples. Problems whose samples all
share the same reward are skipped. For every remaining problem, the
highest-scoring solution is the chosen response and a randomly selected
lowest-scoring solution is the rejected response.

Output: JSONL with fields system_prompt, prompt, chosen, rejected, source_index.
The run can be interrupted and resumed; problems already present in the output
file are skipped. Problems are selected with an even stride over the
collection, so separate runs with --start_index 0 and 1 cover the even- and
odd-indexed problems; combine them with merge_preference_data.py.

Example:
  python build_math_preference_data.py \
    --dataset_path orz_math_57k_collection.json \
    --output_path data/bpo_math_preference.jsonl
"""

import argparse
import gc
import json
import os
import random
import re
import subprocess
import time

import torch
from datasets import load_dataset
from sympy import simplify, sympify
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
USER_TEMPLATE = (
    "The following is the math problem:\n[Math Problem]\n{}\n"
    "Let’s think step by step and output the final answer within \\boxed{{}}."
)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Math-7B")
    ap.add_argument("--dataset_path", default="orz_math_57k_collection.json",
                    help="Local copy of Open-Reasoner-Zero/orz_math_57k_collection.")
    ap.add_argument("--output_path", default="data/bpo_math_preference.jsonl")
    ap.add_argument("--max_samples", type=int, default=28000, help="Number of problems to sample from the collection.")
    ap.add_argument("--start_index", type=int, default=0, help="First problem index of the evenly strided selection.")
    ap.add_argument("--max_attempts", type=int, default=8, help="Maximum samples per problem.")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_tokens", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu_temp_limit", type=int, default=78,
                    help="Pause 1 s between rounds when any GPU reaches this temperature in C (0 disables).")
    return ap.parse_args()


def get_gpu_temps():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"]
        )
        return [int(t.strip()) for t in output.decode("utf-8").strip().split("\n")]
    except Exception as e:
        print(f"Failed to read GPU temperatures: {e}")
        return []


def extract_problem_and_answer(example):
    return {
        "question": example["0"]["value"],
        "answer": example["1"]["ground_truth"]["value"],
    }


def extract_boxed(text):
    match = re.search(r"\\?boxed\{([^{}]+)\}", text)
    return match.group(1).strip() if match else None


def normalize_expr(expr_str):
    try:
        return simplify(sympify(expr_str.replace(" ", ""), evaluate=True))
    except Exception:
        return None


def evaluate_response(response_text, ground_truth):
    """Return 1 if the boxed answer is symbolically equal to the ground truth, else 0."""
    try:
        extracted = extract_boxed(response_text)
        if not extracted:
            return 0
        expr1 = normalize_expr(extracted)
        expr2 = normalize_expr(ground_truth.strip())
        if expr1 is not None and expr2 is not None:
            return int(simplify(expr1 - expr2) == 0)
        return 0
    except Exception:
        return 0


def create_dpo_samples_batch(llm, tokenizer, sampling_params, samples, indices, args):
    boxless_count = skipped_count = total_generations = written_count = 0

    for i in tqdm(range(0, len(samples), args.batch_size), desc="Generating in batches"):
        batch_samples = samples[i:i + args.batch_size]
        batch_indices = indices[i:i + args.batch_size]

        prompts = []
        for sample in batch_samples:
            if sample.get("done", False):
                continue
            user_prompt = USER_TEMPLATE.format(sample["question"])
            sample["raw_user_prompt"] = user_prompt
            prompts.append(tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            ))
            sample["scored"] = []
            sample["done"] = False
            sample["tries"] = 0

        for _ in range(args.max_attempts):
            if all(sample.get("done", False) for sample in batch_samples):
                break

            try:
                outputs = llm.generate(prompts, sampling_params)
                total_generations += len(outputs)
            except Exception as e:
                print(f"Generation error at batch index {i}: {e}")
                continue

            for j, output in enumerate(outputs):
                if j >= len(batch_samples):
                    continue
                sample = batch_samples[j]
                if sample["done"]:
                    continue

                sample["tries"] += 1
                if not output.outputs:
                    print(f"[{batch_indices[j]}] Empty output")
                    continue

                response = output.outputs[0].text.strip()
                score = evaluate_response(response, sample["answer"])
                if extract_boxed(response) is None:
                    boxless_count += 1

                sample["scored"].append((response, score))
                scores = [s for _, s in sample["scored"]]
                if len(scores) >= 2 and len(set(scores)) >= 2:
                    sample["done"] = True
                elif sample["tries"] >= args.max_attempts:
                    sample["done"] = True

            temps = get_gpu_temps() if args.gpu_temp_limit > 0 else []
            if temps and any(t >= args.gpu_temp_limit for t in temps):
                print(f"High GPU temperature {temps}, pausing 1 s")
                time.sleep(1.0)
            else:
                time.sleep(0.2)

        for j, sample in enumerate(batch_samples):
            idx = batch_indices[j]
            scored = sample.get("scored", [])
            if len(scored) < 2 or len(set(s for _, s in scored)) < 2:
                skipped_count += 1
                continue

            scored.sort(key=lambda x: x[1], reverse=True)
            min_score = scored[-1][1]
            lowest = [r for r, s in scored if s == min_score]
            rejected = random.choice(lowest) if lowest else scored[-1][0]

            pair = {
                "system_prompt": SYSTEM_PROMPT,
                "prompt": sample["raw_user_prompt"],
                "chosen": scored[0][0],
                "rejected": rejected,
                "source_index": idx,
            }
            with open(args.output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
            written_count += 1

        torch.cuda.empty_cache()
        gc.collect()

    print("\nSummary")
    print(f"Total generations       : {total_generations}")
    print(f"Responses without boxed : {boxless_count}")
    print(f"Skipped (no reward gap) : {skipped_count}")
    print(f"Pairs written           : {written_count}")


def main():
    args = parse_args()
    random.seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        dtype="auto",
        tensor_parallel_size=torch.cuda.device_count(),
    )
    sampling_params = SamplingParams(
        temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens
    )

    raw_dataset = load_dataset("json", data_files={"train": args.dataset_path}, split="train")

    stride = max(1, len(raw_dataset) // args.max_samples)
    all_indices = list(range(args.start_index, len(raw_dataset), stride))[:args.max_samples]

    completed = set()
    if os.path.exists(args.output_path):
        with open(args.output_path, "r", encoding="utf-8") as f:
            for line in f:
                completed.add(json.loads(line)["source_index"])
    else:
        os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)

    remaining = [idx for idx in all_indices if idx not in completed]
    print(f"Completed: {len(completed)}, remaining: {len(remaining)}")

    samples = [extract_problem_and_answer(raw_dataset[i]) for i in remaining]
    create_dpo_samples_batch(llm, tokenizer, sampling_params, samples, remaining, args)
    print("Done.")


if __name__ == "__main__":
    main()

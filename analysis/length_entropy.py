"""Response length and generation entropy of math-evaluation outputs.

Uses the generations that LightEval saved during the accuracy evaluation
(eval_reasoning/run_math_eval.sh), so accuracy, length, truncation and entropy
all come from the same generations. Nothing is re-generated: each prompt plus
its generated tokens is fed back through the model once (teacher forcing), the
entropy of the full-vocabulary distribution is computed at every generated
position, averaged per question, and then summarized per benchmark.

Outputs:
  benchmark_entropy_length.tsv     per method and benchmark: entropy, length
                                   statistics, truncated / no-EOS counts
  per_question_entropy_length.tsv  per question values
and, when two methods are given, a paired comparison (mean difference with a
bootstrap 95% confidence interval).

Example:
  python length_entropy.py \
    --method DPO    ../eval_reasoning/outputs/bpo/details/<dpo_model>    <dpo_model> \
    --method DT-DPO ../eval_reasoning/outputs/bpo/details/<dt_dpo_model> <dt_dpo_model>
"""

import argparse
import ast
import csv
import sys
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TOKEN_COLUMNS = ("input_tokens",)
PROMPT_TEXT_COLUMNS = ("full_prompt",)
CONT_TOKEN_COLUMNS = ("cont_tokens", "generated_token_ids", "generated_tokens")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", nargs=3, action="append", required=True,
                    metavar=("NAME", "DETAILS_DIR", "CHECKPOINT"),
                    help="Method name, LightEval details directory of that model "
                         "(<output_dir>/details/<model>), and the evaluated checkpoint. Repeatable.")
    ap.add_argument("--max_new_tokens", type=int, default=2048, help="Generation limit used in evaluation.")
    ap.add_argument("--max_model_length", type=int, default=2048,
                    help="Prompt + generation limit used in evaluation (0 = none).")
    ap.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature for entropy.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=256, help="Positions per lm_head call (lower to save memory).")
    ap.add_argument("--n_bootstrap", type=int, default=10000)
    ap.add_argument("--output", default="benchmark_entropy_length.tsv")
    ap.add_argument("--per_question_output", default="per_question_entropy_length.tsv")
    return ap.parse_args()


def find_details(details_dir: Path):
    """Return the newest LightEval run directory and its details parquet files."""
    for run_dir in sorted(details_dir.glob("*/"), reverse=True):
        paths = sorted(run_dir.glob("details_*.parquet"))
        if paths:
            return run_dir, paths
    raise FileNotFoundError(f"No details_*.parquet found under {details_dir}")


def token_ids(value):
    """Convert a token column value (string, nested list or ndarray) to list[int]."""
    original = value
    if isinstance(value, str):
        value = ast.literal_eval(value)
    while True:
        if hasattr(value, "tolist"):
            value = value.tolist()
        if not isinstance(value, (list, tuple)):
            break
        if all(isinstance(t, Integral) and not isinstance(t, bool) for t in value):
            return list(value)
        if len(value) != 1:
            break
        value = value[0]
    raise ValueError(f"Cannot read single-sample token IDs: {repr(original)[:300]}")


def first_col(df, candidates):
    return next((c for c in candidates if c in df and df[c].notna().all()), None)


def load_examples(details_dir: Path, tokenizer):
    """Return {task: [(prompt_ids, cont_ids), ...]}."""
    run_dir, paths = find_details(details_dir)
    print(f"Evaluation outputs: {run_dir}", file=sys.stderr)

    examples = {}
    for path in paths:
        df = pd.read_parquet(path)
        task = path.name.split("|")[1]

        cont_col = first_col(df, CONT_TOKEN_COLUMNS)
        if cont_col is None:
            raise ValueError(f"{path.name} has no generated-token column: {df.columns.tolist()}")
        conts = df[cont_col].map(token_ids).tolist()

        prompt_col = first_col(df, PROMPT_TOKEN_COLUMNS)
        prompts = df[prompt_col].map(token_ids).tolist() if prompt_col else None
        if prompts is None or any(len(p) == 0 for p in prompts):
            text_col = first_col(df, PROMPT_TEXT_COLUMNS)
            if text_col is None:
                raise ValueError(f"{path.name} has no prompt column: {df.columns.tolist()}")
            print(f"[{task}] re-tokenizing prompts from {text_col}", file=sys.stderr)
            prompts = [
                tokenizer.encode(t if isinstance(t, str) else t[0], add_special_tokens=False)
                for t in df[text_col]
            ]

        examples[task] = list(zip(prompts, conts))
    return examples


@torch.inference_mode()
def mean_entropy(model, prompt_ids, cont_ids, device, temperature, chunk):
    """Mean entropy (nats) over the generated positions."""
    seq = torch.tensor([prompt_ids + cont_ids[:-1]], dtype=torch.long, device=device)
    p, g = len(prompt_ids), len(cont_ids)

    hidden = model.base_model(input_ids=seq, use_cache=False).last_hidden_state
    hidden = hidden[0, p - 1: p - 1 + g]
    lm_head = model.get_output_embeddings()

    total = 0.0
    for h in hidden.split(chunk, dim=0):
        logp = (lm_head(h).float() / temperature).log_softmax(dim=-1)
        total -= (logp.exp() * logp).sum().item()
    return total / g


def eos_ids(tokenizer, model):
    ids = set()
    for tid in (tokenizer.eos_token_id, model.generation_config.eos_token_id):
        if isinstance(tid, int):
            ids.add(tid)
        elif tid is not None:
            ids.update(tid)
    for tok in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid != tokenizer.unk_token_id:
            ids.add(tid)
    return ids


def summarize(method, task, recs):
    d = pd.DataFrame(recs)
    s = d.cont_len
    return {
        "Method": method,
        "Dataset": task,
        "N_questions": len(d),
        "Entropy_nats": round(d.entropy.mean(), 4),
        "Mean_tokens": round(s.mean(), 2),
        "Median_tokens": s.median(),
        "Q1": s.quantile(0.25),
        "Q3": s.quantile(0.75),
        "Max_tokens": s.max(),
        "Max_prompt_plus_gen": (d.prompt_len + s).max(),
        "N_truncated": int(d.truncated.sum()),
        "N_no_eos": int((~d.ends_with_eos).sum()),
    }


def paired_test(per_q, metric, baseline, target, n_bootstrap):
    """Per-question difference target - baseline: mean, bootstrap 95% CI, share of questions lower."""
    w = per_q.pivot_table(index=["Dataset", "idx"], columns="Method", values=metric)
    rng = np.random.default_rng(0)
    out = {}
    for task, g in list(w.groupby(level=0)) + [("ALL", w)]:
        diff = (g[target] - g[baseline]).to_numpy()
        boots = rng.choice(diff, (n_bootstrap, len(diff))).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[task] = f"{diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  lower in {(diff < 0).mean():.0%}"
    return pd.Series(out, name=f"{metric}: {target} - {baseline}")


def main():
    args = parse_args()
    max_model_length = args.max_model_length or None
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    rows, per_question = [], []
    for name, details_dir, checkpoint in args.method:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        examples = load_examples(Path(details_dir), tokenizer)
        model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=dtype).to(device).eval()

        eos = eos_ids(tokenizer, model)
        for task, items in examples.items():
            recs = []
            for idx, (prompt_ids, cont_ids) in enumerate(items):
                if len(cont_ids) == 0:
                    raise ValueError(f"{name}/{task} contains an empty generation")
                truncated = len(cont_ids) >= args.max_new_tokens or (
                    max_model_length is not None and len(prompt_ids) + len(cont_ids) >= max_model_length
                )
                recs.append({
                    "Method": name, "Dataset": task, "idx": idx,
                    "entropy": mean_entropy(model, prompt_ids, cont_ids, device, args.temperature, args.chunk),
                    "prompt_len": len(prompt_ids),
                    "cont_len": len(cont_ids),
                    "ends_with_eos": cont_ids[-1] in eos,
                    "truncated": truncated,
                })
            per_question.extend(recs)
            row = summarize(name, task, recs)
            rows.append(row)
            print("\t".join(map(str, row.values())), flush=True)

        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(args.output, sep="\t", index=False, quoting=csv.QUOTE_MINIMAL)
    per_q = pd.DataFrame(per_question)
    per_q.to_csv(args.per_question_output, sep="\t", index=False)

    if len(args.method) == 2:
        baseline, target = args.method[0][0], args.method[1][0]
        a = df[df.Method == baseline].set_index("Dataset")
        b = df[df.Method == target].set_index("Dataset")
        cmp = pd.DataFrame({
            "N": a.N_questions,
            "Entropy": a.Entropy_nats.map("{:.4f}".format) + " -> " + b.Entropy_nats.map("{:.4f}".format)
                       + " (" + (b.Entropy_nats - a.Entropy_nats).map("{:+.4f}".format) + ")",
            "Mean tokens": a.Mean_tokens.map("{:.2f}".format) + " -> " + b.Mean_tokens.map("{:.2f}".format)
                           + " (" + ((b.Mean_tokens / a.Mean_tokens - 1) * 100).map("{:+.1f}%".format) + ")",
            "Median": a.Median_tokens.astype(str) + " -> " + b.Median_tokens.astype(str),
            "Truncated": a.N_truncated.astype(str) + " -> " + b.N_truncated.astype(str),
            "No EOS": a.N_no_eos.astype(str) + " -> " + b.N_no_eos.astype(str),
        })
        print(f"\n{baseline} -> {target}\n" + cmp.to_string())

        per_q["cont_len"] = per_q.cont_len.astype(float)
        print("\nPaired per-question comparison (mean difference [bootstrap 95% CI])")
        print(paired_test(per_q, "entropy", baseline, target, args.n_bootstrap).to_string())
        print(paired_test(per_q, "cont_len", baseline, target, args.n_bootstrap).to_string())

    print(f"\nWrote {args.output} and {args.per_question_output} "
          f"(max_new_tokens={args.max_new_tokens}, max_model_length={max_model_length}, "
          f"temperature={args.temperature})")


if __name__ == "__main__":
    main()

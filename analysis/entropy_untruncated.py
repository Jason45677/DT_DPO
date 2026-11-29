"""Entropy comparison restricted to questions that neither method truncated.

Reads the per-question file written by length_entropy.py and reports
(1) mean entropy of truncated vs. untruncated generations per method, and
(2) the paired entropy difference (target - baseline) with a bootstrap 95%
confidence interval, using only questions untruncated under both methods.

Example:
  python entropy_untruncated.py per_question_entropy_length.tsv --baseline DPO --target DT-DPO
"""

import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("per_question_file", nargs="?", default="per_question_entropy_length.tsv")
    ap.add_argument("--baseline", default="DPO")
    ap.add_argument("--target", default="DT-DPO")
    ap.add_argument("--n_bootstrap", type=int, default=10000)
    args = ap.parse_args()

    d = pd.read_csv(args.per_question_file, sep="\t")

    print(d.groupby(["Method", "truncated"]).entropy.agg(["mean", "count"]).round(4))

    w = d.pivot_table(index=["Dataset", "idx"], columns="Method", values=["entropy", "truncated"])
    ok = (w["truncated"][args.baseline] == 0) & (w["truncated"][args.target] == 0)
    diff = (w["entropy"][args.target] - w["entropy"][args.baseline])[ok]

    rng = np.random.default_rng(0)
    print(f"\nEntropy {args.target} - {args.baseline} (questions untruncated under both)")
    for task, g in list(diff.groupby(level=0)) + [("ALL", diff)]:
        b = rng.choice(g.to_numpy(), (args.n_bootstrap, len(g))).mean(axis=1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        print(f"{task:15s} n={len(g):4d}  {g.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()

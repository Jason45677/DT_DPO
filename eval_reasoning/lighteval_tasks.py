# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Obtained via "Sober Reasoning" (https://github.com/bethgelab/sober-reasoning).
# Modified: added the BPO prompt (selectable with the MATH_PROMPT environment
# variable) and kept only the five benchmarks used in the paper.

"""Custom LightEval tasks: AIME2024, MATH500, AMC2023, Minerva Math and Olympiad Bench."""

import os

from lighteval.metrics.dynamic_metrics import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    multilingual_extractive_match_metric,
)
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc
from lighteval.utils.language import Language


# "Sober" prompt, adapted from
# - simple-evals: https://github.com/openai/simple-evals/blob/6e84f4e2aed6b60f6a0c7b8f06bbbf4bfde72e58/math_eval.py#L17
# - Llama 3: https://huggingface.co/datasets/meta-llama/Llama-3.2-1B-Instruct-evals
# Note that it is important to have the final answer in a box for math-verify to work correctly
SOBER_QUERY_TEMPLATE = """
Solve the following math problem efficiently and clearly.  The last line of your response should be of the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) where ANSWER is just the final number or expression that solves the problem. Think step by step before answering.

{Question}
""".strip()

# BPO prompt (Sun et al., 2025), Section 4.1.5.1 of the paper.
BPO_QUERY_TEMPLATE = """The following is the math problem:
[Math Problem]
{Question} Let’s think step by step and output the final answer within \\boxed{{}}.""".strip()

MATH_PROMPT = os.environ.get("MATH_PROMPT", "bpo").lower()
if MATH_PROMPT not in ("bpo", "sober"):
    raise ValueError("MATH_PROMPT must be 'bpo' or 'sober'.")
MATH_QUERY_TEMPLATE = BPO_QUERY_TEMPLATE if MATH_PROMPT == "bpo" else SOBER_QUERY_TEMPLATE

latex_gold_metric = multilingual_extractive_match_metric(
    language=Language.ENGLISH,
    fallback_mode="first_match",
    precision=5,
    gold_extraction_target=(LatexExtractionConfig(),),
    # Match boxed first before trying other regexes
    pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0)),
    aggregation_function=max,
)

expr_gold_metric = multilingual_extractive_match_metric(
    language=Language.ENGLISH,
    fallback_mode="first_match",
    precision=5,
    gold_extraction_target=(ExprExtractionConfig(),),
    # Match boxed first before trying other regexes
    pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0)),
    aggregation_function=max,
)


def _make_prompt_fn(question_key: str, answer_key: str):
    def prompt_fn(line, task_name: str = None):
        return Doc(
            task_name=task_name,
            query=MATH_QUERY_TEMPLATE.format(Question=line[question_key]),
            choices=[line[answer_key]],
            gold_index=0,
        )

    return prompt_fn


def _task(name, hf_repo, split, prompt_fn, metric):
    return LightevalTaskConfig(
        name=name,
        suite=["custom"],
        prompt_function=prompt_fn,
        hf_repo=hf_repo,
        hf_subset="default",
        hf_avail_splits=[split],
        evaluation_splits=[split],
        few_shots_split=None,
        few_shots_select=None,
        generation_size=32768,
        metric=[metric],
        version=1,
    )


aime24 = _task("aime24", "HuggingFaceH4/aime_2024", "train", _make_prompt_fn("problem", "answer"), expr_gold_metric)
math_500 = _task("math_500", "HuggingFaceH4/MATH-500", "test", _make_prompt_fn("problem", "solution"), latex_gold_metric)
amc23 = _task("amc23", "knoveleng/AMC-23", "train", _make_prompt_fn("problem", "answer"), expr_gold_metric)
minerva = _task("minerva", "knoveleng/Minerva-Math", "train", _make_prompt_fn("problem", "solution"), latex_gold_metric)
olympiadbench = _task(
    "olympiadbench", "knoveleng/OlympiadBench", "train", _make_prompt_fn("question", "answer"), latex_gold_metric
)

TASKS_TABLE = [aime24, math_500, amc23, minerva, olympiadbench]

if __name__ == "__main__":
    print([t.name for t in TASKS_TABLE])

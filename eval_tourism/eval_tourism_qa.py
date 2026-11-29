"""LLM-as-a-judge metric for the conversational style of Taitung tourism answers.

The judge prompt is in Traditional Chinese, the language of the evaluated responses.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path
from pydantic import BaseModel

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

from judge_vllm import CustomVLLMJudge


class ChatStyleResult(BaseModel):
    score: float
    reason: str


class TaitungChatStyleMetric(BaseMetric):
    def __init__(self, model, threshold: float = 0.7):
        self.model = model
        self.threshold = threshold
        self.score = None
        self.reason = None
        self.success = False

    def measure(self, test_case: LLMTestCase):
        raise NotImplementedError("Use the asynchronous a_measure().")

    async def a_measure(self, test_case: LLMTestCase):
        prompt = f"""
你是一個評估「臺東旅遊聊天助手」回答品質的評審。

評估重點：
1. 語氣是否自然口語，像在地人聊天
2. 是否有旅遊推薦或景色描述
3. 是否沒有教科書或報告語氣

高分回答通常：
自然、生動、有旅遊感。

低分回答通常：
像報告或教科書，例如「根據資料」「綜合來說」。

請給 0.0~1.0 分數。

只輸出 JSON：

{{
"score": 0.8,
"reason": "語氣自然且有旅遊感"
}}

=== 評估 ===
使用者問題: {test_case.input}
AI 回答: {test_case.actual_output}
"""

        res: ChatStyleResult = await self.model.a_generate(prompt, schema=ChatStyleResult)

        try:
            self.score = float(res.score)
        except Exception:
            self.score = 0.0
        self.reason = (res.reason or "").replace("\n", " ").replace("\r", " ").strip()
        self.success = self.score >= self.threshold

        return self.score

    def is_successful(self):
        return self.success

    @property
    def __name__(self):
        return "Taitung Chat Style Metric"


def load_test_cases(json_path: str) -> list[LLMTestCase]:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    test_cases: list[LLMTestCase] = []

    for item in data:
        inp = (item.get("input") or "").strip()
        out = (item.get("actual_output") or "").strip()

        if not inp or not out:
            continue

        test_cases.append(
            LLMTestCase(
                input=inp,
                actual_output=out,
            )
        )

    return test_cases


async def run_one_async(i: int, tc: LLMTestCase, custom_llm: CustomVLLMJudge, threshold: float) -> dict:
    metric = TaitungChatStyleMetric(model=custom_llm, threshold=threshold)

    try:
        await metric.a_measure(tc)
        return {
            "i": i,
            "input": tc.input,
            "actual_output": tc.actual_output,
            "score": metric.score,
            "passed": metric.is_successful(),
            "reason": metric.reason,
        }
    except Exception as e:
        return {
            "i": i,
            "input": tc.input,
            "actual_output": tc.actual_output,
            "score": None,
            "passed": False,
            "reason": f"ERROR: {repr(e)}",
        }


async def async_main(args):
    test_cases = load_test_cases(args.json)
    if args.limit and args.limit > 0:
        test_cases = test_cases[: args.limit]

    print(f"[loaded] test_cases={len(test_cases)} from {args.json}")

    custom_llm = CustomVLLMJudge()
    out_path = Path(args.out)

    passed = failed = errors = 0
    t0 = time.time()

    sem = asyncio.Semaphore(args.workers)

    async def bound_task(task_coro):
        async with sem:
            return await task_coro

    tasks = [run_one_async(i, tc, custom_llm, args.threshold) for i, tc in enumerate(test_cases)]
    bounded_tasks = [bound_task(t) for t in tasks]

    with out_path.open("w", encoding="utf-8") as f:
        done = 0
        for fut in asyncio.as_completed(bounded_tasks):
            row = await fut
            done += 1

            if isinstance(row.get("reason"), str) and row["reason"].startswith("ERROR:"):
                errors += 1
            else:
                ok = bool(row["passed"]) and (row["score"] is not None)
                passed += int(ok)
                failed += int(not ok)

            f.write(json.dumps(row, ensure_ascii=False) + "\n")

            score_str = "None" if row["score"] is None else f"{row['score']:.3f}"
            print(f"[{done}/{len(test_cases)}] score={score_str} pass={row['passed']}")

    dt = time.time() - t0

    print("\n================ SUMMARY ================")
    print(f"total        : {len(test_cases)}")
    print(f"passed       : {passed}")
    print(f"failed       : {failed}")
    print(f"errors       : {errors}")
    print(f"out          : {out_path.resolve()}")
    print(f"elapsed      : {dt / 60:.2f} min")
    print("========================================\n")

    summary = {
        "total": len(test_cases),
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "threshold": args.threshold,
        "elapsed_sec": round(dt, 3),
        "model": custom_llm.get_model_name(),
        "workers": args.workers,
        "input_json": args.json,
        "output_jsonl": str(out_path),
    }

    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary : {summary_path.resolve()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", required=True, help="JSON list of {input, actual_output} items.")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--out", default="tourism_qa_results.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="0=all")
    ap.add_argument("--workers", type=int, default=16, help="Number of concurrent requests.")
    args = ap.parse_args()

    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
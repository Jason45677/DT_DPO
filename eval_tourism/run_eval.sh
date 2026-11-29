#!/usr/bin/env bash
# Judge Traditional Chinese tourism answers with DeepEval (Section 4.2.7).
# Usage: bash run_eval.sh <responses.json> [output.jsonl] [workers]
#   <responses.json> is a JSON list of {"input": question, "actual_output": model answer}.
# Requires a judge server started with serve_judge.sh.
set -euo pipefail

INPUT="${1:?Usage: bash run_eval.sh <responses.json> [output.jsonl] [workers]}"
OUT="${2:-tourism_qa_results.jsonl}"
WORKERS="${3:-16}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"
export EVAL_MODEL_ID="${EVAL_MODEL_ID:-taide/Gemma-3-TAIDE-12b-Chat}"
export EVAL_MAX_TOKENS="${EVAL_MAX_TOKENS:-768}"
export EVAL_JSON_REPAIR_ROUNDS="${EVAL_JSON_REPAIR_ROUNDS:-2}"
export EVAL_BAD_JSON_DIR="${EVAL_BAD_JSON_DIR:-./bad_json}"
export VLLM_GUIDED_DECODING_BACKEND="${VLLM_GUIDED_DECODING_BACKEND:-lm-format-enforcer}"

INPUT="$(realpath "${INPUT}")"
OUT="$(realpath -m "${OUT}")"
cd "$(dirname "${BASH_SOURCE[0]}")"
python eval_tourism_qa.py --json "${INPUT}" --threshold 0.7 --out "${OUT}" --workers "${WORKERS}"

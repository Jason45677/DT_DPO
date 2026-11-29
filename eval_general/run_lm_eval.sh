#!/usr/bin/env bash
# General-capability evaluation with EleutherAI lm-evaluation-harness (vLLM backend).
# Usage: bash run_lm_eval.sh <model_id_or_path> [gpu_memory_utilization] [tasks]
# Example: CUDA_VISIBLE_DEVICES=0 bash run_lm_eval.sh meta-llama/Llama-3.2-3B-Instruct 0.3
set -euo pipefail

MODEL="${1:?Usage: bash run_lm_eval.sh <model_id_or_path> [gpu_memory_utilization] [tasks]}"
GPU_MEM="${2:-0.3}"
TASKS="${3:-mmlu_pro,ifeval,bbh,gsm8k,hendrycks_math,arc_challenge}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

lm_eval --model vllm \
  --model_args "pretrained=${MODEL},dtype=auto,gpu_memory_utilization=${GPU_MEM}" \
  --tasks "${TASKS}" \
  --batch_size auto \
  --output_path results

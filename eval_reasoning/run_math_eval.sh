#!/usr/bin/env bash
# Greedy evaluation on AIME2024, MATH500, AMC2023, Minerva Math and Olympiad Bench.
# Usage: bash run_math_eval.sh <model_id_or_path> [bpo|sober] [gpu_memory_utilization]
# Example: CUDA_VISIBLE_DEVICES=0 bash run_math_eval.sh Qwen/Qwen2.5-Math-7B bpo 0.3
set -euo pipefail

MODEL="${1:?Usage: bash run_math_eval.sh <model_id_or_path> [bpo|sober] [gpu_memory_utilization]}"
export MATH_PROMPT="${2:-bpo}"
GPU_MEM="${3:-0.3}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

python main.py \
  --model "${MODEL}" \
  --task "custom|aime24|0|0","custom|math_500|0|0","custom|amc23|0|0","custom|minerva|0|0","custom|olympiadbench|0|0" \
  --temperature 0 \
  --top_p 1 \
  --seed 0 \
  --output_dir "./outputs/${MATH_PROMPT}" \
  --max_new_tokens 2048 \
  --custom_tasks_directory lighteval_tasks.py \
  --use_chat_template \
  --gpu_memory_utilization "${GPU_MEM}" \
  --system_prompt "Please reason step by step, and put your final answer within \\boxed{}."

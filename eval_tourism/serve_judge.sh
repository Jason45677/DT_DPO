#!/usr/bin/env bash
# Serve the judge model (taide/Gemma-3-TAIDE-12b-Chat) through vLLM's OpenAI-compatible API.
# Usage: bash serve_judge.sh [gpu_memory_utilization]
set -euo pipefail

GPU_MEM="${1:-0.5}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

vllm serve taide/Gemma-3-TAIDE-12b-Chat \
  --dtype auto \
  --api-key "${VLLM_API_KEY:-EMPTY}" \
  --gpu-memory-utilization "${GPU_MEM}"

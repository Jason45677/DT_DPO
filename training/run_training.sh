#!/usr/bin/env bash
# Usage: bash run_training.sh <config.yaml> [DPO|DPOP|Cal-DPO|BPO|DT-DPO] [extra train_dpo.py arguments...]
# Example: CUDA_VISIBLE_DEVICES=0 bash run_training.sh configs/bpo_math/qwen2.5-math-7b.yaml DT-DPO
set -euo pipefail

CONFIG="${1:?Usage: bash run_training.sh <config.yaml> [DPO|DPOP|Cal-DPO|BPO|DT-DPO] [extra args...]}"
LOSS="${2:-DT-DPO}"
shift $(( $# >= 2 ? 2 : 1 ))
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

SETTING="$(basename "$(dirname "${CONFIG}")")"
MODEL="$(basename "${CONFIG}" .yaml)"
OUTPUT_DIR="${OUTPUT_DIR:-runs/${SETTING}-${MODEL}-${LOSS}-lora}"

python train_dpo.py --config "${CONFIG}" --loss_type "${LOSS}" --output_dir "${OUTPUT_DIR}" "$@"

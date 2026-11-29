#!/usr/bin/env bash
# DT-DPO ablations (Section 4.2.5, Tables 8-11), DPO+NLL (Table 1) and multi-seed runs (Section 4.2.6, Table 12).
# Usage: bash run_ablation.sh <variant> [config.yaml]
#   <variant>: chosen-penalty-only | rejected-penalty-only | relative-margin | two-sided-fixed-targets |
#              thresholds | dpo-nll | seeds | all
#   [config.yaml] defaults to configs/bpo_math/qwen2.5-math-7b.yaml
# Example: CUDA_VISIBLE_DEVICES=0 bash run_ablation.sh chosen-penalty-only
set -euo pipefail

VARIANT="${1:?Usage: bash run_ablation.sh <variant> [config.yaml]}"
CONFIG="${2:-configs/bpo_math/qwen2.5-math-7b.yaml}"
cd "$(dirname "${BASH_SOURCE[0]}")"

SETTING="$(basename "$(dirname "${CONFIG}")")"
MODEL="$(basename "${CONFIG}" .yaml)"
PREFIX="runs/ablation/${SETTING}-${MODEL}"

run() {
  local name="$1" loss="$2"; shift 2
  echo "=== ${name} ==="
  OUTPUT_DIR="${PREFIX}-${name}-lora" bash run_training.sh "${CONFIG}" "${loss}" "$@"
}

case "${VARIANT}" in
  chosen-penalty-only)     run bpo-chosen-penalty-only   DT-DPO --dt_penalty chosen ;;
  rejected-penalty-only)   run bpo-rejected-penalty-only DT-DPO --dt_penalty rejected ;;
  relative-margin)         run relative-margin-penalty   DT-DPO --dt_margin relative ;;
  two-sided-fixed-targets) run two-sided-fixed-targets   DT-DPO --dt_target_mode two-sided ;;
  thresholds)
    for t in "100 250" "166 250" "125 225" "125 300"; do
      read -r trw trl <<< "${t}"
      run "dt-dpo-t${trw}-${trl}" DT-DPO --dt_pos_target "${trw}" --dt_neg_target "${trl}"
    done
    ;;
  dpo-nll)                 run dpo-nll DPO --rpo_alpha 1.0 ;;
  seeds)
    for seed in 0 1; do
      run "dt-dpo-seed${seed}" DT-DPO --seed "${seed}"
      run "bpo-seed${seed}"    BPO    --seed "${seed}"
    done
    ;;
  all)
    for v in chosen-penalty-only rejected-penalty-only relative-margin two-sided-fixed-targets thresholds dpo-nll seeds; do
      bash "$0" "${v}" "${CONFIG}"
    done
    ;;
  *) echo "Unknown variant: ${VARIANT}" >&2; exit 1 ;;
esac

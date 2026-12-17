#!/bin/bash
# HAWK on Qwen2.5-VL-7B inside this lmms-eval checkout.
# prune_ratio is the fraction of visual tokens removed.
# Paper native-resolution settings: 0.6, 0.8, 0.9.
# The fixed-resolution 1008-token setting is --keep_ratio 0.198 (do not also pass prune_ratio).
set -euo pipefail

export PYTHONPATH="/root/HAWK/src:/root/Spherical_K-Means:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/.cache/huggingface}"

MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct}"
TASK="${TASK:-mme}"
PRUNE_RATIO="${PRUNE_RATIO:-0.8}"
LIMIT="${LIMIT:-}"
OUTPUT="${OUTPUT:-/root/autodl-tmp/lmms-eval/logs/hawk_qwen25vl}"

cd /root/Spherical_K-Means/lmms-eval

args=(
  python -m lmms_eval
  --model qwen2_5_vl
  --model_args "pretrained=${MODEL_PATH},max_pixels=12845056,min_pixels=1003520,device_map=cuda"
  --plug_in_model hawk
  --prune_ratio "${PRUNE_RATIO}"
  --tasks "${TASK}"
  --batch_size 1
  --log_samples
  --log_samples_suffix "hawk_p${PRUNE_RATIO}"
  --output_path "${OUTPUT}"
)
if [[ -n "${LIMIT}" ]]; then
  args+=(--limit "${LIMIT}")
fi

"${args[@]}"

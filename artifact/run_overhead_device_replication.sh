#!/usr/bin/env bash
set -euo pipefail

artifact_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$artifact_dir"
export PYTHONPATH="$artifact_dir/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON_BIN:-python3}"
if [[ -x "$artifact_dir/.venv/bin/python" ]]; then
  python_bin="$artifact_dir/.venv/bin/python"
fi

preflight_dir="results/server-v2-overhead-device-preflight-20260904"
if [[ -e "$preflight_dir" ]]; then
  echo "Refusing to overwrite $preflight_dir" >&2
  exit 1
fi
mkdir "$preflight_dir"
date --iso-8601=seconds > "$preflight_dir/started_at.txt"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total \
  --format=csv,noheader > "$preflight_dir/gpu_state.csv"
nvidia-smi --query-compute-apps=pid,used_memory \
  --format=csv,noheader > "$preflight_dir/compute_process_state.csv" || true
sha256sum benchmark_overhead.py benchmark_overhead_device.py \
  verify_overhead.py verify_overhead_device.py src/neuralops/core.py \
  configs/server_v2_cifar10.yaml configs/server_v2_cifar100.yaml \
  results/server-v2-cifar10-20260904/source_model.pt \
  results/server-v2-cifar100-20260904/source_model.pt \
  > "$preflight_dir/input_sha256.txt"

run_one() {
  local dataset="$1"
  local config="$2"
  local checkpoint="$3"
  local result="$4"
  if [[ -e "$result" ]]; then
    echo "Refusing to overwrite $result" >&2
    exit 1
  fi
  "$python_bin" benchmark_overhead_device.py \
    --config "$config" \
    --checkpoint "$checkpoint" \
    --output "$result" \
    --repeats 8 \
    > "$preflight_dir/${dataset}-benchmark.stdout.json"
  "$python_bin" verify_overhead_device.py \
    --config "$config" \
    --checkpoint "$checkpoint" \
    --result "$result" \
    > "$preflight_dir/${dataset}-integrity-verification.json"
  if "$python_bin" verify_overhead_device.py \
    --config "$config" \
    --checkpoint "$checkpoint" \
    --result "$result" \
    --require-scientific-gate \
    > "$preflight_dir/${dataset}-scientific-gate.json"; then
    echo pass > "$preflight_dir/${dataset}-scientific-gate-status.txt"
  else
    echo fail > "$preflight_dir/${dataset}-scientific-gate-status.txt"
  fi
}

run_one \
  cifar10 \
  configs/server_v2_cifar10.yaml \
  results/server-v2-cifar10-20260904/source_model.pt \
  results/server-v2-cifar10-overhead-device-v1

run_one \
  cifar100 \
  configs/server_v2_cifar100.yaml \
  results/server-v2-cifar100-20260904/source_model.pt \
  results/server-v2-cifar100-overhead-device-v1

date --iso-8601=seconds > "$preflight_dir/completed_at.txt"

#!/usr/bin/env bash
set -euo pipefail

artifact_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$artifact_dir"
export PYTHONPATH="$artifact_dir/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON_BIN:-python3}"
if [[ -x "$artifact_dir/.venv/bin/python" ]]; then
  python_bin="$artifact_dir/.venv/bin/python"
fi

fresh_result="results/server-v2-cifar10-lag-repair-fresh-20260904"
fresh_analysis="results/server-v2-cifar10-lag-repair-fresh-analysis-v1"

"$python_bin" -m neuralops.cli verify \
  --result results/server-v2-cifar10-repair-fresh-20260904

if [[ -e "$fresh_result" || -e "$fresh_analysis" ]]; then
  echo "Refusing to overwrite a registered R1d directory." >&2
  exit 2
fi

"$python_bin" -m neuralops.cli run \
  --config configs/server_v2_cifar10_lag_repair_fresh.yaml \
  --output "$fresh_result"

"$python_bin" -m neuralops.cli verify --result "$fresh_result"

"$python_bin" analyze_lag_repair.py \
  --config configs/server_v2_cifar10_lag_repair_fresh.yaml \
  --development-traces "$fresh_result/all_traces.csv" \
  --evaluation-traces "$fresh_result/all_traces.csv" \
  --evaluation-seeds 35-44 \
  --evidence-status fresh-replication \
  --output "$fresh_analysis"

"$python_bin" verify_lag_repair.py \
  --config configs/server_v2_cifar10_lag_repair_fresh.yaml \
  --result "$fresh_result" \
  --analysis "$fresh_analysis" \
  --require-scientific-gates

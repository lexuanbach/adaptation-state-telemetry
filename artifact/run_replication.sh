#!/usr/bin/env bash
set -euo pipefail

cifar10_output="${1:-results/server-v2-cifar10-20260904}"
cifar100_output="${2:-results/server-v2-cifar100-20260904}"

for output_dir in "$cifar10_output" "$cifar100_output"; do
  if [[ -e "$output_dir" ]]; then
    echo "Refusing to overwrite registered output: $output_dir" >&2
    exit 2
  fi
done

PYTHONPATH=src python3 -m neuralops.cli run \
  --config configs/server_v2_cifar10.yaml \
  --output "$cifar10_output"

PYTHONPATH=src python3 -m neuralops.cli run \
  --config configs/server_v2_cifar100.yaml \
  --output "$cifar100_output"

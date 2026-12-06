#!/usr/bin/env bash
set -euo pipefail

output_dir="${1:-results/server}"
if [[ -e "$output_dir" ]]; then
  echo "Refusing to overwrite existing output: $output_dir" >&2
  exit 2
fi

PYTHONPATH=src python3 -m neuralops.cli run \
  --config configs/server.yaml \
  --output "$output_dir"

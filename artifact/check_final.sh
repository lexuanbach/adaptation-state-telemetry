#!/usr/bin/env bash
set -euo pipefail

artifact_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$artifact_dir"

export PYTHONPATH="$artifact_dir/src${PYTHONPATH:+:$PYTHONPATH}"

shasum -a 256 -c SOURCE_MANIFEST.sha256
pytest -q
python3 -m neuralops.cli verify --result results/server-v2-cifar10-20260904
python3 -m neuralops.cli verify --result results/server-v2-cifar100-20260904
python3 verify_replication.py results/server-v2-replication-analysis-v1
python3 verify_fable_response.py \
  --sensitivity results/fable-response-analysis-v1 \
  --endogenous results/fable-endogenous-cifar10-v1
python3 - <<'PY'
import json
from pathlib import Path

clean = json.loads(Path("results/clean-accept-analysis-v2/summary.json").read_text())
endogenous = json.loads(Path("results/endogenous-bn-control-cifar10-gx10-v1/summary.json").read_text())
diagnostics = json.loads(Path("results/review-closure-analysis-v1/summary.json").read_text())
assert clean["status"] == "complete" and clean["bootstrap_draws"] == 2000
assert endogenous["status"] == "complete" and endogenous["runs"] == 100 and endogenous["rows"] == 12000
assert diagnostics["status"] == "complete" and diagnostics["seed"] == 20260905
print("Capacity-matched analysis, endpoint diagnostics, and BN-only endogenous control verified.")
PY
python3 verify_overhead.py \
  --config configs/server_v2_cifar10.yaml \
  --checkpoint results/server-v2-cifar10-20260904/source_model.pt \
  --result results/server-v2-cifar10-overhead-v2
python3 verify_overhead.py \
  --config configs/server_v2_cifar100.yaml \
  --checkpoint results/server-v2-cifar100-20260904/source_model.pt \
  --result results/server-v2-cifar100-overhead-v2
python3 verify_repair.py \
  --config configs/server_v2_cifar10_repair_fresh.yaml \
  --result results/server-v2-cifar10-repair-fresh-20260904 \
  --analysis results/server-v2-cifar10-repair-fresh-analysis-v1 \
  --evidence-status fresh-replication
python3 verify_lag_repair.py \
  --config configs/server_v2_cifar10_lag_repair_fresh.yaml \
  --result results/server-v2-cifar10-lag-repair-fresh-20260904 \
  --analysis results/server-v2-cifar10-lag-repair-fresh-analysis-v1 \
  --require-scientific-gates
python3 verify_overhead_device.py \
  --config configs/server_v2_cifar10.yaml \
  --checkpoint results/server-v2-cifar10-20260904/source_model.pt \
  --result results/server-v2-cifar10-overhead-device-v1
python3 verify_overhead_device.py \
  --config configs/server_v2_cifar100.yaml \
  --checkpoint results/server-v2-cifar100-20260904/source_model.pt \
  --result results/server-v2-cifar100-overhead-device-v1
python3 - <<'PY'
import json
from pathlib import Path

for dataset in ("cifar10", "cifar100"):
    path = Path(f"results/server-v2-{dataset}-overhead-device-v1/summary.json")
    if json.loads(path.read_text())["scientific_gate"]["pass"]:
        raise SystemExit(f"unexpected scientific disposition in {path}")
print("Registered R2b negative dispositions confirmed on both datasets.")
PY
python3 analyze_cost_30x.py \
  --result results/clean-cost-cifar10-gx10-v1 \
  --result results/clean-cost-cifar100-gx10-v1 \
  --output results/clean-cost-analysis-check
python3 - <<'PY'
import json
import shutil
from pathlib import Path

path = Path("results/clean-cost-analysis-check/summary.json")
summary = json.loads(path.read_text())
assert summary["status"] == "complete" and summary["bootstrap_draws"] == 10000
for dataset in ("cifar10", "cifar100"):
    run = json.loads(Path(f"results/clean-cost-{dataset}-gx10-v1/summary.json").read_text())
    assert run["repeats"] == 30 and run["device"] == "cuda"
shutil.rmtree(path.parent)
print("Thirty-repeat paired cost packages verified.")
PY

cd ../manuscript/04_draft
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
if rg -n "undefined references|undefined citations|Citation.*undefined|There were undefined references" main.log; then
  echo "LaTeX reference verification failed" >&2
  exit 1
fi

echo "Final artifact, evidence, repair, and manuscript checks passed."

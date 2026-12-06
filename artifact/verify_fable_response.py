#!/usr/bin/env python3
"""Read-only integrity checks for the post-review analyses and stress run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def canonical(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_sensitivity(path: Path) -> list[str]:
    failures = []
    required = ["analysis_source.json", "executed_analysis.py", "sensitivity_summary.csv", "per_seed_timing.csv", "dynamics_summary.csv", "tent_sharpness_similarity.csv"]
    failures += [f"missing sensitivity output: {name}" for name in required if not (path / name).is_file()]
    if failures:
        return failures
    source = json.loads((path / "analysis_source.json").read_text())
    if source.get("status") != "complete": failures.append("sensitivity status is not complete")
    if source.get("executed_analysis_sha256") != digest(path / "executed_analysis.py"): failures.append("sensitivity script digest mismatch")
    for item in source.get("sources", []):
        study = Path(item["study"])
        for name, key in [("all_traces.csv", "traces_sha256"), ("detector_predictions.csv", "predictions_sha256")]:
            if not (study / name).is_file(): failures.append(f"missing sensitivity source: {study / name}")
            elif digest(study / name) != item[key]: failures.append(f"sensitivity source digest mismatch: {study / name}")
    summary = pd.read_csv(path / "sensitivity_summary.csv")
    if set(summary.dataset) != {"cifar10", "cifar100"}: failures.append("sensitivity datasets incomplete")
    if not {"registered-anchor-24", "position-matched"}.issubset(set(summary.window_scheme)): failures.append("sensitivity window schemes incomplete")
    return failures


def verify_endogenous(path: Path) -> list[str]:
    failures = []
    required = ["summary.json", "resolved_config.yaml", "executed_runner.py", "all_traces.csv", "run_ledger.csv", "detector_metrics.csv"]
    failures += [f"missing endogenous output: {name}" for name in required if not (path / name).is_file()]
    if failures:
        return failures
    summary = json.loads((path / "summary.json").read_text())
    config = yaml.safe_load((path / "resolved_config.yaml").read_text())
    traces = pd.read_csv(path / "all_traces.csv")
    ledger = pd.read_csv(path / "run_ledger.csv")
    if summary.get("status") != "complete": failures.append("endogenous status is not complete")
    if summary.get("config_hash") != canonical(config): failures.append("endogenous config hash mismatch")
    if summary.get("trace_sha256") != digest(path / "all_traces.csv"): failures.append("endogenous trace hash mismatch")
    if summary.get("executed_runner_sha256") != digest(path / "executed_runner.py"): failures.append("endogenous runner hash mismatch")
    expected_runs = len(config["seeds"]) * len(config["methods"]) * len(config["scenarios"])
    if len(ledger) != expected_runs or traces.run_id.nunique() != expected_runs: failures.append("endogenous run count mismatch")
    if len(traces) != expected_runs * int(config["stream_batches"]): failures.append("endogenous row count mismatch")
    if traces.isna().any().any(): failures.append("endogenous trace contains missing values")
    if int(traces.groupby("run_id").incident.max().sum()) != int(summary.get("incident_streams", -1)): failures.append("endogenous incident count mismatch")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--endogenous", type=Path, required=True)
    args = parser.parse_args()
    failures = verify_sensitivity(args.sensitivity) + verify_endogenous(args.endogenous)
    result = {"status": "pass" if not failures else "fail", "failures": failures}
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if not failures else 1)


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""Read-only integrity and scientific-gate verifier for fresh R1d evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from neuralops.core import canonical_hash, file_sha256, verify_result


REGISTERED_WRAPPER_SHA256 = "d7fc9d470e12158eb42157e6cd709ae96fd70bd770b5300b8eb1b870b963846e"
REGISTERED_BASE_ANALYSIS_SHA256 = "52e83c88287a2a6808364fcb71a81e8f5cb2075338e8d7ec2b03ea2ea966c765"
REGISTERED_REPAIR_MODULE_SHA256 = "a43a834965863fd0eae7e79b19deb603f52023cac6154b8773f1c100f6fbb9de"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--require-scientific-gates", action="store_true")
    args = parser.parse_args()

    failures: list[str] = []
    registered_result = verify_result(args.result)
    if registered_result["status"] != "pass":
        failures.extend(f"registered result: {item}" for item in registered_result["failures"])
    required = [
        "analysis_source.json",
        "repair_specification.json",
        "repair_primary_summary.json",
        "repair_scenario_transfer.csv",
        "repair_event_scores.csv",
        "repair_overall_event_scores.csv",
        "repair_overall_metrics.csv",
        "repair_overall_deltas.csv",
        "executed_repair_analysis.py",
        "executed_repair_module.py",
        "executed_lag_analysis.py",
        "EVIDENCE_STATUS",
    ]
    failures.extend(
        f"missing analysis output: {name}"
        for name in required
        if not (args.analysis / name).is_file()
    )
    if failures:
        print(json.dumps({"status": "fail", "failures": failures}, indent=2))
        raise SystemExit(1)

    config = yaml.safe_load(args.config.read_text())
    source = json.loads((args.analysis / "analysis_source.json").read_text())
    specification = json.loads((args.analysis / "repair_specification.json").read_text())
    primary = json.loads((args.analysis / "repair_primary_summary.json").read_text())
    checks = {
        "config file": (source.get("config_sha256"), file_sha256(args.config)),
        "canonical config": (source.get("canonical_config_hash"), canonical_hash(config)),
        "evaluation traces": (
            source.get("evaluation_trace_sha256"),
            file_sha256(args.result / "all_traces.csv"),
        ),
        "executed lag wrapper": (
            source.get("executed_lag_analysis_sha256"),
            file_sha256(args.analysis / "executed_lag_analysis.py"),
        ),
        "executed base analysis": (
            source.get("executed_base_analysis_sha256"),
            file_sha256(args.analysis / "executed_repair_analysis.py"),
        ),
        "executed repair module": (
            source.get("executed_repair_module_sha256"),
            file_sha256(args.analysis / "executed_repair_module.py"),
        ),
    }
    for label, (recorded, observed) in checks.items():
        if recorded != observed:
            failures.append(f"{label} digest mismatch")
    registered = {
        "lag wrapper": (source.get("executed_lag_analysis_sha256"), REGISTERED_WRAPPER_SHA256),
        "base analysis": (source.get("executed_base_analysis_sha256"), REGISTERED_BASE_ANALYSIS_SHA256),
        "repair module": (source.get("executed_repair_module_sha256"), REGISTERED_REPAIR_MODULE_SHA256),
    }
    for label, (observed, expected) in registered.items():
        if observed != expected:
            failures.append(f"{label} differs from registration")
    if source.get("evidence_status") != "fresh-replication":
        failures.append("evidence status is not fresh-replication")
    if source.get("repair_variant") != "R1d-lag-aware-causal-corroboration":
        failures.append("repair variant mismatch")
    if specification.get("external_history_observations") != 6:
        failures.append("external history differs from registration")
    if specification.get("causal_consecutive_observations") != 2:
        failures.append("persistence differs from registration")
    if specification.get("outcome_tuned_hyperparameters") != 0:
        failures.append("repair reports outcome-tuned hyperparameters")
    if args.require_scientific_gates and not primary.get("all_primary_gates_pass", False):
        failures.append("registered scientific R1d gates did not all pass")

    report = {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "registered_result": registered_result,
        "all_primary_gates_pass": bool(primary.get("all_primary_gates_pass", False)),
    }
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

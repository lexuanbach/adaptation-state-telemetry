#!/usr/bin/env python3
"""Read-only integrity verification for a fresh benign-tail repair analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from neuralops.core import canonical_hash, file_sha256, verify_result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument(
        "--evidence-status",
        choices=["retrospective-diagnostic", "fresh-replication"],
        required=True,
    )
    parser.add_argument("--require-scientific-gates", action="store_true")
    args = parser.parse_args()

    failures: list[str] = []
    result_report = verify_result(args.result)
    if result_report["status"] != "pass":
        failures.extend(f"registered result: {item}" for item in result_report["failures"])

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
        "EVIDENCE_STATUS",
    ]
    for name in required:
        if not (args.analysis / name).is_file():
            failures.append(f"missing analysis output: {name}")
    if failures:
        print(json.dumps({"status": "fail", "failures": failures}, indent=2))
        raise SystemExit(1)

    with args.config.open() as handle:
        config = yaml.safe_load(handle)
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
        "executed analysis": (
            source.get("executed_analysis_sha256"),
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
    if source.get("evidence_status") != args.evidence_status:
        failures.append("analysis-source evidence status mismatch")
    if specification.get("evidence_status") != args.evidence_status:
        failures.append("repair-specification evidence status mismatch")
    if specification.get("causal_consecutive_observations") != 2:
        failures.append("repair persistence differs from registration")
    if specification.get("outcome_tuned_hyperparameters") != 0:
        failures.append("repair unexpectedly reports outcome-tuned hyperparameters")
    if args.require_scientific_gates and not primary.get("all_primary_gates_pass", False):
        failures.append("registered scientific repair gates did not all pass")

    report = {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "registered_result": result_report,
        "evidence_status": args.evidence_status,
        "all_primary_gates_pass": bool(primary.get("all_primary_gates_pass", False)),
        "analysis_source": source,
    }
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

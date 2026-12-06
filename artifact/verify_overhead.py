#!/usr/bin/env python3
"""Verify a registered paired telemetry-overhead result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from neuralops.core import canonical_hash, file_sha256


REGISTERED_BENCHMARK_SHA256 = "6100bd62bed3e156d41955ddde87e0fce1700fc817e8dc80970e2a8735391c27"
REGISTERED_CORE_SHA256 = "b99b27ee94da7d117f656619e61f0d6b2c68ee378c6c874f782f416a738ab8ac"


def close(left: float, right: float, tolerance: float = 1e-9) -> bool:
    return abs(float(left) - float(right)) <= tolerance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--require-scientific-gate", action="store_true")
    args = parser.parse_args()
    failures: list[str] = []
    required = ["overhead_repeats.csv", "summary.json", "provenance.json", "executed_benchmark.py"]
    for name in required:
        if not (args.result / name).is_file():
            failures.append(f"missing output: {name}")
    if failures:
        print(json.dumps({"status": "fail", "failures": failures}, indent=2))
        raise SystemExit(1)

    frame = pd.read_csv(args.result / "overhead_repeats.csv")
    summary = json.loads((args.result / "summary.json").read_text())
    provenance = json.loads((args.result / "provenance.json").read_text())
    config = yaml.safe_load(args.config.read_text())
    if len(frame) != int(summary.get("repeats", -1)) or len(frame) != 8:
        failures.append("registered repeat count is not eight")
    if sorted(frame.repeat.tolist()) != list(range(8)):
        failures.append("repeat identifiers are incomplete")
    required_columns = {
        "paired_external_overhead_percent",
        "paired_sampled10_overhead_percent",
        "paired_overhead_percent",
        "sampled10_peak_memory_delta_bytes",
        "peak_memory_delta_bytes",
    }
    if not required_columns.issubset(frame.columns):
        failures.append("missing registered measurement columns")
    checks = {
        "config file": (provenance.get("config_file_sha256"), file_sha256(args.config)),
        "canonical config": (provenance.get("canonical_config_hash"), canonical_hash(config)),
        "checkpoint": (provenance.get("checkpoint_sha256"), file_sha256(args.checkpoint)),
        "executed benchmark": (
            provenance.get("executed_benchmark_sha256"),
            file_sha256(args.result / "executed_benchmark.py"),
        ),
    }
    for label, (recorded, observed) in checks.items():
        if recorded != observed:
            failures.append(f"{label} digest mismatch")
    if provenance.get("benchmark_script_sha256") != REGISTERED_BENCHMARK_SHA256:
        failures.append("benchmark script differs from registration")
    if provenance.get("executed_benchmark_sha256") != REGISTERED_BENCHMARK_SHA256:
        failures.append("executed benchmark differs from registration")
    if provenance.get("core_sha256") != REGISTERED_CORE_SHA256:
        failures.append("benchmark core differs from frozen v2 core")
    if required_columns.issubset(frame.columns):
        recomputed = {
            "median_external_overhead_percent": frame.paired_external_overhead_percent.median(),
            "median_sampled10_overhead_percent": frame.paired_sampled10_overhead_percent.median(),
            "median_overhead_percent": frame.paired_overhead_percent.median(),
        }
        for name, value in recomputed.items():
            if not close(summary.get(name, float("nan")), value):
                failures.append(f"summary mismatch: {name}")
        low, high = frame.paired_sampled10_overhead_percent.quantile([0.025, 0.975])
        recorded = summary.get("sampled10_overhead_ci_percent", [float("nan"), float("nan")])
        if len(recorded) != 2 or not close(recorded[0], low) or not close(recorded[1], high):
            failures.append("summary mismatch: sampled10 empirical interval")
        gate = summary.get("scientific_gate", {})
        expected_gate = bool(recomputed["median_sampled10_overhead_percent"] <= 5 and high <= 10)
        if bool(gate.get("pass", False)) != expected_gate:
            failures.append("scientific gate does not match measurements")
        if args.require_scientific_gate and not expected_gate:
            failures.append("registered scientific overhead gate failed")
    report = {"status": "pass" if not failures else "fail", "failures": failures}
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Verify R2b device-resident overhead evidence and its frozen wrapper."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from neuralops.core import file_sha256


REGISTERED_DEVICE_BENCHMARK_SHA256 = "cfc4a81e3d1ee321fe953e76af8d36a8ae6fb4596b91b2abdb4dd2f8009f3b85"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--require-scientific-gate", action="store_true")
    args = parser.parse_args()

    failures: list[str] = []
    base_command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "verify_overhead.py"),
        "--config", str(args.config),
        "--checkpoint", str(args.checkpoint),
        "--result", str(args.result),
    ]
    if args.require_scientific_gate:
        base_command.append("--require-scientific-gate")
    environment = os.environ.copy()
    source = str(Path(__file__).resolve().parent / "src")
    environment["PYTHONPATH"] = source + (
        os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    base = subprocess.run(
        base_command,
        text=True,
        capture_output=True,
        check=False,
        env=environment,
    )
    if base.returncode:
        failures.append("base overhead integrity/scientific verifier failed")

    required = ["executed_device_benchmark.py", "provenance.json", "summary.json"]
    failures.extend(
        f"missing R2b output: {name}"
        for name in required
        if not (args.result / name).is_file()
    )
    if not failures or all((args.result / name).is_file() for name in required):
        provenance = json.loads((args.result / "provenance.json").read_text())
        summary = json.loads((args.result / "summary.json").read_text())
        observed = file_sha256(args.result / "executed_device_benchmark.py")
        if provenance.get("executed_device_benchmark_sha256") != observed:
            failures.append("device benchmark provenance digest mismatch")
        if observed != REGISTERED_DEVICE_BENCHMARK_SHA256:
            failures.append("device benchmark differs from registration")
        if provenance.get("overhead_repair_variant") != "R2b-device-resident-telemetry":
            failures.append("overhead repair variant mismatch")
        if summary.get("execution_architecture") != "device-resident telemetry and scalar detector score":
            failures.append("execution architecture mismatch")
        if summary.get("request_path_host_transfers") != 0:
            failures.append("request path unexpectedly reports host transfers")

    report = {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "base_verifier_stdout": base.stdout.strip(),
    }
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

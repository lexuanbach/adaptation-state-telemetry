#!/usr/bin/env python3
"""Verify every authoritative NeuralOps v2 result without modifying it."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def command(label: str, arguments: list[str], required_paths: list[Path], allow_pending: bool) -> dict:
    missing = [str(path.relative_to(ROOT)) for path in required_paths if not path.exists()]
    if missing and allow_pending:
        return {"label": label, "status": "pending", "missing": missing}
    if missing:
        return {"label": label, "status": "fail", "missing": missing}
    environment = os.environ.copy()
    source_path = str(ROOT / "src")
    environment["PYTHONPATH"] = source_path + (
        os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    result = subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    return {
        "label": label,
        "status": "pass" if result.returncode == 0 else "fail",
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def expected_gate(label: str, summary: Path, expected: bool, allow_pending: bool) -> dict:
    if not summary.exists() and allow_pending:
        return {"label": label, "status": "pending", "missing": [str(summary.relative_to(ROOT))]}
    if not summary.exists():
        return {"label": label, "status": "fail", "missing": [str(summary.relative_to(ROOT))]}
    observed = bool(json.loads(summary.read_text())["scientific_gate"]["pass"])
    return {
        "label": label,
        "status": "pass" if observed is expected else "fail",
        "expected_scientific_gate": expected,
        "observed_scientific_gate": observed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="report not-yet-created registered outputs as pending instead of failing",
    )
    args = parser.parse_args()
    checks = [
        command(
            "cifar10-original",
            ["-m", "neuralops.cli", "verify", "--result", "results/server-v2-cifar10-20260904"],
            [ROOT / "results/server-v2-cifar10-20260904"],
            args.allow_pending,
        ),
        command(
            "cifar100-original",
            ["-m", "neuralops.cli", "verify", "--result", "results/server-v2-cifar100-20260904"],
            [ROOT / "results/server-v2-cifar100-20260904"],
            args.allow_pending,
        ),
        command(
            "cross-dataset-analysis",
            ["verify_replication.py", "results/server-v2-replication-analysis-v1"],
            [ROOT / "results/server-v2-replication-analysis-v1"],
            args.allow_pending,
        ),
        command(
            "fable-response-analysis-and-endogenous-stress",
            [
                "verify_fable_response.py",
                "--sensitivity", "results/fable-response-analysis-v1",
                "--endogenous", "results/fable-endogenous-cifar10-v1",
            ],
            [
                ROOT / "results/fable-response-analysis-v1",
                ROOT / "results/fable-endogenous-cifar10-v1",
            ],
            args.allow_pending,
        ),
        command(
            "cifar10-overhead-host-negative",
            [
                "verify_overhead.py",
                "--config", "configs/server_v2_cifar10.yaml",
                "--checkpoint", "results/server-v2-cifar10-20260904/source_model.pt",
                "--result", "results/server-v2-cifar10-overhead-v2",
            ],
            [ROOT / "results/server-v2-cifar10-overhead-v2"],
            args.allow_pending,
        ),
        command(
            "cifar100-overhead-host-negative",
            [
                "verify_overhead.py",
                "--config", "configs/server_v2_cifar100.yaml",
                "--checkpoint", "results/server-v2-cifar100-20260904/source_model.pt",
                "--result", "results/server-v2-cifar100-overhead-v2",
            ],
            [ROOT / "results/server-v2-cifar100-overhead-v2"],
            args.allow_pending,
        ),
        command(
            "fresh-r1c-negative",
            [
                "verify_repair.py",
                "--config", "configs/server_v2_cifar10_repair_fresh.yaml",
                "--result", "results/server-v2-cifar10-repair-fresh-20260904",
                "--analysis", "results/server-v2-cifar10-repair-fresh-analysis-v1",
                "--evidence-status", "fresh-replication",
            ],
            [
                ROOT / "results/server-v2-cifar10-repair-fresh-20260904",
                ROOT / "results/server-v2-cifar10-repair-fresh-analysis-v1",
            ],
            args.allow_pending,
        ),
        command(
            "fresh-r1d-lag-repair",
            [
                "verify_lag_repair.py",
                "--config", "configs/server_v2_cifar10_lag_repair_fresh.yaml",
                "--result", "results/server-v2-cifar10-lag-repair-fresh-20260904",
                "--analysis", "results/server-v2-cifar10-lag-repair-fresh-analysis-v1",
                "--require-scientific-gates",
            ],
            [
                ROOT / "results/server-v2-cifar10-lag-repair-fresh-20260904",
                ROOT / "results/server-v2-cifar10-lag-repair-fresh-analysis-v1",
            ],
            args.allow_pending,
        ),
        command(
            "cifar10-overhead-device-integrity",
            [
                "verify_overhead_device.py",
                "--config", "configs/server_v2_cifar10.yaml",
                "--checkpoint", "results/server-v2-cifar10-20260904/source_model.pt",
                "--result", "results/server-v2-cifar10-overhead-device-v1",
            ],
            [ROOT / "results/server-v2-cifar10-overhead-device-v1"],
            args.allow_pending,
        ),
        command(
            "cifar100-overhead-device-integrity",
            [
                "verify_overhead_device.py",
                "--config", "configs/server_v2_cifar100.yaml",
                "--checkpoint", "results/server-v2-cifar100-20260904/source_model.pt",
                "--result", "results/server-v2-cifar100-overhead-device-v1",
            ],
            [ROOT / "results/server-v2-cifar100-overhead-device-v1"],
            args.allow_pending,
        ),
        expected_gate(
            "cifar10-overhead-device-registered-negative",
            ROOT / "results/server-v2-cifar10-overhead-device-v1/summary.json",
            False,
            args.allow_pending,
        ),
        expected_gate(
            "cifar100-overhead-device-registered-negative",
            ROOT / "results/server-v2-cifar100-overhead-device-v1/summary.json",
            False,
            args.allow_pending,
        ),
    ]
    failure = any(item["status"] == "fail" for item in checks)
    report = {"status": "fail" if failure else "pass", "checks": checks}
    print(json.dumps(report, indent=2))
    if failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

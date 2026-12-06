#!/usr/bin/env python3
"""Run the frozen repair analysis with lag-aware R1d fusion and bind both sources."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import analyze_oneclass_repair as base_analysis
from neuralops.core import file_sha256
from neuralops.repair_lag import LagAwareBenignTailFusion


def argument_value(name: str) -> Path:
    try:
        return Path(sys.argv[sys.argv.index(name) + 1])
    except (ValueError, IndexError) as exc:
        raise SystemExit(f"{name} is required") from exc


def main() -> None:
    output = argument_value("--output")
    base_analysis.BenignTailFusion = LagAwareBenignTailFusion
    base_analysis.main()

    executed_wrapper = output / "executed_lag_analysis.py"
    shutil.copy2(Path(__file__).resolve(), executed_wrapper)
    specification_path = output / "repair_specification.json"
    specification = json.loads(specification_path.read_text())
    specification["fusion"] = (
        "maximum(supervised combined probability, geometric mean of persistent "
        "benign-tail alarm and the causal six-observation external-risk maximum)"
    )
    specification_path.write_text(json.dumps(specification, indent=2))
    source_path = output / "analysis_source.json"
    source = json.loads(source_path.read_text())
    source.update({
        "executed_lag_analysis_sha256": file_sha256(executed_wrapper),
        "executed_base_analysis_sha256": file_sha256(
            output / "executed_repair_analysis.py"
        ),
        "repair_variant": "R1d-lag-aware-causal-corroboration",
    })
    source_path.write_text(json.dumps(source, indent=2))


if __name__ == "__main__":
    main()

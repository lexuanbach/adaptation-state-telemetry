#!/usr/bin/env python3
"""Verify cross-study NeuralOps analysis inputs and required outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from neuralops.core import file_sha256


REGISTERED_ANALYSIS_SHA256 = "fc6457a4aed3b17d73b84d23764770e866a494ae3efab674b99347f8c80d0d21"
REGISTERED_CORE_SHA256 = "b99b27ee94da7d117f656619e61f0d6b2c68ee378c6c874f782f416a738ab8ac"


REQUIRED = {
    "analysis_sources.json",
    "cross_dataset_events.csv",
    "cross_dataset_deltas.csv",
    "cross_dataset_transfer.csv",
    "diagnosis_metrics.csv",
    "method_transfer_metrics.csv",
    "paired_deltas_all_references.csv",
    "pooled_metrics.csv",
    "scenario_transfer_metrics.csv",
    "study_integrity.csv",
    "study_metrics.csv",
    "summary.json",
    "provenance.json",
    "executed_cross_analysis.py",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", type=Path)
    args = parser.parse_args()
    failures = [f"missing output: {name}" for name in sorted(REQUIRED) if not (args.analysis / name).exists()]
    sources_path = args.analysis / "analysis_sources.json"
    checked = 0
    if sources_path.exists():
        for source in json.loads(sources_path.read_text()):
            checked += 1
            for key, digest_key in (
                ("config_path", "config_file_sha256"),
                ("trace_path", "trace_sha256"),
            ):
                path = Path(source[key])
                if not path.exists():
                    failures.append(f"{source['label']}: missing source {path}")
                elif file_sha256(path) != source[digest_key]:
                    failures.append(f"{source['label']}: digest mismatch for {path}")
            metrics = Path(source["analysis_path"]) / "detector_metrics.csv"
            if not metrics.exists():
                failures.append(f"{source['label']}: missing detector metrics")
            elif file_sha256(metrics) != source["detector_metrics_sha256"]:
                failures.append(f"{source['label']}: detector-metrics digest mismatch")
    provenance_path = args.analysis / "provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        executed = args.analysis / "executed_cross_analysis.py"
        if provenance.get("analysis_script_sha256") != REGISTERED_ANALYSIS_SHA256:
            failures.append("cross-analysis script differs from registration")
        if provenance.get("executed_analysis_sha256") != REGISTERED_ANALYSIS_SHA256:
            failures.append("executed cross-analysis differs from registration")
        if executed.exists() and file_sha256(executed) != REGISTERED_ANALYSIS_SHA256:
            failures.append("executed cross-analysis digest mismatch")
        if provenance.get("core_sha256") != REGISTERED_CORE_SHA256:
            failures.append("cross-analysis core differs from frozen v2 core")
    transfer_path = args.analysis / "cross_dataset_transfer.csv"
    delta_path = args.analysis / "cross_dataset_deltas.csv"
    if transfer_path.exists() and delta_path.exists():
        transfer = pd.read_csv(transfer_path)
        deltas = pd.read_csv(delta_path)
        directions = transfer[["train_dataset", "test_dataset"]].drop_duplicates()
        if len(directions) != 2:
            failures.append("expected two cross-dataset directions")
        expected_monitors = {"external-only", "internal-only", "combined-full"}
        for direction in directions.itertuples(index=False):
            mask = transfer.train_dataset.eq(direction.train_dataset) & transfer.test_dataset.eq(direction.test_dataset)
            if set(transfer.loc[mask, "monitor"]) != expected_monitors:
                failures.append(f"{direction.train_dataset}->{direction.test_dataset}: monitor set mismatch")
            delta_mask = deltas.train_dataset.eq(direction.train_dataset) & deltas.test_dataset.eq(direction.test_dataset)
            if set(deltas.loc[delta_mask, "monitor"]) != {"internal-only", "combined-full"}:
                failures.append(f"{direction.train_dataset}->{direction.test_dataset}: paired delta set mismatch")
        numeric = transfer.select_dtypes(include="number")
        if numeric.isna().any().any():
            failures.append("cross-dataset transfer contains missing numeric results")
    report = {
        "status": "pass" if not failures else "fail",
        "checked_studies": checked,
        "failures": failures,
    }
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

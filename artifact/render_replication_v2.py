#!/usr/bin/env python3
"""Render LaTeX tables for the multi-dataset replication."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from neuralops.report import DISPLAY


SELECTED = ["sequential-risk-cs", "external-only", "internal-only", "combined-full"]
DATASET_DISPLAY = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
METHOD_DISPLAY = {
    "rdumb": "Periodic reset",
    "sar": "Sharpness-aware Tent",
    "source": "Source",
    "tent": "Tent",
}
FAULT_DISPLAY = {
    "collapse_push": "Classifier-bias push",
    "contamination": "Contamination",
    "lr_spike": "Learning-rate spike",
    "state_corruption": "State corruption",
}


def display(value: object) -> str:
    if value == "sequential-risk-cs":
        return "Sequential heuristic"
    return DISPLAY.get(value, str(value))


def overhead_spec(value: str) -> tuple[str, Path]:
    label, path = value.split(":", 1)
    return label, Path(path)


def write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def tex(value: object) -> str:
    return str(value).replace("_", r"\_")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--overhead", type=overhead_spec, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(args.analysis / "study_metrics.csv")
    metrics = metrics[metrics.monitor.isin(SELECTED)]
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Dataset & Monitor & AUPRC (95\% CI) & AUROC & Recall & FA/10k \\",
        r"\midrule",
    ]
    for row in metrics.itertuples():
        ci = f"{row.event_auprc:.3f} [{row.event_auprc_ci_low:.3f}, {row.event_auprc_ci_high:.3f}]"
        lines.append(
            f"{DATASET_DISPLAY.get(row.dataset, row.dataset)} & {display(row.monitor)} & {ci} & "
            f"{row.event_auroc:.3f} & {row.detected_event_recall:.3f} & {row.false_alarms_per_10000:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write(args.output / "replication_detection_table.tex", lines)

    deltas = pd.read_csv(args.analysis / "paired_deltas_all_references.csv")
    deltas = deltas[
        deltas.monitor.isin(["internal-only", "combined-full"])
        & deltas.reference.isin(["external-only", "sequential-risk-cs"])
    ]
    plugin_auprc = {
        (row.dataset, row.monitor): row.event_auprc
        for row in pd.read_csv(args.analysis / "study_metrics.csv").itertuples()
    }
    lines = [
        r"\begin{tabular}{llllr}",
        r"\toprule",
        r"Dataset & Monitor & Reference & $\Delta$AUPRC & 95\% CI \\",
        r"\midrule",
    ]
    for row in deltas.itertuples():
        observed_delta = (
            plugin_auprc[(row.dataset, row.monitor)]
            - plugin_auprc[(row.dataset, row.reference)]
        )
        lines.append(
            f"{DATASET_DISPLAY.get(row.dataset, row.dataset)} & {display(row.monitor)} & "
            f"{display(row.reference)} & {observed_delta:.3f} & "
            f"[{row.ci_low:.3f}, {row.ci_high:.3f}] \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write(args.output / "replication_delta_table.tex", lines)

    transfer = pd.read_csv(args.analysis / "cross_dataset_transfer.csv")
    lines = [
        r"\begin{tabular}{lllrr}",
        r"\toprule",
        r"Development & Test & Monitor & AUPRC & 95\% CI \\",
        r"\midrule",
    ]
    for row in transfer.itertuples():
        lines.append(
            f"{DATASET_DISPLAY.get(row.train_dataset, row.train_dataset)} & "
            f"{DATASET_DISPLAY.get(row.test_dataset, row.test_dataset)} & "
            f"{display(row.monitor)} & "
            f"{row.event_auprc:.3f} & [{row.event_auprc_ci_low:.3f}, {row.event_auprc_ci_high:.3f}] \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write(args.output / "cross_dataset_table.tex", lines)

    cross_deltas = pd.read_csv(args.analysis / "cross_dataset_deltas.csv")
    cross_deltas = cross_deltas[cross_deltas.monitor.eq("combined-full")]
    lines = [
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"Development & Test & $\Delta$AUPRC vs. external & 95\% CI \\",
        r"\midrule",
    ]
    for row in cross_deltas.itertuples():
        lines.append(
            f"{DATASET_DISPLAY.get(row.train_dataset, row.train_dataset)} & "
            f"{DATASET_DISPLAY.get(row.test_dataset, row.test_dataset)} & {row.event_auprc_delta:.3f} & "
            f"[{row.ci_low:.3f}, {row.ci_high:.3f}] \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write(args.output / "cross_dataset_delta_table.tex", lines)

    integrity = pd.read_csv(args.analysis / "study_integrity.csv")
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Dataset & Source acc. & Runs & Rows & Incident rows & Locked clusters & Locked events \\",
        r"\midrule",
    ]
    for row in integrity.itertuples():
        lines.append(
            f"{DATASET_DISPLAY.get(row.dataset, tex(row.dataset))} & {row.source_accuracy:.3f} & {int(row.registered_runs)} & "
            f"{int(row.trace_rows)} & {int(row.incident_rows)} & {int(row.locked_clusters)} & "
            f"{int(row.locked_incident_events)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write(args.output / "replication_integrity_table.tex", lines)

    method = pd.read_csv(args.analysis / "method_transfer_metrics.csv")
    pivot = method.pivot(index=["dataset", "held_out"], columns="monitor", values="event_auprc")
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Dataset & Held-out method & External & Internal & Combined \\",
        r"\midrule",
    ]
    for (dataset, held_out), row in pivot.iterrows():
        lines.append(
            f"{DATASET_DISPLAY.get(dataset, tex(dataset))} & "
            f"{METHOD_DISPLAY.get(held_out, tex(held_out))} & {row['external-only']:.3f} & "
            f"{row['internal-only']:.3f} & {row['combined-full']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write(args.output / "replication_method_transfer_table.tex", lines)

    fault = pd.read_csv(args.analysis / "scenario_transfer_metrics.csv")
    pivot = fault.pivot(index=["dataset", "held_out"], columns="monitor", values="event_auprc")
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Dataset & Held-out fault & External & Internal & Combined \\",
        r"\midrule",
    ]
    for (dataset, held_out), row in pivot.iterrows():
        lines.append(
            f"{DATASET_DISPLAY.get(dataset, tex(dataset))} & "
            f"{FAULT_DISPLAY.get(held_out, tex(held_out))} & {row['external-only']:.3f} & "
            f"{row['internal-only']:.3f} & {row['combined-full']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write(args.output / "replication_fault_transfer_table.tex", lines)

    diagnosis = pd.read_csv(args.analysis / "diagnosis_metrics.csv")
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Dataset & Monitor & Accuracy & Macro-F1 & Test events \\",
        r"\midrule",
    ]
    for row in diagnosis.itertuples():
        lines.append(
            f"{DATASET_DISPLAY.get(row.dataset, tex(row.dataset))} & {display(row.monitor)} & "
            f"{row.accuracy:.3f} & {row.macro_f1:.3f} & {int(row.n_test_events)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write(args.output / "replication_diagnosis_table.tex", lines)

    if args.overhead:
        lines = [
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Dataset & External (\%) & Sampled-10 (\%) & Full (\%) & Full 2.5--97.5\% range & Peak $\Delta$ (MiB) \\",
            r"\midrule",
        ]
        for label, path in args.overhead:
            summary = json.loads(path.read_text())
            low, high = summary["overhead_ci_percent"]
            memory = summary["median_peak_memory_delta_bytes"] / (1024 * 1024)
            lines.append(
                f"{label} & {summary['median_external_overhead_percent']:.2f} & "
                f"{summary['median_sampled10_overhead_percent']:.2f} & "
                f"{summary['median_overhead_percent']:.2f} & [{low:.2f}, {high:.2f}] & "
                f"{memory:.2f} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}"])
        write(args.output / "overhead_table.tex", lines)


if __name__ == "__main__":
    main()

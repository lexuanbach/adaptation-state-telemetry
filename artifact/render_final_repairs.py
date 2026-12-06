#!/usr/bin/env python3
"""Render final LaTeX tables for fault-transfer and systems repairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


FAULT_DISPLAY = {
    "lr_spike": "Learning-rate spike",
    "state_corruption": "State corruption",
}


def named_path(value: str) -> tuple[str, Path]:
    name, path = value.split(":", 1)
    return name, Path(path)


def write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repair", type=named_path, action="append", default=[])
    parser.add_argument("--overhead", type=named_path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.repair:
        summary_lines = [
            r"\begin{tabular}{lrrrrl}",
            r"\toprule",
            r"Repair & Original & Repaired & Two-fault $\Delta$ [95\% CI] & $\Delta$ FA/10k & Gate \\",
            r"\midrule",
        ]
        transfer_lines = [
            r"\begin{tabular}{llrr}",
            r"\toprule",
            r"Repair & Held-out fault & Repaired AUPRC & $\Delta$ vs. external [95\% CI] \\",
            r"\midrule",
        ]
        for label, directory in args.repair:
            summary = json.loads((directory / "repair_primary_summary.json").read_text())
            transfer = pd.read_csv(directory / "repair_scenario_transfer.csv")
            transfer = transfer[
                transfer.monitor.eq("combined-benign-tail")
                & transfer.held_out.isin(["lr_spike", "state_corruption"])
            ]
            observed_mean_delta = transfer.delta_vs_external_estimate.mean()
            summary_lines.append(
                f"{label} & {summary['original_combined_event_auprc']:.3f} & "
                f"{summary['repaired_combined_event_auprc']:.3f} & "
                f"${observed_mean_delta:.3f}\\;"
                f"[{summary['two_family_mean_delta_ci_low']:.3f}, "
                f"{summary['two_family_mean_delta_ci_high']:.3f}]$ & "
                f"{summary['false_alarm_increase_per_10000']:.1f} & "
                f"{'pass' if summary['all_primary_gates_pass'] else 'fail'} \\\\"
            )
            for row in transfer.itertuples():
                name = FAULT_DISPLAY.get(str(row.held_out), str(row.held_out).replace("_", r"\_"))
                transfer_lines.append(
                    f"{label} & {name} & {row.event_auprc:.3f} & "
                    f"${row.delta_vs_external_estimate:.3f}\\;"
                    f"[{row.delta_vs_external_ci_low:.3f}, {row.delta_vs_external_ci_high:.3f}]$ \\\\"
                )
        summary_lines.extend([r"\bottomrule", r"\end{tabular}"])
        transfer_lines.extend([r"\bottomrule", r"\end{tabular}"])
        write(args.output / "repair_summary_table.tex", summary_lines)
        write(args.output / "repair_transfer_table.tex", transfer_lines)

    if args.overhead:
        lines = [
            r"\begin{tabular}{lrrrl}",
            r"\toprule",
            r"Dataset/path & External median & Sampled-10 median [range] & Full median [range] & Gate \\",
            r"\midrule",
        ]
        for label, path in args.overhead:
            summary = json.loads(path.read_text())
            sampled_low, sampled_high = summary["sampled10_overhead_ci_percent"]
            full_low, full_high = summary["overhead_ci_percent"]
            lines.append(
                f"{label} & {summary['median_external_overhead_percent']:.2f}\\% & "
                f"{summary['median_sampled10_overhead_percent']:.2f}\\% "
                f"$[{sampled_low:.2f}, {sampled_high:.2f}]$ & "
                f"{summary['median_overhead_percent']:.2f}\\% "
                f"$[{full_low:.2f}, {full_high:.2f}]$ & "
                f"{'pass' if summary['scientific_gate']['pass'] else 'fail'} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}"])
        write(args.output / "overhead_comparison_table.tex", lines)


if __name__ == "__main__":
    main()

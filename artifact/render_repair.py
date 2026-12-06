#!/usr/bin/env python3
"""Render machine-generated LaTeX tables for the fresh repair analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def latex_name(value: str) -> str:
    return value.replace("_", r"\_").replace(r"collapse\_push", "collapse")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    transfer = pd.read_csv(args.analysis / "repair_scenario_transfer.csv")
    pivot = transfer.pivot(index="held_out", columns="monitor", values="event_auprc")
    repaired = transfer[transfer.monitor.eq("combined-benign-tail")].set_index("held_out")
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Held-out fault & External & Original & Repaired & $\Delta$ repaired--external \\",
        r"\midrule",
    ]
    order = ["lr_spike", "state_corruption", "contamination", "collapse_push"]
    for scenario in order:
        row = repaired.loc[scenario]
        interval = f"{row.delta_vs_external_estimate:.3f} [{row.delta_vs_external_ci_low:.3f}, {row.delta_vs_external_ci_high:.3f}]"
        lines.append(
            f"{latex_name(scenario)} & {pivot.loc[scenario, 'external-only']:.3f} & "
            f"{pivot.loc[scenario, 'combined-original']:.3f} & "
            f"{pivot.loc[scenario, 'combined-benign-tail']:.3f} & {interval} \\\\\\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (args.output / "repair_transfer_table.tex").write_text("\n".join(lines) + "\n")

    summary = json.loads((args.analysis / "repair_primary_summary.json").read_text())
    gate_lines = [
        r"\begin{tabular}{lrrl}",
        r"\toprule",
        r"Gate & Original & Repaired & Result \\",
        r"\midrule",
        f"Ordinary event AUPRC & {summary['original_combined_event_auprc']:.3f} & {summary['repaired_combined_event_auprc']:.3f} & {'pass' if summary['nondegradation_gate'] else 'fail'} \\\\\\\\ ",
        f"False alarms / 10,000 & {summary['original_false_alarms_per_10000']:.1f} & {summary['repaired_false_alarms_per_10000']:.1f} & {'pass' if summary['false_alarm_gate'] else 'fail'} \\\\\\\\ ",
        f"Two-fault mean $\\Delta$ AUPRC & 0.000 & {summary['two_family_mean_delta']:.3f} & {'pass' if summary['transfer_gate'] else 'fail'} \\\\\\\\ ",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (args.output / "repair_gate_table.tex").write_text("\n".join(gate_lines) + "\n")


if __name__ == "__main__":
    main()

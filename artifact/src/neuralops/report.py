from __future__ import annotations

from pathlib import Path

import pandas as pd


DISPLAY = {
    "sequential-risk-cs": "Sequential-risk CS",
    "risk-proxy-ewma": "Risk-proxy EWMA",
    "external-only": "External-only",
    "internal-only": "Internal-only",
    "combined-full": "Combined full",
    "combined-minimal": "Combined minimal",
    "combined-minimal-s5": "Combined minimal, sampled every 5 batches",
    "combined-minimal-s10": "Combined minimal, sampled every 10 batches",
}


def _number(value: float, digits: int = 3) -> str:
    return "--" if pd.isna(value) else f"{value:.{digits}f}"


def render_latex(analysis: Path, output: Path) -> list[Path]:
    output.mkdir(parents=True, exist_ok=True)
    detectors = pd.read_csv(analysis / "detector_metrics.csv")
    diagnosis = pd.read_csv(analysis / "diagnosis_metrics.csv")
    policies = pd.read_csv(analysis / "policy_metrics.csv")
    deltas = pd.read_csv(analysis / "event_auprc_deltas.csv")
    method_transfer = pd.read_csv(analysis / "method_transfer_metrics.csv")
    scenario_transfer = pd.read_csv(analysis / "scenario_transfer_metrics.csv")

    paths = []
    detection_lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Monitor & Event AUPRC (95\\% CI) & AUROC & Recall & FA/10k & Rank cost (\\%) & Full/CS cost (\\%) \\\\",
        "\\midrule",
    ]
    for row in detectors.itertuples():
        label = DISPLAY.get(row.monitor, row.monitor).replace("every ", "every~")
        ci = f"{row.event_auprc:.3f} [{row.event_auprc_ci_low:.3f}, {row.event_auprc_ci_high:.3f}]"
        full_cost = (
            row.sequential_monitor_overhead_percent
            if row.monitor == "sequential-risk-cs"
            else row.full_telemetry_overhead_percent
        )
        detection_lines.append(
            f"{label} & {ci} & {row.event_auroc:.3f} & {row.detected_event_recall:.3f} & "
            f"{row.false_alarms_per_10000:.1f} & {row.rank_probe_overhead_percent:.2f} & {full_cost:.2f} \\\\"
        )
    detection_lines.extend(["\\bottomrule", "\\end{tabular}"])
    path = output / "detection_table.tex"
    path.write_text("\n".join(detection_lines) + "\n")
    paths.append(path)

    diagnosis_lines = ["\\begin{tabular}{lrr}", "\\toprule", "Telemetry & Accuracy & Macro-F1 \\\\", "\\midrule"]
    for row in diagnosis.itertuples():
        diagnosis_lines.append(f"{DISPLAY.get(row.monitor, row.monitor)} & {row.accuracy:.3f} & {row.macro_f1:.3f} \\\\ ")
    diagnosis_lines.extend(["\\bottomrule", "\\end{tabular}"])
    path = output / "diagnosis_table.tex"
    path.write_text("\n".join(diagnosis_lines) + "\n")
    paths.append(path)

    policy_lines = [
        "\\begin{tabular}{l@{\\qquad}r@{\\qquad}r@{\\qquad}r@{\\qquad}r@{\\qquad}r}",
        "\\toprule",
        "Policy & Accuracy & Worst-5 & Regret & Actions & False actions \\\\",
        "\\midrule",
    ]
    for row in policies.itertuples():
        policy_lines.append(
            f"{row.method.title()} & {row.mean_accuracy:.3f} & {row.worst_window_accuracy:.3f} & "
            f"{row.cumulative_regret:.3f} & {int(row.actions)} & {int(row.false_actions)} \\\\"
        )
    policy_lines.extend(["\\bottomrule", "\\end{tabular}"])
    path = output / "policy_table.tex"
    path.write_text("\n".join(policy_lines) + "\n")
    paths.append(path)

    delta_lines = ["\\begin{tabular}{lrr}", "\\toprule", "Monitor & $\\Delta$AUPRC vs. external & 95\\% CI \\\\", "\\midrule"]
    for row in deltas.itertuples():
        delta_lines.append(f"{DISPLAY.get(row.monitor, row.monitor)} & {row.event_auprc_delta:.3f} & [{row.ci_low:.3f}, {row.ci_high:.3f}] \\\\ ")
    delta_lines.extend(["\\bottomrule", "\\end{tabular}"])
    path = output / "event_delta_table.tex"
    path.write_text("\n".join(delta_lines) + "\n")
    paths.append(path)

    transfer_lines = [
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Holdout type & Held-out unit & External & Internal & Combined \\\\",
        "\\midrule",
    ]
    for holdout_type, frame in (("Method", method_transfer), ("Fault", scenario_transfer)):
        pivot = frame.pivot(index="held_out", columns="monitor", values="event_auprc")
        for held_out, row in pivot.iterrows():
            label = str(held_out).replace("_", "\\_")
            transfer_lines.append(
                f"{holdout_type} & {label} & {row['external-only']:.3f} & "
                f"{row['internal-only']:.3f} & {row['combined-full']:.3f} \\\\"
            )
    transfer_lines.extend(["\\bottomrule", "\\end{tabular}"])
    path = output / "transfer_table.tex"
    path.write_text("\n".join(transfer_lines) + "\n")
    paths.append(path)
    return paths

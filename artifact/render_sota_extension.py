"""Render the manuscript tables for the state-of-the-art baseline extension."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

LABEL = {"all-added-paths": "all three", "cotta": "mean teacher", "eata": "filtered entropy", "t3a": "prototype"}
ORDER = ["all-added-paths", "cotta", "eata", "t3a"]

parser = argparse.ArgumentParser()
parser.add_argument("--cifar10", type=Path, required=True)
parser.add_argument("--cifar100", type=Path, required=True)
parser.add_argument("--cifar10-run", type=Path, required=True)
parser.add_argument("--cifar100-run", type=Path, required=True)
parser.add_argument("--registered-cifar10-run", type=Path, required=True)
parser.add_argument("--registered-cifar100-run", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

args.output.mkdir(parents=True, exist_ok=True)


def interval(row) -> str:
    return f"{row.event_auprc_delta:.3f} [{row.ci_low:.3f}, {row.ci_high:.3f}]"


panels = {"within": [], "across": []}
for dataset, path in (("CIFAR-10", args.cifar10), ("CIFAR-100", args.cifar100)):
    table = pd.read_csv(path / "sota_extension_deltas.csv")
    table = table[table.monitor == "combined-full"]
    sources = {
        "within": table[table.decision != "4-out-of-family"].set_index("evaluated_on"),
        "across": table[table.decision == "4-out-of-family"].set_index("evaluated_on"),
    }
    for key, frame in sources.items():
        panels[key].append(rf"\multicolumn{{4}}{{l}}{{\itshape {dataset}}} \\")
        for scope in ORDER:
            row = frame.loc[scope]
            panels[key].append(
                f"\\quad {LABEL[scope]} & {row.reference_event_auprc:.3f} & {row.event_auprc:.3f} & "
                f"{interval(row)} \\\\"
            )
        if key == "within" and dataset == "CIFAR-10":
            panels[key].append(r"\midrule")
        if key == "across" and dataset == "CIFAR-10":
            panels[key].append(r"\midrule")


def panel(rows: list[str]) -> str:
    return "\n".join([
        r"\begin{tabular}{lrrl}",
        r"\toprule",
        r"added path & external & combined & difference [95\%] \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n"


(args.output / "sota_extension_table.tex").write_text(panel(panels["within"]))
(args.output / "sota_extension_table_transfer.tex").write_text(panel(panels["across"]))

policy = []
for dataset, extension, registered in (
    ("CIFAR-10", args.cifar10_run, args.registered_cifar10_run),
    ("CIFAR-100", args.cifar100_run, args.registered_cifar100_run),
):
    merged = {}
    for path in (registered, extension):
        for record in json.loads((path / "summary.json").read_text())["policy_metrics"]:
            merged[record["method"]] = record
    block = [rf"\multicolumn{{5}}{{l}}{{\itshape {dataset}}} \\"]
    for method in ("source", "tent", "sar", "rdumb", "cotta", "eata", "t3a"):
        record = merged[method]
        block.append(
            f"\\quad \\texttt{{{method}}} & {record['mean_accuracy']:.3f} & "
            f"{record['worst_window_accuracy']:.3f} & {record['cumulative_regret']:.2f} & "
            f"{int(record['incident_batches'])} \\\\"
        )
    policy.append(block)

lines = [
    r"\begin{tabular}{lrrrr}",
    r"\toprule",
    r"path & accuracy & worst window & regret & incidents \\",
    r"\midrule",
    *policy[0],
    r"\midrule",
    *policy[1],
    r"\bottomrule",
    r"\end{tabular}",
]
(args.output / "sota_extension_policy_table.tex").write_text("\n".join(lines) + "\n")
print("wrote", args.output / "sota_extension_table.tex", "and", args.output / "sota_extension_policy_table.tex")

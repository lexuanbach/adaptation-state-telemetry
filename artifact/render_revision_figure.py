#!/usr/bin/env python3
"""Render the manuscript sensitivity forest with embedded TrueType fonts."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

root = Path(__file__).resolve().parent
table = pd.read_csv(root / "results/fable-response-analysis-v1/sensitivity_summary.csv")
table = table[
    table.window_scheme.eq("position-matched")
    & table.endpoint.eq("injected-degradation")
    & table.reference.isin(["external-only", "sequential-risk-heuristic"])
    & table.monitor.isin(["internal-only", "combined-full"])
].copy()
table["label"] = (
    table.dataset.str.replace("cifar", "CIFAR-", regex=False)
    + ": " + table.monitor.str.replace("-", " ")
    + " vs " + table.reference.str.replace("-", " ")
)
table = table.sort_values(["dataset", "reference", "monitor"]).reset_index(drop=True)
plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(8.2, max(3.8, 0.48 * len(table))))
y = np.arange(len(table))
x = table.observed_delta.to_numpy()
ax.errorbar(
    x, y,
    xerr=np.vstack([x - table.ci_low.to_numpy(), table.ci_high.to_numpy() - x]),
    fmt="o", capsize=3,
)
ax.axvline(0, color="black", linewidth=1, linestyle="--")
ax.set_yticks(y, table.label)
ax.set(xlabel="Position-matched event-AUPRC difference", title="Sensitivity to event-window position")
fig.tight_layout()
output = root.parent / "manuscript/04_draft/figures/v2_paired_delta_forest.pdf"
fig.savefig(output)
plt.close(fig)
print(output)

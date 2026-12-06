"""Overview figure for the NeuralOps manuscript, drawn from real data only.

(a) real CIFAR-10 test images under the registered benign recurring shift at three batches;
(b) measured telemetry from one locked-seed stream per scenario: accuracy (external), entropy (external),
    update ratio and activation participation ratio (internal), with the fault anchor and incident batches marked;
(c) the monitoring pipeline as a compact strip.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from neuralops.core import _read_cifar_parquet, corrupt  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--parquet", type=Path, required=True, help="CIFAR-10 test.parquet (SHA-256-checked object)")
parser.add_argument("--traces", type=Path, required=True, help="registered trace directory")
parser.add_argument("--seed", type=int, default=5)
parser.add_argument("--method", type=str, default="tent")
parser.add_argument("--scenarios", nargs="+", default=["lr_spike", "state_corruption", "contamination", "collapse_push"])
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import gridspec  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

fig = plt.figure(figsize=(5.25, 7.15))
outer = gridspec.GridSpec(3, 1, height_ratios=[1.0, 2.6, 3.3], hspace=0.34, figure=fig)


def heading(row, text, x=0.01):
    pos = outer[row].get_position(fig)
    fig.text(x, pos.y1 + 0.018, text, fontsize=11, fontweight="bold", va="bottom")


# (a) pipeline strip ---------------------------------------------------------------------------------------------
ax = fig.add_subplot(outer[0])
ax.set_xlim(-0.2, 15.0)
ax.set_ylim(-0.32, 1.18)
ax.axis("off")
boxes = [
    (0.0, 1.9, 0.55, "shift/fault\nstream"),
    (2.3, 1.8, 0.55, "adaptive\nmodel"),
    (4.4, 3.7, 0.86, "external signals\n(input, output)"),
    (4.4, 3.7, 0.24, "internal probes\n(updates, state, features)"),
    (8.7, 2.9, 0.55, "incident estimator\n(risk, family)"),
    (12.1, 2.7, 0.55, "operator policy\n(continue, reset)"),
]
for x, w, y, label in boxes:
    ax.add_patch(FancyBboxPatch((x, y - 0.21), w, 0.42, boxstyle="round,pad=0.02", fc="#eef0fa", ec="black", lw=0.7))
    ax.text(x + w / 2, y, label, ha="center", va="center", fontsize=6.2)
arrows = [((1.9, 0.55), (2.3, 0.55)), ((4.1, 0.62), (4.4, 0.86)), ((4.1, 0.48), (4.4, 0.24)),
          ((8.1, 0.86), (8.7, 0.62)), ((8.1, 0.24), (8.7, 0.48)), ((11.6, 0.55), (12.1, 0.55))]
for a, b in arrows:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.8, color="black"))
ax.add_patch(FancyArrowPatch((13.4, 0.34), (13.4, -0.14), arrowstyle="-", lw=0.6, color="black", ls="--"))
ax.add_patch(FancyArrowPatch((13.4, -0.14), (3.2, -0.14), arrowstyle="-", lw=0.6, color="black", ls="--"))
ax.add_patch(FancyArrowPatch((3.2, -0.14), (3.2, 0.34), arrowstyle="-|>", mutation_scale=8, lw=0.6, color="black", ls="--"))
ax.text(8.3, -0.20, "optional intervention", ha="center", va="top", fontsize=6.2)
heading(0, "(a) monitoring pipeline: detection is evaluated independently of the optional intervention path")

# (b) real images under the registered benign recurring shift ------------------------------------------------------
x_test, y_test = _read_cifar_parquet(args.parquet)
rng = np.random.default_rng(0)
picks = rng.choice(len(x_test), size=2, replace=False)
images = torch.from_numpy(x_test[picks])
batches = [0, 14, 29]
gb = gridspec.GridSpecFromSubplotSpec(2, len(batches) * 2 - 1, subplot_spec=outer[1], wspace=0.03, hspace=0.05, width_ratios=[1, 0.14, 1, 0.14, 1])
for c, b in enumerate(batches):
    shifted = corrupt(images.clone(), b, 60, "benign_recurring", seed=args.seed)
    for k in range(2):
        axi = fig.add_subplot(gb[k, c * 2])
        axi.imshow(shifted[k].permute(1, 2, 0).numpy(), interpolation="nearest")
        axi.set_xticks([])
        axi.set_yticks([])
        if k == 0:
            axi.set_title(f"batch {b}", fontsize=7.5, pad=3)
heading(1, "(b) CIFAR-10 test images under the registered benign recurring shift (noise and contrast schedule)")

# (c) measured telemetry ------------------------------------------------------------------------------------------
gc = gridspec.GridSpecFromSubplotSpec(4, len(args.scenarios), subplot_spec=outer[2], hspace=0.28, wspace=0.2)
rows = [("accuracy", "accuracy"), ("entropy", "entropy"), ("update_ratio", "update ratio"), ("activation_participation_ratio", "participation ratio")]
for j, scenario in enumerate(args.scenarios):
    path = args.traces / f"seed{args.seed}-{args.method}-{scenario}.csv"
    tr = pd.read_csv(path)
    for i, (col, label) in enumerate(rows):
        axc = fig.add_subplot(gc[i, j])
        axc.plot(tr["batch"], tr[col], color="tab:blue" if i < 2 else "tab:red", lw=0.8)
        fault = tr["fault_active"].astype(bool).to_numpy()
        incident = tr["incident"].astype(bool).to_numpy()
        axc.fill_between(tr["batch"], 0, 1, where=fault, color="gray", alpha=0.12, transform=axc.get_xaxis_transform())
        axc.fill_between(tr["batch"], 0, 1, where=incident, color="red", alpha=0.15, transform=axc.get_xaxis_transform())
        axc.tick_params(labelsize=5.5, pad=1.5, length=2)
        axc.yaxis.get_offset_text().set_fontsize(7)
        if i == 0:
            axc.set_title(f"{scenario.replace('_', ' ')}", fontsize=6.5, pad=2)
        if j == 0:
            axc.set_ylabel(label, fontsize=8, labelpad=2)
        if i < 3:
            axc.set_xticklabels([])
        else:
            axc.set_xlabel("batch", fontsize=9)
heading(2, "(c) measured telemetry: gray = injected fault active, red = behavioral incident; internal probes respond to mechanism, external signals to outcome")

args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, bbox_inches="tight")
print("wrote", args.output)

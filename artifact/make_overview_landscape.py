"""Overview figure for the NeuralOps manuscript, drawn from real data only.

(a) the monitoring pipeline as a full-width strip;
(b) real CIFAR-10 test images under the registered benign recurring shift at three batches;
(c) measured telemetry from one locked-seed stream per scenario: accuracy (external), entropy (external),
    update ratio and activation participation ratio (internal), with fault and incident batches marked.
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
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

fig = plt.figure(figsize=(8.4, 4.6))
outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 3.15], hspace=0.30, figure=fig,
                          left=0.035, right=0.997, top=0.895, bottom=0.078)
lower = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.0, 2.55], wspace=0.16)


def heading(spec, text, x=None, dy=0.018):
    pos = spec.get_position(fig)
    fig.text(pos.x0 if x is None else x, pos.y1 + dy, text, fontsize=8, fontweight="bold", va="bottom")


# (a) pipeline strip ---------------------------------------------------------------------------------------------
ax = fig.add_subplot(outer[0])
ax.axis("off")
strip_in = ax.get_position().width * fig.get_figwidth()  # x is measured in inches below
ax.set_xlim(0.0, strip_in)
ax.set_ylim(-0.46, 1.22)

BH = 0.50     # box height, y units
PADX = 0.075  # horizontal padding inside a box, inches
FS = 7.0
renderer = fig.canvas.get_renderer()


def text_width_in(label):
    """Width of the widest line of ``label`` in inches, so a box is only as wide as its text."""
    t = ax.text(0, 0, label, fontsize=FS)
    w = t.get_window_extent(renderer).width / fig.dpi
    t.remove()
    return w


columns = [
    [(0.52, "shift/fault\nstream")],
    [(0.52, "adaptive\nmodel")],
    [(0.90, "external signals\n(input, output)"), (0.14, "internal probes\n(updates, state, features)")],
    [(0.52, "incident estimator\n(risk, family)")],
    [(0.52, "operator policy\n(continue, reset)")],
]
widths = [max(text_width_in(lab) for _, lab in col) + 2 * PADX for col in columns]
gap = min(0.72, max(0.26, (strip_in - sum(widths)) / (len(columns) - 1)))
lefts, x = [], max(0.0, (strip_in - sum(widths) - gap * (len(columns) - 1)) / 2)
for w in widths:
    lefts.append(x)
    x += w + gap
rights = [left + w for left, w in zip(lefts, widths)]
for left, w, col in zip(lefts, widths, columns):
    for y, label in col:
        ax.add_patch(FancyBboxPatch((left, y - BH / 2), w, BH, boxstyle="round,pad=0.012",
                                    fc="#eef0fa", ec="black", lw=0.7))
        ax.text(left + w / 2, y, label, ha="center", va="center", fontsize=FS)
arrows = [((rights[0], 0.52), (lefts[1], 0.52)),
          ((rights[1], 0.60), (lefts[2], 0.90)), ((rights[1], 0.44), (lefts[2], 0.14)),
          ((rights[2], 0.90), (lefts[3], 0.60)), ((rights[2], 0.14), (lefts[3], 0.44)),
          ((rights[3], 0.52), (lefts[4], 0.52))]
for a, b in arrows:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=0.8, color="black"))
back_x, fwd_x = lefts[4] + widths[4] / 2, lefts[1] + widths[1] / 2
ax.add_patch(FancyArrowPatch((back_x, 0.27), (back_x, -0.24), arrowstyle="-", lw=0.6, color="black", ls="--"))
ax.add_patch(FancyArrowPatch((back_x, -0.24), (fwd_x, -0.24), arrowstyle="-", lw=0.6, color="black", ls="--"))
ax.add_patch(FancyArrowPatch((fwd_x, -0.24), (fwd_x, 0.27), arrowstyle="-|>", mutation_scale=9, lw=0.6, color="black", ls="--"))
ax.text((back_x + fwd_x) / 2, -0.30, "optional intervention", ha="center", va="top", fontsize=FS)
heading(outer[0], "(a) monitoring pipeline: detection is evaluated independently of the optional intervention path")

# (b) real images under the registered benign recurring shift ------------------------------------------------------
x_test, y_test = _read_cifar_parquet(args.parquet)
rng = np.random.default_rng(0)
picks = rng.choice(len(x_test), size=4, replace=False)
images = torch.from_numpy(x_test[picks])
batches = [0, 14, 29]
gb = gridspec.GridSpecFromSubplotSpec(len(picks), len(batches), subplot_spec=lower[0], wspace=0.06, hspace=0.06)
for c, b in enumerate(batches):
    shifted = corrupt(images.clone(), b, 60, "benign_recurring", seed=args.seed)
    for k in range(len(picks)):
        axi = fig.add_subplot(gb[k, c])
        axi.imshow(shifted[k].permute(1, 2, 0).numpy(), interpolation="nearest")
        axi.set_xticks([])
        axi.set_yticks([])
        for s in axi.spines.values():
            s.set_linewidth(0.4)
        if k == 0:
            axi.set_title(f"batch {b}", fontsize=7.5, pad=3)
heading(lower[0], "(b) CIFAR-10, recurring shift", dy=0.052)


def compact(v, _pos):
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 0.1:
        return f"{v:.2f}".rstrip("0").rstrip(".")
    if a >= 0.001:
        return f"{v:.3f}"
    s = f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e")
    return s


# (c) measured telemetry ------------------------------------------------------------------------------------------
gc = gridspec.GridSpecFromSubplotSpec(4, len(args.scenarios), subplot_spec=lower[1], hspace=0.16, wspace=0.30)
rows = [("accuracy", "accuracy"), ("entropy", "entropy"), ("update_ratio", "update ratio"),
        ("activation_participation_ratio", "participation\nratio")]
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
        axc.tick_params(labelsize=5.8, pad=1.2, length=2)
        axc.yaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
        axc.yaxis.set_major_formatter(FuncFormatter(compact))
        axc.xaxis.set_major_locator(MaxNLocator(nbins=4))
        for s in axc.spines.values():
            s.set_linewidth(0.6)
        if i == 0:
            axc.set_title(f"{scenario.replace('_', ' ')}", fontsize=7.0, pad=3)
        if j == 0:
            axc.set_ylabel(label, fontsize=7.0, labelpad=2, linespacing=0.95)
        if i < 3:
            axc.set_xticklabels([])
        else:
            axc.set_xlabel("batch", fontsize=7.0, labelpad=1)
heading(lower[1], "(c) telemetry: gray = fault active, red = incident", dy=0.052)

args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output)
print("wrote", args.output)

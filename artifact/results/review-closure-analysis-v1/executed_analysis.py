#!/usr/bin/env python3
"""Review-closure analyses from immutable P12 trace ledgers.

The script adds two published-style label-free baselines, recurring-only
negative controls, equal-false-alarm operating curves, secondary batch
endpoints, and robust summaries of the paired timing study.  It never edits
the source result directories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import analyze_clean_accept as clean


SEED = 20260905
EXTERNAL = ["input_mean", "input_std", "entropy", "max_probability", "class_coverage", "prediction_change"]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    points = np.sort(np.concatenate([a, b]))
    return float(np.max(np.abs(np.searchsorted(a, points, side="right") / len(a) - np.searchsorted(b, points, side="right") / len(b))))


def label_free_scores(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ks = np.zeros(len(frame), dtype=float)
    mahal = np.zeros(len(frame), dtype=float)
    for _, indices in frame.groupby("run_id", sort=False).groups.items():
        indices = np.asarray(list(indices), dtype=int)
        group = frame.loc[indices].sort_values("batch")
        baseline = group[group.batch.lt(8)]
        center = baseline[EXTERNAL].mean().to_numpy(float)
        covariance = np.cov(baseline[EXTERNAL].to_numpy(float), rowvar=False)
        scale = float(np.trace(covariance) / len(EXTERNAL))
        precision = np.linalg.pinv(covariance + np.eye(len(EXTERNAL)) * max(scale, 1e-6) * 0.1)
        values = group[EXTERNAL].to_numpy(float)
        diff = values - center
        mahal_values = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", diff, precision, diff)))
        ks_values = []
        for row_index in range(len(group)):
            recent = group.iloc[max(0, row_index - 7):row_index + 1]
            ks_values.append(max(ks_statistic(baseline[name].to_numpy(), recent[name].to_numpy()) for name in ("input_mean", "input_std")))
        ordered_indices = group.index.to_numpy(int)
        ks[ordered_indices] = np.asarray(ks_values)
        mahal[ordered_indices] = mahal_values
    return ks, mahal


def event_frames(locked: pd.DataFrame, scores: dict[str, np.ndarray]) -> list[pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    outputs = []
    for draw in range(5):
        negative_ends = clean.fable.sampled_negative_ends(locked, "incident", rng)
        outputs.append(pd.concat([
            clean.fable.event_table(locked, values, "incident", negative_ends).assign(monitor=name, position_draw=draw)
            for name, values in scores.items()
        ], ignore_index=True))
    return outputs


def event_summary(dataset: str, frames: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for monitor in sorted(frames[0].monitor.unique()):
        values = []
        recurring = []
        for frame in frames:
            block = frame[frame.monitor.eq(monitor)]
            values.append(average_precision_score(block.event_label, block.event_score))
            keep = block.event_label.eq(1) | block.scenario.eq("benign_recurring")
            balanced = block[keep]
            recurring.append(average_precision_score(balanced.event_label, balanced.event_score))
        rows.append({
            "dataset": dataset,
            "monitor": monitor,
            "all_negative_schedules_auprc": float(np.mean(values)),
            "recurring_only_negative_auprc": float(np.mean(recurring)),
        })
    return pd.DataFrame(rows)


def batch_endpoints(dataset: str, locked: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    labels = locked.future_incident.to_numpy(int)
    rows = []
    for monitor, values in scores.items():
        clipped = np.clip(values, 0, 1)
        rows.append({
            "dataset": dataset,
            "monitor": monitor,
            "batch_auprc": average_precision_score(labels, values),
            "batch_auroc": roc_auc_score(labels, values),
            "brier": brier_score_loss(labels, clipped),
        })
    return pd.DataFrame(rows)


def operating_curve(dataset: str, locked: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    budgets = (100, 500, 1000)
    negative = locked.future_incident.eq(0).to_numpy()
    positive = locked.future_incident.eq(1).to_numpy()
    for monitor, values in scores.items():
        for budget in budgets:
            threshold = float(np.quantile(values[negative], 1 - budget / 10000))
            alarms = values > threshold
            fa = 10000 * float(np.mean(alarms[negative]))
            recall = float(np.mean(alarms[positive]))
            event_hits = []
            separations = []
            scored = locked[["run_id", "batch", "incident"]].copy()
            scored["score"] = values
            for _, group in scored.groupby("run_id", sort=False):
                incident_batches = group.loc[group.incident.eq(1), "batch"]
                if incident_batches.empty:
                    continue
                onset = int(incident_batches.iloc[0])
                candidate = group[(group.batch.ge(24)) & (group.batch.le(onset)) & group.score.gt(threshold)]
                event_hits.append(int(not candidate.empty))
                if not candidate.empty:
                    separations.append(onset - int(candidate.batch.iloc[0]))
            rows.append({
                "dataset": dataset,
                "monitor": monitor,
                "target_fa_per_10000": budget,
                "observed_fa_per_10000": fa,
                "batch_recall": recall,
                "event_recall": float(np.mean(event_hits)),
                "median_lead_batches_detected": float(np.median(separations)) if separations else np.nan,
            })
    return pd.DataFrame(rows)


def timing_summary(dataset: str, directory: Path) -> pd.DataFrame:
    frame = pd.read_csv(directory / "paired_repeats.csv")
    rows = []
    for path, column in (("sampled-10", "restricted_s10_marginal_percent"), ("full-rate", "restricted_full_marginal_percent")):
        values = np.sort(frame[column].to_numpy(float))
        cut = int(np.floor(0.2 * len(values)))
        trimmed = values[cut:len(values) - cut]
        rows.append({
            "dataset": dataset,
            "path": path,
            "median_percent_vs_external": float(np.median(values)),
            "trimmed_mean_20_percent_vs_external": float(np.mean(trimmed)),
        })
    base = frame.base_seconds.to_numpy(float) / 60 * 1000
    external = frame.external_seconds.to_numpy(float) / 60 * 1000
    full = frame.restricted_full_seconds.to_numpy(float) / 60 * 1000
    rows.append({
        "dataset": dataset,
        "path": "base-serving-ms-per-batch",
        "median_percent_vs_external": float(np.median(base)),
        "trimmed_mean_20_percent_vs_external": float(np.mean(np.sort(base)[6:-6])),
    })
    rows.append({
        "dataset": dataset,
        "path": "full-rate-percent-vs-serving",
        "median_percent_vs_external": float(100 * np.median((full - base) / base)),
        "trimmed_mean_20_percent_vs_external": float(100 * np.mean(np.sort((full - base) / base)[6:-6])),
    })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar10", type=Path, required=True)
    parser.add_argument("--cifar100", type=Path, required=True)
    parser.add_argument("--cost-cifar10", type=Path, required=True)
    parser.add_argument("--cost-cifar100", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("Refusing to overwrite non-empty output")
    args.output.mkdir(parents=True, exist_ok=True)
    event_tables = []
    batch_tables = []
    curve_tables = []
    sources = []
    selected = ["external-nonlinear", "combined-nonlinear-full", "combined-nonlinear-restricted", "sequential-heuristic"]
    for dataset, directory in (("cifar10", args.cifar10), ("cifar100", args.cifar100)):
        raw = pd.read_csv(directory / "all_traces.csv")
        config = yaml.safe_load((directory / "resolved_config.yaml").read_text())
        normalized = clean.prepare(raw)
        locked, all_scores = clean.score_map(normalized, config)
        ks, mahal = label_free_scores(locked)
        scores = {name: all_scores[name] for name in selected}
        scores["input-moment-ks"] = ks
        scores["external-mahalanobis"] = mahal
        frames = event_frames(locked, scores)
        event_tables.append(event_summary(dataset, frames))
        batch_tables.append(batch_endpoints(dataset, locked, scores))
        curve_tables.append(operating_curve(dataset, locked, scores))
        sources.append({"dataset": dataset, "traces": str((directory / "all_traces.csv").resolve()), "sha256": digest(directory / "all_traces.csv")})
    pd.concat(event_tables, ignore_index=True).to_csv(args.output / "event_baselines_and_schedule_control.csv", index=False)
    pd.concat(batch_tables, ignore_index=True).to_csv(args.output / "batch_endpoints.csv", index=False)
    pd.concat(curve_tables, ignore_index=True).to_csv(args.output / "recall_false_alarm_curves.csv", index=False)
    pd.concat([
        timing_summary("cifar10", args.cost_cifar10),
        timing_summary("cifar100", args.cost_cifar100),
    ], ignore_index=True).to_csv(args.output / "robust_timing.csv", index=False)
    executed = args.output / "executed_analysis.py"
    shutil.copy2(Path(__file__).resolve(), executed)
    summary = {"status": "complete", "seed": SEED, "sources": sources, "executed_analysis_sha256": digest(executed)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

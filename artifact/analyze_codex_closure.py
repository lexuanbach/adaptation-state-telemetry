#!/usr/bin/env python3
"""Close output-baseline, base-rate, and split-reporting review items."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import analyze_clean_accept as clean
import analyze_fable_response as fable


DIRECT_BASELINES = [
    "atc-max-confidence",
    "atc-negative-entropy",
    "mano",
    "difference-of-confidences",
]
DEPLOYMENT_MONITORS = [
    "external-nonlinear",
    "combined-nonlinear-restricted",
]
PREVALENCES = [0.001, 0.01, 0.05]
FALSE_ALARM_QUANTILE = 0.95
FALSE_ALARM_COST = 1.0
MISS_COST = 20.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def escape(value: str) -> str:
    return value.replace("_", "\\_")


def add_output_scores(
    original_locked: pd.DataFrame,
    original_scores: dict[str, np.ndarray],
    replay_path: Path,
    test_seeds: list[int],
) -> tuple[dict[str, np.ndarray], dict[str, float | int]]:
    replay = pd.read_csv(replay_path / "all_traces.csv")
    replay = replay[replay.seed.isin(test_seeds)].sort_values(["run_id", "batch"]).reset_index(drop=True)
    keys = ["run_id", "seed", "method", "scenario", "batch"]
    if len(replay) != len(original_locked):
        raise RuntimeError("Output-baseline replay and locked analysis have different row counts")
    for key in keys:
        if not replay[key].equals(original_locked[key]):
            raise RuntimeError(f"Output-baseline replay differs on key {key}")
    required = {
        "atc_max_confidence_accuracy",
        "atc_negative_entropy_accuracy",
        "mano_accuracy_score",
        "difference_of_confidences_accuracy",
    }
    missing = required - set(replay.columns)
    if missing:
        raise RuntimeError(f"Replay is missing output-baseline columns: {sorted(missing)}")
    scores = dict(original_scores)
    scores.update({
        "atc-max-confidence": 1.0 - replay.atc_max_confidence_accuracy.to_numpy(float),
        "atc-negative-entropy": 1.0 - replay.atc_negative_entropy_accuracy.to_numpy(float),
        "mano": 1.0 - replay.mano_accuracy_score.to_numpy(float),
        "difference-of-confidences": 1.0 - replay.difference_of_confidences_accuracy.to_numpy(float),
    })
    return scores, {
        "rows": int(len(replay)),
        "incident_label_mismatches": int(
            np.sum(replay.incident.to_numpy(int) != original_locked.incident.to_numpy(int))
        ),
        "future_incident_label_mismatches": int(
            np.sum(replay.future_incident.to_numpy(int) != original_locked.future_incident.to_numpy(int))
        ),
        "maximum_absolute_accuracy_difference": float(
            np.max(np.abs(replay.accuracy.to_numpy(float) - original_locked.accuracy.to_numpy(float)))
        ),
    }


def baseline_contrasts(dataset: str, frames: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for monitor in ("combined-nonlinear-full", "combined-nonlinear-restricted"):
        for reference in DIRECT_BASELINES:
            points = []
            for frame in frames:
                pivot = frame.pivot(index="run_id", columns="monitor", values="event_score")
                labels = frame.drop_duplicates("run_id").set_index("run_id").loc[pivot.index, "event_label"]
                points.append(
                    average_precision_score(labels, pivot[monitor])
                    - average_precision_score(labels, pivot[reference])
                )
            low, high = fable.bootstrap_delta(frames, monitor, reference)
            rows.append({
                "dataset": dataset,
                "monitor": monitor,
                "reference": reference,
                "delta_auprc": float(np.mean(points)),
                "ci_low": low,
                "ci_high": high,
            })
    return pd.DataFrame(rows)


def deployment_rates(dataset: str, frames: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for monitor in DEPLOYMENT_MONITORS:
        per_draw = []
        for frame in frames:
            part = frame[frame.monitor.eq(monitor)]
            negative = part.loc[part.event_label.eq(0), "event_score"].to_numpy(float)
            threshold = float(np.quantile(negative, FALSE_ALARM_QUANTILE, method="higher"))
            positive_scores = part.loc[part.event_label.eq(1), "event_score"].to_numpy(float)
            negative_scores = part.loc[part.event_label.eq(0), "event_score"].to_numpy(float)
            per_draw.append({
                "threshold": threshold,
                "tpr": float(np.mean(positive_scores >= threshold)),
                "fpr": float(np.mean(negative_scores >= threshold)),
            })
        for prevalence in PREVALENCES:
            adjusted = []
            for observed in per_draw:
                tpr = observed["tpr"]
                fpr = observed["fpr"]
                alert_rate = prevalence * tpr + (1.0 - prevalence) * fpr
                precision = prevalence * tpr / alert_rate if alert_rate > 0 else 0.0
                false_alarms = 1000.0 * (1.0 - prevalence) * fpr
                misses = 1000.0 * prevalence * (1.0 - tpr)
                adjusted.append({
                    "precision": precision,
                    "alerts_per_1000": 1000.0 * alert_rate,
                    "false_alarms_per_1000": false_alarms,
                    "misses_per_1000": misses,
                    "cost_per_1000": FALSE_ALARM_COST * false_alarms + MISS_COST * misses,
                    "tpr": tpr,
                    "fpr": fpr,
                })
            rows.append({
                "dataset": dataset,
                "monitor": monitor,
                "target_prevalence": prevalence,
                **{key: float(np.mean([item[key] for item in adjusted])) for key in adjusted[0]},
            })
    return pd.DataFrame(rows)


def split_contrasts(paths: list[tuple[str, Path]]) -> pd.DataFrame:
    rows = []
    for name, path in paths:
        raw, config = clean.load_study(path)
        normalized = clean.prepare(raw)
        locked, scores = clean.score_map(normalized, config)
        frames = clean.matched_frames(locked, scores)
        table = clean.summarize_contrasts("cifar10", frames)
        row = table[
            table.monitor.eq("combined-nonlinear-restricted")
            & table.reference.eq("external-nonlinear")
        ].iloc[0]
        rows.append({
            "split": name,
            "delta_auprc": float(row.delta_auprc),
            "ci_low": float(row.ci_low),
            "ci_high": float(row.ci_high),
        })
    return pd.DataFrame(rows)


def render_tables(
    folder: Path,
    metrics: pd.DataFrame,
    rates: pd.DataFrame,
    splits: pd.DataFrame,
    any_degradation: pd.DataFrame,
) -> None:
    keep = DIRECT_BASELINES + ["external-nonlinear", "combined-nonlinear-restricted"]
    selected = metrics[metrics.monitor.isin(keep)]
    lines = [
        "\\begin{tabular}{llr}",
        "\\toprule",
        "Dataset & Monitor & Event AUPRC [95\\% CI] \\\\",
        "\\midrule",
    ]
    labels = {
        "atc-max-confidence": "ATC, max confidence",
        "atc-negative-entropy": "ATC, negative entropy",
        "mano": "MaNo",
        "difference-of-confidences": "Difference of confidences",
        "external-nonlinear": "Learned external",
        "combined-nonlinear-restricted": "External plus restricted state",
    }
    for dataset, block in selected.groupby("dataset", sort=False):
        for row in block.itertuples():
            lines.append(
                f"{escape(dataset.upper())} & {labels[row.monitor]} & "
                f"{row.event_auprc:.3f} [{row.ci_low:.3f}, {row.ci_high:.3f}] \\\\")
        lines.append("\\addlinespace")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (folder / "output_baseline_table.tex").write_text("\n".join(lines) + "\n")

    lines = [
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Data & Monitor & Rate & Precision & Alerts & Misses \\\\",
        "\\midrule",
    ]
    for row in rates.itertuples():
        monitor = "External" if row.monitor == "external-nonlinear" else "External plus state"
        lines.append(
            f"{escape(row.dataset.upper())} & {monitor} & {100 * row.target_prevalence:.1f}\\% & "
            f"{row.precision:.3f} & {row.alerts_per_1000:.1f} & {row.misses_per_1000:.1f} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (folder / "base_rate_table.tex").write_text("\n".join(lines) + "\n")

    lines = [
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "CIFAR-10 split & $\\Delta$ AUPRC & 95\\% CI \\\\",
        "\\midrule",
    ]
    for row in splits.itertuples():
        lines.append(f"{escape(row.split)} & {row.delta_auprc:.3f} & [{row.ci_low:.3f}, {row.ci_high:.3f}] \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (folder / "restricted_split_table.tex").write_text("\n".join(lines) + "\n")

    lines = [
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Dataset & Prevalence & External & Combined $-$ external \\\\",
        "\\midrule",
    ]
    for dataset in ("cifar10", "cifar100"):
        ext = any_degradation[
            any_degradation.dataset.eq(dataset)
            & any_degradation.monitor.eq("external-only")
            & any_degradation.reference.eq("chance")
        ].iloc[0]
        delta = any_degradation[
            any_degradation.dataset.eq(dataset)
            & any_degradation.monitor.eq("combined-full")
            & any_degradation.reference.eq("external-only")
        ].iloc[0]
        lines.append(
            f"{escape(dataset.upper())} & {ext.chance_auprc:.3f} & {ext.observed_auprc:.3f} & "
            f"{delta.observed_delta:.3f} [{delta.ci_low:.3f}, {delta.ci_high:.3f}] \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (folder / "any_degradation_table.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar10", type=Path, required=True)
    parser.add_argument("--cifar100", type=Path, required=True)
    parser.add_argument("--baseline-cifar10", type=Path, required=True)
    parser.add_argument("--baseline-cifar100", type=Path, required=True)
    parser.add_argument("--cifar10-split2", type=Path, required=True)
    parser.add_argument("--cifar10-split3", type=Path, required=True)
    parser.add_argument("--any-degradation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("Refusing to overwrite non-empty output")
    args.output.mkdir(parents=True, exist_ok=True)

    metric_tables, contrast_tables, rate_tables, matched_tables = [], [], [], []
    replay_checks = {}
    sources = []
    for dataset, original_path, replay_path in (
        ("cifar10", args.cifar10, args.baseline_cifar10),
        ("cifar100", args.cifar100, args.baseline_cifar100),
    ):
        raw, config = clean.load_study(original_path)
        normalized = clean.prepare(raw)
        locked, scores = clean.score_map(normalized, config)
        scores, replay_check = add_output_scores(
            locked, scores, replay_path, list(config["test_seeds"])
        )
        frames = clean.matched_frames(locked, scores)
        metrics = clean.summarize_monitors(dataset, frames)
        metric_tables.append(metrics)
        contrast_tables.append(baseline_contrasts(dataset, frames))
        rate_tables.append(deployment_rates(dataset, frames))
        matched_tables.extend([frame.assign(dataset=dataset) for frame in frames])
        replay_checks[dataset] = replay_check
        for kind, path in (("locked", original_path), ("output_baseline_replay", replay_path)):
            sources.append({
                "dataset": dataset,
                "kind": kind,
                "path": str(path.resolve()),
                "trace_sha256": sha256(path / "all_traces.csv"),
            })

    metrics = pd.concat(metric_tables, ignore_index=True)
    contrasts = pd.concat(contrast_tables, ignore_index=True)
    rates = pd.concat(rate_tables, ignore_index=True)
    matched = pd.concat(matched_tables, ignore_index=True)
    splits = split_contrasts([
        ("seeds 5 to 14", args.cifar10),
        ("seeds 20 to 29", args.cifar10_split2),
        ("seeds 35 to 44", args.cifar10_split3),
    ])
    any_degradation = pd.read_csv(args.any_degradation)
    any_degradation = any_degradation[
        any_degradation.endpoint.eq("any-degradation")
        & any_degradation.window_scheme.eq("position-matched")
    ].copy()

    metrics.to_csv(args.output / "output_baseline_metrics.csv", index=False)
    contrasts.to_csv(args.output / "output_baseline_contrasts.csv", index=False)
    rates.to_csv(args.output / "base_rate_operating_points.csv", index=False)
    matched.to_csv(args.output / "matched_event_scores.csv", index=False)
    splits.to_csv(args.output / "restricted_split_contrasts.csv", index=False)
    any_degradation.to_csv(args.output / "any_degradation_summary.csv", index=False)
    render_tables(args.output, metrics, rates, splits, any_degradation)

    executed = args.output / "executed_analysis.py"
    shutil.copy2(Path(__file__).resolve(), executed)
    summary = {
        "status": "complete",
        "analysis_type": "registered output-baseline and base-rate closure",
        "position_draws": clean.MATCH_DRAWS,
        "bootstrap_draws": clean.BOOTSTRAP_DRAWS,
        "target_prevalences": PREVALENCES,
        "false_alarm_quantile": FALSE_ALARM_QUANTILE,
        "false_alarm_cost": FALSE_ALARM_COST,
        "miss_cost": MISS_COST,
        "replay_checks": replay_checks,
        "sources": sources,
        "executed_analysis_sha256": sha256(executed),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

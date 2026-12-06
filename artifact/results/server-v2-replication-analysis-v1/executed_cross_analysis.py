#!/usr/bin/env python3
"""Compare frozen NeuralOps studies and evaluate cross-dataset transfer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neuralops.core import (
    EXTERNAL_FEATURES,
    INTERNAL_FEATURES,
    _bootstrap_events,
    canonical_hash,
    event_scores,
    file_sha256,
    normalize_by_calibration,
    paired_event_deltas,
)


FEATURE_SETS = {
    "external-only": EXTERNAL_FEATURES,
    "internal-only": INTERNAL_FEATURES,
    "combined-full": EXTERNAL_FEATURES + INTERNAL_FEATURES,
}


def parse_study(value: str) -> tuple[str, Path, Path, Path]:
    parts = value.split(":", 3)
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("study must be LABEL:CONFIG:TRACES:ANALYSIS")
    return parts[0], Path(parts[1]), Path(parts[2]), Path(parts[3])


def load_study(spec: tuple[str, Path, Path, Path]) -> dict:
    label, config_path, trace_path, analysis_path = spec
    with config_path.open() as handle:
        config = yaml.safe_load(handle)
    traces = pd.read_csv(trace_path)
    expected_hash = canonical_hash(config)
    if set(traces.config_hash.unique()) != {expected_hash}:
        raise RuntimeError(f"{label}: trace/config hash mismatch")
    analysis_source_path = analysis_path / "analysis_source.json"
    if analysis_source_path.exists():
        analysis_source = json.loads(analysis_source_path.read_text())
        if analysis_source.get("trace_sha256") != file_sha256(trace_path):
            raise RuntimeError(f"{label}: per-study analysis points to different traces")
    normalized = normalize_by_calibration(
        traces,
        EXTERNAL_FEATURES + INTERNAL_FEATURES,
        int(config["calibration_batches"]),
    )
    normalized["run_id"] = label + "-" + normalized.run_id.astype(str)
    registered_summary_path = trace_path.parent / "summary.json"
    registered_summary = (
        json.loads(registered_summary_path.read_text())
        if registered_summary_path.exists() else {}
    )
    return {
        "label": label,
        "config": config,
        "traces": normalized,
        "analysis": analysis_path,
        "registered_summary": registered_summary,
        "trace_path": trace_path,
        "source_record": {
            "label": label,
            "config_path": str(config_path.resolve()),
            "config_file_sha256": file_sha256(config_path),
            "canonical_config_hash": expected_hash,
            "trace_path": str(trace_path.resolve()),
            "trace_sha256": file_sha256(trace_path),
            "analysis_path": str(analysis_path.resolve()),
            "detector_metrics_sha256": file_sha256(analysis_path / "detector_metrics.csv"),
        },
    }


def cross_dataset(source: dict, target: dict) -> tuple[list[dict], list[pd.DataFrame]]:
    train = source["traces"][source["traces"].seed.isin(source["config"]["development_seeds"])]
    test = target["traces"][target["traces"].seed.isin(target["config"]["test_seeds"])]
    records, event_frames = [], []
    for monitor, features in FEATURE_SETS.items():
        estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0),
        )
        estimator.fit(train[features], train.future_incident)
        probability = estimator.predict_proba(test[features])[:, 1]
        events = event_scores(
            test,
            probability,
            int(target["config"]["future_horizon"]),
            int(target["config"]["fault_batch"]),
        )
        events["cluster_id"] = target["label"] + "-" + events.cluster_id.astype(str)
        events = events.assign(
            monitor=monitor,
            train_dataset=source["label"],
            test_dataset=target["label"],
        )
        y = events.event_label.to_numpy()
        score = events.event_score.to_numpy()
        stats = _bootstrap_events(events)
        records.append({
            "train_dataset": source["label"],
            "test_dataset": target["label"],
            "monitor": monitor,
            "event_auprc": average_precision_score(y, score),
            "event_auroc": roc_auc_score(y, score),
            "n_events": len(events),
            "n_incident_events": int(y.sum()),
            **stats,
        })
        event_frames.append(events)
    return records, event_frames


def make_figures(study_metrics: pd.DataFrame, deltas: pd.DataFrame, transfer: pd.DataFrame, output: Path) -> None:
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    selected = study_metrics[study_metrics.monitor.isin([
        "sequential-risk-cs", "external-only", "internal-only", "combined-full"
    ])]
    pivot = selected.pivot(index="dataset", columns="monitor", values="event_auprc")
    ax = pivot.plot(kind="bar", figsize=(8.0, 4.4), rot=0)
    ax.set(ylabel="Locked-test event AUPRC", xlabel="Dataset", ylim=(0, 1.05), title="Replication across datasets")
    ax.legend(fontsize=8, ncol=2)
    ax.figure.tight_layout()
    ax.figure.savefig(figures / "dataset_replication.pdf")
    ax.figure.savefig(figures / "dataset_replication.png", dpi=180)
    plt.close(ax.figure)

    forest = deltas[
        deltas.monitor.isin(["internal-only", "combined-full"])
        & deltas.reference.isin(["external-only", "sequential-risk-cs"])
    ].copy()
    forest["label"] = forest.dataset + ": " + forest.monitor + " vs " + forest.reference
    forest = forest.sort_values(["dataset", "reference", "monitor"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.2, max(3.8, 0.42 * len(forest))))
    y = np.arange(len(forest))
    x = forest.event_auprc_delta.to_numpy()
    lower = x - forest.ci_low.to_numpy()
    upper = forest.ci_high.to_numpy() - x
    ax.errorbar(x, y, xerr=np.vstack([lower, upper]), fmt="o", capsize=3)
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_yticks(y, forest.label)
    ax.set(xlabel="Paired event-AUPRC difference", title="Internal-telemetry gains over direct comparators")
    fig.tight_layout()
    fig.savefig(figures / "paired_delta_forest.pdf")
    fig.savefig(figures / "paired_delta_forest.png", dpi=180)
    plt.close(fig)

    combined = transfer[transfer.monitor.eq("combined-full")]
    matrix = combined.pivot(index="train_dataset", columns="test_dataset", values="event_auprc")
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    image = ax.imshow(matrix.to_numpy(), vmin=0, vmax=1, cmap="Blues")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix.iloc[i, j]:.3f}", ha="center", va="center")
    ax.set_xticks(range(matrix.shape[1]), matrix.columns)
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.set(xlabel="Test dataset", ylabel="Development dataset", title="Cross-dataset combined-monitor transfer")
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(figures / "cross_dataset_transfer.pdf")
    fig.savefig(figures / "cross_dataset_transfer.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", action="append", type=parse_study, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.study) < 2:
        raise SystemExit("At least two --study arguments are required")
    args.output.mkdir(parents=True, exist_ok=False)
    script_path = Path(__file__).resolve()
    core_path = script_path.parent / "src" / "neuralops" / "core.py"
    shutil.copy2(script_path, args.output / "executed_cross_analysis.py")
    (args.output / "provenance.json").write_text(json.dumps({
        "analysis_script_sha256": file_sha256(script_path),
        "executed_analysis_sha256": file_sha256(args.output / "executed_cross_analysis.py"),
        "core_sha256": file_sha256(core_path),
    }, indent=2))
    studies = [load_study(spec) for spec in args.study]
    (args.output / "analysis_sources.json").write_text(json.dumps(
        [study["source_record"] for study in studies], indent=2
    ))

    study_metrics, paired = [], []
    method_transfer, scenario_transfer, diagnosis = [], [], []
    integrity = []
    pooled_events = []
    for study in studies:
        metrics = pd.read_csv(study["analysis"] / "detector_metrics.csv")
        metrics.insert(0, "dataset", study["label"])
        study_metrics.append(metrics)
        events = pd.read_csv(study["analysis"] / "event_scores.csv")
        events["run_id"] = study["label"] + "-" + events.run_id.astype(str)
        events["cluster_id"] = study["label"] + "-" + events.cluster_id.astype(str)
        events.insert(0, "dataset", study["label"])
        pooled_events.append(events)
        for filename, destination in (
            ("method_transfer_metrics.csv", method_transfer),
            ("scenario_transfer_metrics.csv", scenario_transfer),
            ("diagnosis_metrics.csv", diagnosis),
        ):
            frame = pd.read_csv(study["analysis"] / filename)
            frame.insert(0, "dataset", study["label"])
            destination.append(frame)
        trace = study["traces"]
        locked = trace[trace.seed.isin(study["config"]["test_seeds"])]
        summary = study["registered_summary"]
        integrity.append({
            "dataset": study["label"],
            "source_accuracy": summary.get("source_accuracy", float("nan")),
            "core_sha256": summary.get("core_sha256", "unrecorded"),
            "registered_runs": int(trace.run_id.nunique()),
            "trace_rows": len(trace),
            "incident_rows": int(trace.incident.sum()),
            "locked_streams": int(locked.run_id.nunique()),
            "locked_clusters": int(locked.cluster_id.nunique()) if "cluster_id" in locked else (
                locked[["seed", "scenario"]].drop_duplicates().shape[0]
            ),
            "locked_incident_events": int(locked.groupby("run_id").incident.max().sum()),
        })
        references = ["external-only"]
        if "sequential-risk-cs" in set(events.monitor):
            references.append("sequential-risk-cs")
        for reference in references:
            delta = paired_event_deltas(events, reference=reference)
            delta.insert(0, "dataset", study["label"])
            paired.append(delta)

    pooled = pd.concat(pooled_events, ignore_index=True)
    pooled_records = []
    for monitor, events in pooled.groupby("monitor", sort=False):
        y = events.event_label.to_numpy()
        score = events.event_score.to_numpy()
        pooled_records.append({
            "monitor": monitor,
            "event_auprc": average_precision_score(y, score),
            "event_auroc": roc_auc_score(y, score),
            "n_events": len(events),
            "n_incident_events": int(y.sum()),
            **_bootstrap_events(events),
        })

    transfer_records, transfer_events = [], []
    for source in studies:
        for target in studies:
            if source["label"] == target["label"]:
                continue
            records, events = cross_dataset(source, target)
            transfer_records.extend(records)
            transfer_events.extend(events)

    transfer_event_frame = pd.concat(transfer_events, ignore_index=True)
    transfer_deltas = []
    for (train_dataset, test_dataset), events in transfer_event_frame.groupby(
        ["train_dataset", "test_dataset"], sort=False
    ):
        delta = paired_event_deltas(events, reference="external-only")
        delta.insert(0, "test_dataset", test_dataset)
        delta.insert(0, "train_dataset", train_dataset)
        transfer_deltas.append(delta)

    study_metrics_frame = pd.concat(study_metrics, ignore_index=True)
    paired_frame = pd.concat(paired, ignore_index=True)
    transfer_frame = pd.DataFrame(transfer_records)
    study_metrics_frame.to_csv(args.output / "study_metrics.csv", index=False)
    paired_frame.to_csv(args.output / "paired_deltas_all_references.csv", index=False)
    pd.DataFrame(pooled_records).to_csv(args.output / "pooled_metrics.csv", index=False)
    transfer_frame.to_csv(args.output / "cross_dataset_transfer.csv", index=False)
    transfer_event_frame.to_csv(args.output / "cross_dataset_events.csv", index=False)
    pd.concat(transfer_deltas, ignore_index=True).to_csv(
        args.output / "cross_dataset_deltas.csv", index=False
    )
    pd.concat(method_transfer, ignore_index=True).to_csv(args.output / "method_transfer_metrics.csv", index=False)
    pd.concat(scenario_transfer, ignore_index=True).to_csv(args.output / "scenario_transfer_metrics.csv", index=False)
    pd.concat(diagnosis, ignore_index=True).to_csv(args.output / "diagnosis_metrics.csv", index=False)
    pd.DataFrame(integrity).to_csv(args.output / "study_integrity.csv", index=False)
    make_figures(study_metrics_frame, paired_frame, transfer_frame, args.output)
    summary = {
        "status": "complete",
        "studies": [study["label"] for study in studies],
        "pooled_events": int(pooled.run_id.nunique()),
        "cross_dataset_directions": len(transfer_records) // len(FEATURE_SETS),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

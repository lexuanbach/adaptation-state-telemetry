#!/usr/bin/env python3
"""Supplemental analyses registered for the clean-accept manuscript pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import analyze_fable_response as fable


RNG_SEED = 20260904
BOOTSTRAP_DRAWS = 2000
MATCH_DRAWS = 5
RESTRICTED = ["representation_drift", "activation_participation_ratio"]
PARTICIPATION = ["activation_participation_ratio"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_study(path: Path) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(path / "all_traces.csv")
    config = yaml.safe_load((path / "resolved_config.yaml").read_text())
    return frame, config


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    out = fable.normalize_by_run(frame, fable.EXTERNAL + fable.INTERNAL)
    out["phase_sin"] = np.sin(4 * np.pi * out.batch / 59)
    out["phase_cos"] = np.cos(4 * np.pi * out.batch / 59)
    for feature in fable.EXTERNAL:
        out[f"abs_{feature}"] = out[feature].abs()
    return out


def sigmoid(values: pd.Series) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values.clip(-30, 30).to_numpy(float)))


def fit_nonlinear_combined(
    train: pd.DataFrame, test: pd.DataFrame, internal_features: list[str]
) -> np.ndarray:
    features = (
        fable.EXTERNAL
        + [f"abs_{feature}" for feature in fable.EXTERNAL]
        + ["phase_sin", "phase_cos"]
        + internal_features
    )
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=0,
    )
    model.fit(train[features], train.future_incident)
    return model.predict_proba(test[features])[:, 1]


def sample_hold(frame: pd.DataFrame, features: list[str], interval: int) -> pd.DataFrame:
    out = frame.copy()
    for _, idx in out.groupby("run_id", sort=False).groups.items():
        group = out.loc[idx]
        held = group[features].where(group.batch.mod(interval).eq(0), np.nan).ffill().bfill()
        out.loc[idx, features] = held.to_numpy()
    return out


def score_map(frame: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    development = frame.seed.isin(config["development_seeds"])
    testing = frame.seed.isin(config["test_seeds"])
    train = frame.loc[development].sort_values(["run_id", "batch"]).reset_index(drop=True)
    locked = frame.loc[testing].sort_values(["run_id", "batch"]).reset_index(drop=True)
    scores: dict[str, np.ndarray] = {
        "external-linear": fable.fit_probabilities(
            train, locked, fable.EXTERNAL, "future_incident"
        ),
        "external-nonlinear": fable.fit_nonlinear_external(
            train, locked, "future_incident"
        ),
        "internal-full": fable.fit_probabilities(
            train, locked, fable.INTERNAL, "future_incident"
        ),
        "combined-full": fable.fit_probabilities(
            train, locked, fable.EXTERNAL + fable.INTERNAL, "future_incident"
        ),
        "combined-nonlinear-full": fit_nonlinear_combined(train, locked, fable.INTERNAL),
        "internal-restricted": fable.fit_probabilities(
            train, locked, RESTRICTED, "future_incident"
        ),
        "combined-restricted": fable.fit_probabilities(
            train, locked, fable.EXTERNAL + RESTRICTED, "future_incident"
        ),
        "combined-nonlinear-restricted": fit_nonlinear_combined(train, locked, RESTRICTED),
        "participation-only": fable.fit_probabilities(
            train, locked, PARTICIPATION, "future_incident"
        ),
        "external-plus-participation": fable.fit_probabilities(
            train, locked, fable.EXTERNAL + PARTICIPATION, "future_incident"
        ),
        "sequential-heuristic": sigmoid(locked.sequential_risk_margin),
    }
    for interval in (5, 10):
        sampled = sample_hold(frame, RESTRICTED, interval)
        sampled_train = sampled.loc[development].sort_values(["run_id", "batch"]).reset_index(drop=True)
        sampled_locked = sampled.loc[testing].sort_values(["run_id", "batch"]).reset_index(drop=True)
        scores[f"combined-restricted-s{interval}"] = fable.fit_probabilities(
            sampled_train, sampled_locked, fable.EXTERNAL + RESTRICTED, "future_incident"
        )
    return locked, scores


def matched_frames(locked: pd.DataFrame, scores: dict[str, np.ndarray]) -> list[pd.DataFrame]:
    rng = np.random.default_rng(RNG_SEED)
    frames = []
    for draw in range(MATCH_DRAWS):
        ends = fable.sampled_negative_ends(locked, "incident", rng)
        parts = [
            fable.event_table(locked, values, "incident", ends).assign(monitor=name, position_draw=draw)
            for name, values in scores.items()
        ]
        frames.append(pd.concat(parts, ignore_index=True))
    return frames


def bootstrap_metric(frames: list[pd.DataFrame], monitor: str) -> tuple[float, float]:
    selected = [frame[frame.monitor.eq(monitor)].reset_index(drop=True) for frame in frames]
    metadata = selected[0]
    clusters = metadata.cluster_id.unique()
    cluster_values = metadata.cluster_id.to_numpy()
    labels = metadata.event_label.to_numpy()
    rng = np.random.default_rng(RNG_SEED + 17)
    values = []
    for _ in range(BOOTSTRAP_DRAWS):
        chosen = clusters[rng.integers(0, len(clusters), len(clusters))]
        take = np.concatenate([np.flatnonzero(cluster_values == cluster) for cluster in chosen])
        y = labels[take]
        if np.unique(y).size < 2:
            continue
        values.append(np.mean([
            average_precision_score(y, frame.event_score.to_numpy()[take]) for frame in selected
        ]))
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def summarize_monitors(dataset: str, frames: list[pd.DataFrame]) -> pd.DataFrame:
    records = []
    prevalence = float(frames[0].drop_duplicates("run_id").event_label.mean())
    for monitor in sorted(frames[0].monitor.unique()):
        scores = []
        aucs = []
        for frame in frames:
            part = frame[frame.monitor.eq(monitor)]
            scores.append(average_precision_score(part.event_label, part.event_score))
            aucs.append(roc_auc_score(part.event_label, part.event_score))
        low, high = bootstrap_metric(frames, monitor)
        records.append({
            "dataset": dataset,
            "monitor": monitor,
            "event_auprc": float(np.mean(scores)),
            "ci_low": low,
            "ci_high": high,
            "event_auroc": float(np.mean(aucs)),
            "chance_auprc": prevalence,
        })
    return pd.DataFrame(records)


def summarize_contrasts(dataset: str, frames: list[pd.DataFrame]) -> pd.DataFrame:
    comparisons = [
        ("combined-full", "external-linear"),
        ("combined-full", "external-nonlinear"),
        ("combined-nonlinear-full", "external-nonlinear"),
        ("combined-full", "sequential-heuristic"),
        ("combined-restricted", "external-linear"),
        ("combined-restricted", "external-nonlinear"),
        ("combined-nonlinear-restricted", "external-nonlinear"),
        ("combined-restricted", "sequential-heuristic"),
        ("external-plus-participation", "external-linear"),
    ]
    records = []
    for monitor, reference in comparisons:
        point = []
        for frame in frames:
            pivot = frame.pivot(index="run_id", columns="monitor", values="event_score")
            labels = frame.drop_duplicates("run_id").set_index("run_id").loc[pivot.index, "event_label"]
            point.append(
                average_precision_score(labels, pivot[monitor])
                - average_precision_score(labels, pivot[reference])
            )
        low, high = fable.bootstrap_delta(frames, monitor, reference)
        records.append({
            "dataset": dataset, "monitor": monitor, "reference": reference,
            "delta_auprc": float(np.mean(point)), "ci_low": low, "ci_high": high,
        })
    return pd.DataFrame(records)


def diagnose_restricted(frame: pd.DataFrame, config: dict, dataset: str) -> pd.DataFrame:
    fault_names = [name for name in config["scenarios"] if not name.startswith("benign_")]
    start = int(config["fault_batch"])
    stop = start + int(config["future_horizon"])
    window = frame[frame.scenario.isin(fault_names) & frame.batch.between(start, stop)]
    incident_runs = frame.groupby("run_id").incident.max()
    window = window[window.run_id.isin(incident_runs[incident_runs.eq(1)].index)]
    rows = []
    for run_id, group in window.groupby("run_id", sort=False):
        row = {"run_id": run_id, "seed": int(group.seed.iloc[0]), "scenario": group.scenario.iloc[0]}
        for feature in fable.EXTERNAL + fable.INTERNAL:
            row[feature] = float(group[feature].mean())
        rows.append(row)
    samples = pd.DataFrame(rows)
    train = samples[samples.seed.isin(config["development_seeds"])]
    test = samples[samples.seed.isin(config["test_seeds"])]
    feature_sets = {
        "external-linear": fable.EXTERNAL,
        "internal-restricted": RESTRICTED,
        "combined-restricted": fable.EXTERNAL + RESTRICTED,
        "participation-only": PARTICIPATION,
    }
    records = []
    for monitor, features in feature_sets.items():
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0),
        )
        model.fit(train[features], train.scenario)
        predicted = model.predict(test[features])
        records.append({
            "dataset": dataset, "monitor": monitor,
            "accuracy": accuracy_score(test.scenario, predicted),
            "macro_f1": f1_score(test.scenario, predicted, average="macro"),
            "test_events": len(test),
        })
    return pd.DataFrame(records)


def fault_chance(frame: pd.DataFrame, config: dict, dataset: str) -> pd.DataFrame:
    test = frame[frame.seed.isin(config["test_seeds"])]
    benign = test.scenario.str.startswith("benign_")
    records = []
    for scenario in [name for name in config["scenarios"] if not name.startswith("benign_")]:
        subset = test[benign | test.scenario.eq(scenario)]
        events = subset.groupby("run_id", as_index=False).incident.max()
        records.append({
            "dataset": dataset, "held_out_fault": scenario,
            "chance_auprc": float(events.incident.mean()),
            "events": len(events), "positive_events": int(events.incident.sum()),
        })
    return pd.DataFrame(records)


def nested_split_bootstrap(split_frames: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    comparisons = [
        ("combined-full", "external-nonlinear"),
        ("combined-nonlinear-full", "external-nonlinear"),
        ("combined-restricted", "external-nonlinear"),
        ("combined-nonlinear-restricted", "external-nonlinear"),
        ("combined-restricted", "sequential-heuristic"),
    ]
    split_names = list(split_frames)
    rng = np.random.default_rng(RNG_SEED + 101)
    records = []
    for monitor, reference in comparisons:
        split_points = []
        prepared = {}
        for split in split_names:
            per_draw = []
            draw_arrays = []
            for frame in split_frames[split]:
                pivot = frame.pivot(index="run_id", columns="monitor", values="event_score")
                metadata = frame.drop_duplicates("run_id").set_index("run_id").loc[pivot.index]
                labels = metadata.event_label.to_numpy()
                monitored = pivot[monitor].to_numpy()
                baseline = pivot[reference].to_numpy()
                per_draw.append(average_precision_score(labels, monitored) - average_precision_score(labels, baseline))
                draw_arrays.append((monitored, baseline))
            split_points.append(float(np.mean(per_draw)))
            cluster_values = metadata.cluster_id.to_numpy()
            clusters = np.unique(cluster_values)
            cluster_indices = [np.flatnonzero(cluster_values == cluster) for cluster in clusters]
            prepared[split] = {
                "labels": labels,
                "draw_arrays": draw_arrays,
                "cluster_indices": cluster_indices,
            }
        boot = []
        for _ in range(BOOTSTRAP_DRAWS):
            chosen_splits = rng.integers(0, len(split_names), len(split_names))
            selected_values = []
            for split_index in chosen_splits:
                current = prepared[split_names[split_index]]
                cluster_indices = current["cluster_indices"]
                chosen_clusters = rng.integers(0, len(cluster_indices), len(cluster_indices))
                take = np.concatenate([cluster_indices[index] for index in chosen_clusters])
                labels = current["labels"]
                draw_values = []
                for monitored, baseline in current["draw_arrays"]:
                    y = labels[take]
                    if np.unique(y).size < 2:
                        continue
                    draw_values.append(average_precision_score(y, monitored[take]) - average_precision_score(y, baseline[take]))
                if draw_values:
                    selected_values.append(float(np.mean(draw_values)))
            if selected_values:
                boot.append(float(np.mean(selected_values)))
        records.append({
            "monitor": monitor, "reference": reference,
            "mean_delta": float(np.mean(split_points)),
            "ci_low": float(np.quantile(boot, 0.025)),
            "ci_high": float(np.quantile(boot, 0.975)),
            "split_estimates": json.dumps(dict(zip(split_names, split_points))),
        })
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar10", type=Path, required=True)
    parser.add_argument("--cifar100", type=Path, required=True)
    parser.add_argument("--cifar10-split2", type=Path, required=True)
    parser.add_argument("--cifar10-split3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("Refusing to overwrite non-empty output")
    args.output.mkdir(parents=True, exist_ok=True)

    monitor_tables = []
    contrast_tables = []
    diagnosis_tables = []
    chance_tables = []
    sources = []
    primary_frames: dict[str, list[pd.DataFrame]] = {}
    for dataset, path in (("cifar10", args.cifar10), ("cifar100", args.cifar100)):
        raw, config = load_study(path)
        normalized = prepare(raw)
        locked, scores = score_map(normalized, config)
        frames = matched_frames(locked, scores)
        primary_frames[dataset] = frames
        monitor_tables.append(summarize_monitors(dataset, frames))
        contrast_tables.append(summarize_contrasts(dataset, frames))
        diagnosis_tables.append(diagnose_restricted(normalized, config, dataset))
        chance_tables.append(fault_chance(raw, config, dataset))
        sources.append({"dataset": dataset, "path": str(path.resolve()), "trace_sha256": sha256(path / "all_traces.csv")})

    pd.concat(monitor_tables, ignore_index=True).to_csv(args.output / "primary_monitor_metrics.csv", index=False)
    pd.concat(contrast_tables, ignore_index=True).to_csv(args.output / "primary_contrasts.csv", index=False)
    pd.concat(diagnosis_tables, ignore_index=True).to_csv(args.output / "restricted_diagnosis.csv", index=False)
    pd.concat(chance_tables, ignore_index=True).to_csv(args.output / "fault_transfer_chance.csv", index=False)

    split_frames: dict[str, list[pd.DataFrame]] = {}
    split_rows = []
    for name, path in (("seeds-5-14", args.cifar10), ("seeds-20-29", args.cifar10_split2), ("seeds-35-44", args.cifar10_split3)):
        raw, config = load_study(path)
        normalized = prepare(raw)
        locked, scores = score_map(normalized, config)
        frames = matched_frames(locked, scores)
        split_frames[name] = frames
        table = summarize_monitors("cifar10", frames)
        table.insert(1, "split", name)
        split_rows.append(table)
        sources.append({"dataset": f"cifar10-{name}", "path": str(path.resolve()), "trace_sha256": sha256(path / "all_traces.csv")})
    pd.concat(split_rows, ignore_index=True).to_csv(args.output / "multi_split_metrics.csv", index=False)
    nested_split_bootstrap(split_frames).to_csv(args.output / "nested_split_contrasts.csv", index=False)

    executed = args.output / "executed_analysis.py"
    shutil.copy2(Path(__file__).resolve(), executed)
    summary = {
        "status": "complete",
        "analysis_type": "registered supplemental clean-accept analysis",
        "random_seed": RNG_SEED,
        "position_draws": MATCH_DRAWS,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "restricted_internal_features": RESTRICTED,
        "sources": sources,
        "executed_analysis_sha256": sha256(executed),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

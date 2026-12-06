#!/usr/bin/env python3
"""Post-review sensitivity analyses over immutable v2 traces.

This script intentionally writes a new result directory and never mutates its
two source studies. Its outputs distinguish observed plug-in estimates from
cluster-bootstrap confidence intervals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


EXTERNAL = [
    "input_mean", "input_std", "entropy", "max_probability",
    "class_coverage", "prediction_change",
]
INTERNAL = [
    "update_ratio", "gradient_norm", "weight_norm", "representation_drift",
    "activation_participation_ratio", "optimizer_state_norm",
]
MONITORS = {
    "external-only": EXTERNAL,
    "internal-only": INTERNAL,
    "combined-full": EXTERNAL + INTERNAL,
}
RNG_SEED = 20260904
HORIZON = 5
FAULT_ANCHOR = 24
CALIBRATION_BATCHES = 8
MATCH_DRAWS = 5
BOOTSTRAP_DRAWS = 2000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_by_run(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for _, idx in out.groupby("run_id", sort=False).groups.items():
        group = out.loc[idx]
        base = group.loc[group.batch.lt(CALIBRATION_BATCHES), features]
        scale = base.std(ddof=0).replace(0, 1.0).fillna(1.0)
        out.loc[idx, features] = (group[features] - base.mean()) / (scale + 1e-8)
    return out


def add_future_label(frame: pd.DataFrame, label: str, future: str) -> pd.DataFrame:
    out = frame.copy()
    out[future] = 0
    for _, idx in out.groupby("run_id", sort=False).groups.items():
        values = out.loc[idx, label].to_numpy(dtype=int)
        out.loc[idx, future] = [values[i : i + HORIZON + 1].max() for i in range(len(values))]
    return out


def any_degradation_labels(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["any_degradation"] = 0
    for _, idx in out.groupby("run_id", sort=False).groups.items():
        group = out.loc[idx]
        baseline = float(group.loc[group.batch.lt(FAULT_ANCHOR), "accuracy"].mean())
        threshold = max(0.10, baseline - 0.15)
        rolling = group.accuracy.rolling(2, min_periods=1).mean()
        values = (rolling.lt(threshold) & group.batch.ge(27)).astype(int)
        out.loc[idx, "any_degradation"] = values.to_numpy()
    return add_future_label(out, "any_degradation", "future_any_degradation")


def sample_hold_all_internal(frame: pd.DataFrame, interval: int = 10) -> pd.DataFrame:
    out = frame.copy()
    for _, idx in out.groupby("run_id", sort=False).groups.items():
        group = out.loc[idx]
        observed = group[INTERNAL].where(group.batch.mod(interval).eq(0), np.nan).ffill().bfill()
        out.loc[idx, INTERNAL] = observed.to_numpy()
    return out


def fit_probabilities(train: pd.DataFrame, test: pd.DataFrame, features: list[str], label: str) -> np.ndarray:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0),
    )
    model.fit(train[features], train[label])
    return model.predict_proba(test[features])[:, 1]


def fit_nonlinear_external(train: pd.DataFrame, test: pd.DataFrame, label: str) -> np.ndarray:
    # Absolute standardized drift plus stream phase gives the external comparator
    # enough capacity to represent non-monotone corruption schedules.
    features = EXTERNAL + [f"abs_{x}" for x in EXTERNAL] + ["phase_sin", "phase_cos"]
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=0,
    )
    model.fit(train[features], train[label])
    return model.predict_proba(test[features])[:, 1]


def event_table(
    frame: pd.DataFrame,
    scores: np.ndarray,
    label: str,
    negative_ends: dict[str, int] | None,
) -> pd.DataFrame:
    values = frame[["run_id", "seed", "method", "scenario", "batch", label]].copy()
    values["score"] = scores
    records = []
    for run_id, group in values.groupby("run_id", sort=False):
        positive = group.loc[group[label].eq(1), "batch"]
        event_label = int(len(positive) > 0)
        end = int(positive.iloc[0]) if event_label else int(
            FAULT_ANCHOR if negative_ends is None else negative_ends[run_id]
        )
        window = group.loc[group.batch.between(end - HORIZON, end), "score"]
        records.append({
            "run_id": run_id,
            "seed": int(group.seed.iloc[0]),
            "method": group.method.iloc[0],
            "scenario": group.scenario.iloc[0],
            "cluster_id": f"seed{int(group.seed.iloc[0])}-{group.scenario.iloc[0]}",
            "event_label": event_label,
            "window_end": end,
            "event_score": float(window.max()),
        })
    return pd.DataFrame(records)


def sampled_negative_ends(frame: pd.DataFrame, label: str, rng: np.random.Generator) -> dict[str, int]:
    onset = {}
    positive_ends = []
    for run_id, group in frame.groupby("run_id", sort=False):
        hits = group.loc[group[label].eq(1), "batch"]
        if len(hits):
            value = int(hits.iloc[0])
            onset[run_id] = value
            positive_ends.append(value)
    if not positive_ends:
        raise RuntimeError(f"No positive event for {label}")
    return {
        run_id: onset.get(run_id, int(rng.choice(positive_ends)))
        for run_id in frame.run_id.unique()
    }


def bootstrap_delta(event_frames: list[pd.DataFrame], monitor: str, reference: str) -> tuple[float, float]:
    pivots = []
    metadata = None
    for events in event_frames:
        pivot = events.pivot(index="run_id", columns="monitor", values="event_score")
        pivots.append(pivot)
        if metadata is None:
            metadata = events.drop_duplicates("run_id").set_index("run_id").loc[pivot.index]
    assert metadata is not None
    clusters = metadata.cluster_id.unique()
    cluster_array = metadata.cluster_id.to_numpy()
    labels = metadata.event_label.to_numpy()
    rng = np.random.default_rng(RNG_SEED + 31)
    estimates = []
    for _ in range(BOOTSTRAP_DRAWS):
        chosen = clusters[rng.integers(0, len(clusters), len(clusters))]
        take = np.concatenate([np.flatnonzero(cluster_array == cluster) for cluster in chosen])
        y = labels[take]
        if np.unique(y).size < 2:
            continue
        differences = [
            average_precision_score(y, pivot[monitor].to_numpy()[take])
            - average_precision_score(y, pivot[reference].to_numpy()[take])
            for pivot in pivots
        ]
        estimates.append(float(np.mean(differences)))
    return float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))


def summarize_event_frames(dataset: str, endpoint: str, scheme: str, frames: list[pd.DataFrame]) -> list[dict]:
    records = []
    all_monitors = sorted(frames[0].monitor.unique())
    prevalence = float(frames[0].drop_duplicates("run_id").event_label.mean())
    for monitor in all_monitors:
        aps = []
        for frame in frames:
            part = frame[frame.monitor.eq(monitor)]
            aps.append(average_precision_score(part.event_label, part.event_score))
        records.append({
            "dataset": dataset, "endpoint": endpoint, "window_scheme": scheme,
            "monitor": monitor, "reference": "chance",
            "observed_auprc": float(np.mean(aps)), "observed_delta": float(np.mean(aps) - prevalence),
            "ci_low": np.nan, "ci_high": np.nan, "chance_auprc": prevalence,
            "position_draws": len(frames),
        })
    for monitor, reference in [
        ("combined-full", "external-only"),
        ("internal-only", "external-only"),
        ("combined-full", "sequential-risk-heuristic"),
        ("internal-only", "sequential-risk-heuristic"),
        ("all-internal-sampled-10", "external-only"),
        ("external-nonlinear-drift", "external-only"),
    ]:
        if monitor not in all_monitors or reference not in all_monitors:
            continue
        values = []
        for frame in frames:
            pivot = frame.pivot(index="run_id", columns="monitor", values="event_score")
            y = frame.drop_duplicates("run_id").set_index("run_id").loc[pivot.index, "event_label"]
            values.append(
                average_precision_score(y, pivot[monitor])
                - average_precision_score(y, pivot[reference])
            )
        low, high = bootstrap_delta(frames, monitor, reference)
        records.append({
            "dataset": dataset, "endpoint": endpoint, "window_scheme": scheme,
            "monitor": monitor, "reference": reference,
            "observed_auprc": np.nan, "observed_delta": float(np.mean(values)),
            "ci_low": low, "ci_high": high, "chance_auprc": prevalence,
            "position_draws": len(frames),
        })
    return records


def label_free_scores(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    internal = frame[INTERNAL].to_numpy(dtype=float)
    anchor = np.sqrt(np.square(internal).sum(axis=1))
    ph = np.zeros(len(frame), dtype=float)
    for _, idx in frame.groupby("run_id", sort=False).groups.items():
        ids = np.asarray(list(idx), dtype=int)
        values = anchor[ids]
        reference = float(np.mean(values[:CALIBRATION_BATCHES]))
        allowance = 0.05 * (float(np.std(values[:CALIBRATION_BATCHES])) + 1e-8)
        cumulative = running_min = 0.0
        for position, value in zip(ids, values):
            cumulative += value - reference - allowance
            running_min = min(running_min, cumulative)
            ph[position] = max(0.0, cumulative - running_min)
    return {"source-anchor-internal": anchor, "page-hinkley-internal": ph}


def trajectory_diagnostics(dataset: str, frame: pd.DataFrame) -> tuple[list[dict], list[dict], list[dict]]:
    similarities = []
    for (seed, scenario), group in frame.groupby(["seed", "scenario"], sort=False):
        left = group[group.method.eq("tent")].sort_values("batch")
        right = group[group.method.eq("sar")].sort_values("batch")
        if len(left) != len(right) or not len(left):
            continue
        for feature in ["accuracy", "entropy", "update_ratio", "gradient_norm", "weight_norm", "representation_drift", "optimizer_state_norm"]:
            a, b = left[feature].to_numpy(), right[feature].to_numpy()
            corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else float(a.tolist() == b.tolist())
            similarities.append({
                "dataset": dataset, "seed": seed, "scenario": scenario, "feature": feature,
                "pearson_r": corr, "exact_fraction": float(np.mean(a == b)),
                "mean_absolute_difference": float(np.mean(np.abs(a - b))),
            })
    timings = []
    for seed, group in frame.groupby("seed", sort=False):
        service = float(group.service_seconds.sum())
        timings.append({
            "dataset": dataset, "seed": int(seed),
            "service_seconds_per_batch": float(group.service_seconds.mean()),
            "telemetry_seconds_per_batch": float(group.telemetry_seconds.mean()),
            "telemetry_to_service_percent": 100 * float(group.telemetry_seconds.sum()) / max(service, 1e-12),
        })
    dynamics = []
    for method, group in frame[frame.seed.ge(5)].groupby("method", sort=False):
        vectors = []
        lag = []
        for _, run in group.groupby("run_id", sort=False):
            x = run.sort_values("batch")[INTERNAL].to_numpy(float)
            x = (x - x[:CALIBRATION_BATCHES].mean(0)) / (x[:CALIBRATION_BATCHES].std(0) + 1e-8)
            norm = np.linalg.norm(x, axis=1)
            if np.std(norm[:-1]) and np.std(norm[1:]):
                lag.append(float(np.corrcoef(norm[:-1], norm[1:])[0, 1]))
            vectors.append(x)
        matrix = np.vstack(vectors)
        covariance = np.cov(matrix, rowvar=False)
        eigenvalues = np.linalg.eigvalsh(covariance).clip(0)
        effective_dimension = float(eigenvalues.sum() ** 2 / max(np.square(eigenvalues).sum(), 1e-12))
        dynamics.append({
            "dataset": dataset, "method": method,
            "median_lag1_internal_departure": float(np.nanmedian(lag)),
            "effective_dimension_of_six": effective_dimension,
            "runs": int(group.run_id.nunique()),
        })
    return similarities, timings, dynamics


def analyze_dataset(dataset: str, study: Path) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    traces = pd.read_csv(study / "all_traces.csv")
    predictions = pd.read_csv(study / "detector_predictions.csv")
    traces = any_degradation_labels(traces)
    normalized = normalize_by_run(traces, EXTERNAL + INTERNAL)
    normalized["phase_sin"] = np.sin(4 * np.pi * normalized.batch / 59)
    normalized["phase_cos"] = np.cos(4 * np.pi * normalized.batch / 59)
    for feature in EXTERNAL:
        normalized[f"abs_{feature}"] = normalized[feature].abs()
    development = normalized.seed.lt(5)
    testing = normalized.seed.ge(5)

    # Reconstruct original learned scores and relabel the sequential object as a
    # heuristic because its example-level coverage assumptions are not met.
    base_scores = {}
    for name in ["external-only", "internal-only", "combined-full", "sequential-risk-cs"]:
        part = predictions[predictions.monitor.eq(name)].sort_values(["run_id", "batch"])
        base_scores[name.replace("sequential-risk-cs", "sequential-risk-heuristic")] = part.probability.to_numpy()
    locked = normalized.loc[testing].sort_values(["run_id", "batch"]).reset_index(drop=True)
    # Predictions have the same locked rows; assert alignment rather than assume.
    pred_key = predictions[predictions.monitor.eq("external-only")].sort_values(["run_id", "batch"])[["run_id", "batch"]].reset_index(drop=True)
    if not pred_key.equals(locked[["run_id", "batch"]]):
        raise RuntimeError(f"{dataset}: prediction/trace alignment mismatch")

    sampled = sample_hold_all_internal(normalized)
    sampled_scores = fit_probabilities(
        sampled.loc[development], sampled.loc[testing], EXTERNAL + INTERNAL, "future_incident"
    )
    nonlinear_scores = fit_nonlinear_external(
        normalized.loc[development], normalized.loc[testing], "future_incident"
    )
    score_map = {
        **base_scores,
        "all-internal-sampled-10": sampled_scores,
        "external-nonlinear-drift": nonlinear_scores,
        **label_free_scores(locked),
    }

    summaries = []
    registered = []
    for monitor, scores in score_map.items():
        registered.append(event_table(locked, scores, "incident", None).assign(monitor=monitor))
    summaries += summarize_event_frames(dataset, "injected-degradation", "registered-anchor-24", [pd.concat(registered)])

    rng = np.random.default_rng(RNG_SEED)
    matched_frames = []
    for _ in range(MATCH_DRAWS):
        ends = sampled_negative_ends(locked, "incident", rng)
        parts = [event_table(locked, scores, "incident", ends).assign(monitor=monitor) for monitor, scores in score_map.items()]
        matched_frames.append(pd.concat(parts, ignore_index=True))
    summaries += summarize_event_frames(dataset, "injected-degradation", "position-matched", matched_frames)

    # Any-degradation endpoint: supervised monitors are refitted to the new label.
    any_scores = {}
    for name, features in MONITORS.items():
        any_scores[name] = fit_probabilities(
            normalized.loc[development], normalized.loc[testing], features, "future_any_degradation"
        )
    any_scores["external-nonlinear-drift"] = fit_nonlinear_external(
        normalized.loc[development], normalized.loc[testing], "future_any_degradation"
    )
    any_scores.update(label_free_scores(locked))
    any_frames = []
    rng = np.random.default_rng(RNG_SEED + 1)
    for _ in range(MATCH_DRAWS):
        ends = sampled_negative_ends(locked, "any_degradation", rng)
        parts = [event_table(locked, scores, "any_degradation", ends).assign(monitor=monitor) for monitor, scores in any_scores.items()]
        any_frames.append(pd.concat(parts, ignore_index=True))
    summaries += summarize_event_frames(dataset, "any-degradation", "position-matched", any_frames)

    similarity, timing, dynamics = trajectory_diagnostics(dataset, traces)
    extras = {
        "matched_event_scores": pd.concat([x.assign(position_draw=i) for i, x in enumerate(matched_frames)]),
        "tent_sharpness_similarity": pd.DataFrame(similarity),
        "per_seed_timing": pd.DataFrame(timing),
        "dynamics_summary": pd.DataFrame(dynamics),
    }
    return summaries, extras


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar10", type=Path, required=True)
    parser.add_argument("--cifar100", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("Refusing to overwrite a non-empty analysis directory")
    args.output.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    extras: dict[str, list[pd.DataFrame]] = {}
    sources = []
    for dataset, study in [("cifar10", args.cifar10), ("cifar100", args.cifar100)]:
        summaries, current = analyze_dataset(dataset, study)
        all_summaries.extend(summaries)
        for name, table in current.items():
            extras.setdefault(name, []).append(table)
        sources.append({
            "dataset": dataset,
            "study": str(study.resolve()),
            "traces_sha256": sha256(study / "all_traces.csv"),
            "predictions_sha256": sha256(study / "detector_predictions.csv"),
        })
    pd.DataFrame(all_summaries).to_csv(args.output / "sensitivity_summary.csv", index=False)
    for name, tables in extras.items():
        pd.concat(tables, ignore_index=True).to_csv(args.output / f"{name}.csv", index=False)
    script_copy = args.output / "executed_analysis.py"
    shutil.copy2(Path(__file__).resolve(), script_copy)
    record = {
        "status": "complete",
        "analysis_type": "post-review exploratory sensitivity",
        "random_seed": RNG_SEED,
        "position_draws": MATCH_DRAWS,
        "cluster_bootstrap_draws": BOOTSTRAP_DRAWS,
        "sources": sources,
        "executed_analysis_sha256": sha256(script_copy),
    }
    (args.output / "analysis_source.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

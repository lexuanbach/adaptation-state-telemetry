"""Registered decisions 3 and 4 of the state-of-the-art baseline extension.

Decision 3 reports the combined-minus-external event-AUPRC difference separately for each added
adaptation path, using the monitors the extension analysis already fits on its development seeds.

Decision 4 is the out-of-family estimate: monitors are fit on the registered v2 traces, which
contain no stream from any added path, and evaluated on the added paths' locked test streams.

Both use whole seed--scenario cluster bootstrap, as registered. Nothing here modifies the locked
v2 analysis or the extension's own result directory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from neuralops.core import (  # noqa: E402
    EXTERNAL_FEATURES,
    INTERNAL_FEATURES,
    event_scores,
    normalize_by_calibration,
)

MONITORS = {
    "external-only": EXTERNAL_FEATURES,
    "internal-only": INTERNAL_FEATURES,
    "combined-full": EXTERNAL_FEATURES + INTERNAL_FEATURES,
}

parser = argparse.ArgumentParser()
parser.add_argument("--extension", type=Path, required=True, help="added-path result directory")
parser.add_argument("--extension-config", type=Path, required=True)
parser.add_argument("--registered", type=Path, required=True, help="locked v2 result directory")
parser.add_argument("--registered-config", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--draws", type=int, default=2000)
args = parser.parse_args()

extension_config = yaml.safe_load(args.extension_config.read_text())
registered_config = yaml.safe_load(args.registered_config.read_text())
features_all = EXTERNAL_FEATURES + INTERNAL_FEATURES

extension = normalize_by_calibration(
    pd.read_csv(args.extension / "all_traces.csv"), features_all, int(extension_config["calibration_batches"])
)
registered = normalize_by_calibration(
    pd.read_csv(args.registered / "all_traces.csv"), features_all, int(registered_config["calibration_batches"])
)

horizon = int(extension_config["future_horizon"])
anchor = int(extension_config["fault_batch"])
extension_development = extension[extension.seed.isin(extension_config["development_seeds"])]
extension_test = extension[extension.seed.isin(extension_config["test_seeds"])]
registered_development = registered[registered.seed.isin(registered_config["development_seeds"])]


def fit(train: pd.DataFrame, features: list[str]):
    estimator = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)
    )
    estimator.fit(train[features], train.future_incident)
    return estimator


def score_events(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """One event score per run and monitor, on the equal-opportunity window."""
    frames = []
    for name, features in MONITORS.items():
        probability = fit(train, features).predict_proba(test[features])[:, 1]
        frame = event_scores(test, probability, horizon, anchor)
        frame["monitor"] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def paired_delta(events: pd.DataFrame, monitor: str, reference: str, draws: int, seed: int) -> dict:
    """Cluster-bootstrap difference in event AUPRC between two monitors on identical runs."""
    scores = events.pivot(index="run_id", columns="monitor", values="event_score")
    metadata = events.drop_duplicates("run_id").set_index("run_id").loc[scores.index]
    labels = metadata["event_label"].to_numpy()
    cluster = metadata.cluster_id.to_numpy()
    clusters = metadata.cluster_id.unique()
    rng = np.random.default_rng(seed)
    observed = (
        average_precision_score(labels, scores[monitor].to_numpy())
        - average_precision_score(labels, scores[reference].to_numpy())
    )
    deltas = []
    for _ in range(draws):
        selected = clusters[rng.integers(0, len(clusters), len(clusters))]
        take = np.concatenate([np.flatnonzero(cluster == item) for item in selected])
        y = labels[take]
        if np.unique(y).size < 2:
            continue
        deltas.append(
            average_precision_score(y, scores[monitor].to_numpy()[take])
            - average_precision_score(y, scores[reference].to_numpy()[take])
        )
    return {
        "monitor": monitor,
        "reference": reference,
        "event_auprc": float(average_precision_score(labels, scores[monitor].to_numpy())),
        "reference_event_auprc": float(average_precision_score(labels, scores[reference].to_numpy())),
        "event_auprc_delta": observed,
        "bootstrap_mean_delta": float(np.mean(deltas)),
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
        "bootstrap_draws": len(deltas),
        "n_events": int(len(labels)),
        "n_incident_events": int(labels.sum()),
        "n_clusters": int(len(clusters)),
    }


records = []

# Decision 3: within-extension monitors, reported per added adaptation path.
within = score_events(extension_development, extension_test)
for scope, subset in [("all-added-paths", within)] + [
    (method, within[within.method == method]) for method in sorted(extension_test.method.unique())
]:
    for monitor in ("combined-full", "internal-only"):
        records.append({
            "decision": "3-per-family" if scope != "all-added-paths" else "1-2-pooled",
            "training": "extension-development-seeds",
            "evaluated_on": scope,
            **paired_delta(subset, monitor, "external-only", args.draws, 20260905),
        })

# Decision 4: monitors fit only on the registered paths, evaluated out of family.
across = score_events(registered_development, extension_test)
for scope, subset in [("all-added-paths", across)] + [
    (method, across[across.method == method]) for method in sorted(extension_test.method.unique())
]:
    for monitor in ("combined-full", "internal-only"):
        records.append({
            "decision": "4-out-of-family",
            "training": "registered-v2-development-seeds",
            "evaluated_on": scope,
            **paired_delta(subset, monitor, "external-only", args.draws, 20260906),
        })

table = pd.DataFrame(records)
args.output.mkdir(parents=True, exist_ok=True)
table.to_csv(args.output / "sota_extension_deltas.csv", index=False)
within.to_csv(args.output / "event_scores_within_extension.csv", index=False)
across.to_csv(args.output / "event_scores_out_of_family.csv", index=False)
(args.output / "inputs.json").write_text(json.dumps({
    "extension": str(args.extension),
    "extension_config": str(args.extension_config),
    "registered": str(args.registered),
    "registered_config": str(args.registered_config),
    "draws": args.draws,
    "added_methods": sorted(extension_test.method.unique().tolist()),
    "registered_methods": sorted(registered_development.method.unique().tolist()),
}, indent=2))
print(table.to_string(index=False))

#!/usr/bin/env python3
"""Run and analyze a fault-injection-free long-stream adaptation stress test."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neuralops.core import (
    CifarResNet18,
    _effective_rank,
    _entropy,
    _flatten,
    _optimizer_norm,
    _prediction_distribution_change,
    configure_tent,
    file_sha256,
    load_data,
    set_seed,
)


EXTERNAL = ["input_mean", "input_std", "entropy", "max_probability", "class_coverage", "prediction_change"]
INTERNAL = ["update_ratio", "gradient_norm", "weight_norm", "representation_drift", "activation_participation_ratio", "optimizer_state_norm"]


def canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_indices(labels: np.ndarray, seed: int, scenario: str, config: dict) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(labels == value) for value in range(10)]
    batches = []
    for batch in range(int(config["stream_batches"])):
        if scenario == "balanced_long" or batch < int(config["warmup_batches"]):
            classes = rng.integers(0, 10, int(config["batch_size"]))
        else:
            dominant = ((batch - int(config["warmup_batches"])) // int(config["shift_block_batches"])) % 10
            majority = rng.random(int(config["batch_size"])) < float(config["majority_probability"])
            classes = rng.integers(0, 10, int(config["batch_size"]))
            classes[majority] = dominant
        batches.append(np.asarray([rng.choice(by_class[value]) for value in classes], dtype=int))
    return batches


@torch.no_grad()
def source_counterfactual(source: torch.nn.Module, test, batches: list[np.ndarray], device: torch.device) -> list[float]:
    source = copy.deepcopy(source).to(device).eval()
    x_all, y_all = test.tensors
    values = []
    for selection in batches:
        x = x_all[torch.from_numpy(selection)].contiguous().to(device)
        y = y_all[torch.from_numpy(selection)].to(device)
        values.append(float((source(x).argmax(1) == y).float().mean()))
    return values


def run_method(source, test, batches, source_accuracy, method, scenario, seed, config, device) -> pd.DataFrame:
    set_seed(seed)
    model = copy.deepcopy(source).to(device)
    source_state = copy.deepcopy(model.state_dict())
    model.train()
    adaptive, optimizer = configure_tent(model, float(method["learning_rate"]))
    use_gradient = bool(method.get("gradient", True))
    monitored = list(adaptive)
    reference_feature = None
    previous_distribution = None
    rows = []
    x_all, y_all = test.tensors
    for batch, selection_np in enumerate(batches):
        selection = torch.from_numpy(selection_np)
        x = x_all[selection].contiguous().to(device)
        y = y_all[selection].contiguous().to(device)
        before = _flatten(monitored)
        started = time.perf_counter()
        logits, features = model(x, return_features=True)
        probabilities = logits.softmax(1)
        prediction = probabilities.argmax(1)
        entropy_values = _entropy(probabilities)
        optimizer.zero_grad(set_to_none=True)
        if use_gradient:
            entropy_values.mean().backward()
            grad_square = sum((p.grad.detach().float().norm() ** 2 for p in adaptive if p.grad is not None), torch.tensor(0.0, device=device))
            gradient_norm = float(torch.sqrt(grad_square))
            optimizer.step()
        else:
            gradient_norm = 0.0
        if bool(method["reset"]) and batch > 0 and batch % int(config["reset_period"]) == 0:
            model.load_state_dict(source_state)
            adaptive, optimizer = configure_tent(model, float(method["learning_rate"]))
            monitored = list(adaptive)
        service_seconds = time.perf_counter() - started
        after = _flatten(monitored)
        feature_mean = features.detach().mean(0).cpu()
        if reference_feature is None:
            reference_feature = feature_mean.clone()
        prediction_change, previous_distribution = _prediction_distribution_change(prediction, previous_distribution, 10)
        rows.append({
            "seed": seed, "method": method["name"], "scenario": scenario, "batch": batch,
            "gradient_update": int(use_gradient),
            "accuracy": float((prediction == y).float().mean()),
            "source_accuracy": source_accuracy[batch],
            "input_mean": float(x.mean()), "input_std": float(x.std()),
            "entropy": float(entropy_values.mean().detach()),
            "max_probability": float(probabilities.max(1).values.mean().detach()),
            "class_coverage": float(prediction.unique().numel() / 10),
            "prediction_change": prediction_change,
            "update_ratio": float((after - before).norm() / before.norm().clamp_min(1e-12)),
            "gradient_norm": gradient_norm, "weight_norm": float(after.norm()),
            "representation_drift": float((feature_mean - reference_feature).norm() / reference_feature.norm().clamp_min(1e-12)),
            "activation_participation_ratio": _effective_rank(features),
            "optimizer_state_norm": _optimizer_norm(optimizer),
            "service_seconds": service_seconds,
        })
    return pd.DataFrame(rows)


def add_incidents(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    out = frame.copy()
    out["incident"] = 0
    out["future_incident"] = 0
    horizon = int(config["future_horizon"])
    for _, idx in out.groupby("run_id", sort=False).groups.items():
        group = out.loc[idx]
        regret = (group.source_accuracy - group.accuracy).rolling(3, min_periods=3).mean()
        incident = (regret.gt(float(config["drop_margin"])) & group.batch.ge(int(config["warmup_batches"]))).astype(int)
        values = incident.to_numpy()
        out.loc[idx, "incident"] = values
        out.loc[idx, "future_incident"] = [values[i : i + horizon + 1].max() for i in range(len(values))]
    return out


def normalize(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    out = frame.copy()
    features = EXTERNAL + INTERNAL
    for _, idx in out.groupby("run_id", sort=False).groups.items():
        group = out.loc[idx]
        base = group[group.batch.lt(int(config["calibration_batches"]))][features]
        scale = base.std(ddof=0).replace(0, 1.0).fillna(1.0)
        out.loc[idx, features] = (group[features] - base.mean()) / (scale + 1e-8)
    return out


def event_scores(frame: pd.DataFrame, score: np.ndarray, ends: dict[str, int]) -> pd.DataFrame:
    values = frame.copy(); values["score"] = score
    rows = []
    for run_id, group in values.groupby("run_id", sort=False):
        hits = group.loc[group.incident.eq(1), "batch"]
        label = int(len(hits) > 0)
        end = int(hits.iloc[0]) if label else ends[run_id]
        rows.append({"run_id": run_id, "event_label": label, "event_score": float(group.loc[group.batch.between(end - 5, end), "score"].max())})
    return pd.DataFrame(rows)


def analyze(frame: pd.DataFrame, config: dict, output: Path) -> pd.DataFrame:
    values = normalize(frame, config)
    dev = values.seed.isin(config["development_seeds"])
    test = values.seed.isin(config["test_seeds"])
    train, locked = values.loc[dev], values.loc[test].reset_index(drop=True)
    score_map = {}
    for name, features in {"external-only": EXTERNAL, "internal-only": INTERNAL, "combined-full": EXTERNAL + INTERNAL}.items():
        if train.future_incident.nunique() < 2:
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0))
        model.fit(train[features], train.future_incident)
        score_map[name] = model.predict_proba(locked[features])[:, 1]
    score_map["source-anchor-internal"] = np.linalg.norm(locked[INTERNAL].to_numpy(float), axis=1)
    positive_onsets = []
    for _, group in locked.groupby("run_id", sort=False):
        hits = group.loc[group.incident.eq(1), "batch"]
        if len(hits): positive_onsets.append(int(hits.iloc[0]))
    rows = []
    if positive_onsets:
        rng = np.random.default_rng(20260904)
        for draw in range(5):
            ends = {run_id: int(rng.choice(positive_onsets)) for run_id in locked.run_id.unique()}
            for name, scores in score_map.items():
                events = event_scores(locked, scores, ends)
                y = events.event_label.to_numpy(); s = events.event_score.to_numpy()
                rows.append({
                    "monitor": name, "position_draw": draw, "event_auprc": average_precision_score(y, s),
                    "event_auroc": roc_auc_score(y, s) if np.unique(y).size == 2 else np.nan,
                    "chance_auprc": float(y.mean()), "events": len(y), "positive_events": int(y.sum()),
                })
    result = pd.DataFrame(rows)
    result.to_csv(output / "detector_metrics_by_draw.csv", index=False)
    if len(result):
        result.groupby("monitor", as_index=False).agg(
            event_auprc=("event_auprc", "mean"), event_auroc=("event_auroc", "mean"),
            chance_auprc=("chance_auprc", "first"), events=("events", "first"), positive_events=("positive_events", "first"),
        ).to_csv(output / "detector_metrics.csv", index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("Refusing to overwrite non-empty output")
    args.output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text())
    device = torch.device(config["device"] if config["device"] != "auto" else "cpu")
    set_seed(int(config["seed"]))
    _, test, model = load_data(config)
    checkpoint = Path(config["source_checkpoint"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    source = model.cpu().eval()
    x_all, y_all = test.tensors
    frames, ledger = [], []
    for seed in config["seeds"]:
        for scenario in config["scenarios"]:
            batches = make_indices(y_all.numpy(), int(seed), scenario, config)
            counterfactual = source_counterfactual(source, test, batches, device)
            for method in config["methods"]:
                run_id = f"seed{seed}-{method['name']}-{scenario}"
                started = time.time()
                trace = run_method(source, test, batches, counterfactual, method, scenario, int(seed), config, device)
                trace["run_id"] = run_id
                frames.append(trace)
                ledger.append({"run_id": run_id, "rows": len(trace), "seconds": time.time() - started})
                print(run_id, f"{ledger[-1]['seconds']:.1f}s", flush=True)
    all_traces = add_incidents(pd.concat(frames, ignore_index=True), config)
    all_traces.to_csv(args.output / "all_traces.csv", index=False)
    pd.DataFrame(ledger).to_csv(args.output / "run_ledger.csv", index=False)
    analyze(all_traces, config, args.output)
    shutil.copy2(Path(__file__).resolve(), args.output / "executed_runner.py")
    shutil.copy2(args.config, args.output / "resolved_config.yaml")
    source_record = {
        "status": "complete", "config_hash": canonical_hash(config),
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": file_sha256(checkpoint),
        "trace_sha256": file_sha256(args.output / "all_traces.csv"),
        "executed_runner_sha256": file_sha256(args.output / "executed_runner.py"),
        "device": str(device), "torch": torch.__version__, "runs": len(ledger), "rows": len(all_traces),
        "incident_streams": int(all_traces.groupby("run_id").incident.max().sum()),
    }
    (args.output / "summary.json").write_text(json.dumps(source_record, indent=2) + "\n")
    print(json.dumps(source_record, indent=2))


if __name__ == "__main__":
    main()

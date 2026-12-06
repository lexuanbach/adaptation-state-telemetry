#!/usr/bin/env python3
"""Thirty-repeat paired benchmark aligned with the restricted scored monitor."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from neuralops.core import CifarResNet18, _entropy, configure_tent, corrupt, file_sha256, load_data


MODES = ("base", "external", "restricted_s10", "restricted_full")
SAMPLING_INTERVAL = 10


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def effective_rank_device(features: torch.Tensor) -> torch.Tensor:
    centered = features.detach().float() - features.detach().float().mean(0, keepdim=True)
    covariance = centered.T @ centered / max(centered.shape[0] - 1, 1)
    trace = torch.trace(covariance)
    return trace.square() / covariance.square().sum().clamp_min(1e-12)


def run_loop(source, test, config: dict, device: torch.device, mode: str, seed: int) -> float:
    model = copy.deepcopy(source).to(device)
    adaptive, optimizer = configure_tent(model, float(config["adapt_learning_rate"]))
    x_all, _ = test.tensors
    batches = int(config["stream_batches"])
    batch_size = int(config["batch_size"])
    indices = np.random.default_rng(seed).integers(0, len(test), size=batches * batch_size)
    reference_feature = None
    previous_distribution = None
    held_internal = torch.zeros(2, device=device)
    sink = torch.zeros((), device=device)
    external_weights = torch.linspace(-0.25, 0.25, 6, device=device)
    restricted_weights = torch.linspace(-0.25, 0.25, 8, device=device)
    synchronize(device)
    started = time.perf_counter()
    for batch in range(batches):
        selection = torch.from_numpy(indices[batch * batch_size : (batch + 1) * batch_size])
        x = x_all[selection].to(device)
        x = corrupt(x, batch, batches, "benign_gradual", seed)
        logits, features = model(x, return_features=True)
        probabilities = logits.softmax(1)
        entropy = _entropy(probabilities)
        optimizer.zero_grad(set_to_none=True)
        entropy.mean().backward()
        optimizer.step()
        if mode == "base":
            continue
        prediction = probabilities.argmax(1)
        distribution = torch.bincount(prediction, minlength=logits.shape[1]).float() / max(len(prediction), 1)
        prediction_change = (
            torch.zeros((), device=device)
            if previous_distribution is None
            else 0.5 * (distribution - previous_distribution).abs().sum()
        )
        previous_distribution = distribution
        external = torch.stack([
            x.mean(), x.std(), entropy.mean().detach(),
            probabilities.max(1).values.mean().detach(),
            distribution.gt(0).float().mean(), prediction_change,
        ])
        if mode in {"restricted_full", "restricted_s10"}:
            observe = mode == "restricted_full" or batch % SAMPLING_INTERVAL == 0
            if observe:
                feature_mean = features.detach().mean(0)
                if reference_feature is None:
                    reference_feature = feature_mean.clone()
                held_internal = torch.stack([
                    (feature_mean - reference_feature).norm() / reference_feature.norm().clamp_min(1e-12),
                    effective_rank_device(features),
                ])
            telemetry = torch.cat([external, held_internal])
            sink = sink + torch.sigmoid(torch.dot(telemetry, restricted_weights))
        else:
            sink = sink + torch.sigmoid(torch.dot(external, external_weights))
    synchronize(device)
    elapsed = time.perf_counter() - started
    if sink.device.type != device.type:
        raise RuntimeError("detector sink left the requested device")
    return elapsed


def profile_components(source, test, config: dict, device: torch.device, seed: int = 88001) -> dict[str, float]:
    model = copy.deepcopy(source).to(device)
    adaptive, optimizer = configure_tent(model, float(config["adapt_learning_rate"]))
    x_all, _ = test.tensors
    batches = int(config["stream_batches"])
    batch_size = int(config["batch_size"])
    indices = np.random.default_rng(seed).integers(0, len(test), size=batches * batch_size)
    reference_feature = None
    previous_distribution = None
    held_internal = torch.zeros(2, device=device)
    weights = torch.linspace(-0.25, 0.25, 8, device=device)
    totals = {"adaptation": 0.0, "external_features": 0.0, "representation_drift": 0.0, "participation_ratio": 0.0, "detector_score": 0.0}
    observations = 0
    for batch in range(batches):
        selection = torch.from_numpy(indices[batch * batch_size : (batch + 1) * batch_size])
        x = corrupt(x_all[selection].to(device), batch, batches, "benign_gradual", seed)
        synchronize(device); started = time.perf_counter()
        logits, features = model(x, return_features=True)
        probabilities = logits.softmax(1); entropy = _entropy(probabilities)
        optimizer.zero_grad(set_to_none=True); entropy.mean().backward(); optimizer.step()
        synchronize(device); totals["adaptation"] += time.perf_counter() - started

        started = time.perf_counter()
        prediction = probabilities.argmax(1)
        distribution = torch.bincount(prediction, minlength=logits.shape[1]).float() / max(len(prediction), 1)
        prediction_change = torch.zeros((), device=device) if previous_distribution is None else 0.5 * (distribution - previous_distribution).abs().sum()
        previous_distribution = distribution
        external = torch.stack([x.mean(), x.std(), entropy.mean().detach(), probabilities.max(1).values.mean().detach(), distribution.gt(0).float().mean(), prediction_change])
        synchronize(device); totals["external_features"] += time.perf_counter() - started

        if batch % SAMPLING_INTERVAL == 0:
            observations += 1
            started = time.perf_counter()
            feature_mean = features.detach().mean(0)
            if reference_feature is None:
                reference_feature = feature_mean.clone()
            representation = (feature_mean - reference_feature).norm() / reference_feature.norm().clamp_min(1e-12)
            synchronize(device); totals["representation_drift"] += time.perf_counter() - started
            started = time.perf_counter()
            participation = effective_rank_device(features)
            synchronize(device); totals["participation_ratio"] += time.perf_counter() - started
            held_internal = torch.stack([representation, participation])
        started = time.perf_counter()
        _ = torch.sigmoid(torch.dot(torch.cat([external, held_internal]), weights))
        synchronize(device); totals["detector_score"] += time.perf_counter() - started
    result = {f"{name}_ms_per_batch": 1000 * seconds / batches for name, seconds in totals.items()}
    result["internal_observations"] = observations
    result["participation_covariance_workspace_bytes"] = 512 * 512 * 4
    result["persistent_telemetry_tensor_bytes"] = 8 * 4
    return result


def summarize(frame: pd.DataFrame, config: dict, device: torch.device, profile: dict) -> dict:
    result = {
        "dataset": config["dataset"],
        "backbone": config.get("backbone", "resnet18"),
        "device": str(device),
        "repeats": len(frame),
        "stream_batches_per_repeat": int(config["stream_batches"]),
        "sampling_interval": SAMPLING_INTERVAL,
        "profile": profile,
        "logical_payload_bytes_per_batch": {
            "external": 48.0,
            "restricted_full": 64.0,
            "restricted_s10_mean": 49.6,
        },
    }
    for mode in MODES:
        values = 1000 * frame[f"{mode}_seconds"] / int(config["stream_batches"])
        result[f"{mode}_median_ms_per_batch"] = float(values.median())
        result[f"{mode}_interval_ms_per_batch"] = [float(values.quantile(0.025)), float(values.quantile(0.975))]
    for mode in ("restricted_s10", "restricted_full"):
        marginal_ms = 1000 * (frame[f"{mode}_seconds"] - frame.external_seconds) / int(config["stream_batches"])
        marginal_pct = 100 * (frame[f"{mode}_seconds"] - frame.external_seconds) / frame.external_seconds
        result[f"{mode}_marginal_median_ms_per_batch"] = float(marginal_ms.median())
        result[f"{mode}_marginal_interval_ms_per_batch"] = [float(marginal_ms.quantile(0.025)), float(marginal_ms.quantile(0.975))]
        result[f"{mode}_marginal_median_percent"] = float(marginal_pct.median())
        result[f"{mode}_marginal_interval_percent"] = [float(marginal_pct.quantile(0.025)), float(marginal_pct.quantile(0.975))]
    result["marginal_sampled10_gate_at_most_5_percent"] = bool(result["restricted_s10_marginal_median_percent"] <= 5.0)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError("Refusing to overwrite output")
    config = yaml.safe_load(args.config.read_text())
    device = choose_device(args.device)
    _, test, model = load_data(config)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    rows = []
    for mode in MODES:
        run_loop(model, test, config, device, mode, 99000)
    for repeat in range(args.repeats):
        order = MODES if repeat % 2 == 0 else tuple(reversed(MODES))
        observations = {}
        for mode in order:
            observations[mode] = run_loop(model, test, config, device, mode, 100000 + repeat)
        row = {"repeat": repeat, **{f"{mode}_seconds": observations[mode] for mode in MODES}}
        for mode in ("restricted_s10", "restricted_full"):
            row[f"{mode}_marginal_ms_per_batch"] = 1000 * (observations[mode] - observations["external"]) / int(config["stream_batches"])
            row[f"{mode}_marginal_percent"] = 100 * (observations[mode] - observations["external"]) / observations["external"]
        rows.append(row)
        print(config["dataset"], repeat + 1, "/", args.repeats, flush=True)
    frame = pd.DataFrame(rows)
    profile = profile_components(model, test, config, device)
    args.output.mkdir(parents=True)
    frame.to_csv(args.output / "paired_repeats.csv", index=False)
    summary = summarize(frame, config, device, profile)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    executed = args.output / "executed_benchmark.py"
    shutil.copy2(Path(__file__).resolve(), executed)
    provenance = {
        "status": "complete", "python": platform.python_version(), "torch": torch.__version__,
        "platform": platform.platform(), "machine": platform.machine(), "device": str(device),
        "config_sha256": file_sha256(args.config), "checkpoint_sha256": file_sha256(args.checkpoint),
        "executed_benchmark_sha256": file_sha256(executed),
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

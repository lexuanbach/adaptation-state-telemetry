#!/usr/bin/env python3
"""Paired end-to-end A/B benchmark for NeuralOps telemetry overhead."""

from __future__ import annotations

import argparse
import copy
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from neuralops.core import (
    EXTERNAL_FEATURES,
    INTERNAL_FEATURES,
    _effective_rank,
    _entropy,
    _flatten,
    _monitored_parameters,
    _optimizer_norm,
    _prediction_distribution_change,
    _synchronize,
    canonical_hash,
    configure_tent,
    corrupt,
    file_sha256,
    load_data,
)


def run_loop(
    source: torch.nn.Module,
    test: torch.utils.data.TensorDataset,
    config: dict,
    device: torch.device,
    mode: str,
    seed: int,
    sampling_interval: int = 10,
) -> tuple[float, int]:
    model = copy.deepcopy(source).to(device)
    adaptive, optimizer = configure_tent(model, float(config["adapt_learning_rate"]))
    monitored = _monitored_parameters(model, adaptive)
    x_all, y_all = test.tensors
    batches = int(config["stream_batches"])
    batch_size = int(config["batch_size"])
    indices = np.random.default_rng(seed).integers(0, len(test), size=batches * batch_size)
    reference_feature = None
    previous_distribution = None
    held_internal = [0.0] * len(INTERNAL_FEATURES)
    sink = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(device)
    started = time.perf_counter()
    for batch in range(batches):
        selection = torch.from_numpy(indices[batch * batch_size : (batch + 1) * batch_size])
        x = x_all[selection].to(device)
        x = corrupt(x, batch, batches, "benign_gradual", seed)
        observe_internal = mode == "full" or (mode == "sampled10" and batch % sampling_interval == 0)
        before = _flatten(monitored) if observe_internal else None
        logits, features = model(x, return_features=True)
        probabilities = logits.softmax(1)
        entropy = _entropy(probabilities)
        optimizer.zero_grad(set_to_none=True)
        entropy.mean().backward()
        gradient_norm = 0.0
        if observe_internal:
            grad_square = sum(
                (
                    parameter.grad.detach().float().norm() ** 2
                    for parameter in adaptive
                    if parameter.grad is not None
                ),
                torch.tensor(0.0, device=device),
            )
            gradient_norm = float(torch.sqrt(grad_square))
        optimizer.step()
        if mode in {"external", "full", "sampled10"}:
            prediction = probabilities.argmax(1)
            prediction_change, previous_distribution = _prediction_distribution_change(
                prediction, previous_distribution, logits.shape[1]
            )
            external = [
                float(x.mean()),
                float(x.std()),
                float(entropy.mean().detach()),
                float(probabilities.max(1).values.mean().detach()),
                float(prediction.unique().numel() / logits.shape[1]),
                prediction_change,
            ]
            telemetry = external
            if observe_internal:
                after = _flatten(monitored)
                feature_mean = features.detach().mean(0).cpu()
                if reference_feature is None:
                    reference_feature = feature_mean.clone()
                held_internal = [
                    float((after - before).norm() / before.norm().clamp_min(1e-12)),
                    gradient_norm,
                    float(after.norm()),
                    float((feature_mean - reference_feature).norm() / reference_feature.norm().clamp_min(1e-12)),
                    _effective_rank(features),
                    _optimizer_norm(optimizer),
                ]
            if mode in {"full", "sampled10"}:
                telemetry += held_internal
            # Deterministic scalar logistic-regression inference with the same
            # dimensionality as the corresponding deployed monitor.
            weights = np.linspace(-0.25, 0.25, len(telemetry))
            logit = float(np.dot(np.asarray(telemetry), weights))
            sink += 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
    _synchronize(device)
    elapsed = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    if sink == float("inf"):
        raise RuntimeError("unreachable telemetry sink")
    return elapsed, peak


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    with args.config.open() as handle:
        config = yaml.safe_load(handle)
    script_path = Path(__file__).resolve()
    core_path = Path(__file__).resolve().parent / "src" / "neuralops" / "core.py"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test, model = load_data(config)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    rows = []
    # One unrecorded warm-up for kernels and allocators.
    for mode in ("base", "external", "full", "sampled10"):
        run_loop(model, test, config, device, mode, 9990)
    for repeat in range(args.repeats):
        order = (
            ("base", "external", "sampled10", "full")
            if repeat % 2 == 0
            else ("full", "sampled10", "external", "base")
        )
        observations = {}
        for mode in order:
            elapsed, peak = run_loop(model, test, config, device, mode, 10000 + repeat)
            observations[mode] = (elapsed, peak)
        base_seconds, base_peak = observations["base"]
        external_seconds, external_peak = observations["external"]
        full_seconds, full_peak = observations["full"]
        sampled_seconds, sampled_peak = observations["sampled10"]
        rows.append({
            "repeat": repeat,
            "base_seconds": base_seconds,
            "external_seconds": external_seconds,
            "full_seconds": full_seconds,
            "sampled10_seconds": sampled_seconds,
            "paired_external_overhead_percent": 100.0 * (external_seconds - base_seconds) / base_seconds,
            "paired_overhead_percent": 100.0 * (full_seconds - base_seconds) / base_seconds,
            "paired_sampled10_overhead_percent": 100.0 * (sampled_seconds - base_seconds) / base_seconds,
            "base_peak_bytes": base_peak,
            "external_peak_bytes": external_peak,
            "full_peak_bytes": full_peak,
            "sampled10_peak_bytes": sampled_peak,
            "external_peak_memory_delta_bytes": external_peak - base_peak,
            "peak_memory_delta_bytes": full_peak - base_peak,
            "sampled10_peak_memory_delta_bytes": sampled_peak - base_peak,
        })
    frame = pd.DataFrame(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(args.output / "overhead_repeats.csv", index=False)
    summary = {
        "dataset": config["dataset"],
        "backbone": config.get("backbone", "compact"),
        "method": "tent",
        "repeats": args.repeats,
        "stream_batches_per_repeat": int(config["stream_batches"]),
        "median_external_overhead_percent": float(frame.paired_external_overhead_percent.median()),
        "external_overhead_ci_percent": [
            float(frame.paired_external_overhead_percent.quantile(0.025)),
            float(frame.paired_external_overhead_percent.quantile(0.975)),
        ],
        "median_overhead_percent": float(frame.paired_overhead_percent.median()),
        "overhead_ci_percent": [
            float(frame.paired_overhead_percent.quantile(0.025)),
            float(frame.paired_overhead_percent.quantile(0.975)),
        ],
        "median_sampled10_overhead_percent": float(frame.paired_sampled10_overhead_percent.median()),
        "sampled10_overhead_ci_percent": [
            float(frame.paired_sampled10_overhead_percent.quantile(0.025)),
            float(frame.paired_sampled10_overhead_percent.quantile(0.975)),
        ],
        "median_peak_memory_delta_bytes": int(frame.peak_memory_delta_bytes.median()),
        "median_external_peak_memory_delta_bytes": int(frame.external_peak_memory_delta_bytes.median()),
        "median_sampled10_peak_memory_delta_bytes": int(frame.sampled10_peak_memory_delta_bytes.median()),
        "external_payload_bytes_per_batch": 8 * len(EXTERNAL_FEATURES),
        "telemetry_payload_bytes_per_batch": 8 * (len(EXTERNAL_FEATURES) + len(INTERNAL_FEATURES)),
        "sampled10_new_payload_bytes_per_batch_mean": 8 * (
            len(EXTERNAL_FEATURES) + len(INTERNAL_FEATURES) / 10
        ),
        "sampling_interval": 10,
        "detector_inference": "deterministic scalar logistic score included in external and full paths",
        "excluded": "remote export and tabular serialization",
        "scientific_gate": {
            "sampled10_median_at_most_5_percent": bool(
                frame.paired_sampled10_overhead_percent.median() <= 5.0
            ),
            "sampled10_empirical_upper_at_most_10_percent": bool(
                frame.paired_sampled10_overhead_percent.quantile(0.975) <= 10.0
            ),
        },
    }
    summary["scientific_gate"]["pass"] = all(summary["scientific_gate"].values())
    shutil.copy2(script_path, args.output / "executed_benchmark.py")
    provenance = {
        "benchmark_script_sha256": file_sha256(script_path),
        "executed_benchmark_sha256": file_sha256(args.output / "executed_benchmark.py"),
        "core_sha256": file_sha256(core_path),
        "config_path": str(args.config.resolve()),
        "config_file_sha256": file_sha256(args.config),
        "canonical_config_hash": canonical_hash(config),
        "checkpoint_path": str(args.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device_type": device.type,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

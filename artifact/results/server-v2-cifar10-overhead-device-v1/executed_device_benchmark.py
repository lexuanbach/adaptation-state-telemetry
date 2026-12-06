#!/usr/bin/env python3
"""R2b paired benchmark with device-resident telemetry and detector scoring."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

import benchmark_overhead as base_benchmark
from neuralops.core import (
    EXTERNAL_FEATURES,
    INTERNAL_FEATURES,
    _entropy,
    _monitored_parameters,
    _synchronize,
    configure_tent,
    corrupt,
    file_sha256,
)


def flatten_device(parameters: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    values = [parameter.detach().reshape(-1) for parameter in parameters]
    return torch.cat(values) if values else torch.zeros(1, device=device)


def optimizer_norm_device(
    optimizer: torch.optim.Optimizer | None, device: torch.device
) -> torch.Tensor:
    values = []
    if optimizer is not None:
        for state in optimizer.state.values():
            for value in state.values():
                if torch.is_tensor(value):
                    values.append(value.detach().float().square().sum())
    return torch.sqrt(torch.stack(values).sum()) if values else torch.zeros((), device=device)


def effective_rank_device(features: torch.Tensor) -> torch.Tensor:
    centered = features.detach().float() - features.detach().float().mean(0, keepdim=True)
    covariance = centered.T @ centered / max(centered.shape[0] - 1, 1)
    trace = torch.trace(covariance)
    return trace.square() / covariance.square().sum().clamp_min(1e-12)


def matches_requested_device(actual: torch.device, requested: torch.device) -> bool:
    """Treat an unspecified CUDA index as the runtime-selected CUDA device."""
    return actual.type == requested.type and (
        requested.index is None or actual.index == requested.index
    )


def run_loop_device(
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
    x_all, _ = test.tensors
    batches = int(config["stream_batches"])
    batch_size = int(config["batch_size"])
    indices = np.random.default_rng(seed).integers(0, len(test), size=batches * batch_size)
    reference_feature = None
    previous_distribution = None
    held_internal = torch.zeros(len(INTERNAL_FEATURES), device=device)
    sink = torch.zeros((), device=device)
    external_weights = torch.linspace(-0.25, 0.25, len(EXTERNAL_FEATURES), device=device)
    combined_weights = torch.linspace(
        -0.25, 0.25, len(EXTERNAL_FEATURES) + len(INTERNAL_FEATURES), device=device
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(device)
    started = time.perf_counter()
    for batch in range(batches):
        selection = torch.from_numpy(indices[batch * batch_size : (batch + 1) * batch_size])
        x = x_all[selection].to(device)
        x = corrupt(x, batch, batches, "benign_gradual", seed)
        observe_internal = mode == "full" or (
            mode == "sampled10" and batch % sampling_interval == 0
        )
        before = flatten_device(monitored, device) if observe_internal else None
        logits, features = model(x, return_features=True)
        probabilities = logits.softmax(1)
        entropy = _entropy(probabilities)
        optimizer.zero_grad(set_to_none=True)
        entropy.mean().backward()
        gradient_norm = torch.zeros((), device=device)
        if observe_internal:
            gradients = [
                parameter.grad.detach().float().square().sum()
                for parameter in adaptive
                if parameter.grad is not None
            ]
            if gradients:
                gradient_norm = torch.sqrt(torch.stack(gradients).sum())
        optimizer.step()
        if mode in {"external", "full", "sampled10"}:
            prediction = probabilities.argmax(1)
            distribution = torch.bincount(
                prediction, minlength=logits.shape[1]
            ).float() / max(len(prediction), 1)
            prediction_change = (
                torch.zeros((), device=device)
                if previous_distribution is None
                else 0.5 * (distribution - previous_distribution).abs().sum()
            )
            previous_distribution = distribution
            external = torch.stack([
                x.mean(),
                x.std(),
                entropy.mean().detach(),
                probabilities.max(1).values.mean().detach(),
                distribution.gt(0).float().mean(),
                prediction_change,
            ])
            if observe_internal:
                assert before is not None
                after = flatten_device(monitored, device)
                feature_mean = features.detach().mean(0)
                if reference_feature is None:
                    reference_feature = feature_mean.clone()
                held_internal = torch.stack([
                    (after - before).norm() / before.norm().clamp_min(1e-12),
                    gradient_norm,
                    after.norm(),
                    (feature_mean - reference_feature).norm()
                    / reference_feature.norm().clamp_min(1e-12),
                    effective_rank_device(features),
                    optimizer_norm_device(optimizer, device),
                ])
            telemetry = (
                torch.cat([external, held_internal])
                if mode in {"full", "sampled10"}
                else external
            )
            weights = (
                combined_weights
                if mode in {"full", "sampled10"}
                else external_weights
            )
            sink = sink + torch.sigmoid(torch.dot(telemetry, weights))
    _synchronize(device)
    elapsed = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    # Keep the detector reduction live without synchronizing it to Python.
    if not matches_requested_device(sink.device, device):
        raise RuntimeError("telemetry sink moved off the registered device")
    return elapsed, peak


def argument_value(name: str) -> Path:
    try:
        return Path(sys.argv[sys.argv.index(name) + 1])
    except (ValueError, IndexError) as exc:
        raise SystemExit(f"{name} is required") from exc


def main() -> None:
    output = argument_value("--output")
    base_benchmark.run_loop = run_loop_device
    base_benchmark.main()
    executed = output / "executed_device_benchmark.py"
    shutil.copy2(Path(__file__).resolve(), executed)
    provenance_path = output / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance.update({
        "executed_device_benchmark_sha256": file_sha256(executed),
        "overhead_repair_variant": "R2b-device-resident-telemetry",
    })
    provenance_path.write_text(json.dumps(provenance, indent=2))
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update({
        "execution_architecture": "device-resident telemetry and scalar detector score",
        "request_path_host_transfers": 0,
        "export_policy": "remote export and tabular serialization remain off the timed request path",
    })
    summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

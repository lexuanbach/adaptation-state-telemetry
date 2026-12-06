import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.data import TensorDataset

_SPEC = importlib.util.spec_from_file_location(
    "benchmark_overhead", Path(__file__).resolve().parents[1] / "benchmark_overhead.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_BENCHMARK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BENCHMARK)
run_loop = _BENCHMARK.run_loop

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_overhead_device import matches_requested_device, run_loop_device


class TinyTelemetryNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(3)
        self.classifier = nn.Linear(3, 3)

    def forward(self, x, return_features=False):
        features = self.bn(x).mean((2, 3))
        logits = self.classifier(features)
        return (logits, features) if return_features else logits


def test_all_paired_overhead_paths_execute_on_the_same_stream():
    generator = torch.Generator().manual_seed(7)
    x = torch.rand(8, 3, 4, 4, generator=generator)
    y = torch.arange(8) % 3
    data = TensorDataset(x, y)
    config = {
        "adapt_learning_rate": 1e-3,
        "stream_batches": 2,
        "batch_size": 2,
    }
    model = TinyTelemetryNet()
    for mode in ("base", "external", "sampled10", "full"):
        elapsed, peak = run_loop(model, data, config, torch.device("cpu"), mode, seed=11)
        assert elapsed >= 0.0
        assert peak == 0


def test_internal_path_computes_gradient_norm_instead_of_using_a_placeholder():
    source = (Path(__file__).resolve().parents[1] / "benchmark_overhead.py").read_text()
    assert "gradient_norm = float(torch.sqrt(grad_square))" in source
    assert "gradient_norm," in source


def test_device_resident_paths_execute_without_host_scalar_extraction():
    generator = torch.Generator().manual_seed(8)
    x = torch.rand(8, 3, 4, 4, generator=generator)
    y = torch.arange(8) % 3
    data = TensorDataset(x, y)
    config = {
        "adapt_learning_rate": 1e-3,
        "stream_batches": 2,
        "batch_size": 2,
    }
    model = TinyTelemetryNet()
    for mode in ("base", "external", "sampled10", "full"):
        elapsed, peak = run_loop_device(
            model, data, config, torch.device("cpu"), mode, seed=12
        )
        assert elapsed >= 0.0
        assert peak == 0
    source = (
        Path(__file__).resolve().parents[1] / "benchmark_overhead_device.py"
    ).read_text()
    run_loop_source = source.split("def run_loop_device", 1)[1].split(
        "def argument_value", 1
    )[0]
    assert ".cpu()" not in run_loop_source
    assert ".item()" not in run_loop_source


def test_unspecified_cuda_index_accepts_the_runtime_selected_device():
    assert matches_requested_device(torch.device("cuda:0"), torch.device("cuda"))
    assert matches_requested_device(torch.device("cuda:1"), torch.device("cuda"))
    assert matches_requested_device(torch.device("cuda:1"), torch.device("cuda:1"))
    assert not matches_requested_device(torch.device("cuda:0"), torch.device("cuda:1"))
    assert not matches_requested_device(torch.device("cpu"), torch.device("cuda"))

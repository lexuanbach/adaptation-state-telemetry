import numpy as np
import pandas as pd

from neuralops.repair import BenignTailFusion
from neuralops.repair_lag import LagAwareBenignTailFusion


def test_benign_tail_detects_unsigned_departure_and_preserves_supervised_score():
    benign = pd.DataFrame({
        "telemetry": np.linspace(-0.5, 0.5, 101),
        "run_id": ["benign"] * 101,
        "batch": np.arange(101),
    })
    repair = BenignTailFusion(["telemetry"]).fit(benign)
    evaluation = pd.DataFrame({
        "telemetry": [-4.0, -4.0, 0.0, 4.0, 4.0],
        "run_id": ["stream"] * 5,
        "batch": np.arange(5),
    })
    supervised = np.array([0.01, 0.01, 0.2, 0.95, 0.95])
    tail = repair.anomaly_tail(evaluation)
    external = np.array([0.04, 0.04, 0.2, 0.81, 0.81])
    fused = repair.fuse(supervised, external, evaluation)
    assert tail.tolist() == [0.0, 1.0, 0.0, 0.0, 1.0]
    assert fused[0] == supervised[0]
    assert fused[1] == 0.2
    assert fused[2] == supervised[2]
    assert fused[4] >= supervised[4]


def test_benign_tail_threshold_is_determined_only_by_reference_count():
    benign = pd.DataFrame({
        "a": np.arange(20),
        "b": np.arange(20) ** 2,
        "run_id": ["benign"] * 20,
        "batch": np.arange(20),
    })
    repair = BenignTailFusion(["a", "b"]).fit(benign)
    assert repair.tail_threshold == 0.95
    assert repair.specification()["outcome_tuned_hyperparameters"] == 0


def test_lag_aware_external_max_is_causal_and_run_local():
    frame = pd.DataFrame({
        "run_id": ["a"] * 7 + ["b"] * 2,
        "batch": list(range(7)) + [0, 1],
    })
    external = np.array([0.1, 0.9, 0.2, 0.1, 0.1, 0.1, 0.1, 0.7, 0.2])
    repair = LagAwareBenignTailFusion(["unused"])
    observed = repair.causal_external_max(external, frame)
    assert observed[:7].tolist() == [0.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
    assert observed[7:].tolist() == [0.7, 0.7]


def test_lag_aware_fusion_can_align_prior_external_and_later_internal_evidence():
    benign = pd.DataFrame({
        "telemetry": np.linspace(-0.5, 0.5, 101),
        "run_id": ["benign"] * 101,
        "batch": np.arange(101),
    })
    repair = LagAwareBenignTailFusion(["telemetry"]).fit(benign)
    evaluation = pd.DataFrame({
        "telemetry": [0.0, 0.0, 4.0, 4.0],
        "run_id": ["stream"] * 4,
        "batch": np.arange(4),
    })
    supervised = np.full(4, 0.1)
    external = np.array([0.81, 0.05, 0.05, 0.05])
    fused = repair.fuse(supervised, external, evaluation)
    assert fused[-1] == 0.9

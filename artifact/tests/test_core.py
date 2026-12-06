import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from neuralops.core import (
    EXTERNAL_FEATURES,
    INTERNAL_FEATURES,
    canonical_hash,
    expected_calibration_error,
    event_scores,
    _sample_and_hold,
    _prediction_distribution_change,
    split_monitor_calibration,
    _sequential_lower_bound,
    split_source_calibration,
    CifarResNet18,
    _atc_threshold,
    _mano_score,
    file_sha256,
    verify_result,
)


def test_config_hash_is_order_invariant():
    assert canonical_hash({"a": 1, "b": 2}) == canonical_hash({"b": 2, "a": 1})


def test_detector_features_do_not_include_outcomes_or_identifiers():
    forbidden = {"accuracy", "incident", "future_incident", "fault_active", "scenario", "seed", "method", "action"}
    assert not forbidden.intersection(EXTERNAL_FEATURES + INTERNAL_FEATURES)


def test_ece_is_zero_for_perfect_two_bin_predictions():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, p, bins=2) == 0.0


def test_trace_schema_feature_groups_are_distinct():
    assert not set(EXTERNAL_FEATURES).intersection(INTERNAL_FEATURES)
    assert len(pd.Index(EXTERNAL_FEATURES + INTERNAL_FEATURES).unique()) == 12


def test_registered_feature_count_is_stable():
    assert len(EXTERNAL_FEATURES) == 6
    assert len(INTERNAL_FEATURES) == 6


def test_event_score_uses_only_warning_horizon():
    frame = pd.DataFrame({
        "run_id": ["a"] * 8,
        "seed": [0] * 8,
        "method": ["tent"] * 8,
        "scenario": ["fault"] * 8,
        "batch": list(range(8)),
        "incident": [0, 0, 0, 0, 0, 1, 1, 1],
    })
    probabilities = np.array([0.99, 0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 0.9])
    result = event_scores(frame, probabilities, horizon=2, anchor_batch=5)
    assert result.iloc[0].event_score == 0.5


def test_nonincident_event_score_uses_equal_length_anchor_window():
    frame = pd.DataFrame({
        "run_id": ["a"] * 8,
        "seed": [0] * 8,
        "method": ["tent"] * 8,
        "scenario": ["benign"] * 8,
        "batch": list(range(8)),
        "incident": [0] * 8,
    })
    probabilities = np.array([0.99, 0.98, 0.1, 0.2, 0.3, 0.4, 0.95, 0.96])
    result = event_scores(frame, probabilities, horizon=2, anchor_batch=5)
    assert result.iloc[0].event_score == 0.4


def test_sample_and_hold_never_uses_a_future_observation():
    frame = pd.DataFrame({
        "run_id": ["a"] * 7,
        "batch": list(range(7)),
        "rank": [10, 11, 12, 13, 14, 20, 21],
    })
    result = _sample_and_hold(frame, "rank", interval=5)
    assert result["rank"].tolist() == [10, 10, 10, 10, 10, 20, 20]


def test_prediction_change_compares_class_distributions_not_sample_positions():
    first = torch.tensor([0, 0, 1, 1])
    reordered = torch.tensor([1, 1, 0, 0])
    changed = torch.tensor([0, 0, 0, 0])
    initial_change, distribution = _prediction_distribution_change(first, None, 2)
    reorder_change, _ = _prediction_distribution_change(reordered, distribution, 2)
    shifted_change, _ = _prediction_distribution_change(changed, distribution, 2)
    assert initial_change == 0.0
    assert reorder_change == 0.0
    assert shifted_change == 0.5


def test_verify_result_checks_registered_trace_digests(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    trace = pd.DataFrame({"run_id": ["r1"], "config_hash": ["abc"], "value": [1.0]})
    trace.to_csv(traces / "r1.csv", index=False)
    trace.to_csv(tmp_path / "all_traces.csv", index=False)
    pd.DataFrame({
        "run_id": ["r1"], "status": ["complete"], "rows": [1],
        "trace_sha256": [file_sha256(traces / "r1.csv")], "config_hash": ["abc"],
    }).to_csv(tmp_path / "run_ledger.csv", index=False)
    # The stricter verifier also rejects incomplete registered result packages.
    report = verify_result(tmp_path)
    assert report["status"] == "fail"
    assert any("missing registered output" in failure for failure in report["failures"])


def test_alpha_spending_lower_bound_is_bounded_and_responds_to_successes():
    low = _sequential_lower_bound(30, 100, 0.0125)
    high = _sequential_lower_bound(90, 100, 0.0125)
    assert 0.0 <= low <= high <= 1.0


def test_source_calibration_split_has_declared_sizes():
    dataset = TensorDataset(torch.arange(30).reshape(10, 3), torch.arange(10))
    remaining, calibration = split_source_calibration(dataset, count=3, seed=7)
    assert len(remaining) == 7
    assert len(calibration) == 3
    assert not set(remaining.tensors[1].tolist()).intersection(calibration.tensors[1].tolist())


def test_monitor_calibration_separates_threshold_tuning_from_bound_evaluation():
    dataset = TensorDataset(torch.arange(30).reshape(10, 3), torch.arange(10))
    tuning, evaluation = split_monitor_calibration(dataset)
    assert len(tuning) == 5
    assert len(evaluation) == 5
    assert not set(tuning.tensors[1].tolist()).intersection(evaluation.tensors[1].tolist())


def test_cifar_resnet18_output_shape():
    model = CifarResNet18(num_classes=10)
    logits, features = model(torch.zeros(2, 3, 32, 32), return_features=True)
    assert logits.shape == (2, 10)
    assert features.shape == (2, 512)


def test_atc_threshold_matches_source_accuracy_count():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    correct = np.array([False, False, True, True])
    threshold = _atc_threshold(scores, correct)
    assert threshold == 0.2


def test_mano_score_is_larger_for_separated_logits():
    ambiguous = torch.zeros(8, 4)
    confident = torch.tensor([[8.0, 0.0, 0.0, 0.0]]).repeat(8, 1)
    assert _mano_score(confident) > _mano_score(ambiguous)

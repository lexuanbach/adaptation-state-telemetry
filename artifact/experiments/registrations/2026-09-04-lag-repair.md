# Registration: R1d lag-aware fresh repair

Registered after the R1c fresh gate failure and the documented retrospective mechanism check, but before generating or inspecting any seed 30--44 trace or aggregate.

## Trigger and single permitted change

R1c passed integrity, overall nondegradation, false-alarm, and two-family mean-delta checks on fresh seeds 20--29, but failed the conjunctive transfer gate because state-corruption AUPRC remained below external-only. Batch-level diagnosis showed temporally staggered evidence: external risk peaked two or three batches before the injected state excursion, while R1c corroborated external and internal scores only at the same batch.

R1d changes only that alignment. The persistent internal benign-tail score is combined with the causal maximum of external risk over the current and previous five observations. Six observations equal the already registered event-warning horizon; no new window is selected. The covariance estimator, empirical tail rule, two-observation persistence, equal-weight geometric mean, maximum with the original combined score, estimator training, event definition, bootstrap, thresholds, and scientific gates remain unchanged.

## Immutable implementation

- Frozen v2 core: `src/neuralops/core.py`, SHA-256 `b99b27ee94da7d117f656619e61f0d6b2c68ee378c6c874f782f416a738ab8ac`
- Base analysis: `analyze_oneclass_repair.py`, SHA-256 `52e83c88287a2a6808364fcb71a81e8f5cb2075338e8d7ec2b03ea2ea966c765`
- Lag-aware wrapper: `analyze_lag_repair.py`, SHA-256 `d7fc9d470e12158eb42157e6cd709ae96fd70bd770b5300b8eb1b870b963846e`
- Lag-aware module: `src/neuralops/repair_lag.py`, SHA-256 `a43a834965863fd0eae7e79b19deb603f52023cac6154b8773f1c100f6fbb9de`
- Verifier: `verify_lag_repair.py`, SHA-256 `55700e07c6d7e9d3b09ad31af7be804960b03ed03d0ab7f729f2a79acdcfe013`
- Execution wrapper: `run_lag_repair_replication.sh`, SHA-256 `f496b884465cc7f02d8e0262cd3be1721ef1fe2215f121188a0b82fbc39b0497`
- Configuration: `configs/server_v2_cifar10_lag_repair_fresh.yaml`, file SHA-256 `714127b044a1f077dfcb7668c629969db0718830a5b82a64b6b17f72cef324b7`, canonical hash `5224e62465ebb7a64c672495d3f0aa9c243f024a3b820591c47788be854527bc`
- Repair tests: `tests/test_repair.py`, SHA-256 `c1ee3a2225b4c91f4368a64510f81ce858e4b58ab4c3cf20d288a678ef73577a`; all 20 artifact tests pass at registration.

Any implementation change after the first seed 30 trace requires a new registration and output directory. Existing result directories are never overwritten.

## Fresh data and execution

- Dataset/backbone/methods/scenarios: unchanged CIFAR-10 ResNet-18 matrix with source, Tent, SAR, RDumb, three benign shifts, and four injected faults.
- Development seeds: 30--34.
- Once-only test seeds: 35--44.
- Total: 420 streams and 25,200 batch rows.
- Result directory: `results/server-v2-cifar10-lag-repair-fresh-20260904`.
- Analysis directory: `results/server-v2-cifar10-lag-repair-fresh-analysis-v1`.
- Evidence label: `fresh-replication`.

The source checkpoint is retrained under the frozen configuration because the canonical configuration hash changes with the registered seed split. Results are inspected only after all traces, the analysis package, and provenance records exist.

## Unchanged scientific gates

R1d passes only if all conditions hold:

1. both learning-rate-spike and state-corruption point deltas over external-only are non-negative;
2. the clustered-bootstrap CI for their mean delta excludes zero;
3. ordinary repaired combined AUPRC is no more than 0.02 below the original combined detector fitted on seeds 30--34;
4. thresholded false alarms increase by no more than 25 per 10,000 eligible batches; and
5. the result and analysis provenance verifiers pass.

The original registered failures and the failed fresh R1c result remain reported regardless of R1d. The earlier R1d calculation on seeds 20--29 is explicitly retrospective and is not pooled with this replication.

## Stop rule

This is the final repair cycle for the state-corruption transfer claim. If any scientific gate fails, no further detector variant will be selected on these benchmark families. The manuscript will report the unresolved failure and narrow the contribution to the replicated primary, cross-dataset, and controlled-diagnosis findings.

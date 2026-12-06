# Fresh-seed registration: benign-tail repair

Frozen: 2026-09-04, after the registered CIFAR-10 v2 result and its retrospective mechanism check, before generating or inspecting any seed 15--29 trace.  
Status: registered with the pre-fresh-evidence R1c amendment below; execution must wait until the original frozen CIFAR-100 study completes.  
Scope: exploratory post-result repair with an independent fresh development/test split; it never replaces the original negative transfer result.

## Trigger and diagnosis

The original combined detector failed to establish positive leave-one-fault-out transfer for learning-rate spike and state corruption. Its signed, supervised logistic coefficients can assign low risk when a new mechanism moves internal telemetry in the opposite direction. Primary literature on Mahalanobis OOD scoring and one-class classification motivates a benign-only magnitude-of-departure score. A retrospective CIFAR-10 check made the repair plausible but invalidated that split for repair confirmation.

## Frozen data split and trace generator

- Configuration: `configs/server_v2_cifar10_repair_fresh.yaml`
- Dataset/backbone: CIFAR-10 / CIFAR-style ResNet-18
- Fresh trace seeds: 15--29
- Repair-development seeds: 15--19
- Once-only repair-test seeds: 20--29
- Methods/scenarios/batches: the same four methods, seven scenarios, and 60-batch streams as v2
- Trace generation: unchanged v2 `core.py`; the repair is analysis-only
- Result directory: `results/server-v2-cifar10-repair-fresh-20260904`
- Repair-analysis directory: `results/server-v2-cifar10-repair-fresh-analysis-v1`

Frozen digests:

- trace core SHA-256: `b99b27ee94da7d117f656619e61f0d6b2c68ee378c6c874f782f416a738ab8ac`
- repair module SHA-256: `d9140df6874a2a046bad20e6ca14ed7b208985a0f3705c7090aa993351c8cadc`
- repair analysis script SHA-256: `52e83c88287a2a6808364fcb71a81e8f5cb2075338e8d7ec2b03ea2ea966c765`
- repair verifier SHA-256: `e66e82c301b66c5044116937e81a76d8dd1be1db830b15efd8774de708f83f67`
- configuration-file SHA-256: `29a127832de3a7b9f56e25e14cf19f727b1ee1c5808ae59db2645084175d5ea6`
- canonical configuration hash: `708fc39f051ebabd720cad4f9255ea36c45fd9cb4b4329f91ec38dd8aadee867`

## Frozen repair

1. Normalize the six registered internal features using the existing per-run calibration-window transform.
2. Fit `StandardScaler` and Ledoit--Wolf covariance on **only the three benign scenarios from repair-development seeds 15--19**.
3. Compute squared Mahalanobis distance and its empirical CDF against those benign development rows.
4. Mark an extreme one-class observation only beyond the empirical threshold `1 - 1/n`, where `n` is the number of benign development rows. No incident outcome selects this threshold.
5. Activate the one-class alarm after **two consecutive** extreme observations in the same stream. This causal persistence of two is fixed as the minimal rejection of an isolated excursion and is not outcome-tuned.
6. Fit the original combined supervised detector on repair-development data under the same leave-one-fault-out rule.
7. Corroborate the persistent benign-tail alarm with external-only risk using their equal-weight geometric mean.
8. Set the repaired score to `max(original_combined_probability, sqrt(persistent_benign_tail_alarm * external_probability))`.

There is no feature search, covariance hyperparameter, fusion weight, or outcome-selected cutoff. The retrospective cutoffs are not candidates in this run.

### Pre-fresh-evidence amendment audit

R1a (a single extreme observation) was registered and run only on the already-invalid retrospective split. It passed its retrospective transfer/non-degradation checks but failed the registered false-alarm check (+100.9 rather than at most +25 alarms per 10,000). No seed 15--29 trace existed. Primary work on conformal martingales motivated accumulating evidence rather than acting on an isolated nonconformity score. R1b added exactly two-observation persistence, without claiming martingale validity, but a second retrospective check still failed at +77.9 alarms per 10,000. The remaining excursions were injected internal faults that did not cause task incidents. R1c therefore requires continuous external-risk corroboration through an equal-weight geometric mean; it introduces no tuned cutoff or fusion weight. The updated repair-code hashes below bind R1c before the fresh run.

## Endpoints and gates

Primary repair families are learning-rate spike and state corruption.

- **Transfer gate:** the repaired-minus-external event-AUPRC delta is non-negative for both families and the equally weighted two-family mean delta has a seed--scenario cluster-bootstrap 95% CI excluding zero.
- **Non-degradation gate:** under ordinary (not leave-one-fault-out) fitting, repaired event AUPRC is no more than 0.02 below original combined event AUPRC.
- **False-alarm gate:** at the frozen 99th-percentile supervised development operating point with the empirical benign-tail alarm applied, false alarms do not increase by more than 25 per 10,000 nonwarning batches relative to combined-original.
- **Integrity gate:** 420/420 traces, one configuration hash, matching trace ledger hashes, an execution-source binding to the frozen trace core, and analysis-source hashes.

Secondary outcomes include all four leave-one-fault-out AUPRCs, held-out-method transfer, detection recall/lead time, diagnosis, and measured overhead. All are reported regardless of sign.

## Interpretation

Passing the gates supports the narrow claim that a direction-agnostic benign-tail component repairs the two observed transfer modes on an independent seed split in the same controlled CIFAR-10 environment. It does not establish cross-dataset, natural-fault, architecture, or production transfer. Failure is retained as an unresolved negative and narrows the manuscript claim accordingly.

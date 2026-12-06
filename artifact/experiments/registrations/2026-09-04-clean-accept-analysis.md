# Clean-accept analysis registration

Date: 2026-09-04 (Asia/Ho_Chi_Minh)

This analysis responds to concerns identified after completion of the immutable primary runs. It is supplemental evidence and does not redefine the preregistered confirmatory gate.

## Fixed inputs

- Primary CIFAR-10 traces: `results/server-v2-cifar10-20260904`
- Primary CIFAR-100 traces: `results/server-v2-cifar100-20260904`
- Additional CIFAR-10 split 2: `results/server-v2-cifar10-repair-fresh-20260904`
- Additional CIFAR-10 split 3: `results/server-v2-cifar10-lag-repair-fresh-20260904`
- Development/test seeds are read from each immutable resolved configuration.

## Analyses

1. **Non-injected-coordinate ablation.** Restrict internal evidence to representation drift and activation participation ratio. Neither coordinate is a parameter directly changed by the registered learning-rate, BN-state, or classifier-bias injectors. Evaluate internal-only and combined monitors under position-matched event scoring. Report event AUPRC, cluster-bootstrap intervals, combined-minus-nonlinear-external and combined-minus-sequential-heuristic contrasts, and diagnosis macro-F1.
2. **Single-feature compactness.** Evaluate activation-participation-ratio-only and external-plus-participation-ratio monitors.
3. **Schedule alignment.** Sample and hold both restricted internal coordinates every 5 or 10 batches. Use the same external-plus-restricted-sampled-10 schedule in the paired systems benchmark.
4. **Canonical resampling.** Use RNG seed 20260904, five fixed position-matching draws, and 2,000 whole seed--scenario cluster-bootstrap draws. One output table is canonical for each contrast.
5. **Between-split uncertainty.** Fit and evaluate monitors separately on the three CIFAR-10 development/test splits. Report split estimates and a two-stage bootstrap that resamples splits and then seed--scenario clusters within selected splits.
6. **Held-out-fault chance levels.** Report positive prevalence beside each held-out-fault AUPRC.

The nonlinear external comparator is fixed as a histogram gradient-boosted classifier with 200 iterations, learning rate 0.05, 15 maximum leaves, L2 regularization 1.0, and random seed 0. Inputs are the six standardized external features, their absolute values, and sine/cosine stream-phase features; no internal coordinate or lagged target is used.


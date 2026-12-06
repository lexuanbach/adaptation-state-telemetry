# Endogenous class-imbalance stress experiment

Date frozen: 2026-09-04 (Asia/Ho_Chi_Minh), before execution.

## Question

Can compact internal telemetry detect accuracy loss that emerges from ordinary
entropy-minimization updates under a long class-imbalanced stream, without any
direct parameter, optimizer, classifier, or input-value fault injection?

## Fixed design

- Reuse the immutable CIFAR-10 v2 source checkpoint; verify and record its hash.
- Replay 120 clean-image batches of size 32. The control samples classes
  uniformly. The stress stream is uniform for 20 batches and then draws 90% of
  each batch from one dominant class, cycling the dominant class every 20
  batches. No pixels, parameters, learning rates, or optimizer states are
  modified by the scenario.
- Evaluate entropy-minimizing BN-affine adaptation at learning rates 0.00025,
  0.0025, and 0.01, plus a 20-batch periodic reset at learning rate 0.01.
- Seeds 45--48 are development; seeds 49--54 are locked test seeds.
- A behavioral incident begins after warm-up when the three-batch rolling
  accuracy regret relative to the frozen source checkpoint on the identical
  batches is strictly greater than 0.15. The online monitors never receive the
  counterfactual accuracy or label.
- Normalize each telemetry feature from the first 12 batches. Fit external,
  internal, and combined balanced logistic monitors on development seeds. Also
  report a label-free internal source-anchor norm.
- Event scores use a six-batch window ending at incident onset. Non-incident
  ends are sampled from the locked positive-onset distribution in five fixed
  draws. Report chance AUPRC and observed plug-in AUPRC.

## Interpretation

This is a post-review exploratory stress test, not a preregistered confirmation
of the original v2 claims. If no configuration produces both incident and
non-incident locked streams, the null result is retained and no detector claim
is made. All configured learning rates and both stream types are reported.


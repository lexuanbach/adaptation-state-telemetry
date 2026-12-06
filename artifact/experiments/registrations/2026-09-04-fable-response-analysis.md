# Post-review sensitivity-analysis record

Date frozen: 2026-09-04 (Asia/Ho_Chi_Minh)

## Purpose and status

This analysis responds to the Fable methodological review. It is a post-review,
exploratory sensitivity analysis of the immutable CIFAR-10 and CIFAR-100 v2
traces. It does not replace or retrospectively relabel the registered v2
analysis. The two source trace files and the executed analysis source are bound
by SHA-256 in the output directory.

## Frozen analyses

1. Recompute event AUPRC with non-incident window ends independently sampled
   from the locked positive-onset distribution. Use five deterministic draws
   and preserve seed--scenario clusters in 2,000 bootstrap resamples.
2. Report incident prevalence (the chance AUPRC), the original registered
   anchor, and the position-matched sensitivity side by side. Point estimates
   are observed plug-in differences; bootstrap distributions are used only for
   intervals.
3. Refit the same logistic monitors for an `any-degradation` endpoint that does
   not condition labels on an injected fault. A degradation is the same strict
   two-batch rolling-accuracy rule used by v2, evaluated from batch 27 onward.
4. Evaluate two label-free internal departures: source-anchor Euclidean norm
   and a Page--Hinkley-style cumulative departure. Their construction uses only
   each run's first eight observations and no incident labels.
5. Evaluate the effectiveness of the exact all-internal-sampled-every-ten path:
   all six internal summaries are observed at batches divisible by ten and held
   between observations; external summaries remain full-rate.
6. Quantify Tent--sharpness-aware-Tent trajectory agreement, per-seed component
   timing, lag-1 autocorrelation of internal departure, and effective dimension
   of the six-dimensional internal telemetry covariance.

## Decision rule

There is no confirmatory pass/fail gate. Every prespecified output is reported,
including adverse results. No model or hyperparameter is selected after viewing
locked outcomes. The analysis uses fixed random seed 20260904.


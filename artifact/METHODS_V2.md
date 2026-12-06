# V2 replication methods

This file fixes the interpretation of the two additions used in the preregistered v2 replication. The executable definitions are in `src/neuralops/core.py`; this prose is explanatory and does not override the frozen configurations.

## Sharpness-aware Tent path

The configuration key remains `sar` for immutable-trace compatibility, but the paper calls it sharpness-aware Tent. It adapts batch-normalization affine parameters only. For each stream batch it:

1. retains examples whose predictive entropy is below `sar_entropy_margin * log(number_of_classes)`;
2. differentiates their mean entropy;
3. perturbs the adaptive parameters by an L2-normalized gradient step of radius `sar_rho`;
4. differentiates entropy at the perturbed point; and
5. restores the parameters and applies the optimizer step from the second gradient.

The implementation omits SAR's recovery heuristic and its recorded accuracy trajectory is near-duplicate of Tent. It must not be described as an independent SAR implementation or a distinct adaptation behavior.

## Sequential-risk heuristic

`sequential-risk-cs` follows the 0--1-loss specialization of the monitor proposed by Schirmer et al. The 1,000-example source calibration set is disjoint from source-model training and is divided deterministically into 500 threshold-tuning and 500 bound-evaluation examples. With source errors `z_i` and uncertainty proxies `u_i = 1 - max_c p(c|x_i)`, the implementation selects a source proxy threshold by maximizing F1 on the tuning half and constructs the Hoeffding bounds on the disjoint evaluation half.

Every ten stream batches, the proxy threshold and both source-side bounds are recalibrated under the current model. This schedule also covers the nominally fixed source path because a registered classifier-corruption fault can change that model. Source-side error probability is allocated over the finite initial and online looks, which covers reuse of the bound-evaluation half. Target labels are never used. Let `I_i` indicate whether an unlabeled target example's uncertainty exceeds the current threshold. At observation count `n`, the lower sequence is

```text
max(0, mean(I_1:n) - sqrt(log(1 / alpha_n) / (2n))),
alpha_n = alpha / (n(n+1)).
```

The source error budget is 0.025, source false-positive and target budgets are 0.0125, seven source looks are scheduled, and tolerance is 0.05. The proxy-exceedance lower sequence is reduced by source false-positive bounds and compared with source-risk bounds. Event ranking applies a clipped logistic map to the signed margin.

Coverage is not claimed. The implementation treats 128 within-batch examples as sequential observations and recalibrates adaptive BN weights in evaluation mode although stream inference uses batch statistics. Dependence, mode equivalence, and proxy-to-loss transfer are not established. The reference instead uses a tighter CM-EB construction. All tables must call this implementation a heuristic.

## Timing

CUDA synchronization brackets timers. `service_seconds` contains prediction and adaptation. The broad `telemetry_seconds` region also encloses accuracy accounting, the risk loop, and periodic-reset work; it is not an isolated telemetry cost. Its CIFAR-100 trace is nonstationary and excluded as cost evidence. `telemetry_bytes` reports the logical 12 persisted float64 summaries and excludes serialization.

Sampling analyses may estimate a schedule as `non-rank telemetry + rank telemetry / interval`, because the registered trace separately times the participation-ratio computation. They must not divide the complete telemetry time by the interval.

The post-trace paired benchmark replays base, external, full, and **all-internal-sampled-10** paths. This is distinct from **rank-sampled minimal-10**, which uses only three internal features and samples only participation ratio. The post-review analysis evaluates the exact all-internal-sampled-10 feature schedule.

Existing immutable traces contain `parameter_displacement`, a noncausal end-of-run scalar broadcast to every row. It was never in a detector feature list and is removed from new core traces.

`prediction_change` is the total-variation distance between consecutive predicted-class histograms. It does not compare positions in independently sampled batches.

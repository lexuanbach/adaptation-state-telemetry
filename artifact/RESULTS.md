# Authoritative results

## Position-matched diagnostic endpoints

- `results/review-closure-analysis-v1`: label-free input-moment KS and external Mahalanobis baselines, recurring-negative controls, batch AUPRC and Brier score, recall at three equal false-alarm budgets, detection lead, and robust timing summaries.

The complete analysis reuses the immutable CIFAR-10 and CIFAR-100 trace ledgers with SHA-256 values `8064f5067e7deeb09327fb031d89183e14c0dafc955cf9ff14c26935b3be81e8` and `2f13803f29f0db29eed04199c87ce6407510ee0986d9912316647a382b9013d9`. At approximately 100 false alarms per 10,000 negative batches, full combined monitoring reaches event recall 1.000 and 0.959, compared with 0.835 and 0.852 for nonlinear external monitoring. Full-rate restricted telemetry has median marginal overhead 0.963% and 1.007% above external monitoring.

## Capacity-matched manuscript analysis

- `results/clean-accept-analysis-v2`: corrected position-matched scores, nonlinear capacity matching, non-injected-coordinate and participation-only ablations, held-out-fault chance levels, restricted diagnosis, and nested three-split CIFAR-10 resampling.
- `results/endogenous-bn-control-cifar10-gx10-v1`: 100/100 complete endogenous streams including a BN-statistics-only control; aggregate trace SHA-256 `c8c9aceeeb4a832f02f6a22b55d9d6f3eee4c50bce7d14267b1f58334d561c0e`.
- `results/clean-cost-cifar10-gx10-v1` and `results/clean-cost-cifar100-gx10-v1`: thirty paired CUDA timing repeats for the efficacy-aligned restricted sampled-10 path.

The capacity-matched nonlinear full-minus-external differences are 0.085 [0.040, 0.151] on CIFAR-10 and 0.054 [0.024, 0.102] on CIFAR-100. Restricting internal telemetry to representation drift and participation ratio yields 0.025 [-0.008, 0.065] and 0.004 [-0.009, 0.019] on the primary split. Across three disjoint CIFAR-10 splits, nested resampling gives 0.029 [0.009, 0.052].

In the endogenous control, BN-statistics-only and original-rate Tent both reach 0.411 mean accuracy on locked shifted streams; high-rate Tent reaches 0.366. External and combined event AUPRC are 1.000, internal-only is 0.916, and label-free source departure is 0.653. This isolates the immediate failure as principally a transductive BN-statistics effect.

The aligned sampled-10 cost path has median marginal overhead of 0.217% on CIFAR-10 (bootstrap median CI [-0.199%, 7.951%]) and 0.193% on CIFAR-100 ([-0.016%, 0.353%]). Absolute sampled-10 medians are 56.963 and 62.269 ms/batch. The point estimates meet the 5% target; the CIFAR-10 confidence interval records residual machine-state variability. `results/clean-cost-analysis-v1` binds both paired-repeat files by SHA-256 and contains 10,000-draw paired-repeat bootstrap intervals.

## V2 replication

- Verified registered CIFAR-10 result: `results/server-v2-cifar10-20260904`
- Verified registered CIFAR-100 result: `results/server-v2-cifar100-20260904`
- Verified frozen cross-study analysis: `results/server-v2-replication-analysis-v1`
- Verified paired host-materializing overhead results: `results/server-v2-cifar10-overhead-v2` and `results/server-v2-cifar100-overhead-v2`

Both result sets contain 420/420 complete streams and 25,200 batch rows. The CIFAR-10 aggregate trace SHA-256 is:

`8064f5067e7deeb09327fb031d89183e14c0dafc955cf9ff14c26935b3be81e8`

The CIFAR-100 aggregate trace SHA-256 is:

`2f13803f29f0db29eed04199c87ce6407510ee0986d9912316647a382b9013d9`

Its executed `core.py` SHA-256 is:

`b99b27ee94da7d117f656619e61f0d6b2c68ee378c6c874f782f416a738ab8ac`

Strict verification reports 420/420 complete traces per dataset. Under the registered position-mismatched windows, observed combined-minus-external AUPRC is 0.315/0.174. Post-review position matching gives 0.334 [0.211, 0.453] and 0.258 [0.174, 0.338]. Combined-minus-sequential-heuristic falls to 0.037 [-0.014, 0.106] and 0.116 [0.027, 0.193], so consistent superiority to that comparator is withdrawn. Cross-dataset results remain exploratory; the reverse result is too fragile for a confirmation claim.

The original results also contain negatives: the sharpness-aware path is behaviorally near-duplicate of Tent; held-out-generator transfer fails; the broad CIFAR-100 timer is invalidated by nonstationarity; and paired sampled-10 cost gates fail. Exact all-internal-sampled-10 effectiveness is positive over the linear external baseline on both datasets, but this does not change the cost failure.

## Post-review evidence

- `results/fable-response-analysis-v1`: position matching, chance baselines, any-degradation target, label-free monitors, nonlinear external monitoring, exact sampled-path efficacy, trajectory similarity, and timing audit.
- `results/fable-endogenous-cifar10-v1`: 80/80 complete long streams. All 40 cyclic-label-shift streams and no balanced controls cross the counterfactual adaptation-regret threshold. External, internal, and combined supervised AUPRC are all 1.000, so internal telemetry adds no supervised benefit; label-free internal AUPRC is 0.691.

The paired A/B integrity verifiers pass, but the registered sampled-10 gate fails on both datasets. Median sampled-10 overhead is 8.81% on CIFAR-10 (empirical 2.5th/97.5th percentiles -3.29%/18.69%) and 5.45% on CIFAR-100 (-1.21%/6.78%); full-rate medians are 33.67% and 31.07%. The separately registered R2b device-resident repair also fails both dataset gates and does not replace these synchronous host-materialization results.

The local artifact includes dedicated verifiers for the cross-dataset, paired-cost, repair, device-resident, and post-review packages; registrations are under `experiments/registrations/`.

```bash
PYTHONPATH=src neuralops verify --result results/server-v2-cifar10-20260904
PYTHONPATH=src neuralops verify --result results/server-v2-cifar100-20260904
PYTHONPATH=src python3 verify_replication.py results/server-v2-replication-analysis-v1
```

## Negative-result repair

- Final retrospective diagnostic: `results/server-v2-cifar10-repair-retrospective-v5`
- Verified R1c fresh traces: `results/server-v2-cifar10-repair-fresh-20260904`
- Verified R1c fresh analysis: `results/server-v2-cifar10-repair-fresh-analysis-v1` (**scientific gate failed**)
- R1d retrospective mechanism check: `results/server-v2-cifar10-repair-fresh-lag-retrospective-v2` (not evidence)
- Verified R1d fresh traces: `results/server-v2-cifar10-lag-repair-fresh-20260904`
- Verified R1d fresh analysis: `results/server-v2-cifar10-lag-repair-fresh-analysis-v1` (**all scientific gates pass**)

The original retrospective R1c directory is not confirmatory. R1a and R1b are retained because their false-alarm gates failed; fresh R1c fails its state-corruption gate. R1d was designed after inspecting R1c test seeds, then frozen for seeds 30--44. Observed gains are 0.751 [0.590, 0.878] and 0.670 [0.452, 0.882], with arithmetic mean 0.710; [0.572, 0.833] is the mean-delta bootstrap interval. R1d is adaptive post-result recovery, not a replacement for original failures.

## Device-resident cost repair

- Verified R2b CIFAR-10 result: `results/server-v2-cifar10-overhead-device-v1` (**scientific gate failed**)
- Verified R2b CIFAR-100 result: `results/server-v2-cifar100-overhead-device-v1` (**scientific gate failed**)
- Completed preflight: `results/server-v2-overhead-device-preflight-20260904`
- Preserved failed assertion preflight: `results/server-v2-overhead-device-preflight-20260904-failed-device-id`
- Registration: `experiments/registrations/2026-09-04-overhead-device.md`

R2b removes per-batch CPU copies and Python scalar extraction from the timed request path while preserving the streams, telemetry features, sampling interval, detector dimensionality, alternating order, repeat count, and original gate. Remote export and serialization remain excluded. Full-rate median overhead falls to 6.11% on CIFAR-10 and 8.46% on CIFAR-100, but sampled-10 medians are 6.15% and 6.49%, with empirical upper endpoints of 18.83% and 20.61%. Both registered conditions fail on both datasets. The low-cost claim is rejected and the no-further-repair stop rule is active.

## Protocol-development pilot

- Registered immutable pilot traces: `results/server-cifar-corrected-20260903`
- Final pilot derived analysis: `results/server-cifar-corrected-analysis-v8`
- Pilot aggregate trace SHA-256: `7788e7fd2c63f8f5e636398e78cde3c58c76d0be123db07f7e6e70cb5df47fc4`

The pilot remains useful for the negative controller result and correction audit, but it must not be substituted for v2 replication evidence. Earlier `server-cifar-20260903` and derived analysis v2--v7 directories are superseded; dated files under `experiments/deviations/` explain the corrections.

All planned v2, recovery, and cost packages are now present and independently verified. Scientific failures remain explicit rather than causing integrity verification to fail.

## State-of-the-art baseline extension (registered 2026-09-05)

- Registration: `experiments/registrations/2026-09-05-sota-baseline-extension.md`
- Added adaptation paths: `cotta` (mean teacher with stochastic restoration), `eata` (filtered entropy with a
  diagonal Fisher anchor), `t3a` (backprop-free prototype head). Independent implementations; not official code.
- CIFAR-10 traces: `results/server-v3-cifar10-sota-20260905` (315 streams; reuses the locked v2 source checkpoint
  SHA-256 `3a6a0860a979861052e8c8034394b09ec2a855ef9c153acd03eb67537268fadc`; `summary.json` SHA-256 `fef87f89837e97d940ef0df53a118d1e5c495d1ef00312bf5d9dd56ac1c41ad8`)
- CIFAR-100 traces: `results/server-v3-cifar100-sota-20260905` (315 streams; reuses the locked v2 source checkpoint
  SHA-256 `61831d7eceb6cbd9cf4287d018ff9f18fb19603df965a8b976a13dbf8b1901d7`; `summary.json` SHA-256 `8cbc4e1d401580671516f110ad9e83d7039cd9738d5d6534f73baebf86dcb187`)
- Derived analyses for registered decisions 3 and 4: `results/sota-extension-analysis-cifar10-v1` and
  `results/sota-extension-analysis-cifar100-v1`
- Both trace directories pass `neuralops verify` with 315 of 315 runs checked.

Regenerate the extension analysis and its manuscript tables with

```bash
PYTHONPATH=src python analyze_sota_extension.py \
  --extension results/server-v3-cifar10-sota-20260905 \
  --extension-config configs/server_v3_cifar10_sota.yaml \
  --registered results/server-v2-cifar10-20260904 \
  --registered-config configs/server_v2_cifar10.yaml \
  --output results/sota-extension-analysis-cifar10-v1
python render_sota_extension.py \
  --cifar10 results/sota-extension-analysis-cifar10-v1 \
  --cifar100 results/sota-extension-analysis-cifar100-v1 \
  --cifar10-run results/server-v3-cifar10-sota-20260905 \
  --cifar100-run results/server-v3-cifar100-sota-20260905 \
  --registered-cifar10-run results/server-v2-cifar10-20260904 \
  --registered-cifar100-run results/server-v2-cifar100-20260904 \
  --output ../manuscript/04_draft/generated
```

The extension does not modify or pool into the registered v2 analysis. The v2 numbers in the manuscript are unchanged.

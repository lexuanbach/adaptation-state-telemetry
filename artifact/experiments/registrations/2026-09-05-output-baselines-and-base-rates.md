# Output-side baselines and deployment-rate sensitivity

## Motivation

The primary comparison uses a learned external monitor over six batch summaries. This extension adds established unsupervised accuracy estimators that require the prediction matrix before summarization. It also translates event discrimination to lower deployment incident rates.

## Frozen execution

- Reuse the locked CIFAR-10 and CIFAR-100 source checkpoints after verifying their SHA-256 digests.
- Reuse all fifteen seeds, four initial adaptation paths, seven scenarios, batch indices, corruption generator, incident rule, and source-calibration split.
- Record Average Thresholded Confidence with maximum confidence and negative entropy. Thresholds use the balance rule from the official implementation on the 1,000 labeled source-calibration examples.
- Record MaNo with the official order-four matrix norm and softrun switch at criterion 5.
- Record Difference of Confidences with the fixed source accuracy and mean confidence.
- Keep these four quantities outside the learned six-coordinate external monitor. They are evaluated as direct output-side event scores.

## Frozen analysis

- Join baseline replays to the original locked traces by dataset, run identifier, and batch. The original incident labels govern the analysis.
- Verify exact agreement of replay metadata and report any accuracy discrepancy before using a replay.
- Use the same five position-matched negative-window draws as the governing analysis.
- Report event area under the precision-recall curve for ATC maximum confidence, ATC negative entropy, MaNo, Difference of Confidences, the learned nonlinear external monitor, and the nonlinear combined monitors.
- Report the full and restricted combined contrasts against the strongest direct output-side baseline.
- At an empirical 5 percent event false-positive rate, report prevalence-adjusted precision, alerts per 1,000 events, misses per 1,000 events, and cost per 1,000 for incident prevalences 0.1, 1, and 5 percent.
- The decision-cost sensitivity uses one unit per false alarm and 20 units per missed incident. This ratio is illustrative and is not tuned from outcomes.

## Interpretation rule

Direct output baselines test whether internal telemetry adds information beyond established accuracy predictors in these controlled streams. They do not convert the injection-conditioned endpoint into a generic degradation claim. Agreement-on-the-Line is not executed because the registered design contains one independently trained source model per dataset rather than a model ensemble.

## Execution

The replay uses the shared NVIDIA GB10 host `gx10`. Planned outputs are `results/server-v4-cifar10-output-baselines-20260905` and `results/server-v4-cifar100-output-baselines-20260905`.

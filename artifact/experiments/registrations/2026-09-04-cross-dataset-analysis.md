# Registration: Cross-dataset v2 analysis

Frozen after the verified CIFAR-10 result but before any CIFAR-100 aggregate was inspected. The two transfer directions were declared in the original v2 protocol; this file binds their executable analysis and paired contrast.

## Source binding

- Analysis: `analyze_replication.py`, SHA-256 `fc6457a4aed3b17d73b84d23764770e866a494ae3efab674b99347f8c80d0d21`
- Verifier: `verify_replication.py`, SHA-256 `130f5b3172727fd2204c31173e46c896770e2c3d0168bbb952da1f29eb64cebb`
- Renderer: `render_replication.py`, SHA-256 `db4e01cb427754dd57f6c1217c2dcf60475a6f656ee0ac1b220e568f1e3754a9`
- Frozen execution core for both trace sets: `b99b27ee94da7d117f656619e61f0d6b2c68ee378c6c874f782f416a738ab8ac`
- Output: `results/server-v2-replication-analysis-v1`; never overwrite.

The scripts passed an end-to-end dry run using two aliases of the already verified CIFAR-10 trace set. Before real cross-dataset execution, a provenance-only amendment made the analysis copy itself, bind its digest and the frozen core digest, and made the verifier require those records plus both transfer directions and paired contrasts. No CIFAR-100 outcome was available to either dry run or amendment.

## Analysis

Within each trace set, features are normalized causally by each run's registered calibration batches. For each direction, a balanced logistic regression is trained on the source dataset's development seeds and evaluated once on the target dataset's locked test seeds. External-only, internal-only, and combined-full feature sets are fixed from the original registration. Event opportunities and cluster bootstrap match the within-dataset analysis.

Report for both CIFAR-10-to-CIFAR-100 and CIFAR-100-to-CIFAR-10:

- event AUPRC/AUROC and cluster-bootstrap intervals for all three monitors;
- paired event-AUPRC differences of internal-only and combined-full versus external-only;
- event and independent seed--scenario cluster counts; and
- pooled within-dataset metrics as descriptive evidence only.

Positive transfer in both directions strengthens a scale-normalized telemetry claim. A negative or inconclusive direction must remain visible and narrows the paper to within-dataset development plus held-out-method transfer; it cannot be repaired by tuning on the target locked seeds.

# NeuralOps artifact

This artifact generates adaptive-image-model traces, evaluates external-only, internal-only, and combined incident monitors, measures probe overhead, and compares simple intervention policies. It never inserts estimated values into the manuscript.

NeuralOps code is released under the MIT license in `LICENSE`. Dataset and third-party exclusions are recorded in `THIRD_PARTY.md`; in particular, the local `external/tta-monitor` provenance checkout is not part of the redistributable NeuralOps source package.

## Quick check

The smoke configuration uses the public scikit-learn digits dataset and exercises the same adaptation, fault, probe, detector, and result interfaces as the server configuration:

```bash
python -m pip install -e .
pytest -q
neuralops run --config configs/smoke.yaml --output results/smoke
```

For a one-command smoke run, use `./run_smoke.sh [output-directory]`. The script installs no dependencies and refuses to overwrite an existing output directory.

## Server study

The server configuration uses the University of Toronto CIFAR-10 dataset card and immutable Parquet objects mirrored by Hugging Face, avoiding a torchvision dependency. Their SHA-256 object identifiers are checked before loading:

```bash
neuralops run --config configs/server.yaml --output results/server
```

The equivalent guarded entrypoint is `./run_full.sh [output-directory]`.

The registered gx10 environment used Python 3.12.3, PyTorch 2.12.0+cu130, CUDA 13.0, and an NVIDIA GB10. Exact package versions are recorded in `requirements-server-lock.txt`; the PyTorch wheel must be selected from the official CUDA 13.0 index for the target architecture.

The preregistered v2 configurations use a CIFAR-style ResNet-18, 15 stream seeds, a sharpness-aware Tent variant without SAR recovery, a Hoeffding-structured sequential-risk heuristic, and synchronized timing:

```bash
neuralops run --config configs/server_v2_cifar10.yaml --output results/server-v2-cifar10-20260904
neuralops run --config configs/server_v2_cifar100.yaml --output results/server-v2-cifar100-20260904
```

`./run_replication.sh` performs these two registered runs in order and refuses to start if either destination already exists. This guard is important because the Python entrypoint itself supports incremental development and does not enforce immutability.

The protocol and pre-result amendments are recorded in `experiments/registrations/2026-09-04-v2.md`; mathematical and implementation distinctions are documented in `METHODS_V2.md`.

`configs/server_v2_svhn.yaml` is an unexecuted contingency configuration retained for provenance; no manuscript result is attributed to it.

The command records `environment.json`, the resolved configuration, a copy and SHA-256 digest of the executing core, the source-model checksum, one CSV trace per run, `run_ledger.csv`, aggregate detector, separability, and policy tables, and manuscript-ready plots. Use a new output directory for every registered execution. The legacy `parameter_displacement` field in existing immutable traces is a broadcast end-of-run value, was never a detector feature, and is removed from new traces.

## Supplemental sensitivity and endogenous stress tests

The Fable-response analysis binds both immutable v2 studies, position-matches non-incident windows, reports chance AUPRC, evaluates any degradation, adds label-free internal departures and a nonlinear external comparator, evaluates the exact all-internal-sampled-10 schedule, and audits trajectory similarity and timing:

```bash
python3 analyze_fable_response.py \
  --cifar10 results/server-v2-cifar10-20260904 \
  --cifar100 results/server-v2-cifar100-20260904 \
  --output results/fable-response-analysis-v1

PYTHONPATH=src python3 run_endogenous_stress.py \
  --config configs/fable_endogenous_cifar10.yaml \
  --output results/fable-endogenous-cifar10-v1

python3 verify_fable_response.py \
  --sensitivity results/fable-response-analysis-v1 \
  --endogenous results/fable-endogenous-cifar10-v1
```

These supplemental analyses do not overwrite the registered trace directories. `neuralops verify` returns a clean unsupported-schema error for specialized ledgers; use their documented dedicated verifier.

The capacity-matched and non-injected-coordinate analysis uses the same immutable traces, then repeats the full fit on two additional disjoint CIFAR-10 splits:

```bash
PYTHONPATH=src python3 analyze_clean_accept.py \
  --cifar10 results/server-v2-cifar10-20260904 \
  --cifar100 results/server-v2-cifar100-20260904 \
  --cifar10-split2 results/server-v2-cifar10-repair-fresh-20260904 \
  --cifar10-split3 results/server-v2-cifar10-lag-repair-fresh-20260904 \
  --output results/clean-accept-analysis-v2
```

The derived endpoint diagnostics add external input-moment KS and Mahalanobis baselines, recurring-only negatives, batch discrimination and calibration, equal-false-alarm recall curves, detection lead, and robust timing summaries:

```bash
PYTHONPATH=src python3 analyze_review_closure.py \
  --cifar10 results/server-v2-cifar10-20260904 \
  --cifar100 results/server-v2-cifar100-20260904 \
  --cost-cifar10 results/clean-cost-cifar10-gx10-v1 \
  --cost-cifar100 results/clean-cost-cifar100-gx10-v1 \
  --output results/review-closure-analysis-v1
```

The BN-statistics-only control and aligned thirty-repeat cost benchmarks were executed on the registered NVIDIA GB10 server:

```bash
PYTHONPATH=src python3 run_endogenous_stress.py \
  --config configs/endogenous_bn_control_cifar10.yaml \
  --output results/endogenous-bn-control-cifar10-gx10-v1

PYTHONPATH=src python3 benchmark_clean_accept.py \
  --config configs/server_v2_cifar10.yaml \
  --checkpoint results/server-v2-cifar10-20260904/source_model.pt \
  --output results/clean-cost-cifar10-gx10-v1 --repeats 30 --device cuda
```

Locked traces can be reanalyzed without mutating their registered directory:

```bash
neuralops analyze \
  --config configs/server.yaml \
  --traces results/server-cifar-corrected-20260903/all_traces.csv \
  --output results/server-cifar-corrected-analysis-v8
```

The derived directory records the source trace path and SHA-256 digest in `analysis_source.json`.

Verify a registered run and its derived analysis with:

```bash
neuralops verify --result results/server-cifar-corrected-20260903
neuralops verify --result results/server-cifar-corrected-analysis-v8
```

`./check_results.sh` calls the read-only `check_results.py` verifier for both authoritative directories and then runs the unit tests.

The earlier paired benchmark alternates base, external-only, all-internal-sampled-10, and full-telemetry paths. It is retained for provenance. The aligned benchmark above supersedes it for interpretation because both efficacy and cost use representation drift plus participation ratio sampled every ten batches.

```bash
PYTHONPATH=src python3 benchmark_overhead.py \
  --config configs/server_v2_cifar10.yaml \
  --checkpoint results/server-v2-cifar10-20260904/source_model.pt \
  --output results/server-v2-cifar10-overhead-v2
```

For the registered two-dataset execution, `./run_overhead_replication.sh` records the preflight accelerator/process state, runs CIFAR-10 and CIFAR-100 sequentially, performs integrity verification, and records the scientific-gate verdict without suppressing the second dataset when the first verdict is negative. Existing output directories cause the wrapper to stop rather than overwrite evidence.

That host-materializing sampled-10 benchmark missed its scientific gate on both datasets. The failure and device-synchronization diagnosis remain in `../reviews/negative-result-research-cifar10.md`. The separately registered R2b benchmark keeps telemetry reductions and scalar detector inference on-device while preserving the original streams, sampling schedule, repeat order, gate, and disclosure that remote export/serialization is excluded:

```bash
./run_overhead_device_replication.sh
```

Its immutable design is `experiments/registrations/2026-09-04-overhead-device.md`; verify an output with `verify_overhead_device.py`. Both completed packages pass integrity and fail the unchanged scientific gate. Sampled-10 median overhead is 6.15% on CIFAR-10 and 6.49% on CIFAR-100, with empirical upper endpoints of 18.83% and 20.61%. R2b does not replace the negative synchronous host-materialization measurement, and the registered stop rule prohibits another cost repair on these checkpoints.

`analyze_replication.py` checks each configuration and trace digest before combining studies and writes `analysis_sources.json`. Verify the combined directory with `PYTHONPATH=src python3 verify_replication.py RESULTS_DIRECTORY` before rendering tables. The verified two-dataset output is `results/server-v2-replication-analysis-v1`. `render_replication_v2.py` is the presentation-only renderer used by the manuscript; its row-terminator correction is documented under `experiments/deviations/` and does not alter any metric. The exact manuscript-render commands are:

```bash
PYTHONPATH=src python3 render_replication_v2.py \
  --analysis results/server-v2-replication-analysis-v1 \
  --output ../manuscript/04_draft/generated

PYTHONPATH=src python3 render_final_repairs.py \
  --repair R1c:results/server-v2-cifar10-repair-fresh-analysis-v1 \
  --repair R1d:results/server-v2-cifar10-lag-repair-fresh-analysis-v1 \
  --overhead 'CIFAR-10 host:results/server-v2-cifar10-overhead-v2/summary.json' \
  --overhead 'CIFAR-100 host:results/server-v2-cifar100-overhead-v2/summary.json' \
  --overhead 'CIFAR-10 device:results/server-v2-cifar10-overhead-device-v1/summary.json' \
  --overhead 'CIFAR-100 device:results/server-v2-cifar100-overhead-device-v1/summary.json' \
  --output ../manuscript/04_draft/generated
```

## Negative-result repair

The original CIFAR-10 and CIFAR-100 studies must remain immutable. Their weak leave-one-fault-out transfer for learning-rate spike and state corruption, plus heterogeneous SAR transfer, are diagnosed in `../reviews/negative-result-research-cifar10.md` and `../reviews/negative-result-research-cifar100.md`. R1c fits a Ledoit--Wolf Mahalanobis model on benign development telemetry, requires two consecutive extreme observations, corroborates that tail signal with external risk by an equal-weight geometric mean, and takes the maximum with the original combined score. Its fresh run improves the mean unseen-fault result but fails the registered state-corruption gate, so the negative is preserved.

To verify every authoritative v2 package, use `PYTHONPATH=src python3 check_results.py`. The checker validates integrity for all outputs, requires R1d's positive scientific gates, and confirms the registered negative disposition of both R2b packages. The `--allow-pending` option remains available for reconstructing the execution history.

The retrospective directories are explicitly marked non-confirmatory. Fresh evidence uses new development seeds 15--19 and once-only test seeds 20--29 under `configs/server_v2_cifar10_repair_fresh.yaml`, after the frozen two-dataset run completes:

```bash
neuralops run \
  --config configs/server_v2_cifar10_repair_fresh.yaml \
  --output results/server-v2-cifar10-repair-fresh-20260904

PYTHONPATH=src ./analyze_oneclass_repair.py \
  --config configs/server_v2_cifar10_repair_fresh.yaml \
  --development-traces results/server-v2-cifar10-repair-fresh-20260904/all_traces.csv \
  --evaluation-traces results/server-v2-cifar10-repair-fresh-20260904/all_traces.csv \
  --evaluation-seeds 20-29 \
  --evidence-status fresh-replication \
  --output results/server-v2-cifar10-repair-fresh-analysis-v1
```

The final R1d repair changes only the temporal alignment used for corroboration: a persistent internal tail at batch `t` may use the causal maximum of external risk from `t-5` through `t`, matching the pre-existing six-observation warning horizon. Its fresh development/test seeds are 30--34/35--44, and its immutable hashes and stop rule are in `experiments/registrations/2026-09-04-lag-repair.md`:

```bash
./run_lag_repair_replication.sh
```

The fresh R1d result is complete and independently verified. Observed fault-family gains are 0.751 and 0.670 (arithmetic mean 0.710); the mean-delta bootstrap interval is [0.572, 0.833]. R1d followed retrospective inspection of R1c test seeds; its stop rule forbids a fifth repair.

The exact repair, hashes, endpoints, and pass/fail rules were frozen in `experiments/registrations/2026-09-04-oneclass-repair.md` before any fresh trace. `repair_primary_summary.json` reports every gate; a positive retrospective diagnostic cannot substitute for the fresh result.

`./run_repair_replication.sh` implements the same sequence with two additional guards: it first requires the original CIFAR-100 directory to pass strict verification, and it refuses to overwrite either fresh destination. Its final verifier exits nonzero if an integrity check or registered scientific repair gate fails while preserving all negative outputs.

## Trace integrity

- Detector features exclude labels, accuracy, injected-fault flags, scenario identifiers, and action outcomes.
- Incident labels use known injected software events plus held-out behavioral envelopes; they do not use internal probes.
- The original event estimator uses equal-length but position-mismatched opportunities. The supplemental sensitivity position-matches window ends.
- `risk-proxy-ewma` is a nonlearned sequential uncertainty baseline; the other monitors fit only on development seeds.
- Seed, configuration hash, dataset split, checkpoint checksum, device, and package versions are recorded.
- Smoke results establish pipeline integrity only and must never be presented as CIFAR evidence.
- `results/server/LOCKED_EVALUATION` is created when locked-test analysis begins. Changes afterward require a deviation note.
- `SOURCE_MANIFEST.sha256` identifies the final source/configuration package. The registered run predates this final analysis manifest, so the immutable trace/config/checkpoint digests and deviation logs remain the authoritative provenance chain for the reported results.

## Main outputs

| Path | Purpose |
|---|---|
| `execution_source.json`, `executed_core.py` | cryptographic binding to the code and raw/canonical configuration used by the run |
| `traces/*.csv` | batch-level external/internal telemetry and outcome-only labels |
| `detector_metrics.csv` | locked-test discrimination, bootstrap intervals, calibration, lead time, false alarms, and measured participation-ratio cost |
| `diagnosis_metrics.csv` | held-seed fault-family classification from equal post-anchor windows |
| `policy_metrics.csv` | paired task, regret, recovery, and false-action outcomes by adaptation/supervisor policy |
| `figures/*.pdf` | manuscript-ready registered plots |
| `summary.json` | machine-readable headline findings and integrity counts |

## Scope

The initial factorial implements source-only inference, Tent, sharpness-aware Tent without SAR recovery, and periodic reset. The sharpness-aware trajectory is near-duplicate of Tent in the recorded runs. A separately registered extension adds independent family-level implementations of mean-teacher restoration, filtered entropy with a Fisher anchor, and a backprop-free prototype head. These paths are not presented as official-code reproductions. Their verified traces and separate analyses are listed in `RESULTS.md`.

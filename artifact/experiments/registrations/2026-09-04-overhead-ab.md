# Registration: Paired A/B telemetry overhead benchmark

Registered before reading any paired A/B outcome. The earlier per-batch component timers are not used to tune this benchmark.

## Immutable implementation

- Benchmark script: `benchmark_overhead.py`
- SHA-256: `6100bd62bed3e156d41955ddde87e0fce1700fc817e8dc80970e2a8735391c27`
- Verifier: `verify_overhead.py`, SHA-256 `f5ec15ae3ff3063161fe474192030b34da66e90baf70bdc3f63215ebcb6c3b96`
- Test: `tests/test_overhead.py`
- Test SHA-256: `6b53130bde0f72b54ea61f7e09a7a9a72f287edf82ef82b44d6e2dcfdf95f6c1`
- Execution wrapper: `run_overhead_replication.sh`, SHA-256 `ff0ed5428e68c1bdab3880c2e9752851badd0e5fb2c4f404cc7a16eb49e81a98`. The wrapper does not alter the benchmark; it records preflight GPU/process state, runs the two frozen dataset jobs sequentially, and preserves integrity and scientific-gate verdicts separately so that a negative first result cannot suppress the second measurement.
- Frozen model checkpoints and dataset configurations: the strictly verified CIFAR-10 and CIFAR-100 v2 result packages.

After the first timed outcome exists, any implementation change requires a new script, hash, registration, and output directory. Registered outputs are never overwritten.

Pre-result provenance amendment: the initially recorded script hash `0157a7d584265f01a3e16fbbdea4e4e5330291c48b00e168589af8a414b3d232` was superseded before execution and before reading any paired outcome. The only additions copy the executed script, bind configuration/checkpoint/core digests, record environment metadata, encode the already written scientific gate, and enable read-only verification. The verifier was then bound to the registered benchmark and frozen core digests before execution. The four timed paths and measurement design are unchanged.

Second pre-result implementation amendment: code inspection found that the full and sampled paths reserved a gradient-norm slot but filled it with a constant instead of reducing the gradients already computed by backpropagation. Before any paired benchmark was launched or any timing outcome read, the monitored paths were corrected to compute the same gradient norm stored by the registered trace collector. This changes the benchmark digest from `40ea2b95f9e815fdf2e99532c28589c5469a18b51ce299d0ac53c4e662ed6bad` to the final digest above and adds a source-level regression test. No mode, order, repeat, seed, workload, endpoint, or gate changes. The superseded script was never executed for an outcome.

Third pre-result execution amendment: the first wrapper invocation stopped at import time because the system `python` lacked NumPy. No benchmark loop ran and no dataset output directory or paired timing was created. The wrapper now selects the project `.venv/bin/python` when available, matching the registered server environment. This infrastructure-only correction changes the wrapper hash from `fa3bb07bffbbe3523f8f95139a165515129295333da7d9d4bdfeeca90b897abb` to the final wrapper hash above; the frozen benchmark script and every scientific design choice remain unchanged.

## Design

- Device: one CUDA GPU; the selected device and concurrent-process state are recorded before execution.
- Repeats: eight per dataset after one unrecorded warm-up.
- Workload per repeat: 60 batches of the same seeded benign-gradual stream through Tent. All four modes use identical sampled indices for that repeat.
- Modes: service only (`base`); service plus six external summaries (`external`); external summaries plus all six internal summaries every batch (`full`); and external summaries every batch plus internal summaries sampled causally every ten batches and held between observations (`sampled10`).
- Order: `base, external, sampled10, full` on even repeats and the reverse on odd repeats.
- Timing: synchronized wall time around the complete service/monitor loop. Detector-score computation is included. Remote export and tabular serialization are excluded and disclosed.
- Memory: peak CUDA allocation relative to the paired base path.
- Payload: 48 new external bytes per batch, 96 bytes per batch for full telemetry, and a mean 52.8 new bytes per batch for sampled-10 telemetry. These are float64 payloads before serialization overhead.

## Endpoints and disposition

The primary **post-result systems-repair** endpoint is paired sampled-10 overhead relative to base, summarized by the median and empirical 2.5th/97.5th percentiles across the eight matched repeats. The repair target is a median no greater than 5%. A stronger pass additionally requires the empirical upper endpoint to be no greater than 10%. Full-rate and external-only overhead, peak-memory deltas, and payload are secondary descriptive endpoints. This does not retroactively change the original v2 full-rate cost hypothesis; that outcome remains reported under the original registration.

If sampled-10 misses the 5% target, the paper will reject cost sufficiency rather than substitute component timing. A follow-on repair may profile individual probes, reduce frequency, or move computation off the request path, but it must receive a new registration and fresh measurements. Negative timings remain in the authoritative result map.

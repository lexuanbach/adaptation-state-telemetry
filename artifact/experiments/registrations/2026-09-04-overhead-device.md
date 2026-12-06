# Registration: R2b device-resident telemetry overhead

Registered after both R2 sampled-10 cost gates failed, but before executing or inspecting any R2b timing. The negative R2 directories remain authoritative evidence for a host-materializing implementation.

## Failure mechanism and permitted change

The R2 hot path repeatedly copied adaptive parameters and feature means to CPU and converted CUDA reductions to Python/NumPy scalars. The repaired path retains telemetry computation and the scalar logistic detector on the accelerator, with no per-batch host scalar extraction. This is the only intended systems change. It follows PyTorch's official guidance to avoid `.item()`, `.cpu()`, and dependent host control flow in latency-sensitive CUDA loops.

R2b does not change the model, test stream, adaptation update, telemetry features, sampled-10 schedule, detector dimensionality, ordering, repeat count, statistical summary, payload accounting, or scientific gate. Remote export and tabular serialization remain excluded and disclosed. Accordingly, R2b estimates an on-device request path; it does not erase the measured overhead of synchronous CPU materialization.

## Immutable implementation

- Frozen v2 core: `src/neuralops/core.py`, SHA-256 `b99b27ee94da7d117f656619e61f0d6b2c68ee378c6c874f782f416a738ab8ac`
- Frozen base benchmark: `benchmark_overhead.py`, SHA-256 `6100bd62bed3e156d41955ddde87e0fce1700fc817e8dc80970e2a8735391c27`
- Device-resident benchmark: `benchmark_overhead_device.py`, SHA-256 `cfc4a81e3d1ee321fe953e76af8d36a8ae6fb4596b91b2abdb4dd2f8009f3b85`
- Base verifier: `verify_overhead.py`, SHA-256 `f5ec15ae3ff3063161fe474192030b34da66e90baf70bdc3f63215ebcb6c3b96`
- R2b verifier: `verify_overhead_device.py`, SHA-256 `afa3539dd20f7767f3bf7153b86a30d2edf73c42a7bf1d4ca0452e0f8ba88299`
- Execution wrapper: `run_overhead_device_replication.sh`, SHA-256 `70f7f78ea6406a4dfb52fbab2f05cf35ce320eeef5f935f71d4fa065ec2b6822`
- Overhead tests: `tests/test_overhead.py`, SHA-256 `2a0e28825d4fc3e14afbcd4e7a7322b483f3b4014778fa8fa25c65d8f2aa817b`
- Test state: all 22 artifact tests pass at amended registration.

Any implementation change after the first R2b timed loop requires a new registration and output directory. Existing results are never overwritten.

### Pre-result amendment

The first wrapper invocation stopped during its unrecorded warm-up because the
residency assertion treated PyTorch's unspecified `cuda` request and concrete
runtime `cuda:0` device as unequal. No result directory or timing value was
created. Before rerun, the assertion was normalized to require the same device
type and to compare indices only when the requested device explicitly supplies
one. This assertion-only correction, its regression test, and the failed-log
disposition are recorded in
`experiments/deviations/2026-09-04-overhead-device-identifier.md`. The hashes
above freeze the amended implementation before the first completed R2b timing.

## Paired design

- Datasets: the strictly verified CIFAR-10 and CIFAR-100 v2 source checkpoints and frozen configurations.
- Method/stream: Tent on the same 60-batch seeded benign-gradual workload used by R2.
- Modes: base; device-resident external; device-resident full; and device-resident causal sampled-10.
- Repeats: eight after one unrecorded warm-up per dataset.
- Order: base/external/sampled-10/full on even repeats and reverse on odd repeats.
- Timing: synchronized wall time around the whole loop. The device detector score is included; remote export and serialization are excluded.
- Memory/payload: paired peak CUDA allocation plus the same 48-byte external, 96-byte full, and 52.8-byte mean sampled-10 scalar payload descriptions.
- Preflight: accelerator utilization and concurrent-process state are recorded immediately before execution.

Output directories:

- `results/server-v2-cifar10-overhead-device-v1`
- `results/server-v2-cifar100-overhead-device-v1`
- `results/server-v2-overhead-device-preflight-20260904`

## Scientific gate and disposition

For each dataset, sampled-10 median overhead must be at most 5% and its empirical 97.5th-percentile endpoint must be at most 10%. Both datasets must pass for a cross-dataset low-cost claim. Full-rate and external-only overhead, peak memory, and logical payload remain descriptive.

If either R2b gate fails, no further cost repair will be selected on these checkpoints. The manuscript will state that neither causal sampling nor device residency establishes the target and will reject low-cost sufficiency. If both pass, the manuscript will report R2 as the synchronous-host negative and R2b as a separately registered device-resident systems repair, without relabeling the original full-rate hypothesis.

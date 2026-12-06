# R2b preflight amendment: CUDA device identifier normalization

The first R2b wrapper invocation stopped during the unrecorded warm-up, before
creating either registered timing directory. The device-residency assertion
compared `torch.device("cuda:0")` (the sink's concrete runtime device) with
`torch.device("cuda")` (the benchmark's intentionally unspecified default
device). PyTorch represents these as unequal objects even when `cuda:0` is the
runtime-selected device. Thus the assertion rejected a device-resident tensor;
it did not detect a host transfer.

The amended assertion requires equal device types and, only when the requested
device includes an explicit index, equal indices. No model, stream, telemetry
feature, sampling rule, detector operation, timing boundary, order, repeat,
summary, or scientific gate changed. A unit test covers unspecified and
explicit CUDA indices. The failed wrapper log is retained remotely; it contains
no timing result. R2b remains a pre-result registered test because no output
directory or scientific value existed when this amendment was made.

# Paired-overhead wrapper interpreter correction

The first invocation of `run_overhead_replication.sh` created a preflight directory and then stopped before entering `benchmark_overhead.py`: the wrapper selected the server's system `python`, where NumPy was unavailable. No warm-up, timed loop, result directory, or paired outcome existed.

The failed preflight is preserved as `results/server-v2-overhead-preflight-20260904-failed-import`. Before any timing outcome, the wrapper was amended to select `.venv/bin/python` when present, matching the environment used by the registered v2 runs. The benchmark script, streams, modes, ordering, repeats, endpoints, and gates were unchanged. The superseding wrapper digest and both pre-result amendments are recorded in `experiments/registrations/2026-09-04-overhead-ab.md`.

#!/usr/bin/env python3
"""Summarize paired cost runs with bootstrap confidence intervals for medians."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


RNG_SEED = 20260904
BOOTSTRAP_DRAWS = 10000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def median_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    samples = values[rng.integers(0, len(values), size=(BOOTSTRAP_DRAWS, len(values)))]
    medians = np.median(samples, axis=1)
    low, high = np.quantile(medians, [0.025, 0.975])
    return float(np.median(values)), float(low), float(high)


def summarize(result: Path, rng: np.random.Generator) -> list[dict]:
    frame = pd.read_csv(result / "paired_repeats.csv")
    summary = json.loads((result / "summary.json").read_text())
    batches = int(summary["stream_batches_per_repeat"])
    records = []
    for mode in ("base", "external", "restricted_s10", "restricted_full"):
        values = 1000 * frame[f"{mode}_seconds"].to_numpy(float) / batches
        median, low, high = median_ci(values, rng)
        records.append({
            "dataset": summary["dataset"], "mode": mode, "quantity": "absolute_ms_per_batch",
            "median": median, "ci_low": low, "ci_high": high,
        })
    for mode in ("restricted_s10", "restricted_full"):
        external = frame.external_seconds.to_numpy(float)
        elapsed = frame[f"{mode}_seconds"].to_numpy(float)
        quantities = {
            "marginal_ms_per_batch": 1000 * (elapsed - external) / batches,
            "marginal_percent_vs_external": 100 * (elapsed - external) / external,
        }
        for quantity, values in quantities.items():
            median, low, high = median_ci(values, rng)
            records.append({
                "dataset": summary["dataset"], "mode": mode, "quantity": quantity,
                "median": median, "ci_low": low, "ci_high": high,
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError("Refusing to overwrite output")
    args.output.mkdir(parents=True)
    rng = np.random.default_rng(RNG_SEED)
    records = []
    sources = []
    for result in args.result:
        records.extend(summarize(result, rng))
        sources.append({
            "path": str(result.resolve()),
            "paired_repeats_sha256": sha256(result / "paired_repeats.csv"),
            "summary_sha256": sha256(result / "summary.json"),
        })
    pd.DataFrame(records).to_csv(args.output / "cost_median_confidence_intervals.csv", index=False)
    shutil.copy2(Path(__file__).resolve(), args.output / "executed_analysis.py")
    metadata = {
        "status": "complete", "random_seed": RNG_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
        "resampling_unit": "paired repeat", "sources": sources,
        "executed_analysis_sha256": sha256(args.output / "executed_analysis.py"),
    }
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import analyze_existing, run_suite, verify_result
from .report import render_latex


def main() -> None:
    parser = argparse.ArgumentParser(prog="neuralops")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run a registered experiment suite")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    analyze = subparsers.add_parser("analyze", help="derive a versioned analysis from immutable traces")
    analyze.add_argument("--config", type=Path, required=True)
    analyze.add_argument("--traces", type=Path, required=True)
    analyze.add_argument("--output", type=Path, required=True)
    report = subparsers.add_parser("report", help="render manuscript LaTeX tables from an analysis directory")
    report.add_argument("--analysis", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    verify = subparsers.add_parser("verify", help="verify trace or derived-analysis integrity")
    verify.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        print(json.dumps(run_suite(args.config, args.output), indent=2, default=float))
    elif args.command == "analyze":
        print(json.dumps(analyze_existing(args.config, args.traces, args.output), indent=2, default=float))
    elif args.command == "report":
        print(json.dumps({"files": [str(path) for path in render_latex(args.analysis, args.output)]}, indent=2))
    elif args.command == "verify":
        result = verify_result(args.result)
        print(json.dumps(result, indent=2))
        if result["status"] != "pass":
            raise SystemExit(1)


if __name__ == "__main__":
    main()

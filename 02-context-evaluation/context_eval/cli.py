from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .runner import run_suite


def build_parser() -> argparse.ArgumentParser:
    package_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Evaluate Write, Select, Compress, and Isolate policies."
    )
    parser.add_argument("--model", default="sonnet")
    parser.add_argument("--spend-cap-usd", type=float, default=12.0)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--output", type=Path, default=package_root / "runs")
    parser.add_argument("--data", type=Path, default=package_root / "eval_data")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        result = asyncio.run(
            run_suite(
                output_root=args.output,
                data_root=args.data,
                model=args.model,
                spend_cap_usd=args.spend_cap_usd,
                repetitions=args.repetitions,
            )
        )
    except (RuntimeError, ValueError) as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    print(json.dumps({"run_root": result["run_root"], "summary": result["summary"]}, indent=2))

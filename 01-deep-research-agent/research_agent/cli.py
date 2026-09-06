from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .runner import DEFAULT_QUESTION, run_comparison, run_once


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run naive and context-engineered Claude research agents."
    )
    parser.add_argument(
        "--mode",
        choices=("naive", "engineered", "compare"),
        default="engineered",
    )
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--model", default="sonnet")
    parser.add_argument("--max-budget-usd", type=float, default=2.0)
    parser.add_argument("--output", type=Path)
    return parser


async def _run(args: argparse.Namespace) -> dict:
    if args.mode == "compare":
        return await run_comparison(
            repetitions=args.runs,
            question=args.question,
            output_root=args.output,
            model=args.model,
            max_budget_usd=args.max_budget_usd,
        )

    metrics = []
    for _ in range(args.runs):
        result = await run_once(
            mode=args.mode,
            question=args.question,
            output_root=args.output,
            model=args.model,
            max_budget_usd=args.max_budget_usd,
        )
        metrics.append(result.to_dict())
    return {"mode": args.mode, "runs": metrics}


def main() -> None:
    args = build_parser().parse_args()
    try:
        payload = asyncio.run(_run(args))
    except (RuntimeError, ValueError) as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    print(json.dumps(payload, indent=2))

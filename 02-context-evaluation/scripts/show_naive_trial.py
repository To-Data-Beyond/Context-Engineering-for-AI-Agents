from __future__ import annotations

import argparse
import json
from pathlib import Path


def integer(value: int | float) -> str:
    return f"{value:,.0f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()

    payload = json.loads(args.comparison.read_text(encoding="utf-8"))
    trial = payload["raw_runs"]["naive"][0]

    print("Naive trial 1")
    print(f"SDK result: {trial['result_subtype']}")
    print(f"Assistant steps: {trial['steps']}")
    print(f"Tool calls: {trial['tool_calls']}")
    for name, count in sorted(trial["tool_names"].items()):
        print(f"  {name}: {count}")
    print(f"Final active context: {integer(trial['final_context_tokens'])} tokens")
    print(
        "Final tool-result payload: "
        f"{integer(trial['final_tool_result_tokens'])} tokens"
    )
    print(f"Cumulative tree input: {integer(trial['total_tree_input_tokens'])} tokens")
    print(f"Estimated cost: ${trial['estimated_cost_usd']:.3f}")


if __name__ == "__main__":
    main()

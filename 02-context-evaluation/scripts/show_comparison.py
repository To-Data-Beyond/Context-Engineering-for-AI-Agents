from __future__ import annotations

import argparse
import json
from pathlib import Path


def integer(value: float | int) -> str:
    return f"{value:,.0f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.comparison.read_text(encoding="utf-8"))
    naive = payload["naive"]
    engineered = payload["engineered"]

    rows = (
        ("Artifact success", f"{naive['artifact_successes']}/3", f"{engineered['artifact_successes']}/3"),
        ("SDK success", f"{naive['sdk_successes']}/3", f"{engineered['sdk_successes']}/3"),
        ("Mean tree input", integer(naive["mean_total_tree_input_tokens"]), integer(engineered["mean_total_tree_input_tokens"])),
        ("Mean peak context", integer(naive["mean_peak_step_input_tokens"]), integer(engineered["mean_peak_step_input_tokens"])),
        ("Final tool-result tokens", integer(naive["mean_final_tool_result_tokens"]), integer(engineered["mean_final_tool_result_tokens"])),
        ("Mean subagents", integer(naive["mean_subagents_spawned"]), integer(engineered["mean_subagents_spawned"])),
        ("Mean estimated cost", f"${naive['mean_estimated_cost_usd']:.3f}", f"${engineered['mean_estimated_cost_usd']:.3f}"),
        ("Compactions", integer(naive["mean_compactions"]), integer(engineered["mean_compactions"])),
    )

    print("Measured comparison - 3 runs per architecture")
    print(f"{'Metric':<28}{'Naive':>14}{'Engineered':>16}")
    for label, baseline, context_engineered in rows:
        print(f"{label:<28}{baseline:>14}{context_engineered:>16}")


if __name__ == "__main__":
    main()

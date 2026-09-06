from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_agent.metrics import RunMetrics
from research_agent.runner import DEFAULT_QUESTION, summarize_runs


def load_runs(root: Path, mode: str) -> list[RunMetrics]:
    runs: list[RunMetrics] = []
    for path in sorted(root.glob(f"*-{mode}-*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.setdefault("sdk_success", payload["result_subtype"] == "success")
        payload.setdefault("query_results", 1)
        payload.setdefault("completion_retries", 0)
        if mode == "engineered":
            artifact_success = (
                payload.get("report_written", False)
                and payload.get("citation_count", 0) >= 2
            )
        else:
            artifact_success = (
                payload["sdk_success"] and payload.get("citation_count", 0) >= 2
            )
        payload.setdefault("artifact_success", artifact_success)
        payload["task_success"] = artifact_success
        runs.append(RunMetrics(**payload))
    if len(runs) != 3:
        raise ValueError(f"expected 3 {mode} runs in {root}, found {len(runs)}")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--naive-root", type=Path, required=True)
    parser.add_argument("--engineered-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    naive = load_runs(args.naive_root, "naive")
    engineered = load_runs(args.engineered_root, "engineered")
    naive_summary = summarize_runs(naive)
    engineered_summary = summarize_runs(engineered)

    def percent_change(field: str) -> float:
        baseline = naive_summary[field]
        return ((engineered_summary[field] / baseline) - 1) * 100

    payload = {
        "question": DEFAULT_QUESTION,
        "model_option": "sonnet",
        "repetitions_per_mode": 3,
        "naive": naive_summary,
        "engineered": engineered_summary,
        "engineered_change_percent": {
            "mean_total_tree_input_tokens": percent_change(
                "mean_total_tree_input_tokens"
            ),
            "mean_peak_step_input_tokens": percent_change(
                "mean_peak_step_input_tokens"
            ),
            "mean_final_tool_result_tokens": percent_change(
                "mean_final_tool_result_tokens"
            ),
            "mean_lead_tool_result_characters": percent_change(
                "mean_lead_tool_result_characters"
            ),
            "mean_estimated_cost_usd": percent_change(
                "mean_estimated_cost_usd"
            ),
        },
        "measurement_notes": [
            "Artifact success requires a substantive report with at least two URLs.",
            "SDK success records whether the final ResultMessage subtype was success.",
            "Estimated cost is the SDK local estimate, not authoritative OpenRouter billing.",
            "No run reached a compaction boundary.",
        ],
        "raw_runs": {
            "naive": [run.to_dict() for run in naive],
            "engineered": [run.to_dict() for run in engineered],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"naive": payload["naive"], "engineered": payload["engineered"]}, indent=2))


if __name__ == "__main__":
    main()

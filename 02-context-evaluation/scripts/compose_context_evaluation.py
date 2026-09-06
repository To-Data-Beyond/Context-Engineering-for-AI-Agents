from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from context_eval.runner import BudgetLedger, summarize


def _compact_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    compact = {
        key: value
        for key, value in snapshot.items()
        if key not in {"gridRows"}
    }
    if "memoryFiles" in compact:
        compact["memoryFiles"] = [
            {
                **item,
                "path": (
                    "trial/CLAUDE.md"
                    if "/runs/" in str(item.get("path", ""))
                    else "code/CLAUDE.md"
                ),
            }
            for item in compact["memoryFiles"]
        ]
    return compact


def _compact_result(result: dict[str, Any]) -> dict[str, Any]:
    compact = copy.deepcopy(result)
    trace = compact.get("trace", {})
    trace["context_snapshots"] = [
        _compact_snapshot(snapshot)
        for snapshot in trace.get("context_snapshots", [])
    ]
    return compact


def compose(
    main_path: Path,
    compression_path: Path,
    isolation_path: Path | None = None,
) -> dict[str, Any]:
    main = json.loads(main_path.read_text(encoding="utf-8"))
    compression = json.loads(compression_path.read_text(encoding="utf-8"))
    original_compression = next(
        item for item in main["results"] if item.get("experiment") == "compress"
    )
    replacement_isolation = (
        json.loads(isolation_path.read_text(encoding="utf-8"))
        if isolation_path
        else None
    )
    results = [
        compression if item is original_compression else item
        for item in main["results"]
    ]
    if replacement_isolation is not None:
        results = [
            replacement_isolation if item.get("experiment") == "isolate" else item
            for item in results
        ]
    compact_results = [_compact_result(item) for item in results]
    ledger = BudgetLedger(cap_usd=15.0, reserve_usd=0.0)
    for result in compact_results:
        ledger.record(result)

    environment_path = main_path.parent / "environment.json"
    return {
        "protocol": {
            "captured_at": json.loads(
                environment_path.read_text(encoding="utf-8")
            )["captured_at"],
            "primary_run": str(main_path),
            "replacement_compression_run": str(compression_path),
            "replacement_isolation_run": (
                str(isolation_path) if isolation_path else None
            ),
            "model_trials": 26,
            "write_select_stress_repetitions": 2,
            "ablation_repetitions": 2,
            "tool_catalog_trials_per_variant": 1,
            "compression_trials": 1,
            "isolation_trials": 1,
            "cost_note": (
                "SDK local estimates for included valid trials; setup, smoke, "
                "and excluded trials are not included"
            ),
        },
        "environment": json.loads(environment_path.read_text(encoding="utf-8")),
        "excluded_trials": [
            {
                "trial": original_compression["trace"]["trial_id"],
                "reason": (
                    "No compact_boundary was emitted; tokens before and after "
                    "were both 29,024, so this was not a compaction trial"
                ),
                "estimated_cost_usd": original_compression["trace"][
                    "estimated_cost_usd"
                ],
            }
        ],
        "summary": summarize(compact_results, ledger),
        "results": compact_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("main", type=Path)
    parser.add_argument("compression", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--isolation", type=Path)
    args = parser.parse_args()
    payload = compose(args.main, args.compression, args.isolation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from typing import Any, Awaitable, Callable
from uuid import uuid4

from .experiments import (
    run_ablation_trial,
    run_compression_trial,
    run_isolation_trial,
    run_selection_trial,
    run_stress_trial,
    run_tool_catalog_trial,
    run_write_trial,
)
from .runtime import has_api_authentication


ABLATION_VARIANTS = (
    "naive",
    "context_engineered",
    "evaluated",
    "no_memory",
    "no_tool_retrieval",
    "no_scratchpad",
    "no_compaction",
    "no_subagents",
)


@dataclass
class BudgetLedger:
    cap_usd: float
    reserve_usd: float = 0.75
    estimated_spend_usd: float = 0.0

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.cap_usd - self.estimated_spend_usd)

    def can_start(self) -> bool:
        return self.remaining_usd > self.reserve_usd

    def record(self, result: dict[str, Any]) -> None:
        trace = result.get("trace", {})
        self.estimated_spend_usd += float(trace.get("estimated_cost_usd", 0.0))


def _new_run_root(output_root: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = output_root / f"{timestamp}-context-eval-{uuid4().hex[:8]}"
    root.mkdir(parents=True)
    return root


def _write_environment(run_root: Path, model: str, spend_cap_usd: float) -> None:
    payload = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "operating_system": platform.platform(),
        "python": sys.version,
        "claude_agent_sdk": version("claude-agent-sdk"),
        "model_option": model,
        "spend_cap_usd": spend_cap_usd,
        "anthropic_base_url": os.environ.get("ANTHROPIC_BASE_URL"),
        "default_sonnet_model": os.environ.get("ANTHROPIC_DEFAULT_SONNET_MODEL"),
        "authentication": (
            "bearer_token" if os.environ.get("ANTHROPIC_AUTH_TOKEN") else "api_key"
        ),
    }
    (run_root / "environment.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def _snapshot_value(result: dict[str, Any], key: str) -> int | None:
    snapshots = result.get("trace", {}).get("context_snapshots", [])
    if not snapshots:
        return None
    value = snapshots[-1].get(key)
    return value if isinstance(value, int) else None


def _mean(results: list[dict[str, Any]], getter: Callable[[dict[str, Any]], Any]) -> float | None:
    values = [value for item in results if (value := getter(item)) is not None]
    return mean(values) if values else None


def summarize(results: list[dict[str, Any]], ledger: BudgetLedger) -> dict[str, Any]:
    write = [item for item in results if item.get("experiment") == "write"]
    select = [item for item in results if item.get("experiment") == "select"]
    tools = [item for item in results if item.get("experiment") == "select_tools"]
    compress = [item for item in results if item.get("experiment") == "compress"]
    stress = [item for item in results if item.get("experiment") == "stress"]
    isolate = [item for item in results if item.get("experiment") == "isolate"]
    ablations = [item for item in results if item.get("experiment") == "ablation"]

    ablation_summary: dict[str, Any] = {}
    for variant in ABLATION_VARIANTS:
        trials = [item for item in ablations if item.get("variant") == variant]
        if not trials:
            continue
        ablation_summary[variant] = {
            "trials": len(trials),
            "task_success_rate": _mean(
                trials,
                lambda item: float(item["score"]["task_success"]),
            ),
            "evidence_recall": _mean(
                trials,
                lambda item: item["score"]["evidence"]["recall"],
            ),
            "context_precision": _mean(
                trials,
                lambda item: item["score"]["exposure"]["context_precision"],
            ),
            "exposure_ratio": _mean(
                trials,
                lambda item: item["score"]["exposure"]["exposure_ratio"],
            ),
            "mean_final_context_tokens": _mean(
                trials,
                lambda item: _snapshot_value(item, "totalTokens"),
            ),
            "mean_estimated_cost_usd": _mean(
                trials,
                lambda item: item["trace"]["estimated_cost_usd"],
            ),
        }

    tool_summary: dict[str, Any] = {}
    for variant in ("all_schemas", "tool_search"):
        trials = [item for item in tools if item.get("variant") == variant]
        if not trials:
            continue
        tool_summary[variant] = {
            "trials": len(trials),
            "precision": _mean(trials, lambda item: item["score"]["precision"]),
            "recall": _mean(trials, lambda item: item["score"]["recall"]),
            "mean_final_context_tokens": _mean(
                trials,
                lambda item: _snapshot_value(item, "totalTokens"),
            ),
            "mean_estimated_cost_usd": _mean(
                trials,
                lambda item: item["trace"]["estimated_cost_usd"],
            ),
        }

    return {
        "estimated_spend_usd": ledger.estimated_spend_usd,
        "spend_cap_usd": ledger.cap_usd,
        "completed_trials": len(results),
        "write": {
            "trials": len(write),
            "precision": _mean(write, lambda item: item["score"]["precision"]),
            "recall": _mean(write, lambda item: item["score"]["recall"]),
            "contradicted_write_rate": _mean(
                write,
                lambda item: float(item["score"]["contradicted_written"]),
            ),
        },
        "select": {
            "trials": len(select),
            "memory_retrieval_precision": _mean(
                select,
                lambda item: item["score"]["memory_retrieval"]["precision"],
            ),
            "memory_retrieval_recall": _mean(
                select,
                lambda item: item["score"]["memory_retrieval"]["recall"],
            ),
            "knowledge_retrieval_precision": _mean(
                select,
                lambda item: item["score"]["knowledge_retrieval"]["precision"],
            ),
            "knowledge_retrieval_recall": _mean(
                select,
                lambda item: item["score"]["knowledge_retrieval"]["recall"],
            ),
        },
        "tool_selection": tool_summary,
        "compress": {
            "trials": len(compress),
            "retention_rate": _mean(
                compress,
                lambda item: item["score"]["retention_rate"],
            ),
            "discard_rate": _mean(
                compress,
                lambda item: item["score"]["discard_rate"],
            ),
            "compression_ratio": _mean(
                compress,
                lambda item: item["score"]["compression_ratio"],
            ),
        },
        "stress": {
            "trials": len(stress),
            "pass_rate": _mean(stress, lambda item: item["score"]["pass_rate"]),
        },
        "isolate": {
            "trials": len(isolate),
            "delegated_prompt_characters": _mean(
                isolate,
                lambda item: item["score"]["delegated_prompt_characters"],
            ),
            "artifact_exposure_ratio": _mean(
                isolate,
                lambda item: item["score"]["artifact_exposure_ratio"],
            ),
        },
        "ablations": ablation_summary,
    }


async def run_suite(
    *,
    output_root: Path,
    data_root: Path,
    model: str = "sonnet",
    spend_cap_usd: float = 12.0,
    repetitions: int = 2,
) -> dict[str, Any]:
    if not has_api_authentication():
        raise RuntimeError("Claude Agent SDK authentication is not configured")
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")
    if not 0 < spend_cap_usd <= 15:
        raise ValueError("spend_cap_usd must be between 0 and 15")

    run_root = _new_run_root(output_root)
    _write_environment(run_root, model, spend_cap_usd)
    ledger = BudgetLedger(spend_cap_usd)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    async def execute(
        name: str,
        factory: Callable[..., Awaitable[dict[str, Any]]],
        *,
        per_query_budget: float,
        **kwargs: Any,
    ) -> bool:
        if not ledger.can_start():
            failures.append({"trial": name, "error": "global spend reserve reached"})
            return False
        trial_root = run_root / name
        trial_root.mkdir(parents=True)
        try:
            result = await factory(
                trial_id=name,
                data_root=data_root,
                run_root=trial_root,
                model=model,
                max_budget_usd=min(per_query_budget, ledger.remaining_usd),
                **kwargs,
            )
        except Exception as error:
            failures.append(
                {"trial": name, "error": f"{type(error).__name__}: {error}"}
            )
            return True
        results.append(result)
        ledger.record(result)
        payload = {
            "results": results,
            "failures": failures,
            "summary": summarize(results, ledger),
        }
        (run_root / "results.json").write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )
        return True

    for repetition in range(1, repetitions + 1):
        if not await execute(
            f"write-{repetition}",
            run_write_trial,
            per_query_budget=0.45,
        ):
            break
        if not await execute(
            f"select-{repetition}",
            run_selection_trial,
            per_query_budget=0.75,
        ):
            break
        if not await execute(
            f"stress-{repetition}",
            run_stress_trial,
            per_query_budget=0.45,
        ):
            break

    for tool_search in (False, True):
        if not await execute(
            f"tools-{'search' if tool_search else 'all'}",
            run_tool_catalog_trial,
            per_query_budget=1.0,
            tool_search=tool_search,
        ):
            break

    await execute(
        "compression-1",
        run_compression_trial,
        per_query_budget=4.0,
    )
    await execute(
        "isolation-1",
        run_isolation_trial,
        per_query_budget=1.1,
    )

    for variant in ABLATION_VARIANTS:
        for repetition in range(1, repetitions + 1):
            if not await execute(
                f"ablation-{variant}-{repetition}",
                run_ablation_trial,
                per_query_budget=0.45,
                variant=variant,
            ):
                break

    payload = {
        "run_root": str(run_root),
        "results": results,
        "failures": failures,
        "summary": summarize(results, ledger),
    }
    (run_root / "results.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload

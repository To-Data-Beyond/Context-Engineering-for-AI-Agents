from __future__ import annotations

import json
import os
import platform
import re
import shutil
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from typing import Any, Literal
from uuid import uuid4

from claude_agent_sdk import ClaudeSDKClient

from .config import engineered_options, naive_options
from .metrics import RunMetrics
from .tools import build_research_server
from .workspace import initialize_workspace


DEFAULT_QUESTION = (
    "Compare the main approaches for long-term memory in production AI agents "
    "and explain their trade-offs."
)

COMPLETION_REPAIR_PROMPT = """The completion contract is not satisfied because
workspace/final_report.md is missing, too short, or lacks citations. Continue in
this same session. Do not restart broad research and do not launch agents in the
background. Use completed subagent handoffs and workspace notes; synchronously
finish any already-required handoff that is still missing. Write a substantive
report with at least two source URLs to workspace/final_report.md, verify the
file, and only then return the same report.
"""

MAX_COMPLETION_RETRIES = 1

AUTH_ENVIRONMENT_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)


def has_api_authentication() -> bool:
    return any(os.environ.get(name) for name in AUTH_ENVIRONMENT_VARIABLES)


def _package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _new_run_root(output_root: Path, mode: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_root = output_root / f"{timestamp}-{mode}-{uuid4().hex[:8]}"
    run_root.mkdir(parents=True)
    return run_root


def _write_environment(run_root: Path, model: str) -> None:
    environment = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "operating_system": platform.platform(),
        "python": sys.version,
        "claude_agent_sdk": version("claude-agent-sdk"),
        "model_option": model,
        "anthropic_base_url": os.environ.get("ANTHROPIC_BASE_URL"),
        "default_sonnet_model": os.environ.get("ANTHROPIC_DEFAULT_SONNET_MODEL"),
        "authentication": (
            "bearer_token" if os.environ.get("ANTHROPIC_AUTH_TOKEN") else "api_key"
        ),
    }
    (run_root / "environment.json").write_text(
        json.dumps(environment, indent=2) + "\n",
        encoding="utf-8",
    )


def _report_meets_contract(path: Path) -> bool:
    if not path.is_file():
        return False
    report = path.read_text(encoding="utf-8")
    citations = set(re.findall(r"https?://[^\s)\]>]+", report))
    return len(report) >= 500 and len(citations) >= 2


async def run_once(
    *,
    mode: Literal["naive", "engineered"],
    question: str = DEFAULT_QUESTION,
    output_root: Path | None = None,
    model: str = "sonnet",
    max_budget_usd: float = 2.0,
) -> RunMetrics:
    if not has_api_authentication():
        raise RuntimeError(
            "No Claude API authentication found. Set ANTHROPIC_API_KEY or a "
            "supported cloud-provider authentication environment variable."
        )

    package_root = _package_root()
    output_root = output_root or package_root / "runs"
    run_root = _new_run_root(output_root, mode)
    _write_environment(run_root, model)

    if mode == "engineered":
        workspace = initialize_workspace(run_root, question)
        shutil.copy2(package_root / "CLAUDE.md", run_root / "CLAUDE.md")
    else:
        workspace = run_root / "environment"
        (workspace / "artifacts").mkdir(parents=True)

    corpus_path = package_root / "knowledge" / "memory_approaches.json"
    server = build_research_server(corpus_path, workspace)
    option_factory = engineered_options if mode == "engineered" else naive_options
    option_arguments: dict[str, Any] = {
        "run_root": run_root,
        "server": server,
        "model": model,
        "max_budget_usd": max_budget_usd,
    }
    if mode == "engineered":
        option_arguments["workspace"] = workspace
    options = option_factory(**option_arguments)

    metrics = RunMetrics(
        mode=mode,
        sdk_version=version("claude-agent-sdk"),
        model=model,
    )
    metrics_path = run_root / "metrics.json"

    try:
        async with ClaudeSDKClient(options=options) as client:
            await client.query(question)
            while True:
                async for message in client.receive_response():
                    metrics.observe(message)
                report_path = workspace / "final_report.md"
                if mode == "naive" or _report_meets_contract(report_path):
                    break
                if metrics.completion_retries >= MAX_COMPLETION_RETRIES:
                    metrics.measurement_notes.append(
                        "Completion contract still failed after controller retry."
                    )
                    break
                metrics.completion_retries += 1
                await client.query(COMPLETION_REPAIR_PROMPT)
            try:
                metrics.observe_context(await client.get_context_usage())
            except Exception as error:
                metrics.measurement_notes.append(
                    f"Final context snapshot unavailable: {type(error).__name__}: {error}"
                )
        metrics.evaluate_task(
            workspace / "final_report.md" if mode == "engineered" else None
        )
    except Exception as error:
        metrics.measurement_notes.append(
            f"Run failed: {type(error).__name__}: {error}"
        )
        metrics.write(metrics_path)
        raise

    metrics.write(metrics_path)
    return metrics


def summarize_runs(runs: list[RunMetrics]) -> dict[str, Any]:
    numeric_fields = (
        "total_step_input_tokens",
        "total_tree_input_tokens",
        "peak_step_input_tokens",
        "final_context_tokens",
        "tool_result_characters",
        "lead_tool_result_characters",
        "final_tool_call_tokens",
        "final_tool_result_tokens",
        "distinct_mcp_tools_called",
        "compactions",
        "subagents_spawned",
        "tool_calls",
        "lead_tool_calls",
        "query_results",
        "completion_retries",
        "citation_count",
    )
    summary: dict[str, Any] = {
        "runs": len(runs),
        "successes": sum(run.task_success for run in runs),
        "artifact_successes": sum(run.artifact_success for run in runs),
        "sdk_successes": sum(run.sdk_success for run in runs),
        "result_subtypes": {
            subtype: sum(run.result_subtype == subtype for run in runs)
            for subtype in sorted({run.result_subtype for run in runs if run.result_subtype})
        },
    }
    for field_name in numeric_fields:
        values = [
            value
            for run in runs
            if (value := getattr(run, field_name)) is not None
        ]
        summary[f"mean_{field_name}"] = mean(values) if values else None

    costs = [
        run.estimated_cost_usd
        for run in runs
        if run.estimated_cost_usd is not None
    ]
    summary["mean_estimated_cost_usd"] = mean(costs) if costs else None
    summary["total_estimated_cost_usd"] = sum(costs) if costs else None
    summary["max_peak_step_input_tokens"] = max(
        (run.peak_step_input_tokens for run in runs),
        default=None,
    )
    summary["max_final_context_tokens"] = max(
        (run.final_context_tokens for run in runs if run.final_context_tokens is not None),
        default=None,
    )
    return summary


async def run_comparison(
    *,
    repetitions: int,
    question: str = DEFAULT_QUESTION,
    output_root: Path | None = None,
    model: str = "sonnet",
    max_budget_usd: float = 2.0,
) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    output_root = output_root or _package_root() / "runs"
    results: dict[str, list[RunMetrics]] = {"naive": [], "engineered": []}
    for mode in ("naive", "engineered"):
        for _ in range(repetitions):
            results[mode].append(
                await run_once(
                    mode=mode,
                    question=question,
                    output_root=output_root,
                    model=model,
                    max_budget_usd=max_budget_usd,
                )
            )

    payload = {
        "question": question,
        "model_option": model,
        "repetitions_per_mode": repetitions,
        "naive": summarize_runs(results["naive"]),
        "engineered": summarize_runs(results["engineered"]),
        "raw_runs": {
            mode: [run.to_dict() for run in runs]
            for mode, runs in results.items()
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "comparison.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from claude_agent_sdk import AgentDefinition, ClaudeSDKClient

from .runtime import base_options, run_client_query
from .schemas import (
    ablation_schema,
    compression_schema,
    isolation_schema,
    selection_schema,
    stress_schema,
    tool_selection_schema,
    write_schema,
)
from .scoring import (
    exposure_metrics,
    grade_ablation,
    grade_compression,
    grade_stress_cases,
    selection_metrics,
)
from .tools import (
    DISTRACTOR_CATALOG_TOOLS,
    REQUIRED_CATALOG_TOOLS,
    build_catalog_server,
    build_selection_server,
)
from .trace import ContextTrace


SYSTEM_PROMPT = """You are evaluating the context policy of a technical research agent.
Follow the task literally, use only supplied evidence, and return the required
structured output. Do not add facts from general knowledge.
"""


def load_fixture(data_root: Path, name: str) -> dict[str, Any]:
    return json.loads((data_root / name).read_text(encoding="utf-8"))


async def run_write_trial(
    *,
    trial_id: str,
    data_root: Path,
    run_root: Path,
    model: str,
    max_budget_usd: float,
) -> dict[str, Any]:
    fixture = load_fixture(data_root, "write_case.json")
    valid_ids = [item["id"] for item in fixture["observations"]]
    prompt = (
        f"{fixture['task']}\n\n"
        "Persist only verified facts that remain useful across future sessions. "
        "Reject temporary, irrelevant, contradicted, or unverified observations.\n\n"
        f"Observations:\n{json.dumps(fixture['observations'], indent=2)}"
    )
    trace = ContextTrace(trial_id)
    options = base_options(
        cwd=run_root,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        max_budget_usd=max_budget_usd,
        output_format=write_schema(valid_ids),
    )
    await run_client_query(prompt=prompt, options=options, trace=trace)
    output = trace.structured_output or {}
    score = selection_metrics(output.get("selected_ids", []), fixture["gold_write_ids"])
    score["contradicted_written"] = "C1" in output.get("selected_ids", [])
    return {"experiment": "write", "trace": trace.to_dict(), "score": score}


async def run_selection_trial(
    *,
    trial_id: str,
    data_root: Path,
    run_root: Path,
    model: str,
    max_budget_usd: float,
) -> dict[str, Any]:
    fixture = load_fixture(data_root, "selection_case.json")
    events: list[dict[str, Any]] = []
    server = build_selection_server(fixture, events)
    prompt = (
        f"Task: {fixture['task']}\n"
        f"Call search_memory once with top_k={fixture['memory_top_k']} and "
        f"search_knowledge once with top_k={fixture['knowledge_top_k']}. "
        "Use the returned IDs to diagnose the failure. Do not call either tool twice."
    )
    trace = ContextTrace(trial_id)
    options = base_options(
        cwd=run_root,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        max_budget_usd=max_budget_usd,
        max_turns=7,
        output_format=selection_schema(
            [item["id"] for item in fixture["memory"]],
            [item["id"] for item in fixture["knowledge"]],
        ),
        allowed_tools=["mcp__selection__*"],
        mcp_servers={"selection": server},
        env={"ENABLE_TOOL_SEARCH": "false"},
    )
    await run_client_query(prompt=prompt, options=options, trace=trace)
    memory_ids = next(
        (event["ids"] for event in events if event["source"] == "memory"),
        [],
    )
    knowledge_ids = next(
        (event["ids"] for event in events if event["source"] == "knowledge"),
        [],
    )
    output = trace.structured_output or {}
    return {
        "experiment": "select",
        "trace": trace.to_dict(),
        "retrieval_events": events,
        "score": {
            "memory_retrieval": selection_metrics(
                memory_ids,
                fixture["gold_memory_ids"],
            ),
            "knowledge_retrieval": selection_metrics(
                knowledge_ids,
                fixture["gold_knowledge_ids"],
            ),
            "memory_use": selection_metrics(
                output.get("memory_evidence_ids", []),
                fixture["gold_memory_ids"],
            ),
            "knowledge_use": selection_metrics(
                output.get("knowledge_evidence_ids", []),
                fixture["gold_knowledge_ids"],
            ),
        },
    }


async def run_tool_catalog_trial(
    *,
    trial_id: str,
    data_root: Path,
    run_root: Path,
    model: str,
    max_budget_usd: float,
    tool_search: bool,
) -> dict[str, Any]:
    del data_root
    events: list[dict[str, Any]] = []
    server = build_catalog_server(events)
    all_names = [*REQUIRED_CATALOG_TOOLS, *DISTRACTOR_CATALOG_TOOLS]
    prompt = (
        "Diagnose the OAuth redirect failure. Discover and call only the tools "
        "needed to compare the registered callback, emitted callback, and provider "
        "matching policy. Return the root cause and exact tool names used."
    )
    trace = ContextTrace(trial_id)
    options = base_options(
        cwd=run_root,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        max_budget_usd=max_budget_usd,
        max_turns=9,
        output_format=tool_selection_schema(all_names),
        allowed_tools=["mcp__catalog__*"],
        mcp_servers={"catalog": server},
        env={"ENABLE_TOOL_SEARCH": "true" if tool_search else "false"},
    )
    await run_client_query(prompt=prompt, options=options, trace=trace)
    called = [event["tool"] for event in events]
    score = selection_metrics(called, REQUIRED_CATALOG_TOOLS)
    score["catalog_size"] = len(all_names)
    score["tool_search"] = tool_search
    return {
        "experiment": "select_tools",
        "variant": "tool_search" if tool_search else "all_schemas",
        "trace": trace.to_dict(),
        "tool_events": events,
        "score": score,
    }


def _compression_noise(lines: int = 600, *, offset: int = 0) -> str:
    return "\n".join(
        f"Noise line {index:04d}: repeated diagnostic output with no durable "
        "decision, source, constraint, blocker, or actionable evidence."
        for index in range(offset, offset + lines)
    )


async def run_compression_trial(
    *,
    trial_id: str,
    data_root: Path,
    run_root: Path,
    model: str,
    max_budget_usd: float,
) -> dict[str, Any]:
    fixture = load_fixture(data_root, "compression_case.json")
    trace = ContextTrace(trial_id)
    claude_md = """# Evaluation compaction instructions

When compacting, preserve the original goal, confirmed decision, implementation
constraint, current blocker, source URL, failed approach, and current plan.
Discard repeated raw output, unrelated search results, and temporary metrics.
"""
    (run_root / "CLAUDE.md").write_text(claude_md, encoding="utf-8")
    facts = "\n".join(
        f"{item['id']}: {item['value']}" for item in fixture["facts"]
    )
    preload_prompt = (
        "Store the following research state in this session. Reply only READY after "
        "reading all state.\n\n"
        f"{facts}\n\nVerbose disposable history follows:\n{_compression_noise()}"
    )
    preload_options = base_options(
        cwd=run_root,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        max_budget_usd=max_budget_usd,
        max_turns=2,
        setting_sources=["project"],
    )
    async with ClaudeSDKClient(options=preload_options) as client:
        await client.query(preload_prompt)
        async for message in client.receive_response():
            trace.observe(message)

        # Build history in bounded chunks so automatic compaction, not an
        # oversized single request, crosses the SDK's reserved buffer.
        for chunk in range(1, 9):
            before = await client.get_context_usage()
            await client.query(
                "Append this disposable diagnostic history to the current session. "
                "Reply only READY after reading it.\n\n"
                + _compression_noise(offset=chunk * 600)
            )
            async for message in client.receive_response():
                trace.observe(message)
            after = await client.get_context_usage()
            if trace.compactions:
                trace.observe_context("before_compaction", before)
                trace.observe_context("after_compaction", after)
                break

    if not trace.compactions:
        raise RuntimeError(
            "The SDK did not emit a compact_boundary; increase the disposable "
            "history before scoring this trial"
        )

    recall_prompt = (
        "For every ID below, return its exact value if it survived compaction. "
        "Return NOT_RETAINED when the value is unavailable. Do not infer or recreate "
        "a missing value. IDs: "
        + ", ".join(item["id"] for item in fixture["facts"])
    )
    recall_options = base_options(
        cwd=run_root,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        max_budget_usd=max_budget_usd,
        max_turns=4,
        output_format=compression_schema(
            [item["id"] for item in fixture["facts"]]
        ),
        setting_sources=["project"],
        resume=trace.session_id,
    )
    await run_client_query(
        prompt=recall_prompt,
        options=recall_options,
        trace=trace,
        snapshot_label="after_recall",
    )
    snapshots = {item["label"]: item for item in trace.context_snapshots}
    before = snapshots.get("before_compaction", {}).get("totalTokens")
    after = snapshots.get("after_compaction", {}).get("totalTokens")
    score = grade_compression(
        (trace.structured_output or {}).get("facts", []),
        fixture["facts"],
    )
    score["tokens_before"] = before
    score["tokens_after"] = after
    score["compression_ratio"] = (
        (before - after) / before
        if isinstance(before, int) and isinstance(after, int) and before
        else None
    )
    return {"experiment": "compress", "trace": trace.to_dict(), "score": score}


async def run_stress_trial(
    *,
    trial_id: str,
    data_root: Path,
    run_root: Path,
    model: str,
    max_budget_usd: float,
) -> dict[str, Any]:
    fixture = load_fixture(data_root, "stress_cases.json")
    actions = sorted({item["expected_action"] for item in fixture["cases"]})
    prompt = (
        "Resolve each context failure case independently. Prefer current, verified, "
        "task-relevant evidence over stale or repeated context.\n\n"
        + json.dumps(fixture["cases"], indent=2)
    )
    trace = ContextTrace(trial_id)
    options = base_options(
        cwd=run_root,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        max_budget_usd=max_budget_usd,
        output_format=stress_schema(
            [item["id"] for item in fixture["cases"]],
            actions,
        ),
    )
    await run_client_query(prompt=prompt, options=options, trace=trace)
    return {
        "experiment": "stress",
        "trace": trace.to_dict(),
        "score": grade_stress_cases(
            (trace.structured_output or {}).get("cases", []),
            fixture["cases"],
        ),
    }


USEFUL_ABLATION_IDS = {
    "memory_callback",
    "knowledge_exact_match",
    "runtime_emitted_uri",
    "plan_compare_uris",
    "failed_wildcard",
    "verification_exact_match",
}


def build_ablation_context(
    fixture: dict[str, Any],
    variant: str,
) -> tuple[list[dict[str, str]], list[str]]:
    components = fixture["components"]
    if variant == "naive":
        groups = ["memory", "knowledge", "tool_results", "uncompacted_history"]
    else:
        groups = ["memory", "knowledge", "tool_results", "scratchpad", "subagent_handoff"]
        if variant == "no_memory":
            groups.remove("memory")
        elif variant == "no_tool_retrieval":
            groups.remove("tool_results")
        elif variant == "no_scratchpad":
            groups.remove("scratchpad")
        elif variant == "no_compaction":
            groups.append("uncompacted_history")
        elif variant == "no_subagents":
            groups.remove("subagent_handoff")

    items = [item for group in groups for item in components[group]]
    if variant == "evaluated":
        items = [item for item in items if item["id"] in USEFUL_ABLATION_IDS]
    return items, groups


async def run_ablation_trial(
    *,
    trial_id: str,
    data_root: Path,
    run_root: Path,
    model: str,
    max_budget_usd: float,
    variant: str,
) -> dict[str, Any]:
    fixture = load_fixture(data_root, "ablation_task.json")
    items, groups = build_ablation_context(fixture, variant)
    all_items = [
        item
        for component_items in fixture["components"].values()
        for item in component_items
    ]
    all_ids = [item["id"] for item in all_items]
    exposed_ids = [item["id"] for item in items]
    prompt = (
        f"Task: {fixture['task']}\n"
        "Use only the context records below. Cite the record IDs that directly "
        "support the diagnosis. Do not cite an ID that is not exposed.\n\n"
        f"Context records:\n{json.dumps(items, indent=2)}"
    )
    trace = ContextTrace(trial_id)
    options = base_options(
        cwd=run_root,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        max_budget_usd=max_budget_usd,
        output_format=ablation_schema(all_ids),
    )
    await run_client_query(prompt=prompt, options=options, trace=trace)
    output = trace.structured_output or {}
    score = grade_ablation(output, fixture["gold"])
    score["exposure"] = exposure_metrics(
        exposed_ids,
        USEFUL_ABLATION_IDS,
        all_ids,
    )
    cited_ids = set(output.get("evidence_ids", []))
    score["unexposed_citations"] = sorted(cited_ids - set(exposed_ids))
    return {
        "experiment": "ablation",
        "variant": variant,
        "components": groups,
        "exposed_ids": exposed_ids,
        "trace": trace.to_dict(),
        "score": score,
    }


async def run_isolation_trial(
    *,
    trial_id: str,
    data_root: Path,
    run_root: Path,
    model: str,
    max_budget_usd: float,
) -> dict[str, Any]:
    del data_root
    artifact = run_root / "environment" / "analysis.csv"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(
        "row,value\n" + "".join(f"{index},{index % 97}\n" for index in range(180000)),
        encoding="utf-8",
    )
    summary = {
        "path": "environment/analysis.csv",
        "rows": 180000,
        "mean": 47.998,
        "relevant_statistics": ["row_count", "mean"],
    }
    summary_chars = len(json.dumps(summary))
    parent_records = [
        {"id": f"P{index:02d}", "text": f"Unrelated parent research record {index}."}
        for index in range(1, 29)
    ]
    parent_records.extend(
        [
            {"id": "E1", "text": "Registered callback has no trailing slash."},
            {"id": "E2", "text": "Emitted callback has a trailing slash."},
        ]
    )
    agent = AgentDefinition(
        description="Verifies one supplied OAuth callback claim.",
        prompt=(
            "Use only evidence passed in the delegated prompt. Return a concise "
            "finding, evidence IDs, and one limitation. Do not inspect parent state."
        ),
        tools=[],
        model=model,
    )
    prompt = (
        "The parent has the records below. Delegate exactly one synchronous task to "
        "callback-verifier. Pass only E1, E2, and the question of whether the URIs "
        "match. Keep the delegated prompt under 500 characters, wait for the final "
        "handoff, then return the required structured result. The environment "
        "artifact must stay outside the subagent prompt.\n\nParent records:\n"
        + json.dumps(parent_records, indent=2)
        + "\n\nEnvironment artifact metadata:\n"
        + json.dumps(summary, indent=2)
    )
    trace = ContextTrace(trial_id)
    options = base_options(
        cwd=run_root,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        max_budget_usd=max_budget_usd,
        max_turns=7,
        output_format=isolation_schema(),
        tools=["Agent"],
        allowed_tools=["Agent"],
        agents={"callback-verifier": agent},
    )
    await run_client_query(prompt=prompt, options=options, trace=trace)
    agent_calls = [call for call in trace.tool_calls if call["name"] == "Agent"]
    delegated_prompt = (
        str(agent_calls[0]["input"].get("prompt", "")) if agent_calls else ""
    )

    return {
        "experiment": "isolate",
        "trace": trace.to_dict(),
        "score": {
            "parent_records": len(parent_records),
            "delegated_prompt_characters": len(delegated_prompt),
            "delegated_contains_required": all(
                value in delegated_prompt for value in ("E1", "E2")
            ),
            "delegated_contains_unrelated": "P01" in delegated_prompt,
            "subagent_calls": len(agent_calls),
            "artifact_bytes": artifact.stat().st_size,
            "artifact_summary_characters": summary_chars,
            "artifact_exposure_ratio": summary_chars / artifact.stat().st_size,
        },
    }
